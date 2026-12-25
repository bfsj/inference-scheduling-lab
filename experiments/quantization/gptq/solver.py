"""Grouped W4 post-training quantization. No model loader or CUDA required here."""
import torch

GROUP=128
BITS=4
BIAS=8
DAMP=.01


def scales(weight, group_size=GROUP):
    """Use the same fixed symmetric grid for both methods (one BF16 scale per row/group)."""
    n,k=weight.shape
    if k%group_size:
        raise ValueError("unhandled partial group")
    peak=weight.float().view(n,-1,group_size).abs().amax(dim=2)
    # GPTQ symmetric [-max,+max] grid divided into 15 intervals; zero at code 8.
    return torch.where(peak==0,1.0,peak/7.5).T.to(torch.bfloat16).contiguous()


def rtn(weight,s):
    n,k=weight.shape
    x=weight.float().view(n,s.shape[0],-1)
    q=(x/s.T.float().unsqueeze(-1)).round().clamp_(-8,7).to(torch.int8)
    return q.view(n,k).T.contiguous()


def curvature(inputs, damp=DAMP):
    """Return upper U with U.T @ U = inv(X.T @ X / n + damping * I)."""
    x=inputs.reshape(-1,inputs.shape[-1]).float()
    gram=x.T @ x
    gram.div_(len(x))
    ridge=damp*gram.diagonal().mean()
    gram.diagonal().add_(ridge)
    # Reversing columns/rows permits one triangular solve instead of two
    # factorizations. U H U.T = I, U has a positive diagonal.
    lower=torch.linalg.cholesky(gram.flip((0,1)))
    identity=torch.eye(len(gram),device=gram.device,dtype=gram.dtype)
    return torch.linalg.solve_triangular(lower,identity,upper=False).flip((0,1)),ridge


def gptq(weight,s,upper,block=GROUP):
    """Sequentially round columns, then defer the remaining rank-one updates to a GEMM."""
    n,k=weight.shape
    if upper.shape!=(k,k) or k%block or s.shape!=(k//block,n):
        raise ValueError("mismatched shape")
    work=weight.T.contiguous().float().clone()
    q=torch.empty((k,n),device=work.device,dtype=torch.int8)
    error=torch.empty((block,n),device=work.device,dtype=work.dtype)
    grid=s.float()
    for start in range(0,k,block):
        end=start+block
        step=grid[start//block]
        for i in range(start,end):
            col=work[i]
            rounded=(col/step).round_().clamp_(-8,7)
            q[i].copy_(rounded)
            err=error[i-start]
            torch.sub(col,rounded*step,out=err)
            err.div_(upper[i,i])
            if i+1<end:
                work[i+1:end].addcmul_(upper[i,i+1:end,None],err[None,:],value=-1)
        if end<k:
            work[end:].addmm_(upper[start:end,end:].T,error,alpha=-1)
    return q


def pack(q,s):
    """AutoGPTQ v1. N in columns. Each int32 holds eight 4-bit values along K."""
    if q.dtype!=torch.int8 or s.dtype!=torch.bfloat16:
        raise TypeError("expected signed int8 codes and BF16 scales")
    k,n=q.shape
    if n%8 or k%GROUP or s.shape!=(k//GROUP,n):
        raise ValueError("incorrect W4 group or packing shape")
    packed=torch.zeros((k//8,n),device=q.device,dtype=torch.int32)
    for i in range(8):
        bits=q[i::8].to(torch.int32).add_(BIAS)
        packed.bitwise_or_(bits.bitwise_left_shift_(4*i))
    # v1 stores zero - 1. vLLM uses the implicit +8 bias in symmetric uint4b8.
    zeros=torch.full((len(s),n//8),0x77777777,dtype=torch.int32,device=q.device)
    return {"qweight":packed,"scales":s.contiguous(),"qzeros":zeros}


def unpack(packed):
    w,s,z=(packed[k] for k in ('qweight','scales','qzeros'))
    if w.shape!=(len(s)*GROUP//8,s.shape[1]) or z.shape!=(len(s),s.shape[1]//8):
        raise ValueError("packed metadata mismatch")
    if not bool(z.eq(0x77777777).all()):
        raise ValueError("unexpected zero points")
    shift=torch.arange(8,device=w.device,dtype=torch.int32)*4
    return (((w[:,None,:] >> shift[None,:,None])&15)-BIAS).to(torch.int8).reshape(-1,w.shape[1])


def dequant(q,s):
    """Return an [N,K] BF16 tensor. The model-quality test uses this reference path."""
    k,n=q.shape
    w=q.reshape(len(s),-1,n).to(s.dtype)*s[:,None,:]
    return w.view(k,n).T.contiguous()
