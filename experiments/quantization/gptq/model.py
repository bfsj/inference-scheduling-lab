"""Layer-at-a-time HF Qwen3 calibration and held-out scoring, without device sharding."""
from pathlib import Path
import json
from contextlib import ExitStack
from hashlib import sha256
import shutil
from time import perf_counter

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config, Qwen3RotaryEmbedding, Qwen3DecoderLayer,
)

import solver

PROJECTIONS = (
    ("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj","mlp.up_proj"),
    ("mlp.down_proj",),
)
TARGETS = tuple(proj for group in PROJECTIONS for proj in group)
META = dict(bits=4,group_size=solver.GROUP,desc_act=False,sym=True,lm_head=False,
            quant_method="gptq",checkpoint_format="gptq",damp_percent=solver.DAMP,
            modules_in_block_to_quantize=[list(group) for group in PROJECTIONS])
MODES=("rtn","gptq")


def clock(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def decoder(cfg, i, state):
    with torch.device("meta"):
        layer=Qwen3DecoderLayer(cfg,layer_idx=i)
    layer.load_state_dict(state,strict=True,assign=True)
    return layer.eval()


def forward(layer,x,rope):
    return layer(x,position_embeddings=rope,attention_mask=None,use_cache=False)


def qwen_config(path):
    cfg=Qwen3Config.from_pretrained(str(path),local_files_only=True)
    cfg._attn_implementation="sdpa"
    return cfg


def rotary(cfg,x):
    positions=torch.arange(x.shape[1],device=x.device)[None,:]
    return Qwen3RotaryEmbedding(cfg).to(x.device)(x,positions)


class State(ExitStack):
    def __init__(self,path,kind,device):
        super().__init__()
        self.device=device
        self.kind=kind
        index=path/"model.safetensors.index.json"
        files=(sorted(set(json.loads(index.read_bytes())["weight_map"].values()))
               if index.exists() else ["model.safetensors"])
        self.files=files
        self.tensors={}
        for name in files:
            obj=self.enter_context(safe_open(path/name,framework='pt',device='cpu'))
            for key in obj.keys():
                assert key not in self.tensors
                self.tensors[key]=obj

    def get(self,key):
        return self.tensors[key].get_tensor(key).to(self.device)

    def projection(self,name):
        if self.kind in MODES:
            packed={k:self.get(name+"."+k) for k in ("qweight","scales","qzeros")}
            return solver.dequant(solver.unpack(packed),packed["scales"])
        w=self.get(name+".weight")
        if self.kind=="fp8":
            scale=self.get(name+".weight_scale_inv")
            n,k=w.shape
            assert w.dtype==torch.float8_e4m3fn and scale.shape==(n//128,k//128)
            w=(w.float().view(n//128,128,k//128,128)*scale[:,None,:,None]).reshape(n,k).bfloat16()
        assert w.dtype==torch.bfloat16
        return w

    def layer(self,i):
        prefix=f"model.layers.{i}."
        weights={p+".weight":self.projection(prefix+p) for p in TARGETS}
        for name in ("input_layernorm","post_attention_layernorm","self_attn.q_norm","self_attn.k_norm"):
            weights[name+".weight"]=self.get(prefix+name+".weight")
        return weights


def encode_group(layer,x,names,prefix,storage):
    device=x.device
    t0=clock(device)
    upper,ridge=solver.curvature(x)
    sizes=[layer.get_submodule(name).weight.size(0) for name in names]
    w=torch.cat([layer.get_submodule(name).weight for name in names],dim=0)
    s=solver.scales(w)
    t1=clock(device)
    qr=solver.rtn(w,s)
    t2=clock(device)
    qg=solver.gptq(w,s,upper)
    t3=clock(device)
    stats=[]
    for name,ws,slice_s,r,g in zip(names,w.split(sizes),s.split(sizes,dim=1),
                                    qr.split(sizes,dim=1),qg.split(sizes,dim=1),strict=True):
        key=prefix+name
        record=dict(key=key,k=ws.size(1),n=ws.size(0),changed=int((r!=g).sum()))
        for method,q in zip(MODES,(r,g),strict=True):
            p=solver.pack(q,slice_s)
            assert torch.equal(solver.unpack(p),q)
            assert torch.isfinite(slice_s).all() and slice_s.gt(0).all()
            quant=solver.dequant(q,slice_s)
            record[method+"_err2"]=float((ws.float()-quant.float()).square().sum())
            storage[method].update({key+"."+k:v.cpu() for k,v in p.items()})
            if method=="gptq":
                layer.get_submodule(name).weight=torch.nn.Parameter(quant,requires_grad=False)
        record["weight2"]=float(ws.float().square().sum())
        stats.append(record)
    return dict(ridge=float(ridge),obs=x.shape[0]*x.shape[1],factor_s=t1-t0,
                rtn_s=t2-t1,gptq_s=t3-t2,pack_checks_s=clock(device)-t3,projections=stats)


def calibrate_layer(layer,x,rope,i,storage):
    prefix=f"model.layers.{i}."
    metrics=[]
    def encode(inputs,index):
        metrics.append(encode_group(layer,inputs,PROJECTIONS[index],prefix,storage))
    z=layer.input_layernorm(x)
    encode(z,0)
    # Capture the true SDPA output after replacing Q/K/V, before the O projection.
    before=[]
    hook=layer.self_attn.o_proj.register_forward_pre_hook(lambda m,args:before.append(args[0]))
    try:
        layer.self_attn(z,position_embeddings=rope,attention_mask=None,use_cache=False)
    finally:
        hook.remove()
    assert len(before)==1
    encode(before[0],1)
    h=x+layer.self_attn.o_proj(before[0])
    z=layer.post_attention_layernorm(h)
    encode(z,2)
    z=layer.mlp.act_fn(layer.mlp.gate_proj(z))*layer.mlp.up_proj(z)
    encode(z,3)
    return h+layer.mlp.down_proj(z),metrics


def store_model(source,target,weights):
    target.mkdir()
    config=json.loads((source/"config.json").read_bytes())
    config["quantization_config"]=META
    (target/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf8")
    (target/"quantize_config.json").write_text(json.dumps(META,indent=2)+"\n",encoding="utf8")
    for filename in ("tokenizer.json","tokenizer_config.json","vocab.json","merges.txt",
                     "generation_config.json","LICENSE"):
        shutil.copyfile(source/filename,target/filename)
    # All projection records are independent contiguous tensors for safetensors.
    save_file(weights,target/"model.safetensors",metadata={"format":"pt"})


@torch.inference_mode()
def quantize(source,out,cfg,calibration,device):
    t0=clock(device)
    storage={a:{} for a in MODES}
    stats=[]
    with State(source,"bf16",device) as original:
        retained={key:tensor.get_tensor(key) for key,tensor in original.tensors.items()
                  if not key.endswith("_proj.weight")}
        assert len(retained)==4*cfg.num_hidden_layers+2
        for method in MODES:
            storage[method].update(retained)
        x=F.embedding(calibration,original.get("model.embed_tokens.weight"))
        rope=rotary(cfg,x)
        for i in range(cfg.num_hidden_layers):
            t=clock(device)
            layer=decoder(cfg,i,original.layer(i))
            y,groups=calibrate_layer(layer,x,rope,i,storage)
            # Confirm the staged calculation against HF's complete quantized layer.
            check=forward(layer,x,rope)
            torch.testing.assert_close(y,check,rtol=0,atol=0)
            x=check
            assert torch.isfinite(x).all()
            duration=clock(device)-t
            print("converted",i,round(duration,3),flush=True)
            stats.append(dict(layer=i,elapsed_s=duration,groups=groups))
            del layer,y
        storage_sizes={}
        end_convert=clock(device)
        for method in MODES:
            t=clock(device)
            store_model(source,out/method,storage[method])
            storage_sizes[method]=dict(tensor_bytes=sum(t.nbytes for t in storage[method].values()),
                                  file_bytes=(out/method/"model.safetensors").stat().st_size,
                                  save_s=clock(device)-t)
    return dict(layers=stats,sizes=storage_sizes,conversion_s=end_convert-t0)


def loss_metrics(embedding,normalization,xs,targets,cfg):
    """No random sampling. Each position predicts exactly the next recorded token."""
    flattened={name:x[:,:-1,:].reshape(-1,cfg.hidden_size) for name,x in xs.items()}
    targets=targets[:,1:].reshape(-1)
    scores={name:[] for name in xs}
    for start in range(0,len(targets),128):
        y=targets[start:start+128]
        for name,x in flattened.items():
            data=x[start:start+len(y)].float()
            data=normalization*(data*torch.rsqrt(data.square().mean(-1,keepdim=True)
                                                  +cfg.rms_norm_eps)).bfloat16()
            logits=F.linear(data,embedding).float()
            logp=F.log_softmax(logits,dim=-1)
            pred=logits.argmax(dim=-1)
            if name=="bf16":
                teacher=logp
                top=pred
            nll=-logp.gather(1,y[:,None]).squeeze(1)
            kl=(teacher.exp()*(teacher-logp)).sum(-1)
            scores[name].append(torch.stack((nll,kl,(pred==y).float(),(pred==top).float()),dim=-1))
    return {name:torch.cat(rows).view(-1,255,4).sum(dim=1,dtype=torch.float64).tolist()
            for name,rows in scores.items()}


@torch.inference_mode()
def evaluate(paths,cfg,held,device):
    """All arms use dequantized BF16 matrices in the same HF forward."""
    stats=[]
    with ExitStack() as stack:
        sources={name:stack.enter_context(State(path,name,device)) for name,path in paths.items()}
        base=sources["bf16"]
        embedding=base.get("model.embed_tokens.weight")
        normalization=base.get("model.norm.weight")
        for state in sources.values():
            assert torch.equal(embedding,state.get("model.embed_tokens.weight"))
            assert torch.equal(normalization,state.get("model.norm.weight"))
        xs={name:F.embedding(held,embedding) for name in sources}
        rope=rotary(cfg,xs["bf16"])
        for i in range(cfg.num_hidden_layers):
            t=clock(device)
            ref=xs["bf16"]
            metrics={}
            for name,state in sources.items():
                layer=decoder(cfg,i,state.layer(i))
                if name=="bf16":
                    original=forward(layer,ref,rope)
                    denom=original.float().square().sum()
                    xs[name]=original
                else:
                    # Isolated layer drift on the same BF16 input and accumulated drift.
                    local=forward(layer,ref,rope)
                    xs[name]=forward(layer,xs[name],rope)
                    metrics[name]=dict(local_err2=float((local.float()-original.float()).square().sum()),
                            prefix_err2=float((xs[name].float()-original.float()).square().sum()))
                del layer
            stats.append(dict(layer=i,energy=float(denom),arms=metrics))
            print("evaluated",i,round(clock(device)-t,3),flush=True)
        results=loss_metrics(embedding,normalization,xs,held,cfg)
    return dict(layers=stats,documents=results)
