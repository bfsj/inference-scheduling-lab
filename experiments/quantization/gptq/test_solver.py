"""Check the block solver against an independent shrinking-Hessian implementation."""
import unittest
import torch
from solver import GROUP, scales, rtn, gptq, curvature, pack, unpack, dequant


def brute_force(w,h,s):
    # Explicit constrained least squares on the remaining free columns.
    result=w.clone().double()
    q=torch.empty_like(result,dtype=torch.int8)
    for i in range(w.shape[1]):
        grid=s[i//8].double()
        target=(result[:,i]/grid).round().clamp(-8,7)
        q[:,i]=target
        if i+1<w.shape[1]:
            rhs=h[i+1:,i]
            correction=torch.linalg.solve(h[i+1:,i+1:],rhs)
            result[:,i+1:]+=(result[:,i]-target*grid)[:,None]*correction[None,:]
    return q.T


class SolverTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)

    def test_factor(self):
        x=torch.randn(42,24)
        x[:,2]=0
        u,ridge=curvature(x)
        h=x.T.double()@x.double()/len(x)+torch.eye(24)*ridge
        torch.testing.assert_close(u.double().T@u.double(),torch.linalg.inv(h),atol=1e-5,rtol=5e-6)
        self.assertTrue(u.tril(-1).eq(0).all())

    def test_block_solver(self):
        x=torch.randn(30,24)
        x[:,1]=.9*x[:,0]+.1*x[:,1]
        w=torch.randn(16,24)
        s=scales(w,8)
        u,ridge=curvature(x)
        h=x.T.double()@x.double()/len(x)+torch.eye(24)*ridge
        q=gptq(w,s,u,8)
        torch.testing.assert_close(q,brute_force(w,h,s))
        self.assertTrue(q.ne(rtn(w,s)).any())

    def test_diagonal(self):
        w=torch.randn(8,256)
        w[0,:128]=0
        s=scales(w)
        q=gptq(w,s,torch.eye(256))
        self.assertTrue(s.gt(0).all())
        torch.testing.assert_close(q,rtn(w,s))

    def test_v1_layout(self):
        q=torch.arange(-8,8,dtype=torch.int8).repeat(16).view(-1,1).expand(-1,16)
        s=torch.ones((2,16),dtype=torch.bfloat16)
        s[1,:]=2
        packed=pack(q,s)
        self.assertEqual(int(packed['qweight'][0,0]),0x76543210)
        self.assertEqual(int(packed['qweight'][1,0]),0xfedcba98-2**32)
        torch.testing.assert_close(unpack(packed),q)
        decoded=dequant(q,s)
        self.assertEqual(decoded[0,GROUP],-16)
        self.assertEqual(decoded[0,-1],14)
        packed['qzeros'][0,0]=0
        with self.assertRaises(ValueError):
            unpack(packed)

    def test_partial_group(self):
        with self.assertRaises(ValueError):
            scales(torch.randn(16,127))


if __name__=='__main__':
    unittest.main()
