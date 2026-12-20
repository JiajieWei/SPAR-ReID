"""Run in the new subdirectory. Original files and results are read-only."""
import unittest,torch
from readout import *
class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.w=torch.randn(24,13,requires_grad=True)
        self.s=SpectralReadout(self.w)
        self.y=torch.arange(4).repeat_interleave(6)
        self.c=torch.tensor([0,5]).repeat(12)
        self.v=(self.c>=5).long()
        self.m=torch.tensor([0,0,1,1,2,2]).repeat(4)
        self.a=torch.randn(24,24,requires_grad=True)
        self.p=torch.randn(24,24,requires_grad=True)
    def run_read(self):
        return self.s(self.a,self.p,self.w,self.v)
    def test_orth_all_pairs(self):
        self.s.logits.data.normal_()
        r=self.run_read()
        z,g,p,share=[r[k] for k in ['z','g','local','share']]
        self.assertLess((g@p.T).abs().max().item(),2e-6)
        dot=(1-share).sqrt()*g
        dot2=share.sqrt()*p
        torch.testing.assert_close(z@z.T,dot@dot.T+dot2@dot2.T)
        torch.testing.assert_close(z.norm(dim=1),torch.ones(24))
    def test_grad_isolation(self):
        loss,route,st=readout_loss(self.run_read(),self.y,self.c,self.m)
        (loss+route).backward()
        for param in self.s.parameters():
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum()>0
        assert all(t.grad is None for t in (self.w,self.a,self.p))
    def test_rivals(self):
        pos,neg,same=training_masks(self.y,self.c,self.m)
        assert not ((self.c[:,None]==self.c)&(pos|neg)).any()
        assert not (pos&neg).any()
        g=unit(self.a)@unit(self.a).T
        ix,ok=matched_rivals(g,neg,self.c,self.m)
        for i,j in (pos&ok).nonzero():
            k=ix[i,j]
            assert self.y[k]!=self.y[i] and self.c[k]==self.c[j]!=self.c[i]
            assert self.m[k]==self.m[j]
            assert g[i,k]==g[i,(self.y!=self.y[i])&(self.c==self.c[j])&(self.m==self.m[j])].max()
    def test_empty_and_single_pid(self):
        for y,c in [(self.y,self.c*0),(self.y*0,self.c)]:
            fit,route,s=readout_loss(self.run_read(),y,c,self.m)
            assert torch.isfinite(fit+route) and s['teach']==s['protected']==0
    def test_shift(self):
        self.s.update(self.p,self.m)
        torch.testing.assert_close(self.s.shift.sum(0),torch.zeros(24),atol=1e-6,rtol=0)
    def test_eval_independent(self):
        self.s.update(self.p,self.m)
        self.s.eval()
        old=self.s.shift.clone()
        r=self.run_read()
        p=self.s(self.a[:1],self.p[:1],self.w,self.v[:1])
        torch.testing.assert_close(p['z'],r['z'][:1])
        assert torch.equal(old,self.s.shift)
    def test_permutation(self):
        a,_,_=readout_loss(self.run_read(),self.y,self.c,self.m)
        i=torch.randperm(len(self.m))
        b,_,_=readout_loss(self.s(self.a[i],self.p[i],self.w,self.v[i]),self.y[i],self.c[i],self.m[i])
        torch.testing.assert_close(a,b)
    def test_cross_damage(self):
        y=torch.tensor([0,0,1,1])
        c=torch.tensor([0,2,2,0])
        m=torch.tensor([0,1,1,0])
        g=F.one_hot(y,2).float()
        z=g[[0,2,1,3]]
        r=dict(g=g,local=g,z=g,patch=g,share=torch.ones(4,1),logits=torch.zeros(4,3))
        assert readout_loss(r,y,c,m)[-1]['guard']==0
        r['z']=z
        assert readout_loss(r,y,c,m)[-1]['guard']>0
if __name__=='__main__':unittest.main()

