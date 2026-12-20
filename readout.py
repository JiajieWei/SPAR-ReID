"""Spectral residual readout for original Unified-SADL-MDO-v2. Inputs to side training are detached."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def unit(x):
    return F.normalize(x.float(),dim=-1,eps=1e-8)

def pack(a,p,w,share):
    # Rows [a,aW] and [-pW^T,p] are mutually orthogonal even for DIFFERENT images.
    g=unit(torch.cat((a,a@w),-1))
    l=unit(torch.cat((-p@w.T,p),-1))
    z=(1-share).sqrt()*g+share.sqrt()*l
    return z,g,l

class SpectralReadout(nn.Module):
    def __init__(self,proj):
        super().__init__()
        d,h=proj.shape
        # Same fixed change of basis for all spectra, chosen only from the initialization.
        basis=torch.linalg.qr(proj.detach().float().cpu(),mode='reduced').Q
        self.register_buffer('basis',basis.contiguous())
        self.register_buffer('shift',torch.zeros(3,d))
        self.register_buffer('updates',torch.zeros((),dtype=torch.long))
        self.router=nn.Linear(d,3)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.gain=nn.Parameter(torch.zeros(3,d))
        self.logits=nn.Parameter(torch.zeros(2,3))
    @torch.no_grad()
    def update(self,patch,mod):
        # The v2 sampler has identical (identity,camera) histograms in each spectrum.
        u=unit(patch.detach())
        oh=F.one_hot(mod.long(),3).float()
        means=oh.T@u/oh.sum(0)[:,None].clamp_min(1)
        delta=means-means.mean(0,keepdim=True)
        self.shift.lerp_(delta,1.0 if self.updates.item()==0 else .02)
        self.updates.add_(1)
    def forward(self,att,patch,w,views):
        a=att.detach().float()
        p=unit(patch.detach())
        w=w.detach().float()
        scores=self.router(F.layer_norm(p,(p.size(-1),)))
        route=scores.softmax(1).detach()
        centered=p-route@self.shift
        gain=1.+.5*(route@self.gain.tanh())
        local=(centered*gain)@self.basis
        share=.08+.44*(route*self.logits[views.long()].sigmoid()).sum(1,keepdim=True)
        z,g,l=pack(a,local,w,share)
        return dict(z=z,g=g,local=l,patch=p,share=share,logits=scores)

def training_masks(y,c,m):
    same_pid=y[:,None]==y[None,:]
    distinct=c[:,None]!=c[None,:]
    same_mod=m[:,None]==m[None,:]
    return distinct & same_pid,distinct & ~same_pid,same_mod

def matched_rivals(g,neg,c,m):
    # One highest-scoring reference rival per (query, target camera, target spectrum).
    cell=c.long()*3+m.long()
    groups=torch.arange(21,device=c.device)
    valid=neg[:,None,:] & (cell[None,None,:]==groups[None,:,None])
    vals,inds=g[:,None,:].masked_fill(~valid,-2.).max(-1)
    return inds[:,cell],vals[:,cell]>-1.5

def avg(x,mask):
    return (x*mask.float()).sum()/mask.sum().clamp_min(1)

def readout_loss(r,y,c,m):
    z,g,p=r['z'],r['g'],r['patch']
    pos,neg,same=training_masks(y,c,m)
    fs=z@z.T
    gs=(g@g.T).detach()
    ps=(p@p.T).detach()
    rival,ok=matched_rivals(gs,neg,c,m)
    local_mask=pos & same & ok
    def gaps(x):
        return x-x.gather(1,rival)
    dg,dp,df=gaps(gs),gaps(ps),gaps(fs)
    # Local positive must actually win. Only teach the extra margin within a fixed camera.
    extra=(dp-dg).clamp(0.,.20)*(dp>0)
    target=dg.clamp(max=.20)+.30*extra
    local=avg(((target-df)/.05).relu().square(),local_mask)
    # For every cross-spectrum positive protect its margin vs the SAME top-10 reference
    # competitors from the entire legal mixed gallery, including same-spectrum distractors.
    k=min(10,len(y))
    val,ind=gs.masked_fill(~neg,-2.).topk(k,1)
    dgx=gs[:,:,None]-val[:,None,:]
    dfx=fs[:,:,None]-fs.gather(1,ind)[:,None,:]
    protect=(pos & ~same)[:,:,None] & (val[:,None,:]>-1.5) & (dgx>0)
    deficit=(dgx.clamp(max=.20)-dfx).relu()
    guard=avg((deficit/.05).square(),protect)
    # Every legal positive competes with all cross-camera negatives, even if the teacher failed.
    bank=(fs/.07).masked_fill(~neg,-1e4).logsumexp(1)
    ce=F.softplus(bank[:,None]-fs/.07)
    rank=.5*avg(ce,pos&same)+.5*avg(ce,pos&~same)
    fit=rank+.35*local+.70*guard
    router=F.cross_entropy(r['logits'],m)
    taught=local_mask & (extra>0)
    st={'rank':rank,'local':local,'guard':guard,'router':router,
        'mod_acc':(r['logits'].argmax(1)==m).float().mean(),
        'local_pairs':local_mask.sum(),'teach':taught.sum(),'protected':protect.sum(),
        'cross_flip':avg((dfx<=0).float(),protect),'cross_gap_drop':avg(deficit,protect),
        'teach_gain':avg(df-dg,taught),'orth_err':(g@r['local'].T).abs().amax()}
    for i,k in enumerate(['rgb','nir','tir']):
        st[k]=avg(r['share'].flatten(),m==i)
    return fit,router,{k:v.detach().float() for k,v in st.items()}

class Capture:
    def __init__(self,model):
        self.value=None
        def collect(_,args):
            self.value=args[0][0].detach().clone()
        self.handle=model.image_encoder.transformer.resblocks[-1].ln_2.register_forward_pre_hook(collect)
    def take(self,model):
        assert self.value is not None
        raw,self.value=self.value,None
        with torch.no_grad():
            return model.image_encoder.ln_post(raw).float()

def infer(model,cap,x,c,v):
    cv=model.sie_coe*model.cv_embed[c*model.view_num+v]
    _,h,pr=model.image_encoder(x,cv)
    att=cap.take(model)
    with torch.amp.autocast('cuda',enabled=False):
        patch=h[:,1:].float().mean(1)
        r=model.spectral_readout(att,patch,model.image_encoder.proj,v)
        r['baseline']=unit(torch.cat((h[:,0],pr[:,0]),1))
    return r

