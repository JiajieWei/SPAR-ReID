"""Stage-1 proven extraction and reference helpers; clean only."""
import argparse, csv, hashlib, json, math, os, random, sys, tempfile, time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F

SCHEME = 'scheme1_balanced_disjoint'
MODELS = {
    'D1': 'D1_SDFT', 'D2': 'D2_SDFT_OSP', 'D3': 'D3_SDFT_CDI',
    'D4': 'D4_OSP_CDI', 'D5': 'DFPT_v1', 'CleanPass': 'D5_DFPT_CleanPass',
}
KEYS = ('z_vis','z_proj','slots','slot_conf','q_score','slot_ent')


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def finite(x):
    return float(x) if np.isfinite(x) else None


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(4*1024*1024), b''): h.update(data)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def cat_feature(out):
    return F.normalize(torch.cat([out['z_vis'],out['z_proj']],dim=-1).float(),dim=-1)


def summarize(a):
    a=np.asarray(a,dtype=float).reshape(-1); a=a[np.isfinite(a)]
    if not len(a): return {'n':0}
    return dict(n=int(len(a)),mean=float(a.mean()),std=float(a.std()),q05=float(np.quantile(a,.05)),q50=float(np.quantile(a,.5)),q95=float(np.quantile(a,.95)))


def spearman(a,b):
    from scipy.stats import spearmanr
    a,b=np.asarray(a),np.asarray(b); keep=np.isfinite(a)&np.isfinite(b)
    if keep.sum()<3 or np.ptp(a[keep])==0 or np.ptp(b[keep])==0: return None
    return finite(spearmanr(a[keep],b[keep]).statistic)


def make_csv(path, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


@torch.no_grad()
def extract(cfg,loaders,dual,net,model,device,forward):
    ev=dual.primary; total=len(loaders.validation.dataset); n=len(dual.needed_sorted)
    assert total==len(dual.needed_mask)
    zv=torch.empty((total,768)); zp=torch.empty((total,512))
    leaf=[torch.empty((n,8,256),dtype=torch.float16),torch.empty((n,8)),torch.empty(n),torch.empty(n)]
    cam_expected=np.concatenate([ev.q_cams,ev.g_cams]); pid_expected=np.concatenate([ev.q_pids,ev.g_pids]); view_expected=np.concatenate([ev.q_views,ev.g_views])
    offset=0
    def ext(bk,idx):
        with torch.amp.autocast('cuda'):
            return net.extract_per_image(bk['z_vis'][idx].float(),bk['z_proj'][idx].float(),bk['patch_vis'][idx].float(),bk['patch_proj'][idx].float())
    for images,pids,cams,views in loaders.validation:
        bs=len(images); end=offset+bs
        if not np.array_equal(np.asarray(cams),cam_expected[offset:end]) or not np.array_equal(np.asarray(pids),pid_expected[offset:end]) or not np.array_equal(np.asarray(views),view_expected[offset:end]):
            raise RuntimeError(f'validation order/labels mismatch at offset {offset}; inspect whumars.data')
        images,cams,views=images.to(device),cams.to(device),views.to(device)
        with torch.amp.autocast('cuda'): bk=forward(model,images,cfg,cam_label=cams,view_label=views)
        zv[offset:end]=bk['z_vis'].float().cpu(); zp[offset:end]=bk['z_proj'].float().cpu()
        loc=np.flatnonzero(dual.needed_mask[offset:end]); ix=torch.as_tensor(loc,device=device)
        if len(loc):
            compact=[dual.pool_to_compact[offset+int(i)] for i in loc]
            for target,value in zip(leaf,ext(bk,ix)): target[compact]=value.detach().cpu().to(target.dtype)
        offset=end
        if offset//10000 != (offset-bs)//10000: print(f'  extract {offset}/{total}',flush=True)
    assert offset==total
    return zv,zp,leaf


def paired_ci(a,b,pids,seed):
    """Cluster bootstrap over identities; query-weighted statistic, fixed checkpoint."""
    a,b,pids=np.asarray(a),np.asarray(b),np.asarray(pids); ok=np.isfinite(a)&np.isfinite(b)
    if not ok.any(): return None
    ids,ix=np.unique(pids[ok],return_inverse=True); sums=np.bincount(ix,weights=(a-b)[ok]); counts=np.bincount(ix)
    rng=np.random.default_rng(seed); boot=rng.integers(len(ids),size=(1000,len(ids)))
    vals=100*sums[boot].sum(1)/counts[boot].sum(1)
    return {'delta_pp':float(100*(a-b)[ok].mean()),'ci95_pp':[float(x) for x in np.quantile(vals,[.025,.975])],'identities':len(ids),'replicates':1000}


def reference_path(root,label):
    r=root/'outputs/research'
    if label=='D5': return r/'paper1_coaf_v3_final/eval_results/dfpt_v1_ep60_unified.json'
    return r/'paper2_dfpt_ablations/eval_results'/f'{MODELS[label]}_ep60_unified.json'


