#!/usr/bin/env python3
"""Unified SADL-MDO Stage-2 60-Epoch Trainer for 1000ID MQAS (DFPT-Free, Unified SQ+MQ).

Architecture (<0.30M total new inference params, zero DFPT, zero inference metadata):
  1. ContentAdaptiveLoRAFiLM on ViT blocks 8-11 (~0.20M, zero-init, bounded 0.5*tanh)
     + linear DropPath (0 -> 0.10) + 60-epoch smooth Cosine LR (warmup 5ep).
  2. Train-Only 3-Stripe Horizontal Part Auxiliary (Top/Mid/Bot of 16x8 patches, 0 inference overhead)
     + CosineCircleMetricLoss (smooth multi-positive cosine metric across h_last, h_vis, h_proj).
  3. Dual-stream Global + Per-Modality SADL (arXiv:2611.21596v1) on H -> BNNeck -> Z in FP32.
  4. DFPT-Free Unified Pure/Mixed-State MDO (~83K params, native 1280D):
     - K=1 (SQ): exact pure state === native single-query cosine retrieval (zero SQ harm).
     - K>=2 (HoMQ-2 / HeMQ-3 / HeMQ-6): mixed-state density operator + Rényi-Born measurement.

Evaluates FULL 4-protocol MQAS (BOTH Unified MDO-Born AND Backbone-Mean) every 10 epochs
(Ep 10, 20, 30, 40, 50, 60) and runs official_eval on Backbone-Mean + saves full checkpoints.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
CODE_DIR = PROJECT_ROOT
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from whumars.runtime import initialize, make_local_model
from whumars.engine import configure_stage, cache_text, load_weights
from whumars.data import seed_worker
from loss.softmax_loss import CrossEntropyLabelSmooth
from solver.make_optimizer_prompt import make_optimizer_2stage
from coaf_module import ScenarioAwarePKMBatchSampler
from frozen_common import seed_all

from mqas_data import load_mqas_train_records, MQASImageDataset, MQASTestRecordsDataset, build_clip_transforms
from mqas_eval import (
    load_mqas_bundle,
    evaluate_groups_gpu,
    summarize_protocol,
    save_features_pt,
    write_results_csv_json,
    format_summary_lines,
    camera_id,
    platform_type,
)
from sadl_losses import GlobalModalitySADLLoss, CosineCircleMetricLoss
from unified_sadl_mdo import (
    attach_droppath_and_film,
    TrainOnlyStripeAuxHead,
    UnifiedPureMixedMDO,
    compute_unified_mdo_batch_loss,
)


def forward_backbone_full(model, x, cfg, cam_label=None, view_label=None):
    """Exposes CLS (h_last, h_vis, h_proj), BNNeck endpoints (z_vis, z_proj), and 128 spatial patches."""
    if cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW and cam_label is not None and view_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[cam_label * model.view_num + view_label]
    elif cfg.MODEL.SIE_CAMERA and cam_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[cam_label]
    elif cfg.MODEL.SIE_VIEW and view_label is not None:
        cv_embed = model.sie_coe * model.cv_embed[view_label]
    else:
        cv_embed = None

    image_features_last, image_features, image_features_proj = model.image_encoder(x, cv_embed)
    h_last = image_features_last[:, 0]
    h_vis = image_features[:, 0]
    h_proj = image_features_proj[:, 0]
    patch_vis = image_features[:, 1:]           # [N, 128, 768]

    z_vis = model.bottleneck(h_vis)
    z_proj = model.bottleneck_proj(h_proj)
    cls_vis = model.classifier(z_vis)
    cls_proj = model.classifier_proj(z_proj)

    return {
        'scores': [cls_vis, cls_proj],
        'h_last': h_last,
        'h_vis': h_vis,
        'h_proj': h_proj,
        'z_vis': z_vis,
        'z_proj': z_proj,
        'patch_vis': patch_vis,
        'h_cat': torch.cat([h_vis, h_proj], dim=1),  # native 1280D
    }


def cosine_warmup_lr_lambda(epoch_idx: int, total_epochs: int, warmup_epochs: int, min_ratio: float = 0.02, warmup_init: float = 0.1):
    ep = max(1, epoch_idx)
    if ep <= warmup_epochs:
        if warmup_epochs <= 1:
            return 1.0
        alpha = (ep - 1) / float(warmup_epochs - 1)
        return warmup_init + (1.0 - warmup_init) * alpha
    t = (ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    t = min(max(t, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t))


def save_ckpt(path: Path, model, film_adapters, part_head, mdo, opt, scaler, epoch: int, meta: dict):
    tmp = path.with_suffix('.tmp')
    torch.save(
        {
            'model': model.state_dict(),
            'film_adapters': film_adapters.state_dict(),
            'part_head': part_head.state_dict(),
            'mdo': mdo.state_dict(),
            'optimizer': opt.state_dict(),
            'scaler': scaler.state_dict(),
            'epoch': epoch,
            'meta': meta,
            'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(),
        },
        tmp,
    )
    os.replace(tmp, path)


def update_link(link_path: Path, target_name: str):
    tmp = link_path.with_name(link_path.name + '.link.tmp')
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    os.symlink(target_name, tmp)
    os.replace(tmp, link_path)


@torch.no_grad()
def extract_mqas_features(cfg, model, film_adapters, bundle, device, batch_size=128, workers=4):
    model.eval()
    film_adapters.eval()
    _, val_tf = build_clip_transforms(cfg)
    ds_test = MQASTestRecordsDataset(bundle['ds'], bundle['records'], val_tf)
    dl_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    feats = []
    for images, _, cams, views, _ in dl_test:
        images = images.to(device, non_blocking=True)
        cams = cams.to(device, non_blocking=True) if cfg.MODEL.SIE_CAMERA else None
        views = views.to(device, non_blocking=True) if cfg.MODEL.SIE_VIEW else None
        with amp.autocast('cuda'):
            f = model(images, cam_label=cams, view_label=views)
        feats.append(f.float().cpu())
    all_feats = torch.cat(feats, dim=0)
    assert all_feats.shape == (len(bundle['records']), 1280) and torch.isfinite(all_feats).all()
    return all_feats


@torch.no_grad()
def evaluate_mdo_groups_gpu(
    mdo: UnifiedPureMixedMDO,
    q_unit: torch.Tensor,
    g_unit: torch.Tensor,
    groups: list,
    gallery_records: list,
    query_records: list,
    lookup: dict,
    chunk_size: int = 64,
    device: torch.device = None,
):
    """Exact GPU camera-excluded AP / CMC evaluation using UnifiedPureMixedMDO Rényi-Born scoring.

    Mirrors mqas_eval.evaluate_groups_gpu identically (same cam_buckets, exact schema, GPU argsort).
    """
    from collections import defaultdict
    mdo.eval()
    n = len(groups)
    rec_lookup = {r['image_id']: r for r in query_records}
    g_pids = np.array([int(r['pid']) for r in gallery_records], dtype=np.int64)
    g_cams = np.array([camera_id(r) for r in gallery_records], dtype=np.int64)
    gf = F.normalize(g_unit.float(), dim=1).to(device)

    cam_buckets = defaultdict(list)
    for i, grp in enumerate(groups):
        cams = tuple(sorted({camera_id(rec_lookup[k]) for k in grp['image_ids']}))
        cam_buckets[cams].append(i)

    per_group = [None] * n
    for cams, indices in sorted(cam_buckets.items()):
        keep_mask = ~np.isin(g_cams, cams)
        keep_idx = np.flatnonzero(keep_mask)
        g_sub = gf[torch.from_numpy(keep_idx).to(device)]
        gp_sub = torch.from_numpy(g_pids[keep_idx]).to(device)
        idx_arr = np.asarray(indices, dtype=np.int64)
        qp_all = torch.tensor([int(groups[i]['pid']) for i in indices], dtype=torch.long, device=device)

        for start in range(0, len(idx_arr), chunk_size):
            end = min(start + chunk_size, len(idx_arr))
            bi = idx_arr[start:end]
            idx_mat = [[lookup[iid] for iid in groups[int(gi)]['image_ids']] for gi in bi]
            states = q_unit[torch.tensor(idx_mat, dtype=torch.long)].to(device, non_blocking=True)
            st = mdo.build_state(states)
            sim = mdo.score(st, g_sub)
            if not torch.isfinite(sim).all():
                raise RuntimeError('Non-finite MDO similarity scores during MQAS evaluation')
            order = torch.argsort(sim, dim=1, descending=True)
            matches = (gp_sub[order] == qp_all[start:end, None]).cpu().numpy()
            for j, row_match in enumerate(matches):
                gi = int(bi[j])
                grp = groups[gi]
                pos = np.flatnonzero(row_match)
                if len(pos) == 0:
                    raise RuntimeError(f"Group {grp['group_id']} has 0 positives after camera exclusion!")
                per_group[gi] = {
                    'group_id': grp['group_id'],
                    'pair_id': grp['pair_id'],
                    'pid': int(grp['pid']),
                    'valid': True,
                    'platform_type': platform_type([rec_lookup[k] for k in grp['image_ids']]),
                    'excluded_cameras': list(cams),
                    'effective_gallery_images': int(len(keep_idx)),
                    'positive_gallery_images': int(len(pos)),
                    'mAP': float(np.mean(np.arange(1, len(pos) + 1, dtype=np.float64) / (pos + 1.0))),
                    'mINP': float(len(pos) / (pos[-1] + 1.0)),
                    'Rank-1': float(pos[0] < 1),
                    'Rank-5': float(pos[0] < 5),
                    'Rank-10': float(pos[0] < 10),
                }
            del sim, order, matches
        del g_sub, gp_sub

    return per_group


@torch.no_grad()
def evaluate_unified_mqas(
    cfg, model, film_adapters, mdo, bundle, out_dir: Path, device,
    chunk=64, workers=4, run_official=False, meta=None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_feats = extract_mqas_features(cfg, model, film_adapters, bundle, device, batch_size=128, workers=workers)
    n_q = len(bundle['query'])
    q_raw = raw_feats[:n_q]
    g_raw = raw_feats[bundle['gallery_order']]
    q_unit = F.normalize(q_raw.float(), dim=1)
    g_unit = F.normalize(g_raw.float(), dim=1)
    lookup = {r['image_id']: i for i, r in enumerate(bundle['query'])}

    # 1. Exact Single-Query evaluation (K=1 pure state === native cosine!)
    sq_groups = bundle['groups']['SQ']
    sq_idx = [lookup[g['image_ids'][0]] for g in sq_groups]
    sq_per = evaluate_groups_gpu(q_unit[sq_idx], g_unit, sq_groups, bundle['gallery'], bundle['query'], chunk_size=128, device=device)
    sq_ap_by_img = {sq_groups[i]['image_ids'][0]: sq_per[i]['mAP'] for i in range(len(sq_groups))}

    # 2. Unified MDO-Born evaluation (K=2, 3, 6)
    mdo_rows = []
    mdo_rows.extend(summarize_protocol('SQ', sq_per, best_single_ap=None))
    mean_rows = []
    mean_rows.extend(summarize_protocol('SQ', sq_per, best_single_ap=None))

    for proto in ('HoMQ-2', 'HeMQ-3', 'HeMQ-6'):
        grps = bundle['groups'][proto]
        best_single = np.array([max(sq_ap_by_img[k] for k in g['image_ids']) for g in grps], dtype=np.float64)

        # MDO-Born scoring
        per_mdo = evaluate_mdo_groups_gpu(
            mdo, q_unit, g_unit, grps, bundle['gallery'], bundle['query'],
            lookup=lookup, chunk_size=chunk, device=device,
        )
        mdo_rows.extend(summarize_protocol(proto, per_mdo, best_single_ap=best_single))

        # Parameter-free Backbone-Mean scoring for direct side-by-side comparison
        fused_list = [F.normalize(q_unit[[lookup[k] for k in g['image_ids']]].mean(dim=0), dim=0) for g in grps]
        fused = torch.stack(fused_list, dim=0)
        per_mean = evaluate_groups_gpu(fused, g_unit, grps, bundle['gallery'], bundle['query'], chunk_size=128, device=device)
        mean_rows.extend(summarize_protocol(proto, per_mean, best_single_ap=best_single))

    write_results_csv_json(mdo_rows, out_dir, 'gpu_mqas_mdo_results')
    write_results_csv_json(mean_rows, out_dir, 'gpu_mqas_mean_results')

    if run_official:
        cache_path = out_dir / 'features.pt'
        save_features_pt(bundle, raw_feats, cache_path, metadata=meta or {})
        off_dir = out_dir / 'official_eval'
        if off_dir.exists():
            import shutil
            shutil.rmtree(off_dir)
        cmd = [
            sys.executable,
            str(bundle['mqas_dir'] / 'tools' / 'evaluate_mq_expanded.py'),
            '--cache', str(cache_path),
            '--output', str(off_dir),
        ]
        subprocess.run(cmd, cwd=str(bundle['mqas_dir']), check=True)
    return mdo_rows, mean_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mqas-dir', default=str(PROJECT_ROOT / 'MQAS-protocols/1000ID'))
    ap.add_argument('--config', default=str(PROJECT_ROOT / 'configs/person/vit_whumars.yml'))
    ap.add_argument('--stage1', default=os.environ.get('SPAR_STAGE1', '/data/weijiajie/code/HDCL/CLIP-ReID/outputs/whumars/WHU-MARS-1000_20261130_171601_251101/stage1_120.pth'))
    ap.add_argument('--output', required=True)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--warmup-epochs', type=int, default=5)
    ap.add_argument('--base-lr', type=float, default=5e-6)
    ap.add_argument('--head-lr-mult', type=float, default=10.0)
    ap.add_argument('--lr-min-ratio', type=float, default=0.02)
    ap.add_argument('--drop-path', type=float, default=0.10)
    ap.add_argument('--film-start-block', type=int, default=8)
    ap.add_argument('--film-rank', type=int, default=16)
    ap.add_argument('--part-weight', type=float, default=0.15)
    ap.add_argument('--metric-weight', type=float, default=1.0)
    ap.add_argument('--circle-margin', type=float, default=0.25)
    ap.add_argument('--circle-gamma', type=float, default=24.0)
    ap.add_argument('--circle-scale', type=float, default=1.5)
    ap.add_argument('--sadl-lambda-d', type=float, default=0.30)
    ap.add_argument('--sadl-lambda-s', type=float, default=0.50)
    ap.add_argument('--sadl-mod-weight', type=float, default=0.50)
    ap.add_argument('--mdo-weight', type=float, default=0.25)
    ap.add_argument('--mdo-tau', type=float, default=0.05)
    ap.add_argument('--mdo-vne-floor', type=float, default=0.25)
    ap.add_argument('--mdo-vne-weight', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--ckpt-period', type=int, default=10)
    ap.add_argument('--eval-period', type=int, default=10)
    ap.add_argument('--eval-chunk', type=int, default=64)
    ap.add_argument('--smoke-steps', type=int, default=0)
    ap.add_argument('--resume', default='')
    args = ap.parse_args()

    out = Path(args.output).resolve()
    init_out = str(out / f'resume_{int(time.time())}') if (args.resume and out.exists()) else str(out)
    ns = SimpleNamespace(
        config_file=args.config,
        output=init_out,
        stage1_checkpoint=args.stage1,
        smoke_steps=args.smoke_steps,
        opts=[
            'SOLVER.SEED', str(args.seed),
            'SOLVER.STAGE2.MAX_EPOCHS', str(args.epochs),
            'SOLVER.STAGE2.BASE_LR', str(args.base_lr),
            'SOLVER.STAGE2.EVAL_PERIOD', str(args.eval_period),
            'SOLVER.STAGE2.CHECKPOINT_PERIOD', str(args.ckpt_period),
            'DATALOADER.NUM_WORKERS', str(args.workers),
        ],
    )
    cfg, _, logger = initialize(ns, testing=False)
    seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    bundle = load_mqas_bundle(Path(args.mqas_dir))
    _, train_ds_info = load_mqas_train_records(Path(args.mqas_dir))
    logger.info(
        '[Unified-SADL-MDO] Loaded %s | train=%d (%d IDs, %d cams) | query_pool=%d | gallery_full=%d',
        args.mqas_dir, len(train_ds_info.train), train_ds_info.num_classes, train_ds_info.num_cameras,
        len(bundle['query']), len(bundle['gallery']),
    )

    train_tf, _ = build_clip_transforms(cfg)
    sampler = ScenarioAwarePKMBatchSampler(
        train_ds_info.train,
        num_modalities=3,
        per_modality=cfg.SOLVER.STAGE2.IMS_PER_BATCH,
        instances=cfg.DATALOADER.NUM_INSTANCE,
        seed=args.seed,
    )
    dl = DataLoader(
        MQASImageDataset(train_ds_info.train, train_tf),
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    model = make_local_model(cfg, train_ds_info)
    device = next(model.parameters()).device
    load_weights(model, args.stage1)
    anchors = cache_text(cfg, model).detach()
    configure_stage(model, 2)

    # Attach DropPath (all 12 blocks) + zero-init Content-Adaptive LoRA-FiLM (blocks 8-11)
    film_adapters = attach_droppath_and_film(
        model,
        drop_path_rate=args.drop_path,
        film_start_block=args.film_start_block,
        film_rank=args.film_rank,
    ).to(device)
    part_head = TrainOnlyStripeAuxHead(dim=768, num_classes=model.num_classes).to(device)
    mdo = UnifiedPureMixedMDO(feat_dim=1280, hidden_dim=64, lam_max=0.55).to(device)

    n_film = sum(p.numel() for p in film_adapters.parameters())
    n_mdo = sum(p.numel() for p in mdo.parameters())
    n_part = sum(p.numel() for p in part_head.parameters())
    logger.info(
        '[Unified-SADL-MDO] New params: FiLM=%.1fK | MDO=%.1fK (total infer=%.1fK) | TrainOnlyPart=%.1fK',
        n_film / 1e3, n_mdo / 1e3, (n_film + n_mdo) / 1e3, n_part / 1e3,
    )

    xent = CrossEntropyLabelSmooth(num_classes=model.num_classes)
    cos_metric = CosineCircleMetricLoss(
        margin=args.circle_margin,
        gamma=args.circle_gamma,
        scale=args.circle_scale,
    )
    sadl_fn = GlobalModalitySADLLoss(
        lambda_d=args.sadl_lambda_d,
        lambda_s=args.sadl_lambda_s,
        mod_weight=args.sadl_mod_weight,
    )

    dummy_center = nn.Linear(1, 1, bias=False).to(device)
    opt, _ = make_optimizer_2stage(cfg, model, dummy_center)
    head_lr = args.base_lr * args.head_lr_mult
    new_params = list(film_adapters.parameters()) + list(part_head.parameters()) + list(mdo.parameters())
    opt.add_param_group({'params': new_params, 'lr': head_lr, 'weight_decay': cfg.SOLVER.STAGE2.WEIGHT_DECAY})
    base_lrs = [pg['lr'] for pg in opt.param_groups]
    scaler = amp.GradScaler('cuda')

    meta = {
        'method': 'Unified-SADL-MDO-DFPTFree',
        'mqas_dir': str(args.mqas_dir),
        'stage1': str(args.stage1),
        'config': str(args.config),
        'epochs': args.epochs,
        'warmup_epochs': args.warmup_epochs,
        'base_lr': args.base_lr,
        'head_lr': head_lr,
        'lr_min_ratio': args.lr_min_ratio,
        'drop_path': args.drop_path,
        'film_start_block': args.film_start_block,
        'film_rank': args.film_rank,
        'part_weight': args.part_weight,
        'metric_weight': args.metric_weight,
        'circle_margin': args.circle_margin,
        'circle_gamma': args.circle_gamma,
        'circle_scale': args.circle_scale,
        'sadl_lambda_d': args.sadl_lambda_d,
        'sadl_lambda_s': args.sadl_lambda_s,
        'sadl_mod_weight': args.sadl_mod_weight,
        'mdo_weight': args.mdo_weight,
        'mdo_tau': args.mdo_tau,
        'mdo_vne_floor': args.mdo_vne_floor,
        'mdo_vne_weight': args.mdo_vne_weight,
        'seed': args.seed,
        'eval_period': args.eval_period,
        'manifest_sha256': bundle['manifest_hashes'],
    }
    (out / 'run_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    logger.info('[Unified-SADL-MDO] Config: %s', json.dumps({k: v for k, v in meta.items() if k != 'manifest_sha256'}))

    seed_all(args.seed + 10000)
    start_ep = 1
    best_sq_map = -1.0
    if args.resume:
        ckpt_path = out / 'latest.pth' if args.resume == 'auto' else Path(args.resume)
        if ckpt_path.exists():
            sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            model.load_state_dict(sd['model'], strict=True)
            film_adapters.load_state_dict(sd['film_adapters'], strict=True)
            part_head.load_state_dict(sd['part_head'], strict=True)
            mdo.load_state_dict(sd['mdo'], strict=True)
            opt.load_state_dict(sd['optimizer'])
            scaler.load_state_dict(sd['scaler'])
            start_ep = int(sd['epoch']) + 1
            best_sq_map = float(sd.get('meta', {}).get('best_sq_map', -1.0))
            random.setstate(sd['python_rng'])
            np.random.set_state(sd['numpy_rng'])
            torch.set_rng_state(sd['torch_rng'])
            torch.cuda.set_rng_state_all(sd['cuda_rng'])
            logger.info('[Unified-SADL-MDO] Resumed from %s -> start_ep=%d', ckpt_path, start_ep)

    max_ep = 1 if args.smoke_steps else args.epochs
    for ep in range(start_ep, max_ep + 1):
        t0 = time.monotonic()
        sampler.set_epoch(ep)
        lr_mult = cosine_warmup_lr_lambda(ep, args.epochs, args.warmup_epochs, min_ratio=args.lr_min_ratio, warmup_init=0.1)
        for pg, base_l in zip(opt.param_groups, base_lrs):
            pg['lr'] = base_l * lr_mult

        model.train()
        film_adapters.train()
        part_head.train()
        mdo.train()

        meters = {k: 0.0 for k in (
            'loss', 'id', 'i2t', 'cos', 'part', 'sadl', 'mdo',
            'vis_fH', 'vis_mod_fH', 'vis_erank', 'vis_q', 'vis_kexc', 'vis_act',
            'proj_fH', 's2_k3', 's2_k6', 'lam_k6', 'born_p',
        )}
        steps = 0

        for images, targets, cams, views, mods in dl:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            cams = cams.to(device, non_blocking=True)
            views = views.to(device, non_blocking=True)
            mods = mods.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda'):
                cam_in = cams if cfg.MODEL.SIE_CAMERA else None
                view_in = views if cfg.MODEL.SIE_VIEW else None
                fwd = forward_backbone_full(model, images, cfg, cam_label=cam_in, view_label=view_in)

                loss_id = sum(xent(s, targets) for s in fwd['scores'])
                loss_i2t = xent(fwd['h_proj'] @ anchors.T, targets)
                part_logits = part_head(fwd['patch_vis'])
                loss_part = sum(xent(pl, targets) for pl in part_logits) / float(len(part_logits))

            # Strict FP32 geometry: CosineCircle + SADL + Unified MDO
            loss_cos = (
                cos_metric(fwd['h_last'], targets)
                + cos_metric(fwd['h_vis'], targets)
                + cos_metric(fwd['h_proj'], targets)
            )
            loss_sadl, st_sadl = sadl_fn(
                fwd['h_vis'], fwd['z_vis'],
                fwd['h_proj'], fwd['z_proj'],
                targets, mods,
            )
            loss_mdo, st_mdo = compute_unified_mdo_batch_loss(
                mdo, fwd['h_cat'], targets, mods,
                tau=args.mdo_tau,
                vne_floor=args.mdo_vne_floor,
                vne_weight=args.mdo_vne_weight,
            )

            loss = (
                cfg.MODEL.ID_LOSS_WEIGHT * loss_id
                + cfg.MODEL.I2T_LOSS_WEIGHT * loss_i2t
                + args.metric_weight * loss_cos
                + args.part_weight * loss_part
                + loss_sadl
                + args.mdo_weight * loss_mdo
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at ep={ep} step={steps}: {loss}')

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            steps += 1
            meters['loss'] += float(loss.detach())
            meters['id'] += float(loss_id.detach())
            meters['i2t'] += float(loss_i2t.detach())
            meters['cos'] += float(loss_cos.detach())
            meters['part'] += float(loss_part.detach())
            meters['sadl'] += float(loss_sadl.detach())
            meters['mdo'] += float(loss_mdo.detach())
            sv, sp = st_sadl['vis'], st_sadl['proj']
            meters['vis_fH'] += sv['f_H']
            meters['vis_mod_fH'] += sv['mod_f_H']
            meters['vis_erank'] += sv['erank_H']
            meters['vis_q'] += sv['q']
            meters['vis_kexc'] += sv['k_exc']
            meters['vis_act'] += sv['active']
            meters['proj_fH'] += sp['f_H']
            meters['s2_k3'] += st_mdo.get('s2_k3', 0.0)
            meters['s2_k6'] += st_mdo.get('s2_k6', 0.0)
            meters['lam_k6'] += st_mdo.get('lam_k6', 0.0)
            meters['born_p'] += st_mdo.get('born_p', 8.0)

            if steps % 100 == 0 or (args.smoke_steps and steps >= args.smoke_steps):
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                logger.info(
                    '[Unified-SADL-MDO] ep=%d/%d step=%d/%d loss=%.4f id=%.3f i2t=%.3f cos=%.3f part=%.3f sadl=%.3f mdo=%.3f | '
                    'vis[fH=%.3f mod_fH=%.3f er=%.1f q=%.3f ke=%.3f act=%.0f%%] '
                    'mdo[s2_3=%.3f s2_6=%.3f lam6=%.2f p=%.1f] lr=%.2e/%.2e vram=%.2fGB',
                    ep, max_ep, steps, len(dl),
                    meters['loss'] / steps, meters['id'] / steps, meters['i2t'] / steps,
                    meters['cos'] / steps, meters['part'] / steps, meters['sadl'] / steps, meters['mdo'] / steps,
                    meters['vis_fH'] / steps, meters['vis_mod_fH'] / steps, meters['vis_erank'] / steps,
                    meters['vis_q'] / steps, meters['vis_kexc'] / steps, 100.0 * meters['vis_act'] / steps,
                    meters['s2_k3'] / steps, meters['s2_k6'] / steps, meters['lam_k6'] / steps, meters['born_p'] / steps,
                    opt.param_groups[0]['lr'], opt.param_groups[-1]['lr'], peak_gb,
                )
            if args.smoke_steps and steps >= args.smoke_steps:
                break

        dt = time.monotonic() - t0
        row = {
            'epoch': ep,
            'steps': steps,
            'seconds': round(dt, 2),
            'lr_bb': opt.param_groups[0]['lr'],
            'lr_head': opt.param_groups[-1]['lr'],
            **{k: round(v / max(1, steps), 5) for k, v in meters.items()},
        }
        logger.info('[Unified-SADL-MDO] EpochSummary %s', json.dumps(row))
        with (out / 'train_metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')

        if not args.smoke_steps and (ep % args.ckpt_period == 0 or ep == args.epochs):
            cp = out / f'ckpt_ep{ep:03d}.pth'
            save_ckpt(cp, model, film_adapters, part_head, mdo, opt, scaler, ep, {**meta, 'best_sq_map': best_sq_map})
            update_link(out / 'latest.pth', cp.name)
            logger.info('[Unified-SADL-MDO] Saved %s', cp.name)

        should_eval = (not args.smoke_steps) and (
            (args.eval_period > 0 and ep % args.eval_period == 0) or ep == args.epochs
        )
        if should_eval:
            is_final = (ep == args.epochs)
            if is_final:
                del opt, scaler, dummy_center
                torch.cuda.empty_cache()
            eval_dir = out / f'eval_ep{ep:03d}'
            mdo_rows, mean_rows = evaluate_unified_mqas(
                cfg, model, film_adapters, mdo, bundle, eval_dir, device,
                chunk=args.eval_chunk, workers=args.workers,
                run_official=is_final, meta={**meta, 'epoch': ep},
            )
            logger.info('\n%s', format_summary_lines(mdo_rows, title=f'Unified-SADL-MDO BORN Ep {ep}'))
            logger.info('\n%s', format_summary_lines(mean_rows, title=f'Unified-SADL-MDO BACKBONE-MEAN Ep {ep}'))
            sq_all = next(
                (r for r in mdo_rows if r['protocol'] == 'SQ' and r['platform_type'] == 'all' and r['average'] == 'query'),
                None,
            )
            if sq_all is not None and float(sq_all['mAP']) > best_sq_map:
                best_sq_map = float(sq_all['mAP'])
                best_cp = out / 'best_sq.pth'
                torch.save({
                    'model': model.state_dict(),
                    'film_adapters': film_adapters.state_dict(),
                    'mdo': mdo.state_dict(),
                    'epoch': ep,
                    'sq_map': best_sq_map,
                    'meta': meta,
                }, best_cp)
                logger.info('[Unified-SADL-MDO] New BEST SQ mAP=%.2f%% at Ep %d -> saved best_sq.pth', 100.0 * best_sq_map, ep)

    (out / 'COMPLETED').write_text('smoke\n' if args.smoke_steps else 'unified_sadl_mdo_complete\n', encoding='utf-8')
    logger.info('[Unified-SADL-MDO] DONE (smoke=%s)', bool(args.smoke_steps))


if __name__ == '__main__':
    main()
