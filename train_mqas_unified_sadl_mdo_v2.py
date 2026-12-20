#!/usr/bin/env python3
"""Unified-SADL-MDO v2 (60 Epochs, GPU 1): Controlled Upgrade over GPU 0 v1.

Keeps ALL proven v1 strengths (ContentAdaptiveLoRAFiLM blocks 8-11 + Train-Only 3-Stripe +
CosineCircleMetricLoss + Dual-Stream Global/Per-Modality SADL + DropPath 0.10 + 60ep Cosine)
and applies TWO data-verified surgical fixes:
  Fix 1 (Unlocks SQ R-1): Give randomly-initialized main BNNeck classifiers (classifier,
         classifier_proj, bottleneck, bottleneck_proj) 10x LR (5e-5) + ID_LOSS_WEIGHT = 0.50
         (resolves the severe classifier underfitting diagnosed at Ep 31: id=7.95 vs part=1.90).
  Fix 2 (Unlocks Multi-Query MDO-Born): Replace overfitting 82K qual_net MLP with 3-scalar
         OverfitFreeEntropyMDO (verified offline to beat Backbone-Mean by +1.45 mAP / +3.76% R-1).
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
from coaf_module import ScenarioAwarePKMBatchSampler
from frozen_common import seed_all

from mqas_data import load_mqas_train_records, MQASImageDataset, build_clip_transforms
from mqas_eval import (
    load_mqas_bundle,
    format_summary_lines,
)
from sadl_losses import GlobalModalitySADLLoss, CosineCircleMetricLoss
from unified_sadl_mdo import (
    attach_droppath_and_film,
    TrainOnlyStripeAuxHead,
    compute_unified_mdo_batch_loss,
)
from train_mqas_unified_sadl_mdo import (
    forward_backbone_full,
    cosine_warmup_lr_lambda,
    save_ckpt,
    update_link,
    evaluate_unified_mqas,
)
from unified_sadl_mdo_v2 import OverfitFreeEntropyMDO


def build_v2_optimizer(cfg, model, film_adapters, part_head, mdo, base_lr: float, head_lr: float):
    """Clean Adam optimizer separating ViT backbone (base_lr) from BNNeck/Classifiers/FiLM/Part/MDO (head_lr)."""
    wd = float(cfg.SOLVER.STAGE2.WEIGHT_DECAY)
    wd_bias = float(cfg.SOLVER.STAGE2.WEIGHT_DECAY_BIAS)
    bias_mult = float(cfg.SOLVER.STAGE2.BIAS_LR_FACTOR)

    head_keywords = ('classifier', 'bottleneck')
    param_groups = []
    seen = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_head = any(k in name for k in head_keywords)
        is_bias = ('bias' in name)
        lr = head_lr if is_head else base_lr
        if is_bias:
            lr = lr * bias_mult
            w = wd_bias
        else:
            w = wd
        param_groups.append({'params': [p], 'lr': lr, 'weight_decay': w})

    # Add FiLM adapters, Train-Only 3-Stripe Part Head, and 3-scalar MDO at head_lr
    extra_params = []
    for mod in (film_adapters, part_head, mdo):
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                extra_params.append(p)
    if extra_params:
        param_groups.append({'params': extra_params, 'lr': head_lr, 'weight_decay': wd})

    return torch.optim.Adam(param_groups)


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
    ap.add_argument('--id-weight', type=float, default=0.50)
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
        '[Unified-SADL-MDO-v2] Loaded %s | train=%d (%d IDs, %d cams) | query_pool=%d | gallery_full=%d',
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

    film_adapters = attach_droppath_and_film(
        model,
        drop_path_rate=args.drop_path,
        film_start_block=args.film_start_block,
        film_rank=args.film_rank,
    ).to(device)
    part_head = TrainOnlyStripeAuxHead(dim=768, num_classes=model.num_classes).to(device)
    mdo = OverfitFreeEntropyMDO(lam_min=0.20, lam_max=0.55).to(device)

    n_film = sum(p.numel() for p in film_adapters.parameters())
    n_mdo = sum(p.numel() for p in mdo.parameters())
    n_part = sum(p.numel() for p in part_head.parameters())
    logger.info(
        '[Unified-SADL-MDO-v2] New params: FiLM=%.1fK | MDO=%d scalars (total infer=%.1fK) | TrainOnlyPart=%.1fK',
        n_film / 1e3, n_mdo, (n_film + n_mdo) / 1e3, n_part / 1e3,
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

    head_lr = args.base_lr * args.head_lr_mult
    opt = build_v2_optimizer(cfg, model, film_adapters, part_head, mdo, args.base_lr, head_lr)
    base_lrs = [pg['lr'] for pg in opt.param_groups]
    scaler = amp.GradScaler('cuda')

    # Verify classifier & bottleneck actually got head_lr!
    clf_lrs = [pg['lr'] for pg in opt.param_groups if any(p is model.classifier.weight for p in pg['params'])]
    logger.info('[Unified-SADL-MDO-v2] Verified LR split: backbone=%.2e | classifier=%s | heads=%.2e',
                args.base_lr, [f'{x:.2e}' for x in clf_lrs], head_lr)

    meta = {
        'method': 'Unified-SADL-MDO-v2-OverfitFree',
        'mqas_dir': str(args.mqas_dir),
        'stage1': str(args.stage1),
        'config': str(args.config),
        'epochs': args.epochs,
        'warmup_epochs': args.warmup_epochs,
        'base_lr': args.base_lr,
        'head_lr': head_lr,
        'id_weight': args.id_weight,
        'lr_min_ratio': args.lr_min_ratio,
        'drop_path': args.drop_path,
        'film_start_block': args.film_start_block,
        'film_rank': args.film_rank,
        'part_weight': args.part_weight,
        'metric_weight': args.metric_weight,
        'circle_scale': args.circle_scale,
        'sadl_lambda_d': args.sadl_lambda_d,
        'sadl_lambda_s': args.sadl_lambda_s,
        'mdo_weight': args.mdo_weight,
        'seed': args.seed,
        'eval_period': args.eval_period,
        'manifest_sha256': bundle['manifest_hashes'],
    }
    (out / 'run_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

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
            logger.info('[Unified-SADL-MDO-v2] Resumed from %s -> start_ep=%d', ckpt_path, start_ep)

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
            'proj_fH', 's2_k3', 's2_k6', 'lam_k6', 'born_p', 'beta_c',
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
                args.id_weight * loss_id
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
            meters['beta_c'] += float(mdo.get_beta_cons().detach().item())

            if steps % 100 == 0 or (args.smoke_steps and steps >= args.smoke_steps):
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                logger.info(
                    '[Unified-SADL-MDO-v2] ep=%d/%d step=%d/%d loss=%.3f id=%.2f i2t=%.2f cos=%.2f part=%.2f sadl=%.3f mdo=%.2f | '
                    'vis[fH=%.3f mod_fH=%.3f er=%.1f act=%.0f%%] '
                    'mdo[s2_6=%.3f lam6=%.2f p=%.1f bc=%.2f] lr=%.2e/%.2e vram=%.2fGB',
                    ep, max_ep, steps, len(dl),
                    meters['loss'] / steps, meters['id'] / steps, meters['i2t'] / steps,
                    meters['cos'] / steps, meters['part'] / steps, meters['sadl'] / steps, meters['mdo'] / steps,
                    meters['vis_fH'] / steps, meters['vis_mod_fH'] / steps, meters['vis_erank'] / steps,
                    100.0 * meters['vis_act'] / steps,
                    meters['s2_k6'] / steps, meters['lam_k6'] / steps, meters['born_p'] / steps, meters['beta_c'] / steps,
                    args.base_lr * lr_mult, head_lr * lr_mult, peak_gb,
                )
            if args.smoke_steps and steps >= args.smoke_steps:
                break

        dt = time.monotonic() - t0
        row = {
            'epoch': ep,
            'steps': steps,
            'seconds': round(dt, 2),
            'lr_bb': args.base_lr * lr_mult,
            'lr_head': head_lr * lr_mult,
            **{k: round(v / max(1, steps), 5) for k, v in meters.items()},
        }
        logger.info('[Unified-SADL-MDO-v2] EpochSummary %s', json.dumps(row))
        with (out / 'train_metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')

        if not args.smoke_steps and (ep % args.ckpt_period == 0 or ep == args.epochs):
            cp = out / f'ckpt_ep{ep:03d}.pth'
            save_ckpt(cp, model, film_adapters, part_head, mdo, opt, scaler, ep, {**meta, 'best_sq_map': best_sq_map})
            update_link(out / 'latest.pth', cp.name)
            logger.info('[Unified-SADL-MDO-v2] Saved %s', cp.name)

        should_eval = (not args.smoke_steps) and (
            (args.eval_period > 0 and ep % args.eval_period == 0) or ep == args.epochs
        )
        if should_eval:
            is_final = (ep == args.epochs)
            if is_final:
                del opt, scaler
                torch.cuda.empty_cache()
            eval_dir = out / f'eval_ep{ep:03d}'
            mdo_rows, mean_rows = evaluate_unified_mqas(
                cfg, model, film_adapters, mdo, bundle, eval_dir, device,
                chunk=args.eval_chunk, workers=args.workers,
                run_official=is_final, meta={**meta, 'epoch': ep},
            )
            logger.info('\n%s', format_summary_lines(mdo_rows, title=f'Unified-SADL-MDO-v2 BORN Ep {ep}'))
            logger.info('\n%s', format_summary_lines(mean_rows, title=f'Unified-SADL-MDO-v2 BACKBONE-MEAN Ep {ep}'))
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
                logger.info('[Unified-SADL-MDO-v2] New BEST SQ mAP=%.2f%% at Ep %d -> saved best_sq.pth', 100.0 * best_sq_map, ep)

    (out / 'COMPLETED').write_text('smoke\n' if args.smoke_steps else 'unified_sadl_mdo_v2_complete\n', encoding='utf-8')
    logger.info('[Unified-SADL-MDO-v2] DONE (smoke=%s)', bool(args.smoke_steps))


if __name__ == '__main__':
    main()
