"""Paired spectral readout. Standalone Stage-2 experiment derived from the v2 launcher."""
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
HERE = PROJECT_ROOT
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
)
from unified_sadl_mdo_v2 import OverfitFreeEntropyMDO


from readout import SpectralReadout, Capture, readout_loss
from audit_eval import evaluate_unified_mqas,small_bundle
from mqas_eval import sha256_file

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
    ap.add_argument('--mqas-dir', default=os.environ.get('SPAR_MQAS_DIR', str(PROJECT_ROOT / 'MQAS-protocols/1000ID')))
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
    ap.add_argument('--main-readout', choices=('z','gp','zp'), default='gp',
                    help='Main retrieval readout: gp=G+P (default for this run), zp=z+P, z=original SR readout')
    ap.add_argument('--fusion-beta', type=float, default=0.8,
                    help='Patch weight beta in fuse(X,P,beta)=[sqrt(1-beta)X, sqrt(beta)P]')
    ap.add_argument('--eval-only', action='store_true',
                    help='Load --resume checkpoint and only run the final (official) evaluation')
    args = ap.parse_args()
    if args.eval_only and not args.resume:
        raise ValueError('--eval-only requires --resume CHECKPOINT')

    out = Path(args.output).resolve()
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expected exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES to a single GPU')
    if args.epochs!=60 or args.eval_period!=10 or args.ckpt_period!=10: raise ValueError('Use 60/10/10')
    if out.exists(): raise FileExistsError('Use a NEW output, including on explicit resume')
    # GP08 run: no per-process VRAM cap and no activation recomputation (same training math as V2+SR).
    if args.resume=='auto': raise ValueError('Resume with explicit checkpoint into fresh directory')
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
        '[V2-SpectralReadout] Loaded %s | train=%d (%d IDs, %d cams) | query_pool=%d | gallery_full=%d',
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
        '[V2-SpectralReadout] New params: FiLM=%.1fK | MDO=%d scalars (total infer=%.1fK) | TrainOnlyPart=%.1fK',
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
    # Keep every v2 trainable tensor and its update rule. Side gradients cannot enter the backbone.
    side=SpectralReadout(model.image_encoder.proj).to(device)
    model.spectral_readout=side
    cap=Capture(model)
    opt.add_param_group(dict(params=list(side.router.parameters()),lr=3e-4,weight_decay=1e-4))
    opt.add_param_group(dict(params=[side.gain,side.logits],lr=.002,weight_decay=1e-5))
    assert all(sum(p is q for pg in opt.param_groups for q in pg['params'])==1 for p in side.parameters())
    assert cfg.MODEL.SIE_CAMERA and cfg.MODEL.SIE_VIEW
    base_lrs = [pg['lr'] for pg in opt.param_groups]
    scaler = amp.GradScaler('cuda')

    # Verify classifier & bottleneck actually got head_lr!
    clf_lrs = [pg['lr'] for pg in opt.param_groups if any(p is model.classifier.weight for p in pg['params'])]
    logger.info('[V2-SpectralReadout] Verified LR split: backbone=%.2e | classifier=%s | heads=%.2e',
                args.base_lr, [f'{x:.2e}' for x in clf_lrs], head_lr)

    meta = {
        'method': 'v2-spectral-readout-v1',
        'experiment': 'v2-sr-gp08-v1',
        'main_readout': args.main_readout,
        'fusion_beta': args.fusion_beta,
        'fusion_formula': 'cat([sqrt(1-beta)*X, sqrt(beta)*P]) with X=G for gp, z for zp',
        'memory_fraction': 'unlimited',
        'recompute': False,
        'args': vars(args), 'stage1_sha256':sha256_file(Path(args.stage1)),
        'side':dict(n=sum(p.numel() for p in side.parameters()),lr_router=3e-4,lr_weights=.002,
                    alpha=[.08,.52],ema=.02,tau=.07,local=.35,guard=.70,grad_to_backbone=False),
        'sources':{str(p):sha256_file(p) for p in sorted(HERE.glob('*.py'))},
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
    loaded_epoch = args.epochs
    best_sq_map = -1.0
    if args.resume:
        ckpt_path = out / 'latest.pth' if args.resume == 'auto' else Path(args.resume)
        if not ckpt_path.is_file(): raise FileNotFoundError(ckpt_path)
        if ckpt_path.exists():
            sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            assert sd['meta']['method']==meta['method'] and not sd['meta']['args']['smoke_steps']
            assert sd['meta']['manifest_sha256']==meta['manifest_sha256']
            model.load_state_dict(sd['model'], strict=True)
            film_adapters.load_state_dict(sd['film_adapters'], strict=True)
            part_head.load_state_dict(sd['part_head'], strict=True)
            mdo.load_state_dict(sd['mdo'], strict=True)
            opt.load_state_dict(sd['optimizer'])
            scaler.load_state_dict(sd['scaler'])
            start_ep = int(sd['epoch']) + 1
            loaded_epoch = int(sd['epoch'])
            best_sq_map = float(sd.get('meta', {}).get('best_sq_map', -1.0))
            random.setstate(sd['python_rng'])
            np.random.set_state(sd['numpy_rng'])
            torch.set_rng_state(sd['torch_rng'])
            torch.cuda.set_rng_state_all(sd['cuda_rng'])
            logger.info('[V2-SpectralReadout] Resumed from %s -> start_ep=%d', ckpt_path, start_ep)

    logger.info("Readout n=%d stage1=%s GPU=%s output=%s",meta['side']['n'],meta['stage1_sha256'],os.environ['CUDA_VISIBLE_DEVICES'],out)
    logger.info("[V2-SR-GP08] main_readout=%s fusion_beta=%.2f memory=unlimited recompute=False", args.main_readout, args.fusion_beta)
    if args.eval_only:
        eval_dir = out / f'eval_ep{loaded_epoch:03d}'
        mdo_rows, mean_rows = evaluate_unified_mqas(
            cfg, model, film_adapters, mdo, bundle, eval_dir, device, cap,
            chunk=args.eval_chunk, workers=args.workers,
            run_official=True, meta={**meta, 'epoch': loaded_epoch, 'eval_only': True},
            main_readout=args.main_readout, fusion_beta=args.fusion_beta,
        )
        logger.info('\n%s', format_summary_lines(mdo_rows, title=f'V2-SR-GP08 BORN Ep {loaded_epoch} (eval-only)'))
        logger.info('\n%s', format_summary_lines(mean_rows, title=f'V2-SR-GP08 BACKBONE-MEAN Ep {loaded_epoch} (eval-only)'))
        (out / 'COMPLETED').write_text('eval_only\n', encoding='utf-8')
        print('EVAL_ONLY DONE', flush=True)
        return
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
        steps = updates = 0
        extra_meters={}
        ramp=min(1.,ep/10) if not args.smoke_steps else 1.
        initial_logits=side.logits.detach().clone()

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

            base_loss = (
                args.id_weight * loss_id
                + cfg.MODEL.I2T_LOSS_WEIGHT * loss_i2t
                + args.metric_weight * loss_cos
                + args.part_weight * loss_part
                + loss_sadl
                + args.mdo_weight * loss_mdo
            )
            patch=fwd['patch_vis'].detach().float().mean(1)
            att=cap.take(model)
            side.update(patch,mods-1)
            read=side(att,patch,model.image_encoder.proj,views)
            fit,route,logs=readout_loss(read,targets,cams,mods-1)
            # The side parameters have independent gradient paths and LR groups.
            loss=base_loss+route+ramp*fit
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at ep={ep} step={steps}: {loss}')

            scaler.scale(loss).backward()
            prev=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            updates+=int(scaler.get_scale()>=prev)
            for k,t in dict(logs,fit=fit.detach(),base=base_loss.detach()).items():
                extra_meters[k]=extra_meters.get(k,0.)+t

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

            if steps in (1,5,20) or steps % 100 == 0 or (args.smoke_steps and steps >= args.smoke_steps):
                logger.info("Readout ep=%d step=%d updates=%d %s",ep,steps,updates,json.dumps({k:round(float(v)/steps,7) for k,v in extra_meters.items()}))
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                logger.info(
                    '[V2-SpectralReadout] ep=%d/%d step=%d/%d loss=%.3f id=%.2f i2t=%.2f cos=%.2f part=%.2f sadl=%.3f mdo=%.2f | '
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
        assert updates>0 and not torch.equal(side.logits.detach(),initial_logits)
        assert float(extra_meters['orth_err'])/steps<1e-4
        assert float(extra_meters['protected'])>0 and float(extra_meters['teach'])>0
        meters.update({k:float(v) for k,v in extra_meters.items()})
        row = {
            'epoch': ep,
            'steps': steps,'adam_updates':updates,'readout_ramp':ramp,'profile':(.08+.44*side.logits.detach().sigmoid()).cpu().tolist(),
            'seconds': round(dt, 2),
            'lr_bb': args.base_lr * lr_mult,
            'lr_head': head_lr * lr_mult,
            **{k: round(v / max(1, steps), 5) for k, v in meters.items()},
        }
        logger.info('[V2-SpectralReadout] EpochSummary %s', json.dumps(row))
        with (out / 'train_metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row) + '\n')

        if args.smoke_steps or ep % args.ckpt_period == 0 or ep == args.epochs:
            cp = out / f'ckpt_ep{ep:03d}.pth'
            if cp.exists(): raise FileExistsError(cp)
            save_ckpt(cp, model, film_adapters, part_head, mdo, opt, scaler, ep, {**meta, 'best_sq_map': best_sq_map})
            update_link(out / 'latest.pth', cp.name)
            logger.info('[V2-SpectralReadout] Saved %s', cp.name)

            if args.smoke_steps:
                check=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
                assert torch.equal(check['model']['spectral_readout.logits'],side.logits.detach().cpu())
                assert check['epoch']==ep and len(check['optimizer']['state'])>0
                assert check['scaler'] and check['cuda_rng'] and check['python_rng']
                del check
        should_eval = bool(args.smoke_steps) or (
            (args.eval_period > 0 and ep % args.eval_period == 0) or ep == args.epochs
        )
        if should_eval:
            is_final = (ep == args.epochs)
            if is_final:
                del opt, scaler
                torch.cuda.empty_cache()
            eval_dir = out / f'eval_ep{ep:03d}'
            mdo_rows, mean_rows = evaluate_unified_mqas(
                cfg, model, film_adapters, mdo, small_bundle(bundle) if args.smoke_steps else bundle, eval_dir, device, cap,
                chunk=args.eval_chunk, workers=args.workers,
                run_official=is_final, meta={**meta, 'epoch': ep},
                main_readout=args.main_readout, fusion_beta=args.fusion_beta,
            )
            logger.info('\n%s', format_summary_lines(mdo_rows, title=f'V2-SpectralReadout BORN Ep {ep}'))
            logger.info('\n%s', format_summary_lines(mean_rows, title=f'V2-SpectralReadout BACKBONE-MEAN Ep {ep}'))
            sq_all = next(
                (r for r in mdo_rows if r['protocol'] == 'SQ' and r['platform_type'] == 'all' and r['average'] == 'query'),
                None,
            )
            if sq_all is not None and float(sq_all['mAP']) > best_sq_map:
                best_sq_map = float(sq_all['mAP'])
                best_cp = out / f'best_sq_ep{ep:03d}.pth'
                if best_cp.exists(): raise FileExistsError(best_cp)
                torch.save({
                    'model': model.state_dict(),
                    'film_adapters': film_adapters.state_dict(),
                    'mdo': mdo.state_dict(),
                    'epoch': ep,
                    'sq_map': best_sq_map,
                    'meta': meta,
                }, best_cp)
                logger.info('[V2-SpectralReadout] New BEST SQ mAP=%.2f%% at Ep %d -> saved best_sq.pth', 100.0 * best_sq_map, ep)

    (out / 'COMPLETED').write_text('smoke\n' if args.smoke_steps else 'v2_sr_gp08_complete\n', encoding='utf-8')
    logger.info('[V2-SpectralReadout] DONE (smoke=%s)', bool(args.smoke_steps))


if __name__ == '__main__':
    main()


