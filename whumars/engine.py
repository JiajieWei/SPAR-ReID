"""Two-stage training, retaining official CLIP-ReID objectives and schedules."""
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import amp

from .metrics import evaluate_protocols


def configure_stage(model, stage):
    if stage not in (1, 2):
        raise ValueError('stage must be 1 or 2')
    for name, param in model.named_parameters():
        trainable = name.startswith('prompt_learner.') if stage == 1 else not name.startswith(('text_encoder.', 'prompt_learner.'))
        # Upstream BNNeck biases are deliberately non-trainable in both stages.
        if name in ('bottleneck.bias', 'bottleneck_proj.bias'):
            trainable = False
        param.requires_grad_(trainable)
        param.grad = None


def stage2_scheduler(cfg, optimizer):
    from solver.lr_scheduler import WarmupMultiStepLR
    s = cfg.SOLVER.STAGE2
    return WarmupMultiStepLR(optimizer, s.STEPS, s.GAMMA, s.WARMUP_FACTOR, s.WARMUP_ITERS, s.WARMUP_METHOD)


def table1_eligibility(cfg, dataset, smoke):
    canonical = len(dataset.modalities) == 3 and set(dataset.modalities) == {'RGB', 'IR', 'Thermal'}
    dataset_match = dataset.path.name == 'WHU-MARS-1000' and dataset.num_classes == 500 and canonical
    a, b = cfg.SOLVER.STAGE1, cfg.SOLVER.STAGE2
    recipe_match = (a.MAX_EPOCHS == 120 and b.MAX_EPOCHS == 60 and a.IMS_PER_BATCH == b.IMS_PER_BATCH == 64
                    and a.OPTIMIZER_NAME == b.OPTIMIZER_NAME == 'Adam'
                    and a.BASE_LR == .00035 and b.BASE_LR == .000005
                    and list(b.STEPS) == [30, 50] and b.GAMMA == .1 and b.WARMUP_ITERS == 10
                    and cfg.MODEL.ID_LOSS_WEIGHT == .25 and cfg.MODEL.I2T_LOSS_WEIGHT == 1.
                    and cfg.MODEL.TRIPLET_LOSS_WEIGHT == 1. and cfg.SOLVER.MARGIN == .3
                    and not cfg.MODEL.NO_MARGIN and cfg.MODEL.IF_LABELSMOOTH == 'on'
                    and cfg.TEST.NECK_FEAT == 'before' and cfg.TEST.FEAT_NORM == 'yes'
                    and not cfg.MODEL.SIE_CAMERA and not cfg.MODEL.SIE_VIEW
                    and cfg.DATALOADER.NUM_INSTANCE == 4)
    return {'comparable_dataset': dataset_match, 'reference_recipe': recipe_match,
            'eligible_reference_check': dataset_match and recipe_match and not smoke}


def model_kwargs(cfg, cams, views, device):
    return {'cam_label': cams.to(device) if cfg.MODEL.SIE_CAMERA else None,
            'view_label': views.to(device) if cfg.MODEL.SIE_VIEW else None}


def save_checkpoint(path, model, stage, epoch, optimizer, scheduler, scaler, cfg):
    weights = model.prompt_learner.state_dict() if stage == 1 else model.state_dict()
    state = {'stage': stage, 'epoch': epoch, 'model': weights, 'prompt_only': stage == 1,
             'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
             'scaler': scaler.state_dict(), 'config': cfg.dump(),
             'rng': {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
                     'numpy': np.random.get_state(), 'python': random.getstate()}}
    torch.save(state, path)


def load_weights(model, path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('prompt_only', False):
        model.prompt_learner.load_state_dict(state['model'], strict=True)
    else:
        weights = state.get('model', state)
        model.load_state_dict({k.removeprefix('module.'): v for k, v in weights.items()}, strict=True)
    return state


def _write_event(output, event):
    with (Path(output) / 'metrics.jsonl').open('a') as handle:
        handle.write(json.dumps(event) + '\n')


@torch.no_grad()
def evaluate(cfg, model, loaders, output, epoch, stage='stage2'):
    logger = logging.getLogger('transreid.train')
    was_training = model.training
    model.eval()
    feats = []
    device = next(model.parameters()).device
    for images, _, cams, views in loaders.validation:
        with amp.autocast('cuda', enabled=device.type == 'cuda'):
            features = model(images.to(device, non_blocking=True), **model_kwargs(cfg, cams, views, device))
        feats.append(features.float().cpu())
    result = evaluate_protocols(torch.cat(feats), loaders.dataset, cfg.WHUMARS.EVAL_CHUNK,
                                cfg.TEST.FEAT_NORM == 'yes')
    for protocol, scores in result.items():
        if scores['mAP'] is None:
            logger.info('Evaluation %s epoch=%s: no valid query', protocol, epoch)
        else:
            logger.info('Evaluation %s epoch=%s mAP=%.2f%% mINP=%.2f%% Rank-1=%.2f%% Rank-5=%.2f%% Rank-10=%.2f%% valid=%s/%s',
                        protocol, epoch, *[100*scores[k] for k in ['mAP', 'mINP', 'Rank-1', 'Rank-5', 'Rank-10']],
                        scores['valid_queries'], scores['total_queries'])
    _write_event(output, {'stage': stage, 'epoch': epoch, 'evaluation': result})
    (Path(output) / 'latest_evaluation.json').write_text(json.dumps({'stage': stage, 'epoch': epoch, 'evaluation': result}, indent=2))
    model.train(was_training)
    return result


@torch.no_grad()
def cache_images(cfg, model, loaders, max_batches=0):
    model.eval()
    device = next(model.parameters()).device
    features, labels = [], []
    logger = logging.getLogger('transreid.train')
    for step, (images, target, _, _) in enumerate(loaders.stage1):
        if max_batches and step >= max_batches:
            break
        with amp.autocast('cuda', enabled=device.type == 'cuda'):
            values = model(images.to(device, non_blocking=True), get_image=True)
        features.append(values.detach().cpu())
        labels.append(target)
        if (step+1) % 100 == 0:
            logger.info('Stage1 image cache %d/%d batches', step+1, len(loaders.stage1))
    if not features:
        raise ValueError('Empty stage1 image cache')
    return torch.cat(features), torch.cat(labels)


def train_stage1(cfg, model, loaders, output, smoke_steps=0):
    from solver.make_optimizer_prompt import make_optimizer_1stage
    from solver.scheduler_factory import create_scheduler
    from loss.supcontrast import SupConLoss
    configure_stage(model, 1)
    logger = logging.getLogger('transreid.train')
    image_cache, labels = cache_images(cfg, model, loaders, max_batches=smoke_steps)
    logger.info('Stage1 cached %d images, feature shape %s, requires_grad=%s', len(labels), tuple(image_cache.shape), image_cache.requires_grad)
    if cfg.WHUMARS.SAVE_IMAGE_CACHE:
        torch.save({'features': image_cache, 'labels': labels}, Path(output) / 'image_cache.pt')
    opt = make_optimizer_1stage(cfg, model)
    s = cfg.SOLVER.STAGE1
    scheduler = create_scheduler(opt, s.MAX_EPOCHS, s.LR_MIN, s.WARMUP_LR_INIT, s.WARMUP_EPOCHS)
    device = next(model.parameters()).device
    scaler = amp.GradScaler('cuda', enabled=device.type == 'cuda')
    contrast = SupConLoss(device)
    batch = s.IMS_PER_BATCH
    epochs = 1 if smoke_steps else s.MAX_EPOCHS
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        scheduler.step(epoch)
        model.train()
        order = torch.randperm(len(labels))
        total, count, steps = 0., 0, 0
        for offset in range(0, len(labels), batch):
            if smoke_steps and steps >= smoke_steps:
                break
            idx = order[offset:offset+batch]
            targets = labels[idx].to(device)
            images = image_cache[idx].to(device)
            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda', enabled=device.type == 'cuda'):
                text = model(label=targets, get_text=True)
            loss_i2t = contrast(images, text, targets, targets)
            loss_t2i = contrast(text, images, targets, targets)
            loss = loss_i2t + loss_t2i
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite stage1 loss epoch {epoch}, step {steps}')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            steps += 1
            total += loss.item() * len(targets)
            count += len(targets)
            if steps % s.LOG_PERIOD == 0 or smoke_steps:
                logger.info('Stage1 epoch=%d step=%d/%d loss=%.5f i2t=%.5f t2i=%.5f lr=%.3e scale=%.0f',
                            epoch, steps, (len(labels)+batch-1)//batch, total/count,
                            loss_i2t.item(), loss_t2i.item(), opt.param_groups[0]['lr'], scaler.get_scale())
        logger.info('Stage1 epoch=%d done loss=%.5f steps=%d seconds=%.1f', epoch, total/count, steps, time.monotonic()-started)
        _write_event(output, {'stage': 'stage1', 'epoch': epoch, 'loss': total/count, 'steps': steps,
                              'lr': opt.param_groups[0]['lr']})
        if epoch % s.CHECKPOINT_PERIOD == 0 or epoch == epochs:
            save_checkpoint(Path(output) / f'stage1_{epoch:03d}.pth', model, 1, epoch, opt, scheduler, scaler, cfg)
    del image_cache, labels, opt, scheduler
    torch.cuda.empty_cache()


@torch.no_grad()
def cache_text(cfg, model):
    model.eval()
    device = next(model.parameters()).device
    batch = cfg.SOLVER.STAGE2.IMS_PER_BATCH
    chunks = []
    for start in range(0, model.num_classes, batch):
        targets = torch.arange(start, min(start+batch, model.num_classes), device=device)
        with amp.autocast('cuda', enabled=device.type == 'cuda'):
            chunks.append(model(label=targets, get_text=True).detach())
    return torch.cat(chunks)


def train_stage2(cfg, model, loaders, output, smoke_steps=0):
    from solver.make_optimizer_prompt import make_optimizer_2stage
    from loss.make_loss import make_loss
    configure_stage(model, 2)
    logger = logging.getLogger('transreid.train')
    loss_fn, center = make_loss(cfg, model.num_classes)
    opt, _ = make_optimizer_2stage(cfg, model, center)
    scheduler = stage2_scheduler(cfg, opt)
    text_anchors = cache_text(cfg, model)
    logger.info('Stage2 fixed all-ID text anchors shape=%s requires_grad=%s', tuple(text_anchors.shape), text_anchors.requires_grad)
    device = next(model.parameters()).device
    scaler = amp.GradScaler('cuda', enabled=device.type == 'cuda')
    s = cfg.SOLVER.STAGE2
    epochs = 1 if smoke_steps else s.MAX_EPOCHS
    best = -1.
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        loaders.sampler.set_epoch(epoch)
        # Exact upstream ordering: one scheduler.step() at the start of each epoch.
        scheduler.step()
        model.train()
        total, acc, id_acc, count, steps = 0., 0., 0., 0, 0
        for images, targets, cams, views in loaders.stage2:
            if smoke_steps and steps >= smoke_steps:
                break
            images, targets = images.to(device, non_blocking=True), targets.to(device)
            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda', enabled=device.type == 'cuda'):
                scores, features, projected = model(images, label=targets, **model_kwargs(cfg, cams, views, device))
                logits = projected @ text_anchors.T
                loss = loss_fn(scores, features, targets, cams, logits)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite stage2 loss epoch {epoch}, step {steps}')
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            size = len(targets)
            count += size
            steps += 1
            total += loss.item() * size
            acc += (logits.argmax(1) == targets).sum().item()
            id_acc += (scores[0].argmax(1) == targets).sum().item()
            if steps % s.LOG_PERIOD == 0 or smoke_steps:
                logger.info('Stage2 epoch=%d step=%d/%d loss=%.5f i2t_acc=%.4f id_acc=%.4f lr_min=%.3e lr_max=%.3e scale=%.0f',
                            epoch, steps, len(loaders.stage2), total/count, acc/count, id_acc/count,
                            min(g['lr'] for g in opt.param_groups), max(g['lr'] for g in opt.param_groups), scaler.get_scale())
        logger.info('Stage2 epoch=%d done loss=%.5f i2t_acc=%.4f id_acc=%.4f steps=%d seconds=%.1f',
                    epoch, total/count, acc/count, id_acc/count, steps, time.monotonic()-started)
        _write_event(output, {'stage': 'stage2', 'epoch': epoch, 'loss': total/count, 'i2t_acc': acc/count,
                              'id_acc': id_acc/count, 'steps': steps, 'lr': min(g['lr'] for g in opt.param_groups)})
        if epoch % s.CHECKPOINT_PERIOD == 0 or epoch == epochs:
            save_checkpoint(Path(output) / f'stage2_{epoch:03d}.pth', model, 2, epoch, opt, scheduler, scaler, cfg)
        if epoch % s.EVAL_PERIOD == 0 or epoch == epochs:
            results = evaluate(cfg, model, loaders, output, epoch)
            score = results['AS-ReID']['mAP']
            if score is None:
                raise ValueError('No valid AS-ReID queries in the supplied dataset')
            if score > best:
                best = score
                torch.save({'model': model.state_dict(), 'stage': 2, 'epoch': epoch, 'config': cfg.dump()},
                           Path(output) / 'best.pth')
                (Path(output) / 'best_evaluation.json').write_text(json.dumps({'epoch': epoch, 'evaluation': results}, indent=2))
            if epoch == epochs:
                reference = {'mAP': .106, 'Rank-1': .266, 'Rank-5': .426, 'Rank-10': .504}
                comparison = {'table': '9237 Table 1, CLIP-ReID, WHU-MARS-1000',
                              **table1_eligibility(cfg, loaders.dataset, bool(smoke_steps)),
                              'smoke_run': bool(smoke_steps), 'reference': reference, 'observed': results['AS-ReID'],
                              'delta_percentage_points': {k: 100*(results['AS-ReID'][k]-v) for k, v in reference.items()},
                              'note': 'Same-camera exclusion follows parent code; exact paper baseline adaptation is not disclosed. Single run does not establish statistical reproduction.'}
                (Path(output) / 'table1_comparison.json').write_text(json.dumps(comparison, indent=2))
