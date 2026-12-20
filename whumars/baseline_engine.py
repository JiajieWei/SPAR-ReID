"""ID + triplet single-stage training, with upstream optimizer and epoch schedule."""
import json
import logging
from pathlib import Path
import time

import torch
from torch import amp

from .baseline import make_scheduler
from .engine import evaluate, model_kwargs, save_checkpoint, _write_event


def load_checkpoint(model, path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.get('stage') != 'baseline' or state.get('prompt_only', False):
        raise ValueError('Supply a single-stage visual baseline checkpoint, not a two-stage checkpoint')
    model.load_state_dict(state['model'], strict=True)
    return state


def train(cfg, model, loaders, output, smoke_steps=0):
    from loss.make_loss import make_loss
    from solver.make_optimizer import make_optimizer
    logger = logging.getLogger('transreid.train')
    loss_fn, center = make_loss(cfg, model.num_classes)
    optimizer, _ = make_optimizer(cfg, model, center)
    scheduler = make_scheduler(cfg, optimizer)
    device = next(model.parameters()).device
    scaler = amp.GradScaler('cuda', enabled=device.type == 'cuda')
    s = cfg.SOLVER
    epochs = 1 if smoke_steps else s.MAX_EPOCHS
    best = -1.
    for epoch in range(1, epochs+1):
        started = time.monotonic()
        loaders.sampler.set_epoch(epoch)
        scheduler.step()  # Original train.py: epoch-start stepping, NOT per iteration.
        model.train()
        total, correct, count, steps = 0., 0, 0, 0
        for images, targets, cams, views in loaders.train:
            if smoke_steps and steps >= smoke_steps:
                break
            images, targets = images.to(device, non_blocking=True), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with amp.autocast('cuda', enabled=device.type == 'cuda'):
                scores, features = model(images, label=targets, **model_kwargs(cfg, cams, views, device))
                # No text anchors, projected @ text.T, SupConLoss, or I2T loss.
                loss = loss_fn(scores, features, targets, cams)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite baseline loss epoch={epoch} step={steps+1}')
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            logits = scores[0] if isinstance(scores, list) else scores
            count += len(targets)
            steps += 1
            total += loss.item()*len(targets)
            correct += (logits.argmax(1) == targets).sum().item()
            if smoke_steps or steps % s.LOG_PERIOD == 0:
                logger.info('Baseline epoch=%d step=%d/%d loss=%.5f id_acc=%.4f lr_min=%.3e lr_max=%.3e scale=%.0f',
                            epoch, steps, len(loaders.train), total/count, correct/count,
                            min(g['lr'] for g in optimizer.param_groups), max(g['lr'] for g in optimizer.param_groups),
                            scaler.get_scale())
        if not count:
            raise ValueError('Empty baseline train loader: not enough identities for requested PKM batch')
        logger.info('Baseline epoch=%d done loss=%.5f id_acc=%.4f steps=%d seconds=%.1f',
                    epoch, total/count, correct/count, steps, time.monotonic()-started)
        _write_event(output, {'stage': 'baseline', 'epoch': epoch, 'loss': total/count,
                              'id_acc': correct/count, 'steps': steps,
                              'lr': min(g['lr'] for g in optimizer.param_groups)})
        if epoch % s.CHECKPOINT_PERIOD == 0 or epoch == epochs:
            save_checkpoint(Path(output) / f'baseline_{epoch:03d}.pth', model, 'baseline', epoch,
                            optimizer, scheduler, scaler, cfg)
        if epoch % s.EVAL_PERIOD == 0 or epoch == epochs:
            results = evaluate(cfg, model, loaders, output, epoch, stage='baseline')
            score = results['AS-ReID']['mAP']
            if score is None:
                raise ValueError('No valid AS-ReID queries in supplied dataset')
            if score > best:
                best = score
                save_checkpoint(Path(output) / 'best.pth', model, 'baseline', epoch,
                                optimizer, scheduler, scaler, cfg)
                (Path(output) / 'best_evaluation.json').write_text(
                    json.dumps({'stage': 'baseline', 'epoch': epoch, 'evaluation': results}, indent=2))
