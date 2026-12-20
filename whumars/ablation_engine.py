"""One-stage visual ablation training, no text branch, shared WHU-MARS evaluation."""
import json
import logging
from pathlib import Path
import time

import torch
from torch import amp

from .ablation import make_loss,make_optimizer,Schedule
from .engine import evaluate,save_checkpoint,_write_event


def feature_evaluation(cfg,model,loaders,output,epoch):
    original = model.retrieval
    result = {}
    try:
        for kind in ['512','768','concat']:
            model.retrieval = kind
            result[kind] = evaluate(cfg,model,loaders,output,epoch,stage='retrieval_'+kind)
    finally:
        model.retrieval = original
    (Path(output)/'final_features.json').write_text(json.dumps(result,indent=2))
    return result


def train(cfg,model,loaders,output,smoke_steps=0):
    output = Path(output)
    logger = logging.getLogger('transreid.train')
    loss_fn = make_loss(cfg,model.num_classes)
    opt = make_optimizer(cfg,model)
    counts = []
    for epoch in range(1,cfg.SOLVER.MAX_EPOCHS+1):
        loaders.sampler.set_epoch(epoch)
        counts.append(len(loaders.train))
    schedule = Schedule(cfg,opt,counts)
    device = next(model.parameters()).device
    scaler = amp.GradScaler('cuda',enabled=device.type=='cuda')
    epochs = 1 if smoke_steps else cfg.SOLVER.MAX_EPOCHS
    global_step,best = 0,-1.
    initial = {name:p.detach().cpu().clone() for name,p in model.named_parameters()
               if name in ['visual.image_encoder.conv1.weight','visual.image_encoder.weight',
                           'visual.classifier.weight','visual.classifier_proj.weight'] and p.requires_grad}
    for epoch in range(1,epochs+1):
        started = time.monotonic()
        loaders.sampler.set_epoch(epoch)
        schedule.epoch(epoch)
        model.train()
        sums = {'loss':0.,'id':0.,'triplet':0.,'correct':0,'images':0,'updates':0,'skipped':0}
        steps = 0
        for images,targets,cams,views in loaders.train:
            if smoke_steps and steps>=smoke_steps:
                break
            schedule.update(global_step)
            images,targets = images.to(device,non_blocking=True),targets.to(device)
            opt.zero_grad(set_to_none=True)
            with amp.autocast('cuda',enabled=device.type=='cuda'):
                scores,features = model(images,label=targets)
                loss,parts = loss_fn(scores,features,targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss {cfg.ABLATION.VARIANT} epoch={epoch} step={steps+1}')
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            if cfg.ABLATION.CLIP_NORM>0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.ABLATION.CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            skipped = scaler.get_scale()<scale_before
            sums['skipped']+=int(skipped)
            sums['updates']+=int(not skipped)
            sums['images']+=len(targets)
            sums['loss']+=loss.item()*len(targets)
            for key in ['id','triplet']:
                sums[key]+=parts[key]*len(targets)
            sums['correct']+=(scores[0].argmax(1)==targets).sum().item()
            steps+=1
            global_step+=1
            if smoke_steps or steps%cfg.SOLVER.LOG_PERIOD==0:
                logger.info('Ablation %s epoch=%d step=%d/%d loss=%.5f id=%.5f triplet=%.5f acc=%.4f lr_min=%.3e lr_max=%.3e updates=%d skipped=%d',
                    cfg.ABLATION.VARIANT,epoch,steps,len(loaders.train),sums['loss']/sums['images'],
                    sums['id']/sums['images'],sums['triplet']/sums['images'],sums['correct']/sums['images'],
                    min(g['lr'] for g in opt.param_groups),max(g['lr'] for g in opt.param_groups),
                    sums['updates'],sums['skipped'])
        if not sums['images'] or not sums['updates']:
            raise RuntimeError('No optimizer updates in epoch; empty data or all AMP updates skipped')
        event = dict(stage='ablation',variant=cfg.ABLATION.VARIANT,epoch=epoch,steps=steps,
                     loss=sums['loss']/sums['images'],id_loss=sums['id']/sums['images'],
                     triplet_loss=sums['triplet']/sums['images'],id_acc=sums['correct']/sums['images'],
                     optimizer_updates=sums['updates'],amp_skipped=sums['skipped'],global_step=global_step,
                     lr_min=min(g['lr'] for g in opt.param_groups),lr_max=max(g['lr'] for g in opt.param_groups))
        logger.info('Ablation %s epoch=%d done loss=%.5f acc=%.4f steps=%d seconds=%.1f',
                    cfg.ABLATION.VARIANT,epoch,event['loss'],event['id_acc'],steps,time.monotonic()-started)
        _write_event(output,event)
        if epoch==epochs or epoch%cfg.SOLVER.CHECKPOINT_PERIOD==0:
            save_checkpoint(output/f'ablation_{epoch:03d}.pth',model,'ablation',epoch,opt,schedule,scaler,cfg)
        if epoch==epochs or epoch%cfg.SOLVER.EVAL_PERIOD==0:
            results = evaluate(cfg,model,loaders,output,epoch,stage='ablation')
            score = results['AS-ReID']['mAP']
            if score is None:
                raise ValueError('No valid AS-ReID query')
            if score>best:
                best = score
                save_checkpoint(output/'best.pth',model,'ablation',epoch,opt,schedule,scaler,cfg)
                (output/'best_evaluation.json').write_text(json.dumps({'epoch':epoch,'evaluation':results},indent=2))
            if epoch==epochs:
                (output/'final_evaluation.json').write_text(json.dumps({'epoch':epoch,'evaluation':results,
                    'smoke':bool(smoke_steps),'variant':cfg.ABLATION.VARIANT},indent=2))
    if smoke_steps:
        for name,param in model.named_parameters():
            if name in initial and torch.equal(initial[name],param.detach().cpu()):
                raise AssertionError(f'No real parameter update: {name}')
        logger.info('Smoke verified real visual/head updates')
    feature_evaluation(cfg,model,loaders,output,epochs)
    (output/'COMPLETED').write_text('smoke\n' if smoke_steps else 'full60\n')
