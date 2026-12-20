"""Controlled 200ID visual-baseline experiments; original source files stay untouched."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import torch
from torch import nn
from torch.nn import functional as F
from yacs.config import CfgNode

from . import baseline

PARENT = Path(__file__).resolve().parents[2]


def recipes():
    anchor = dict(branch='single768', loss='hard', label_smooth=False, id_weight=1.,
                  head_lr=.00035, backbone_bias=1., schedule='itercosine', clip_norm=1.)
    changes = {
        'user_effective_soft': {'loss':'soft'},
        'anchor_margin': {},
        'reference_baseline': dict(branch='dual', label_smooth=True, head_lr=.000005,
                                   backbone_bias=2., schedule='multistep', clip_norm=0.),
        'no_clip': {'clip_norm':0.},
        'low_head_lr': {'head_lr':.000005},
        'backbone_bias2': {'backbone_bias':2.},
        'multistep': {'schedule':'multistep'},
        'epoch_cosine': {'schedule':'cosine'},
        'label_smoothing': {'label_smooth':True},
        'dual_branch': {'branch':'dual'},
        'single512': {'branch':'single512'},
        'wrt_loss': {'loss':'wrt'},
        'id_weight025': {'id_weight':.25},
    }
    return {name:dict(anchor,**change) for name,change in changes.items()}


def get_config(variant, overrides=()):
    if variant not in recipes():
        raise ValueError(f'Unknown ablation variant {variant}')
    recipe = recipes()[variant]
    cfg = baseline.get_config()
    cfg.DATASETS.DIRECTORY = 'WHU-MARS-200ID'
    cfg.WHUMARS.INITIAL_EVAL = False
    cfg.MODEL.IF_LABELSMOOTH = 'on' if recipe['label_smooth'] else 'off'
    cfg.MODEL.ID_LOSS_WEIGHT = recipe['id_weight']
    cfg.MODEL.NO_MARGIN = recipe['loss']=='soft'
    cfg.SOLVER.BASE_LR = recipe['head_lr']
    cfg.SOLVER.CHECKPOINT_PERIOD = 60
    cfg.ABLATION = CfgNode({'VARIANT':variant, 'BRANCH':recipe['branch'], 'LOSS':recipe['loss'],
                           'BACKBONE_LR':.000005, 'BACKBONE_BIAS_FACTOR':recipe['backbone_bias'],
                           'SCHEDULE':recipe['schedule'], 'CLIP_NORM':recipe['clip_norm'],
                           'WARMUP_STEPS':100, 'WARMUP_EPOCHS':5,
                           'COSINE_WARMUP_LR':3.5e-6, 'COSINE_MIN_LR':7e-7,
                           'RETRIEVAL':'concat' if recipe['branch']=='dual' else recipe['branch'][6:]})
    cfg.OUTPUT_DIR = str(baseline.ROOT/'outputs/whumars_ablation')
    cfg.merge_from_list(list(overrides))
    return cfg


def external_module(name, relative):
    """Isolate parent package names from CLIP-ReID's config/model/solver packages."""
    full = '_whumars_parent_audit.'+name
    if full not in sys.modules:
        if '_whumars_parent_audit' not in sys.modules:
            package = types.ModuleType('_whumars_parent_audit')
            package.__path__ = []
            sys.modules[package.__name__] = package
        spec = importlib.util.spec_from_file_location(full,PARENT/relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[full] = module
        spec.loader.exec_module(module)
    return sys.modules[full]


def initialize(args):
    cfg = get_config(args.variant,args.opts)
    if cfg.DATASETS.DIRECTORY != 'WHU-MARS-200ID' or cfg.MODEL.SIE_CAMERA or cfg.MODEL.SIE_VIEW:
        raise ValueError('These experiments require 200ID and SIE disabled')
    original = baseline.get_config
    baseline.get_config = lambda *a,**kw:cfg
    try:
        cfg,output,logger = baseline.initialize(args)
    finally:
        baseline.get_config = original
    manifest_path = output/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    parent_paths = ['loss/make_loss.py','loss/wrt_loss.py','solver/cosine_lr.py','solver/scheduler.py',
                    'configs/foundation/whu_mars_1000_clip_visual768_iterwarmup.yml']
    manifest.update(stage='ablation',variant=args.variant,recipe=recipes()[args.variant],
                    scheduler=cfg.ABLATION.SCHEDULE,model_factory='upstream visual-only + branch selection',
                    retrieval_feature=cfg.ABLATION.RETRIEVAL,
                    parent_hashes={p:hashlib.sha256((PARENT/p).read_bytes()).hexdigest() for p in parent_paths},
                    note='Controlled common harness, not a bitwise replay of historical parent sampling/AMP order')
    manifest_path.write_text(json.dumps(manifest,indent=2))
    return cfg,output,logger


class VisualAblation(nn.Module):
    def __init__(self, visual, branch, retrieval=None):
        super().__init__()
        if branch not in ('single768','single512','dual'):
            raise ValueError(f'Unsupported branch {branch}')
        self.visual = visual
        self.num_classes = visual.num_classes
        self.branch = branch
        self.retrieval = retrieval or ('concat' if branch=='dual' else branch[6:])
        inactive = ('classifier_proj.','bottleneck_proj.') if branch=='single768' else (
            ('classifier.','bottleneck.') if branch=='single512' else ())
        for name,param in self.visual.named_parameters():
            if name.startswith(inactive) or (branch=='single768' and name=='image_encoder.proj'):
                param.requires_grad_(False)

    def forward(self, images, label=None, cam_label=None, view_label=None):
        result = self.visual(images,label=label,cam_label=cam_label,view_label=view_label)
        if self.training:
            scores,features = result
            if self.branch=='dual':
                return scores,features
            index = 0 if self.branch=='single768' else 1
            # Parent single-branch model explicitly promotes global_feat to float32.
            return [scores[index]],[features[1 if index==0 else 2].float()]
        split = self.visual.classifier.in_features
        if self.retrieval=='768':
            return result[:,:split]
        if self.retrieval=='512':
            return result[:,split:]
        if self.retrieval=='concat':
            return result
        raise ValueError(f'Unknown retrieval {self.retrieval}')


def make_loss(cfg,num_classes):
    from loss.triplet_loss import TripletLoss
    if cfg.ABLATION.LOSS=='wrt':
        triplet = external_module('wrt','loss/wrt_loss.py').TripletLoss_WRT()
    else:
        triplet = TripletLoss(None if cfg.MODEL.NO_MARGIN else cfg.SOLVER.MARGIN)
    def loss_fn(scores,features,target):
        # Exact uniform-label smoothing objective; device-safe on CPU and GPU.
        smooth = .1 if cfg.MODEL.IF_LABELSMOOTH=='on' else 0.
        ce = sum(F.cross_entropy(score,target,label_smoothing=smooth) for score in scores)
        metric = sum(triplet(feature,target)[0] for feature in features)
        total = cfg.MODEL.ID_LOSS_WEIGHT*ce+cfg.MODEL.TRIPLET_LOSS_WEIGHT*metric
        return total,{'id':ce.detach().item(),'triplet':metric.detach().item()}
    return loss_fn


def make_optimizer(cfg,model):
    groups = []
    for name,param in model.named_parameters():
        if not param.requires_grad:
            continue
        bias = 'bias' in name
        if '.image_encoder.' in name:
            lr = cfg.ABLATION.BACKBONE_LR*(cfg.ABLATION.BACKBONE_BIAS_FACTOR if bias else 1.)
        else:
            lr = cfg.SOLVER.BASE_LR*(cfg.SOLVER.BIAS_LR_FACTOR if bias else 1.)
        groups.append({'params':[param],'lr':lr,'name':name,
                       'weight_decay':cfg.SOLVER.WEIGHT_DECAY_BIAS if bias else cfg.SOLVER.WEIGHT_DECAY})
    return torch.optim.Adam(groups)


class Schedule:
    def __init__(self,cfg,optimizer,epoch_counts):
        self.mode = cfg.ABLATION.SCHEDULE
        counts = [epoch_counts]*cfg.SOLVER.MAX_EPOCHS if isinstance(epoch_counts,int) else epoch_counts
        if len(counts)!=cfg.SOLVER.MAX_EPOCHS or min(counts)<=0:
            raise ValueError('Need a positive exact batch count for every configured epoch')
        if self.mode=='multistep':
            self.scheduler = baseline.make_scheduler(cfg,optimizer)
        else:
            external_module('scheduler','solver/scheduler.py')
            cosine = external_module('cosine_lr','solver/cosine_lr.py').CosineLRScheduler
            iteration = self.mode=='itercosine'
            if self.mode not in ('itercosine','cosine'):
                raise ValueError(f'Unknown schedule {self.mode}')
            warm = cfg.ABLATION.WARMUP_STEPS if iteration else cfg.ABLATION.WARMUP_EPOCHS
            total = sum(counts)-warm if iteration else cfg.SOLVER.MAX_EPOCHS
            if total<=0:
                raise ValueError('Warmup exceeds training length')
            self.scheduler = cosine(optimizer,t_initial=total,lr_min=cfg.ABLATION.COSINE_MIN_LR,
                warmup_lr_init=cfg.ABLATION.COSINE_WARMUP_LR,warmup_t=warm,warmup_prefix=iteration,
                cycle_limit=1,t_in_epochs=not iteration,decay_rate=.1)

    def epoch(self,epoch):
        if self.mode=='multistep':
            self.scheduler.step()
        elif self.mode=='cosine':
            self.scheduler.step(epoch)

    def update(self,step):
        if self.mode=='itercosine':
            self.scheduler.step_update(step)

    def state_dict(self):
        return {'mode':self.mode,'scheduler':self.scheduler.state_dict()}
