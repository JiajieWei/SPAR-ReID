"""Single-stage runtime for the visual model used by upstream train.py."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from yacs.config import CfgNode

from config.defaults_base import _C

ROOT = Path(__file__).resolve().parents[1]


def get_config(config_file=None, overrides=()):
    cfg = _C.clone()
    cfg.MODEL.NAME = 'ViT-B-16'
    cfg.MODEL.PRETRAIN_PATH = '/home/lishihao/.cache/clip/ViT-B-16.pt'
    cfg.MODEL.ID_LOSS_WEIGHT = 1.
    cfg.MODEL.TRIPLET_LOSS_WEIGHT = 1.
    cfg.MODEL.I2T_LOSS_WEIGHT = 0.
    cfg.MODEL.IF_LABELSMOOTH = 'on'
    cfg.MODEL.METRIC_LOSS_TYPE = 'triplet'
    cfg.MODEL.NO_MARGIN = False
    cfg.MODEL.SIE_CAMERA = cfg.MODEL.SIE_VIEW = False
    cfg.MODEL.STRIDE_SIZE = [16, 16]
    cfg.INPUT.SIZE_TRAIN = cfg.INPUT.SIZE_TEST = [256, 128]
    cfg.INPUT.PIXEL_MEAN = cfg.INPUT.PIXEL_STD = [.5, .5, .5]
    cfg.DATASETS.NAMES = 'WHU-MARS'
    cfg.DATASETS.ROOT_DIR = str(ROOT.parent / 'data')
    cfg.DATASETS.DIRECTORY = 'WHU-MARS-1000'
    cfg.DATASETS.MODALITIES = ['RGB', 'IR', 'Thermal']
    cfg.DATALOADER.SAMPLER = 'softmax_triplet'
    cfg.DATALOADER.NUM_INSTANCE = 4
    cfg.DATALOADER.NUM_WORKERS = 4
    cfg.SOLVER.OPTIMIZER_NAME = 'Adam'
    cfg.SOLVER.BASE_LR = 5e-6
    cfg.SOLVER.BIAS_LR_FACTOR = 2.
    cfg.SOLVER.WEIGHT_DECAY = cfg.SOLVER.WEIGHT_DECAY_BIAS = 1e-4
    cfg.SOLVER.LARGE_FC_LR = False
    cfg.SOLVER.IMS_PER_BATCH = 64  # Per modality in the WHU-MARS adapter.
    cfg.SOLVER.MAX_EPOCHS = 60
    cfg.SOLVER.MARGIN = .3
    cfg.SOLVER.WARMUP_METHOD = 'linear'
    cfg.SOLVER.WARMUP_ITERS = 10  # Epochs, exactly as upstream train.py.
    cfg.SOLVER.WARMUP_FACTOR = .1
    cfg.SOLVER.STEPS = [30, 50]
    cfg.SOLVER.GAMMA = .1
    cfg.SOLVER.CHECKPOINT_PERIOD = 10
    cfg.SOLVER.EVAL_PERIOD = 5
    cfg.SOLVER.LOG_PERIOD = 50
    cfg.TEST.NECK_FEAT = 'before'
    cfg.TEST.FEAT_NORM = 'yes'
    cfg.TEST.RE_RANKING = False
    cfg.WHUMARS = CfgNode({'EVAL_CHUNK': 64, 'INITIAL_EVAL': True})
    cfg.OUTPUT_DIR = str(ROOT / 'outputs/whumars_baseline')
    if config_file:
        cfg.merge_from_file(str(config_file))
    cfg.merge_from_list(list(overrides))
    return cfg


def parse_args(testing=False):
    parser = argparse.ArgumentParser(description='Single-stage visual CLIP baseline on WHU-MARS')
    parser.add_argument('--config_file', default=str(ROOT / 'configs/person/vit_whumars_baseline.yml'))
    parser.add_argument('--output', help='New output directory; must not exist')
    if testing:
        parser.add_argument('--checkpoint', required=True)
    else:
        parser.add_argument('--smoke-steps', type=int, default=0,
                            help='Short one-epoch verification, not a full experiment')
    parser.add_argument('opts', nargs=argparse.REMAINDER, help='YACS KEY VALUE overrides')
    return parser.parse_args()


def initialize(args, testing=False):
    cfg = get_config(args.config_file, args.opts)
    if cfg.MODEL.DIST_TRAIN:
        raise ValueError('Single-stage WHU-MARS adapter currently supports single-GPU training only')
    if cfg.MODEL.NAME != 'ViT-B-16' or cfg.DATALOADER.SAMPLER != 'softmax_triplet':
        raise ValueError('Validated baseline requires ViT-B-16 and softmax_triplet sampling')
    if cfg.MODEL.METRIC_LOSS_TYPE != 'triplet' or cfg.MODEL.IF_WITH_CENTER != 'no':
        raise ValueError('Validated baseline uses ID + triplet loss without center loss')
    if cfg.MODEL.I2T_LOSS_WEIGHT != 0:
        raise ValueError('Visual baseline has no image-to-text loss; I2T_LOSS_WEIGHT must be zero')
    if cfg.TEST.RE_RANKING:
        raise ValueError('WHU-MARS baseline reports non-reranked metrics')
    if getattr(args, 'smoke_steps', 0) < 0:
        raise ValueError('--smoke-steps must be nonnegative')
    if min(cfg.SOLVER.MAX_EPOCHS, cfg.SOLVER.LOG_PERIOD, cfg.SOLVER.EVAL_PERIOD,
           cfg.SOLVER.CHECKPOINT_PERIOD) <= 0:
        raise ValueError('Epoch count and log/eval/checkpoint periods must be positive')
    if not torch.cuda.is_available():
        raise RuntimeError('Upstream CLIP visual factory requires a CUDA GPU')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    random.seed(cfg.SOLVER.SEED)
    np.random.seed(cfg.SOLVER.SEED)
    torch.manual_seed(cfg.SOLVER.SEED)
    torch.cuda.manual_seed_all(cfg.SOLVER.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    output = Path(args.output) if args.output else Path(cfg.OUTPUT_DIR) / (
        f'{cfg.DATASETS.DIRECTORY}_{datetime.now():%Y%m%d_%H%M%S_%f}')
    output.mkdir(parents=True, exist_ok=False)
    cfg.OUTPUT_DIR = str(output.resolve())
    cfg.freeze()
    from utils.logger import setup_logger
    from .runtime import source_hashes
    logger = setup_logger('transreid', cfg.OUTPUT_DIR, if_train=not testing)
    (output / 'config.yml').write_text(cfg.dump())
    manifest = {'command': sys.argv, 'python': sys.executable, 'torch': torch.__version__,
                'source_hashes': source_hashes(), 'stage': 'baseline', 'text_branch': False,
                'model_factory': 'model.make_model.make_model', 'seed': cfg.SOLVER.SEED,
                'gpu': torch.cuda.get_device_name(0),
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'smoke_steps': getattr(args, 'smoke_steps', 0),
                'checkpoint': getattr(args, 'checkpoint', None),
                'batch_per_modality': cfg.SOLVER.IMS_PER_BATCH,
                'batch_total': cfg.SOLVER.IMS_PER_BATCH * len(cfg.DATASETS.MODALITIES),
                'scheduler': 'WarmupMultiStepLR, epoch-start step; WARMUP_ITERS counts epochs',
                'retrieval_feature': '768+512 visual concatenation, ' + cfg.TEST.NECK_FEAT + ' BNNeck',
                'evaluation_filter': 'remove all gallery images sharing query camera',
                'eligible_table1_clipreid_reference': False}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    logger.info('Single-stage visual baseline; no text/prompt branches\n%s', cfg)
    logger.info('Run directory: %s', output.resolve())
    return cfg, output, logger


def make_loaders(cfg):
    """Bridge only the shared data utility; training configuration stays single-stage."""
    from .config import get_config as data_config
    from .data import make_loaders as shared_loaders
    bridge = data_config()
    bridge.MODEL.DIST_TRAIN = cfg.MODEL.DIST_TRAIN
    bridge.DATASETS = cfg.DATASETS.clone()
    bridge.DATALOADER = cfg.DATALOADER.clone()
    bridge.INPUT = cfg.INPUT.clone()
    bridge.TEST = cfg.TEST.clone()
    bridge.SOLVER.SEED = cfg.SOLVER.SEED
    bridge.SOLVER.STAGE2.IMS_PER_BATCH = cfg.SOLVER.IMS_PER_BATCH
    bundle = shared_loaders(bridge)
    bundle.train = bundle.stage2
    # No image-feature cache/prompt training loader is exposed by this adapter.
    del bundle.stage1, bundle.stage2
    return bundle


def make_local_model(cfg, dataset):
    """Reuse exactly the visual-only factory imported by upstream train.py."""
    from model import make_model as upstream
    checkpoint = Path(cfg.MODEL.PRETRAIN_PATH).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'CLIP checkpoint missing: {checkpoint}')
    def local_loader(name, height, width, stride):
        try:
            state = torch.jit.load(str(checkpoint), map_location='cpu').eval().state_dict()
        except RuntimeError:
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        return upstream.clip.build_model(state, height, width, stride)
    original = upstream.load_clip_to_cpu
    upstream.load_clip_to_cpu = local_loader
    try:
        model = upstream.make_model(cfg, dataset.num_classes, dataset.camera_num, dataset.view_num)
    finally:
        upstream.load_clip_to_cpu = original
    if any('text_encoder' in name or 'prompt_learner' in name for name, _ in model.named_parameters()):
        raise AssertionError('Visual baseline unexpectedly contains text/prompt parameters')
    return model.cuda()


def make_scheduler(cfg, optimizer):
    from solver.lr_scheduler import WarmupMultiStepLR
    s = cfg.SOLVER
    return WarmupMultiStepLR(optimizer, s.STEPS, s.GAMMA, s.WARMUP_FACTOR, s.WARMUP_ITERS, s.WARMUP_METHOD)
