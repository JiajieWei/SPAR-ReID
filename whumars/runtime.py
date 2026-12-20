import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

from .config import get_config


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    paths = [p for p in root.rglob('*.py') if 'outputs' not in p.relative_to(root).parts]
    paths += list((root / 'configs').rglob('*.yml'))
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def parse_args(description, testing=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config_file', default=str(Path(__file__).resolve().parents[1] / 'configs/person/vit_whumars.yml'))
    parser.add_argument('--output', help='Exact new output directory (must not already exist)')
    if testing:
        parser.add_argument('--checkpoint', required=True, help='Model checkpoint for testing')
    if not testing:
        parser.add_argument('--stage1-checkpoint', help='Completed stage1 checkpoint; skips prompt training')
        parser.add_argument('--smoke-steps', type=int, default=0, help='Short integration test; NOT a reproduction experiment')
    parser.add_argument('opts', nargs=argparse.REMAINDER, help='YACS KEY VALUE overrides')
    return parser.parse_args()


def initialize(args, testing=False):
    cfg = get_config(args.config_file, args.opts)
    if cfg.MODEL.DIST_TRAIN:
        raise ValueError('Use a single visible GPU for this adapter')
    if cfg.MODEL.NAME != 'ViT-B-16':
        raise ValueError('This validated adapter currently targets ViT-B-16')
    if cfg.TEST.RE_RANKING:
        raise ValueError('This adapter reports non-reranked metrics; disable TEST.RE_RANKING')
    if cfg.DATALOADER.SAMPLER != 'softmax_triplet':
        raise ValueError('WHU-MARS adapter requires official softmax_triplet loss with PKM sampling')
    if not torch.cuda.is_available():
        raise RuntimeError('Official CLIP-ReID model construction requires a CUDA GPU')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    random.seed(cfg.SOLVER.SEED)
    np.random.seed(cfg.SOLVER.SEED)
    torch.manual_seed(cfg.SOLVER.SEED)
    torch.cuda.manual_seed_all(cfg.SOLVER.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True  # upstream choice, recorded for reproducibility
    root = Path(cfg.OUTPUT_DIR).expanduser()
    name = f'{cfg.DATASETS.DIRECTORY}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output = Path(args.output) if args.output else root / name
    output.mkdir(parents=True, exist_ok=False)
    cfg.OUTPUT_DIR = str(output.resolve())
    cfg.freeze()
    from utils.logger import setup_logger
    logger = setup_logger('transreid', str(output), if_train=not testing)
    (output / 'config.yml').write_text(cfg.dump())
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                              text=True, capture_output=True).stdout.strip()
    manifest = {'command': sys.argv, 'python': sys.executable, 'torch': torch.__version__, 'revision': revision,
                'source_hashes': source_hashes(),
                'gpu': torch.cuda.get_device_name(0), 'seed': cfg.SOLVER.SEED,
                'cuda_visible_devices': __import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
                'stage1_checkpoint': getattr(args, 'stage1_checkpoint', None),
                'smoke_steps': getattr(args, 'smoke_steps', 0),
                'stage2_batch_size': cfg.SOLVER.STAGE2.IMS_PER_BATCH * len(cfg.DATASETS.MODALITIES),
                'evaluation_filter': 'remove all gallery images sharing query camera',
                'retrieval_feature': 'official 768+512 concatenation, before BNNeck by default'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    logger.info('Resolved config:\n%s', cfg)
    logger.info('Run directory: %s', output.resolve())
    return cfg, output, logger


def make_local_model(cfg, dataset):
    """Use upstream factory with a scoped local-checkpoint loader (no downloads)."""
    from model import make_model_clipreid as upstream
    checkpoint = Path(cfg.MODEL.PRETRAIN_PATH).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f'CLIP checkpoint missing: {checkpoint}; set MODEL.PRETRAIN_PATH')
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
    return model.cuda()
