from pathlib import Path

from config.defaults import _C
from yacs.config import CfgNode


def get_config(config_file=None, overrides=()):
    cfg = _C.clone()
    cfg.DATASETS.NAMES = 'WHU-MARS'
    cfg.DATASETS.ROOT_DIR = str(Path(__file__).resolve().parents[2] / 'data')
    cfg.DATASETS.DIRECTORY = 'WHU-MARS-200ID'
    cfg.DATASETS.MODALITIES = ['RGB', 'IR', 'Thermal']
    cfg.MODEL.PRETRAIN_PATH = str(Path('/home/lishihao/.cache/clip/ViT-B-16.pt'))
    cfg.MODEL.NAME = 'ViT-B-16'
    cfg.MODEL.ID_LOSS_WEIGHT = .25
    cfg.MODEL.TRIPLET_LOSS_WEIGHT = 1.
    cfg.MODEL.I2T_LOSS_WEIGHT = 1.
    cfg.MODEL.IF_LABELSMOOTH = 'on'
    cfg.MODEL.METRIC_LOSS_TYPE = 'triplet'
    cfg.MODEL.NO_MARGIN = False
    cfg.MODEL.SIE_CAMERA = False
    cfg.MODEL.SIE_VIEW = False
    cfg.INPUT.SIZE_TRAIN = [256, 128]
    cfg.INPUT.SIZE_TEST = [256, 128]
    cfg.INPUT.PIXEL_MEAN = [.5, .5, .5]
    cfg.INPUT.PIXEL_STD = [.5, .5, .5]
    cfg.DATALOADER.SAMPLER = 'softmax_triplet'
    cfg.DATALOADER.NUM_INSTANCE = 4
    cfg.SOLVER.STAGE1.MAX_EPOCHS = 120
    cfg.SOLVER.STAGE1.IMS_PER_BATCH = 64
    cfg.SOLVER.STAGE1.BASE_LR = .00035
    cfg.SOLVER.STAGE1.WEIGHT_DECAY = .0001
    cfg.SOLVER.STAGE1.WEIGHT_DECAY_BIAS = .0001
    cfg.SOLVER.STAGE1.WARMUP_EPOCHS = 5
    cfg.SOLVER.STAGE1.WARMUP_LR_INIT = .00001
    cfg.SOLVER.STAGE1.LR_MIN = .000001
    cfg.SOLVER.STAGE1.CHECKPOINT_PERIOD = 20
    cfg.SOLVER.STAGE1.LOG_PERIOD = 100
    cfg.SOLVER.STAGE2.MAX_EPOCHS = 60
    cfg.SOLVER.STAGE2.IMS_PER_BATCH = 64
    cfg.SOLVER.STAGE2.BASE_LR = .000005
    cfg.SOLVER.STAGE2.WEIGHT_DECAY = .0001
    cfg.SOLVER.STAGE2.WEIGHT_DECAY_BIAS = .0001
    cfg.SOLVER.STAGE2.BIAS_LR_FACTOR = 2
    cfg.SOLVER.STAGE2.LARGE_FC_LR = False
    cfg.SOLVER.STAGE2.WARMUP_ITERS = 10
    cfg.SOLVER.STAGE2.WARMUP_FACTOR = .1
    cfg.SOLVER.STAGE2.STEPS = [30, 50]
    cfg.SOLVER.STAGE2.GAMMA = .1
    cfg.SOLVER.STAGE2.CHECKPOINT_PERIOD = 10
    cfg.SOLVER.STAGE2.EVAL_PERIOD = 5
    cfg.SOLVER.STAGE2.LOG_PERIOD = 50
    cfg.WHUMARS = CfgNode()
    cfg.WHUMARS.EVAL_CHUNK = 64
    cfg.WHUMARS.INITIAL_EVAL = True
    cfg.WHUMARS.SAVE_IMAGE_CACHE = False
    cfg.OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / 'outputs' / 'whumars')
    if config_file:
        cfg.merge_from_file(config_file)
    cfg.merge_from_list(list(overrides))
    return cfg
