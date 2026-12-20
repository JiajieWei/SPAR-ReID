"""WHU-MARS metadata and exact-length, modality-balanced PKM batches."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import re
from types import SimpleNamespace

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T
from timm.data.random_erasing import RandomErasing


@dataclass(frozen=True)
class Record:
    path: str
    pid: int
    cam: int
    modality: int
    view: int


class WHUMARS:
    def __init__(self, root, directory, modalities):
        self.path = Path(root).expanduser() / directory
        self.modalities = list(modalities)
        if len(set(self.modalities)) != len(self.modalities) or not self.modalities:
            raise ValueError('Modalities must be nonempty and unique')
        self.train = self._read('train')
        self.query = self._read('query')
        self.gallery = self._read('test')
        train_ids = sorted({r.pid for r in self.train})
        test_ids = {r.pid for r in self.query + self.gallery}
        if set(train_ids) & test_ids:
            raise ValueError('Training and testing identities overlap')
        relabel = {pid: i for i, pid in enumerate(train_ids)}
        self.train = [Record(r.path, relabel[r.pid], r.cam, r.modality, r.view) for r in self.train]
        self.num_classes = len(train_ids)
        self.camera_num = 1 + max(r.cam for r in self.train + self.query + self.gallery)
        self.view_num = 2
        self.summary = {'directory': directory, 'resolved_path': str(self.path.resolve()),
                        'train_id_map': relabel, 'modalities': self.modalities,
                        'num_classes': self.num_classes, 'camera_embedding_size': self.camera_num}
        for split in ['train', 'query', 'gallery']:
            records = getattr(self, split)
            self.summary[split] = {'images': len(records), 'identities': len({r.pid for r in records}),
                                   'per_modality': {m: sum(r.modality == i for r in records)
                                                    for i, m in enumerate(self.modalities, 1)}}

    def _read(self, split):
        records = []
        for mid, modality in enumerate(self.modalities, 1):
            folder = self.path / split / modality
            if not folder.is_dir():
                raise FileNotFoundError(f'Missing WHU-MARS directory: {folder}')
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
            if not paths:
                raise ValueError(f'No images in {folder}')
            for path in paths:
                match = re.match(r'(\d+)_c(\d+)', path.name)
                if not match:
                    raise ValueError(f'Cannot parse PID/camera: {path}')
                pid, camera = map(int, match.groups())
                if not 1 <= camera <= 7:
                    raise ValueError(f'Unexpected WHU-MARS camera {camera}: {path}')
                records.append(Record(str(path), pid, camera - 1, mid, int(camera >= 6)))
        return records


class ImageRecords(Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(r.path) as image:
            image = self.transform(image.convert('RGB'))
        return image, r.pid, r.cam, r.view


class PKMBatchSampler(Sampler):
    """Parent PKM semantics, returning one flat official-model batch of P*K*M images.

    A cached epoch plan makes __len__ equal the number of actually yielded batches.
    Sampling is independent of global RNG so inspecting length cannot perturb training.
    """
    def __init__(self, records, num_modalities, per_modality=64, instances=4, seed=1234):
        if instances <= 0 or per_modality % instances:
            raise ValueError('Per-modality batch size must be divisible by instances')
        self.p = per_modality // instances
        if self.p < 2:
            raise ValueError('Triplet training requires at least two identities per batch')
        self.k, self.m, self.seed, self.epoch = instances, num_modalities, seed, 0
        self.indices = defaultdict(lambda: defaultdict(list))
        for i, record in enumerate(records):
            self.indices[record.pid][record.modality].append(i)
        if len(self.indices) < self.p:
            raise ValueError(f'Need {self.p} identities, found {len(self.indices)}')
        for pid, items in self.indices.items():
            if set(items) != set(range(1, self.m + 1)):
                raise ValueError(f'Identity {pid} is missing a training modality')
        self._plan = None

    def set_epoch(self, epoch):
        self.epoch, self._plan = epoch, None

    def _batches(self):
        if self._plan is not None:
            return self._plan
        rng = random.Random(self.seed + self.epoch)
        groups = {}
        for pid in sorted(self.indices):
            modalities = self.indices[pid]
            need = max(self.k, max(len(v) for v in modalities.values()))
            need -= need % self.k
            groups[pid] = {}
            for mid in range(1, self.m + 1):
                source = modalities[mid]
                if len(source) >= need:
                    selected = rng.sample(source, need)
                else:
                    count, remainder = divmod(need, len(source))
                    selected = source * count + rng.sample(source, remainder)
                rng.shuffle(selected)
                groups[pid][mid] = [selected[j:j+self.k] for j in range(0, need, self.k)]
        available = sorted(groups)
        plan = []
        while len(available) >= self.p:
            chosen = rng.sample(available, self.p)
            batch = []
            for mid in range(1, self.m + 1):
                for pid in chosen:
                    batch.extend(groups[pid][mid].pop())
            plan.append(batch)
            for pid in chosen:
                if not groups[pid][1]:
                    available.remove(pid)
        self._plan = plan
        return plan

    def __len__(self):
        return len(self._batches())

    def __iter__(self):
        return iter(self._batches())


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    __import__('numpy').random.seed(seed)


def make_loaders(cfg):
    if cfg.MODEL.DIST_TRAIN:
        raise ValueError('WHU-MARS adapter currently supports single-GPU training only')
    ds = WHUMARS(cfg.DATASETS.ROOT_DIR, cfg.DATASETS.DIRECTORY, cfg.DATASETS.MODALITIES)
    training = T.Compose([T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=T.InterpolationMode.BICUBIC),
                          T.RandomHorizontalFlip(cfg.INPUT.PROB), T.Pad(cfg.INPUT.PADDING),
                          T.RandomCrop(cfg.INPUT.SIZE_TRAIN), T.ToTensor(),
                          T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD),
                          RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu')])
    validation = T.Compose([T.Resize(cfg.INPUT.SIZE_TEST), T.ToTensor(),
                            T.Normalize(cfg.INPUT.PIXEL_MEAN, cfg.INPUT.PIXEL_STD)])
    common = {'num_workers': cfg.DATALOADER.NUM_WORKERS, 'pin_memory': torch.cuda.is_available(),
              'worker_init_fn': seed_worker}
    sampler = PKMBatchSampler(ds.train, len(ds.modalities), cfg.SOLVER.STAGE2.IMS_PER_BATCH,
                              cfg.DATALOADER.NUM_INSTANCE, cfg.SOLVER.SEED)
    stage2 = DataLoader(ImageRecords(ds.train, training), batch_sampler=sampler, **common)
    # Stage 1 caching enumerates every image exactly once, without data augmentation.
    stage1 = DataLoader(ImageRecords(ds.train, validation), batch_size=cfg.SOLVER.STAGE1.IMS_PER_BATCH,
                        shuffle=True, **common)
    val = DataLoader(ImageRecords(ds.query + ds.gallery, validation), batch_size=cfg.TEST.IMS_PER_BATCH,
                     shuffle=False, **common)
    return SimpleNamespace(dataset=ds, stage1=stage1, stage2=stage2, validation=val,
                           num_query=len(ds.query), sampler=sampler)
