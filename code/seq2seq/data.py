import json
import random
import unicodedata
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .tokenizer import BOS_ID, EOS_ID, PAD_ID

SPLITS = {"train": "train.jsonl", "valid": "val.jsonl", "test": "test.jsonl"}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def load_split(data_dir: Path, split: str) -> List[Dict[str, str]]:
    rows = []
    with open(Path(data_dir) / SPLITS[split], encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            rows.append({"de": normalize(r["de"]), "en": normalize(r["en"])})
    return rows


class ParallelDataset(Dataset):
    """预先 id 化好的平行语料。tgt 存为 [BOS] y [EOS]。"""

    def __init__(self, src: List[List[int]], tgt: List[List[int]], max_len: int = 128):
        self.src = [s[:max_len] + [EOS_ID] for s in src]
        self.tgt = [[BOS_ID] + t[:max_len] + [EOS_ID] for t in tgt]

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return i, self.src[i], self.tgt[i]


def collate(batch):
    idx, src, tgt = zip(*batch)
    s_len = torch.tensor([len(s) for s in src])
    t_len = torch.tensor([len(t) for t in tgt])
    S = torch.full((len(batch), int(s_len.max())), PAD_ID, dtype=torch.long)
    T = torch.full((len(batch), int(t_len.max())), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(zip(src, tgt)):
        S[i, : len(s)] = torch.tensor(s)
        T[i, : len(t)] = torch.tensor(t)
    return {"idx": torch.tensor(idx), "src": S, "src_len": s_len, "tgt": T}


class BucketSampler(Sampler):
    """按源句长度分桶：先打乱，再在大块内按长度排序后切 batch，减少 padding。"""

    def __init__(self, lengths: List[int], batch_size: int, shuffle: bool, seed: int = 0, pool: int = 50):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool = pool
        self.rng = random.Random(seed)

    def __iter__(self):
        idx = list(range(len(self.lengths)))
        if self.shuffle:
            self.rng.shuffle(idx)
        chunk = self.batch_size * self.pool
        batches = []
        for i in range(0, len(idx), chunk):
            part = sorted(idx[i : i + chunk], key=lambda j: self.lengths[j])
            batches += [part[k : k + self.batch_size] for k in range(0, len(part), self.batch_size)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def load_encoded(artifact_dir: Path, split: str, src_lang: str, tgt_lang: str) -> ParallelDataset:
    enc = torch.load(Path(artifact_dir) / f"{split}.ids.pt")
    return ParallelDataset(enc[src_lang], enc[tgt_lang])


def make_loader(ds: ParallelDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    sampler = BucketSampler([len(s) for s in ds.src], batch_size, shuffle, seed)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=0)
