import json
import os
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    input_ids: torch.Tensor
    targets: torch.Tensor


class PackedTokenDataset:
    def __init__(self, bin_path: str, seq_len: int):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(bin_path)
        self.bin_path = bin_path
        self.seq_len = seq_len
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"Dataset too short for seq_len={seq_len}: {len(self.data)} tokens")

    @property
    def num_tokens(self) -> int:
        return int(len(self.data))

    def sample_batch(self, batch_size: int, device: torch.device) -> Batch:
        max_start = len(self.data) - self.seq_len - 1
        starts = np.random.randint(0, max_start, size=batch_size)
        x = np.stack([self.data[s:s + self.seq_len].astype(np.int64) for s in starts])
        y = np.stack([self.data[s + 1:s + 1 + self.seq_len].astype(np.int64) for s in starts])
        return Batch(
            input_ids=torch.from_numpy(x).to(device=device, non_blocking=True),
            targets=torch.from_numpy(y).to(device=device, non_blocking=True),
        )

    def iter_eval_batches(self, batch_size: int, max_batches: int, device: torch.device):
        stride = self.seq_len
        starts = range(0, min(len(self.data) - self.seq_len - 1, max_batches * batch_size * stride), stride)
        xs, ys = [], []
        yielded = 0
        for s in starts:
            xs.append(self.data[s:s + self.seq_len].astype(np.int64))
            ys.append(self.data[s + 1:s + 1 + self.seq_len].astype(np.int64))
            if len(xs) == batch_size:
                yielded += 1
                yield Batch(
                    input_ids=torch.from_numpy(np.stack(xs)).to(device=device, non_blocking=True),
                    targets=torch.from_numpy(np.stack(ys)).to(device=device, non_blocking=True),
                )
                xs, ys = [], []
                if yielded >= max_batches:
                    break
        if xs and yielded < max_batches:
            yield Batch(
                input_ids=torch.from_numpy(np.stack(xs)).to(device=device, non_blocking=True),
                targets=torch.from_numpy(np.stack(ys)).to(device=device, non_blocking=True),
            )


def read_bin_meta(bin_path: str) -> dict:
    meta_path = bin_path + ".json"
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
