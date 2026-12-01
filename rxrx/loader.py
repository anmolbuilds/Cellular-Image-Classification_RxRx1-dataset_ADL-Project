"""Data loading that works on servers with a tiny /dev/shm (common in Docker containers: 64 MB).

PyTorch's multi-process DataLoader passes every batch through /dev/shm; one 256 px batch of 64 six-channel images
is ~100 MB, so it fails there with "unable to allocate shared memory". When /dev/shm is small we load batches with
threads instead (numpy, OpenCV and memmap reads release the GIL, so this still runs in parallel).
"""
from __future__ import annotations

import os
import shutil
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data._utils.collate import default_collate

MIN_SHM_BYTES = 8 * 1024**3


def shm_ok() -> bool:
    if os.environ.get("RXRX_LOADER") == "threads":
        return False
    if os.environ.get("RXRX_LOADER") == "processes":
        return True
    try:
        return shutil.disk_usage("/dev/shm").free >= MIN_SHM_BYTES
    except OSError:
        return False


class ThreadLoader:
    def __init__(self, ds, batch_size, shuffle=False, drop_last=False, num_threads=16, generator=None,
                 pin_memory=False, prefetch=None):
        self.ds, self.bs, self.shuffle, self.drop_last = ds, batch_size, shuffle, drop_last
        self.nt, self.gen, self.pin = max(1, num_threads), generator, pin_memory
        self.prefetch = prefetch or min(2 * self.nt, 8)

    def __len__(self):
        n = len(self.ds)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def _batch(self, idx):
        b = default_collate([self.ds[i] for i in idx])
        return [t.pin_memory() if self.pin and isinstance(t, torch.Tensor) else t for t in b]

    def __iter__(self):
        n = len(self.ds)
        order = torch.randperm(n, generator=self.gen).tolist() if self.shuffle else list(range(n))
        batches = [order[i:i + self.bs] for i in range(0, n, self.bs)]
        if self.drop_last and batches and len(batches[-1]) < self.bs:
            batches.pop()
        with ThreadPoolExecutor(self.nt) as ex:
            q = deque()
            it = iter(batches)
            for b in it:
                q.append(ex.submit(self._batch, b))
                if len(q) >= self.prefetch:
                    break
            while q:
                out = q.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q.append(ex.submit(self._batch, nxt))
                yield out


_announced = set()


def make_loader(ds, batch_size, shuffle, drop_last, num_workers, pin_memory, generator=None, worker_init_fn=None):
    use_threads = num_workers > 0 and not shm_ok()
    kind = "threads" if use_threads else ("processes" if num_workers > 0 else "main process")
    if kind not in _announced:
        _announced.add(kind)
        print(f"[loader] using {kind} for data loading ({num_workers} workers)", flush=True)
    if use_threads:
        return ThreadLoader(ds, batch_size, shuffle, drop_last, num_workers, generator, pin_memory)
    sampler = RandomSampler(ds, generator=generator) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, shuffle=False, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=worker_init_fn,
                      persistent_workers=num_workers > 0)
