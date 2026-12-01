"""Decode every PNG once into a uint8 memmap (wells x 2 sites x 6 channels x S x S) per split.

At S=512 this takes ~190 GB of disk (train ~130 GB, test ~60 GB); at S=256 about a quarter of that.
Training then reads one contiguous block per sample instead of decoding 6 PNGs, which keeps a fast GPU busy.

usage: python scripts/build_cache.py --data DATA_ROOT --cache CACHE_DIR --size 512 --workers 16
"""
import argparse
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rxrx.data import load_metadata  # noqa: E402
from rxrx.io import ImageSource, read_site_robust  # noqa: E402

G = {}


def _init(data, path, n, size):
    G["src"] = ImageSource(data)
    G["mm"] = np.memmap(path, np.uint8, "r+", shape=(n, 2, 6, size, size))
    G["size"] = size


def _work(job):
    row, split, exp, plate, well = job
    status = []
    for site in (1, 2):
        x, st = read_site_robust(G["src"], split, exp, plate, well, site)
        status.append(st)
        if x.shape[1] != G["size"] or x.shape[2] != G["size"]:
            x = np.stack([cv2.resize(c, (G["size"], G["size"]), interpolation=cv2.INTER_AREA) for c in x])
        G["mm"][row, site - 1] = x
    return row, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    labeled, test = load_metadata(ImageSource(a.data))
    allw = pd.concat([labeled, test])[["id_code", "split", "experiment", "plate", "well"]].drop_duplicates("id_code")
    for split in ("train", "test"):
        idx_path = cache / f"{split}_{a.size}_index.csv"
        if idx_path.exists():
            print(f"{idx_path} exists, skipping {split}")
            continue
        d = allw[allw.split == split].sort_values("id_code").reset_index(drop=True)
        d["row"] = np.arange(len(d))
        path = cache / f"{split}_{a.size}.u8"
        need = len(d) * 2 * 6 * a.size * a.size
        have = shutil.disk_usage(cache).free + (path.stat().st_size if path.exists() else 0)
        print(f"{split}: needs {need / 1e9:.1f} GB, {have / 1e9:.1f} GB free in {cache}")
        if need * 1.05 > have:
            raise SystemExit(f"Not enough disk for the {a.size}px {split} cache. Free space or use --size 256 / a bigger disk.")
        np.memmap(path, np.uint8, "w+", shape=(len(d), 2, 6, a.size, a.size)).flush()
        jobs = list(zip(d.row, d.split, d.experiment, d.plate, d.well))
        with Pool(a.workers, _init, (a.data, path, len(d), a.size)) as pool:
            bad = []
            for i, (row, status) in enumerate(pool.imap_unordered(_work, jobs, chunksize=16)):
                if i % 2000 == 0:
                    print(f"{split}: {i}/{len(jobs)}", flush=True)
                for site, st in zip((1, 2), status):
                    if st:
                        bad.append((row, site, {1: "copied from other site", 2: "blank (both sites unreadable)"}[st]))
        if bad:
            rep = pd.DataFrame(bad, columns=["row", "site", "action"]).merge(d[["row", "id_code"]], on="row")
            rep.to_csv(cache / f"{split}_{a.size}_substituted.csv", index=False)
            print(f"{split}: {len(rep)} unreadable sites substituted ({rep.action.value_counts().to_dict()}), "
                  f"see {split}_{a.size}_substituted.csv")
        d[["id_code", "experiment", "plate", "well", "row"]].to_csv(idx_path, index=False)  # written last = marks the cache complete
        print(f"{split}: done, {len(d)} wells -> {path}")


if __name__ == "__main__":
    main()
