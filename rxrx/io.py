"""Uniform access to the competition files, whether extracted to a folder or still inside the Kaggle zip.

Reading straight from the zip means Colab / local machines only need ~46 GB of disk instead of ~92 GB
(zip + extracted copy). Each DataLoader worker opens its own zip handle.
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_SPLITS = ("train/", "test/")


def _normalize_member(name: str) -> str | None:
    """Strip any leading folder so that keys look like 'train/HUVEC-01/Plate1/B02_s1_w1.png' or 'train.csv'."""
    for s in _SPLITS:
        i = name.find(s)
        if i != -1 and name.endswith(".png"):
            return name[i:]
    if name.endswith(".csv"):
        return name.rsplit("/", 1)[-1]
    return None


class ImageSource:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.is_zip = self.root.suffix == ".zip"
        self._zf = None
        self._pid = None
        self.index = None
        if self.is_zip:
            with zipfile.ZipFile(self.root) as zf:
                names = zf.namelist()
            nested = [n for n in names if n.endswith(("train.zip", "test.zip"))]
            if nested:
                raise RuntimeError(
                    f"{self.root} contains nested archives {nested}. Extract it once (unzip) and pass the folder instead."
                )
            self.index = {}
            for n in names:
                k = _normalize_member(n)
                if k is not None:
                    self.index[k] = n
        elif not self.root.is_dir():
            raise FileNotFoundError(self.root)

    # -- pickling: never ship an open zip handle to worker processes
    def __getstate__(self):
        d = self.__dict__.copy()
        d["_zf"] = None
        d["_pid"] = None
        return d

    def _zip(self) -> zipfile.ZipFile:
        if self._zf is None or self._pid != os.getpid():
            self._zf = zipfile.ZipFile(self.root)
            self._pid = os.getpid()
        return self._zf

    def exists(self, rel: str) -> bool:
        return rel in self.index if self.is_zip else (self.root / rel).exists()

    def read_bytes(self, rel: str) -> bytes:
        if self.is_zip:
            return self._zip().read(self.index[rel])
        return (self.root / rel).read_bytes()

    def read_csv(self, name: str) -> pd.DataFrame:
        if self.is_zip:
            return pd.read_csv(io.BytesIO(self.read_bytes(name)))
        return pd.read_csv(self.root / name)

    def read_png(self, rel: str) -> np.ndarray:
        if self.is_zip:
            buf = np.frombuffer(self.read_bytes(rel), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(str(self.root / rel), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"could not read {rel}")
        return img

    @staticmethod
    def image_rel(split: str, experiment: str, plate: int, well: str, site: int, channel: int) -> str:
        return f"{split}/{experiment}/Plate{plate}/{well}_s{site}_w{channel}.png"

    def read_6ch(self, split, experiment, plate, well, site) -> np.ndarray:
        """Returns uint8 array (6, H, W)."""
        return np.stack(
            [self.read_png(self.image_rel(split, experiment, plate, well, site, c)) for c in range(1, 7)]
        )


def find_data_root(candidates=None) -> str:
    """Locate the competition data on Kaggle, Colab or locally."""
    candidates = candidates or [
        os.environ.get("RXRX_DATA", ""),
        "/kaggle/input/recursion-cellular-image-classification",
        "/content/data",
        "/content/recursion-cellular-image-classification.zip",
        "./data",
        "./recursion-cellular-image-classification.zip",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("Competition data not found. Set RXRX_DATA or run scripts/download_kaggle.sh")


class CachedSource:
    """Same interface as ImageSource, but images come from a pre-decoded uint8 memmap built by
    scripts/build_cache.py (shape: wells x 2 sites x 6 channels x S x S). Much faster than PNG decoding.
    CSVs are still read from the original data."""

    def __init__(self, base: ImageSource, cache_dir, size: int):
        self.base, self.size = base, size
        self.cache_dir = Path(cache_dir)
        self._mm, self._row = {}, {}
        for split in ("train", "test"):
            idx = pd.read_csv(self.cache_dir / f"{split}_{size}_index.csv", dtype={"experiment": str, "well": str})
            if "experiment" not in idx:
                raise RuntimeError(f"{self.cache_dir} was built by an older version; delete it and rebuild the cache")
            self._row[split] = {(e, int(p), w): r for e, p, w, r in zip(idx.experiment, idx.plate, idx.well, idx.row)}
            self._shape = (len(idx), 2, 6, size, size)
            self._mm[split] = None

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_mm"] = {k: None for k in self._mm}
        return d

    def _memmap(self, split):
        if self._mm[split] is None:
            n = len(self._row[split])
            self._mm[split] = np.memmap(self.cache_dir / f"{split}_{self.size}.u8", np.uint8, "r",
                                        shape=(n, 2, 6, self.size, self.size))
        return self._mm[split]

    def read_csv(self, name):
        return self.base.read_csv(name)

    def read_6ch(self, split, experiment, plate, well, site):
        r = self._row[split][(experiment, int(plate), well)]
        return np.asarray(self._memmap(split)[r, site - 1])


def open_source(data_root, cache_dir=None, img_size=None):
    """Use the smallest cache whose resolution is >= img_size, else the raw PNGs."""
    base = ImageSource(data_root)
    if cache_dir and Path(cache_dir).exists():
        sizes = sorted(int(p.name.split("_")[1]) for p in Path(cache_dir).glob("train_*_index.csv"))
        ok = [s for s in sizes if img_size is None or s >= img_size]
        if ok and (Path(cache_dir) / f"test_{ok[0]}_index.csv").exists():
            print(f"[io] using {ok[0]}px image cache in {cache_dir}")
            return CachedSource(base, cache_dir, ok[0])
    return base


_FALLBACK_LOGGED = set()


def read_site_robust(src, split, experiment, plate, well, site):
    """Read one site; if any of its 6 files is missing/unreadable use the other site of the same well, and if both
    are unusable return a blank image. Returns (uint8 array (6, H, W), status) with status 0 = ok,
    1 = other site used, 2 = blank. A few RxRx1 images are missing, so one bad file must not stop a 10-hour run."""
    for status, s in ((0, site), (1, 3 - site)):
        try:
            x = src.read_6ch(split, experiment, plate, well, s)
            src._last_shape = x.shape
            return x, status
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            key = (split, experiment, plate, well, s)
            if key not in _FALLBACK_LOGGED and len(_FALLBACK_LOGGED) < 50:
                _FALLBACK_LOGGED.add(key)
                print(f"[io] unreadable image {split}/{experiment}/Plate{plate}/{well}_s{s}: using fallback", flush=True)
    return np.zeros(getattr(src, "_last_shape", (6, 512, 512)), np.uint8), 2
