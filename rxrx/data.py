"""Metadata, plate-level normalisation and the PyTorch dataset."""
from __future__ import annotations

import random
import re

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .io import ImageSource, read_site_robust

N_TREAT = 1108          # siRNA classes scored by the competition
N_CONTROL = 31          # 30 positive controls + 1 negative control, sirna ids 1108..1138
N_CLASSES = N_TREAT + N_CONTROL
CELL_TYPES = ["HEPG2", "HUVEC", "RPE", "U2OS"]
CELL_TO_IDX = {c: i for i, c in enumerate(CELL_TYPES)}

# Default hold-out: the last training experiment of every cell type (test experiments come after these in time).
DEFAULT_VAL_EXPERIMENTS = ["HEPG2-07", "HUVEC-16", "RPE-07", "U2OS-03"]


def cell_type(experiment: str) -> str:
    return experiment.split("-")[0].upper()


def _digits(series: pd.Series) -> pd.Series:
    """'Plate3' / 'sirna_250' / 'w1' / '3' / 3 -> 3. Handles both the original 2019 files and the re-release."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)
    out = series.astype(str).str.extract(r"(\d+)\s*$")[0]
    if out.isna().any():
        bad = series[out.isna()].iloc[0]
        raise ValueError(f"cannot read a number from value {bad!r} in column {series.name!r}")
    return out.astype(int)


def load_metadata(src: ImageSource):
    """Returns (labeled, test).

    labeled: train treatments + train controls + test controls (test-control labels are public in the
             competition files, so they are legitimate extra training data).
    test:    test treatment wells (to predict).
    Columns: id_code, experiment, plate, well, sirna (int class index), sirna_raw (label exactly as in the CSV),
             split, is_control, well_type, cell_type, cell_idx

    Class indices: the 1,108 treatment siRNAs are 0..1107 and the controls 1108..1138, ordered by the number in
    the label. Labels may be ints (original release) or strings such as 'sirna_250' (re-release); both work.
    """
    cols = ["id_code", "experiment", "plate", "well", "sirna", "split", "is_control", "well_type"]

    def prep(df, split, is_control):
        df = df.copy()
        df["split"] = split
        df["is_control"] = is_control
        if "sirna" not in df:
            df["sirna"] = -1
        if "well_type" not in df:
            df["well_type"] = "treatment"
        return df[cols]

    train = prep(src.read_csv("train.csv"), "train", False)
    test = prep(src.read_csv("test.csv"), "test", False)
    parts = [train]
    for name, split in [("train_controls.csv", "train"), ("test_controls.csv", "test")]:
        try:
            parts.append(prep(src.read_csv(name), split, True))
        except (FileNotFoundError, KeyError):
            print(f"[data] {name} not found, skipping")
    labeled = pd.concat(parts, ignore_index=True)
    labeled["well_type"] = labeled["well_type"].fillna("").astype(str).str.lower()
    if labeled["sirna"].isna().any():
        raise ValueError(f"{int(labeled.sirna.isna().sum())} labelled wells have an empty sirna value")
    labeled["sirna_raw"] = labeled["sirna"].astype(str).str.strip()
    for c in ("id_code", "experiment", "plate", "well"):
        for name, df in (("labelled", labeled), ("test", test)):
            if df[c].isna().any():
                raise ValueError(f"{name} rows with empty {c!r}: {int(df[c].isna().sum())}")

    def order(labels):  # by trailing number when there is one ('sirna_250' -> 250), non-numeric labels last
        def key(v):
            m = re.search(r"(\d+)\s*$", v)
            return (0, int(m.group(1)), v) if m else (1, 0, v)
        return sorted(set(labels), key=key)

    # Treatment classes 0..1107 from train.csv. Control classes 1108.. are kept separate, keyed by their own label
    # (e.g. 'UNTREATED' or a positive-control siRNA), so no assumption is made about overlap with treatment labels.
    treat = order(labeled.loc[~labeled.is_control, "sirna_raw"])
    ctrl = order(labeled.loc[labeled.is_control, "sirna_raw"])
    if len(treat) != N_TREAT:
        raise ValueError(f"expected {N_TREAT} treatment siRNAs in train.csv, found {len(treat)}")
    if len(ctrl) > N_CONTROL:
        raise ValueError(f"expected at most {N_CONTROL} control labels, found {len(ctrl)}")
    t_index = {v: i for i, v in enumerate(treat)}
    c_index = {v: N_TREAT + i for i, v in enumerate(ctrl)}
    labeled["sirna"] = [c_index[v] if c else t_index[v] for v, c in zip(labeled.sirna_raw, labeled.is_control)]
    labeled["sirna"] = labeled["sirna"].astype(int)
    test["sirna"] = -1
    test["sirna_raw"] = ""
    for df in (labeled, test):
        df["plate"] = _digits(df["plate"].rename("plate"))
        df["experiment"] = df["experiment"].astype(str)
        df["well"] = df["well"].astype(str)
        df["cell_type"] = df["experiment"].map(cell_type)
        unknown = set(df["cell_type"]) - set(CELL_TYPES)
        if unknown:
            raise ValueError(f"unknown cell types {unknown}")
        df["cell_idx"] = df["cell_type"].map(CELL_TO_IDX).astype(int)
    return labeled, test.reset_index(drop=True)


def class_names(labeled: pd.DataFrame) -> list:
    """Original label (as written in train.csv) for each treatment class index 0..1107, for the submission."""
    t = labeled[~labeled.is_control].drop_duplicates("sirna").set_index("sirna")["sirna_raw"]
    return [t[i] for i in range(N_TREAT)]


def describe(labeled: pd.DataFrame, test: pd.DataFrame) -> None:
    tr = labeled[~labeled.is_control]
    print(f"[data] train treatment wells {len(tr)}, control wells {int(labeled.is_control.sum())}, test wells {len(test)}")
    print(f"[data] experiments: train {tr.experiment.nunique()}, test {test.experiment.nunique()}; "
          f"plates {sorted(labeled.plate.unique())}; label example {tr.sirna_raw.iloc[0]!r} -> class {tr.sirna.iloc[0]}")
    print(f"[data] well types: {labeled.well_type.value_counts().to_dict()}")


def plate_stats(src: ImageSource, mode: str, labeled: pd.DataFrame | None = None) -> dict:
    """Per (experiment, plate) per-channel mean/std on the 0..255 scale, from pixel_stats.csv.

    mode = 'plate'       : all wells of the plate (both sites)
           'neg_control' : only the negative-control wells of the plate (closest to 'untreated' cells)
    """
    ps = src.read_csv("pixel_stats.csv")
    if not {"experiment", "plate"} <= set(ps.columns):
        parts = ps["id_code"].str.rsplit("_", n=2, expand=True)
        ps["experiment"], ps["plate"] = parts[0], parts[1]
    ps["experiment"] = ps["experiment"].astype(str)
    ps["plate"] = _digits(ps["plate"].rename("plate"))
    ps["channel"] = _digits(ps["channel"].rename("channel"))
    if mode == "neg_control":
        neg = labeled.loc[labeled.well_type.str.contains("negative"), ["experiment", "plate", "well"]]
        neg_keys = set(zip(neg.experiment, neg.plate, neg.well))
        if "well" not in ps:
            ps["well"] = ps["id_code"].str.rsplit("_", n=2, expand=True)[2]
        sub = ps[[k in neg_keys for k in zip(ps.experiment, ps.plate, ps.well.astype(str))]]
        print(f"[data] negative-control normalisation: {sub[['experiment', 'plate']].drop_duplicates().shape[0]} plates with controls")
        missing = set(map(tuple, ps[["experiment", "plate"]].drop_duplicates().values)) - set(
            map(tuple, sub[["experiment", "plate"]].drop_duplicates().values)
        )
        if missing:
            print(f"[data] {len(missing)} plates lack negative controls, using all wells for them")
            sub = pd.concat([sub, ps[ps[["experiment", "plate"]].apply(tuple, axis=1).isin(missing)]])
        ps = sub
    elif mode != "plate":
        raise ValueError(mode)
    ps = ps.assign(sq=ps["std"] ** 2 + ps["mean"] ** 2)
    g = ps.groupby(["experiment", "plate", "channel"]).agg(mean=("mean", "mean"), sq=("sq", "mean")).reset_index()
    g["std"] = np.sqrt(np.maximum(g["sq"] - g["mean"] ** 2, 1e-6))
    out = {}
    for (e, p), d in g.groupby(["experiment", "plate"]):
        d = d.sort_values("channel")
        out[(e, int(p))] = (d["mean"].values.astype(np.float32), d["std"].values.astype(np.float32))
    return out


GLOBAL_MEAN = np.array([6.0, 14.0, 8.5, 8.5, 4.5, 3.5], np.float32)  # rough RxRx1 channel means (0..255)
GLOBAL_STD = np.array([7.0, 12.0, 6.0, 7.0, 6.0, 4.0], np.float32)


class RxDataset(Dataset):
    """One item = one site image of one well (6 channels).

    train=True : one item per well, site sampled at random each time, with augmentation.
    train=False: one item per (well, site) for site 1 and 2; predictions get averaged per well later.
    norm: 'plate' | 'neg_control' (use `stats`), 'image' (per-image standardisation), 'global' (fixed constants)
    """

    def __init__(self, df, src, norm="plate", stats=None, img_size=384, train=False, sites=(1, 2), aug=True):
        self.df = df.reset_index(drop=True)
        self.src, self.norm, self.stats = src, norm, stats
        self.img_size, self.train, self.aug = img_size, train, aug
        self.items = (
            [(i, None) for i in range(len(self.df))]
            if train
            else [(i, s) for i in range(len(self.df)) for s in sites]
        )
        self._split = self.df["split"].values
        self._exp = self.df["experiment"].values
        self._plate = self.df["plate"].values
        self._well = self.df["well"].values
        self._y = self.df["sirna"].values
        self._cell = self.df["cell_idx"].values

    def __len__(self):
        return len(self.items)

    def _normalise(self, x, i):
        if self.norm == "image":
            m = x.reshape(6, -1).mean(1)
            s = x.reshape(6, -1).std(1) + 1e-3
        elif self.norm == "global":
            m, s = GLOBAL_MEAN, GLOBAL_STD
        else:
            m, s = self.stats[(self._exp[i], int(self._plate[i]))]
        return (x - m[:, None, None]) / s[:, None, None]

    def _augment(self, x):
        h, w = x.shape[1:]
        # random resized crop (scale 0.6-1.0, square)
        scale = random.uniform(0.6, 1.0)
        ch, cw = int(h * np.sqrt(scale)), int(w * np.sqrt(scale))
        y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
        x = x[:, y0 : y0 + ch, x0 : x0 + cw]
        # dihedral group (cell images have no canonical orientation)
        k = random.randint(0, 3)
        x = np.rot90(x, k, axes=(1, 2))
        if random.random() < 0.5:
            x = x[:, :, ::-1]
        x = self._resize(np.ascontiguousarray(x))
        # per-channel intensity jitter in normalised space
        a = np.random.uniform(0.85, 1.15, (6, 1, 1)).astype(np.float32)
        b = np.random.uniform(-0.15, 0.15, (6, 1, 1)).astype(np.float32)
        return x * a + b

    def _resize(self, x):
        if x.shape[1] == self.img_size and x.shape[2] == self.img_size:
            return x
        return np.stack([cv2.resize(c, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA) for c in x])

    def __getitem__(self, k):
        i, site = self.items[k]
        if site is None:
            site = random.randint(1, 2)
        x, _ = read_site_robust(self.src, self._split[i], self._exp[i], int(self._plate[i]), self._well[i], site)
        x = self._normalise(x.astype(np.float32), i).astype(np.float32)
        x = self._augment(x) if (self.train and self.aug) else self._resize(x)
        return (
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            int(self._y[i]),
            int(self._cell[i]),
            i,
        )
