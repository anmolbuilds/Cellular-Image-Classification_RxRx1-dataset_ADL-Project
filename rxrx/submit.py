"""Ensembling of checkpoints (generalist + optional cell-type specialists), validation of the ensemble,
and the test submission."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import CELL_TYPES, N_TREAT, _digits, class_names, describe, load_metadata
from .engine import get_stats
from .infer import predict_site_probs, well_probs
from .io import open_source
from .leak import find_plate_groups, postprocess
from .model import build_model


def ensemble_probs(ckpts, df, data_root, cache_dir=None, tta=8, device=None, specialist_weight=1.0):
    """Average of 2-site + TTA probabilities over checkpoints. A specialist only votes on its own cell type."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = df.reset_index(drop=True)
    acc = np.zeros((len(df), N_TREAT), np.float64)
    weight = np.zeros(len(df))
    stats_cache = {}
    for ck in ckpts:
        state = torch.load(ck, map_location="cpu")
        cfg = state["cfg"]
        src = open_source(data_root, cache_dir, cfg["img_size"])
        model = build_model(cfg, pretrained=False)
        model.load_state_dict(state["model"])
        model.to(device)
        if cfg["norm"] not in stats_cache:
            labeled, _ = load_metadata(src)
            stats_cache[cfg["norm"]] = get_stats(src, cfg["norm"], labeled)
        rows = df.index.values if not cfg["cell_types"] else df.index[df.cell_type.isin(cfg["cell_types"])].values
        if len(rows) == 0:
            continue
        w = specialist_weight if cfg["cell_types"] else 1.0
        print(f"[ensemble] {ck}: {len(rows)} wells, weight {w}")
        sp = predict_site_probs(model, df.loc[rows], src, cfg, stats_cache[cfg["norm"]], device, tta=tta)
        acc[rows] += w * well_probs(sp, "both", True)
        weight[rows] += w
    assert (weight > 0).all(), "some wells were not covered by any checkpoint"
    return (acc / weight[:, None]).astype(np.float32)


def evaluate_ensemble(ckpts, data_root, out_dir, val_experiments, cache_dir=None, name="final_ensemble", description=""):
    """Validation metrics for an ensemble, written like a normal run so the report picks it up."""
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    src = open_source(data_root, cache_dir, None)
    labeled, _ = load_metadata(src)
    va = labeled[labeled.experiment.isin(val_experiments) & ~labeled.is_control].reset_index(drop=True)
    groups = find_plate_groups(labeled[~labeled.experiment.isin(val_experiments)])
    probs = ensemble_probs(ckpts, va, data_root, cache_dir)
    pp = postprocess(probs, va, groups)
    y = va.sirna.values
    res = {"run": name, "description": description or f"Ensemble of {len(ckpts)} checkpoints", "profile": "full",
           "backbone": "ensemble", "n_params_M": float("nan"), "train_time_min": float("nan"), "ckpts": list(map(str, ckpts)),
           "acc_2sites_TTA": float((pp["argmax"] == y).mean()),
           "acc_2sites_TTA_groupmask": float((pp["plate_group_mask"] == y).mean()),
           "acc_2sites_TTA_groupmask_hungarian": float((pp["plate_group_mask+hungarian"] == y).mean())}
    for ct in CELL_TYPES:
        m = (va.cell_type == ct).values
        if m.any():
            res[f"acc_raw_{ct}"] = float((pp["argmax"][m] == y[m]).mean())
            res[f"acc_final_{ct}"] = float((pp["plate_group_mask+hungarian"][m] == y[m]).mean())
    json.dump(res, open(out / "results.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res


def make_submission(ckpts, data_root, out_dir="submission", cache_dir=None, tta=8):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = open_source(data_root, cache_dir, None)
    labeled, test = load_metadata(src)
    describe(labeled, test)
    groups = find_plate_groups(labeled)  # siRNA groups from all training experiments
    # write labels in the same form as sample_submission.csv (ints in the 2019 files, e.g. 'sirna_250' later)
    names = pd.Series(class_names(labeled), name="sirna")
    try:
        sample = src.read_csv("sample_submission.csv")
    except Exception:
        sample = None
    if sample is not None and pd.api.types.is_numeric_dtype(sample["sirna"]):
        names = _digits(names)
    print(f"[submit] label format: class 0 -> {names.iloc[0]!r}")
    probs = ensemble_probs(ckpts, test, data_root, cache_dir, tta=tta)
    np.save(out / "probs_test.npy", probs.astype(np.float16))
    pp = postprocess(probs, test, groups)
    for fname, key in [("submission_raw.csv", "argmax"), ("submission_groupmask.csv", "plate_group_mask"),
                       ("submission.csv", "plate_group_mask+hungarian")]:
        pd.DataFrame({"id_code": test.id_code, "sirna": names.values[pp[key]]}).to_csv(out / fname, index=False)
    sub = pd.read_csv(out / "submission.csv")
    assert len(sub) == len(test) and sub.sirna.notna().all()
    if sample is not None:
        assert set(sub.id_code) == set(sample.id_code), "submission ids differ from sample_submission.csv"
        sub = sub.set_index("id_code").loc[sample.id_code].reset_index()  # same row order as the sample
        sub.to_csv(out / "submission.csv", index=False)
    dup = pd.Series(pp["plate_group_mask+hungarian"]).groupby([test.experiment.values, test.plate.values]).apply(
        lambda x: x.duplicated().sum()).sum()
    print(f"[submit] wrote {out / 'submission.csv'}: {len(sub)} rows, duplicate siRNAs within a plate: {dup}")
    return sub
