"""Inference with both sites and dihedral test-time augmentation."""
from __future__ import annotations

import numpy as np
import torch
from .loader import make_loader

from .data import N_TREAT, RxDataset

# the 8 symmetries of the square
DIHEDRAL = [(k, f) for f in (False, True) for k in range(4)]


def _apply(x, k, flip):
    if flip:
        x = x.flip(-1)
    return torch.rot90(x, k, dims=(-2, -1)) if k else x


@torch.no_grad()
def predict_site_probs(model, df, src, cfg, stats, device, tta=8, batch_size=None):
    """Softmax probabilities over the 1,108 treatment siRNAs.

    Returns dict with arrays of shape (n_wells, N_TREAT):
      's1_notta', 's2_notta', 's1_tta', 's2_tta'
    Controls are excluded from the softmax because test wells are never controls.
    """
    ds = RxDataset(df, src, cfg["norm"], stats, cfg["img_size"], train=False, sites=(1, 2))
    dl = make_loader(ds, batch_size or cfg["batch_size"] * 2, shuffle=False, drop_last=False,
                     num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    n = len(df)
    out = {k: np.zeros((n, N_TREAT), np.float32) for k in ("s1_notta", "s2_notta", "s1_tta", "s2_tta")}
    model.eval()
    sites = np.array([s for _, s in ds.items])
    pos = 0
    use_amp = cfg["amp"] and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    for x, _, cell, idx in dl:
        x, cell = x.to(device, non_blocking=True), cell.to(device)
        b = len(idx)
        site_b = sites[pos : pos + b]
        pos += b
        acc = None
        for t, (k, f) in enumerate(DIHEDRAL[: max(tta, 1)]):
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(_apply(x, k, f), cell)
            p = torch.softmax(logits.float()[:, :N_TREAT], 1).cpu().numpy()
            if t == 0:
                for s in (1, 2):
                    m = site_b == s
                    out[f"s{s}_notta"][idx.numpy()[m]] = p[m]
            acc = p if acc is None else acc + p
        acc /= max(tta, 1)
        for s in (1, 2):
            m = site_b == s
            out[f"s{s}_tta"][idx.numpy()[m]] = acc[m]
    return out


def well_probs(site_probs, sites="both", tta=True):
    suf = "tta" if tta else "notta"
    if sites == "s1":
        return site_probs[f"s1_{suf}"]
    return 0.5 * (site_probs[f"s1_{suf}"] + site_probs[f"s2_{suf}"])
