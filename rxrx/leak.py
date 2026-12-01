"""Plate-structure post-processing.

Facts about RxRx1 that this exploits (both checked on train.csv by `find_plate_groups`):
  1. The 1,108 siRNAs split into 4 fixed groups of 277. In every experiment each of the 4 plates holds exactly
     one group, and which group sits on which plate changes between experiments.
  2. Inside a plate every siRNA of its group appears exactly once.
So for a test experiment we (a) pick the group->plate assignment that the model's probabilities support best,
(b) zero out siRNAs that cannot be on that plate, and (c) solve a one-to-one wells<->siRNAs matching per plate
with the Hungarian algorithm.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .data import N_TREAT


def find_plate_groups(train: pd.DataFrame, n_treat: int = N_TREAT, verbose=True) -> np.ndarray:
    """Group id (0..G-1) for each siRNA from the treatment wells of training experiments, -1 if never seen.

    Every plate of every experiment holds siRNAs of exactly one group, so the groups are the connected components
    of "appeared on the same plate". This is robust to wells that are missing from some experiments.
    """
    t = train[(~train.is_control) & (train.sirna < n_treat)]
    parent = np.arange(n_treat)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, s in t.groupby(["experiment", "plate"])["sirna"]:
        s = s.values
        r0 = find(s[0])
        for v in s[1:]:
            rv = find(v)
            if rv != r0:
                parent[rv] = r0
    seen = np.zeros(n_treat, bool)
    seen[t.sirna.unique()] = True
    roots = np.array([find(i) for i in range(n_treat)])
    _, codes = np.unique(roots[seen], return_inverse=True)
    groups = np.full(n_treat, -1)
    groups[seen] = codes
    sizes = np.bincount(groups[groups >= 0])
    if verbose:
        print(f"[leak] {len(sizes)} siRNA groups, sizes {sorted(sizes.tolist())}, unseen siRNAs {int((~seen).sum())}")
    if len(sizes) != 4:
        print("[leak] WARNING: expected 4 groups of 277; plate leak may be unreliable on this data")
    return groups


def assign_plate_groups(probs: np.ndarray, meta: pd.DataFrame, groups: np.ndarray) -> dict:
    """For each experiment choose the bijection plate -> group maximising sum_wells log P(siRNA in group).

    probs: (n_wells, n_treat) row-normalised probabilities, aligned with meta rows.
    Returns {(experiment, plate): group_id}.
    """
    G = groups.max() + 1
    # mass[i, g] = probability that well i belongs to group g
    mass = np.stack([probs[:, groups == g].sum(1) for g in range(G)], 1)
    logm = np.log(mass + 1e-12)
    out = {}
    for exp, d in meta.groupby("experiment"):
        plates = sorted(d.plate.unique())
        idx = {p: d.index[d.plate == p].values for p in plates}
        best, best_s = None, -np.inf
        for perm in itertools.permutations(range(G), len(plates)):
            s = sum(logm[idx[p], g].sum() for p, g in zip(plates, perm))
            if s > best_s:
                best, best_s = perm, s
        for p, g in zip(plates, best):
            out[(exp, p)] = g
    return out


def apply_group_mask(probs, meta, groups, plate_group):
    p = probs.copy()
    for (exp, plate), g in plate_group.items():
        rows = meta.index[(meta.experiment == exp) & (meta.plate == plate)].values
        p[np.ix_(rows, np.where(groups != g)[0])] = 0
    return p / np.maximum(p.sum(1, keepdims=True), 1e-12)


def hungarian_per_plate(probs, meta, groups, plate_group) -> np.ndarray:
    """One-to-one assignment of wells to the plate's siRNAs, minimising -sum log p."""
    pred = probs.argmax(1).copy()
    for (exp, plate), g in plate_group.items():
        rows = meta.index[(meta.experiment == exp) & (meta.plate == plate)].values
        cand = np.where(groups == g)[0]
        cost = -np.log(probs[np.ix_(rows, cand)] + 1e-12)
        r, c = linear_sum_assignment(cost)  # handles n_wells != n_candidates
        pred[rows[r]] = cand[c]
    return pred


def postprocess(probs, meta, groups):
    """Returns dict of predictions for each stage of the post-processing, for ablation tables."""
    meta = meta.reset_index(drop=True)
    if groups.max() + 1 != 4:  # structure not found: never apply a wrong constraint
        print("[leak] plate-group structure not found, post-processing skipped (all variants = argmax)")
        am = probs.argmax(1)
        return {"argmax": am, "plate_group_mask": am, "plate_group_mask+hungarian": am, "_plate_group": {}}
    plate_group = assign_plate_groups(probs, meta, groups)
    masked = apply_group_mask(probs, meta, groups, plate_group)
    return {
        "argmax": probs.argmax(1),
        "plate_group_mask": masked.argmax(1),
        "plate_group_mask+hungarian": hungarian_per_plate(masked, meta, groups, plate_group),
        "_plate_group": plate_group,
    }
