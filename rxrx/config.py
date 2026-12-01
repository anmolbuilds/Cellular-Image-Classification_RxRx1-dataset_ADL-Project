"""Default hyper-parameters, run profiles, and the registry of every experiment used in the report."""
from __future__ import annotations

import copy

from .data import DEFAULT_VAL_EXPERIMENTS, N_CLASSES

BASE = dict(
    # model
    backbone="efficientnet_b2",
    head="arcface",          # 'arcface' | 'softmax'
    emb_dim=512,
    cell_film=True,          # cell-type conditioning of pooled features
    arc_s=30.0,
    arc_m=0.3,
    dropout=0.2,
    n_classes=N_CLASSES,     # 1108 siRNAs + 31 controls (controls are extra supervised classes)
    pretrained=True,
    # data
    norm="plate",            # 'global' | 'image' | 'plate' | 'neg_control'
    use_controls=True,       # add train+test control wells as training data
    aug=True,
    img_size=384,
    val_experiments=list(DEFAULT_VAL_EXPERIMENTS),  # [] -> train on everything
    cell_types=None,         # e.g. ['HUVEC'] for a cell-type specialist
    # optimisation
    epochs=30,
    batch_size=32,
    lr=3e-4,
    head_lr_mult=10.0,
    weight_decay=1e-4,
    warmup_epochs=1,
    margin_warmup_epochs=3,  # ArcFace margin ramps 0 -> arc_m
    amp=True,
    grad_clip=5.0,
    init_from=None,          # checkpoint to start from (used for cell-type fine-tuning)
    # system
    num_workers=16,          # shared server: 16 of 224 cores is plenty with the image cache
    seed=42,
    max_steps_per_epoch=None,  # for smoke tests
    max_eval_wells=None,       # for smoke tests
)

PROFILES = {
    # used for the model comparison and the ablation study (sized for a ~30 GB H100 MIG slice)
    "quick": dict(img_size=256, epochs=12, batch_size=64),
    # final model at native resolution
    "full": dict(img_size=512, epochs=30, batch_size=32),
    # CPU smoke test on synthetic data
    "smoke": dict(img_size=32, epochs=2, batch_size=8, pretrained=False, num_workers=0, amp=False),
}

LADDER_BACKBONE = "efficientnet_b2"


def _r(**kw):
    return kw


# Each entry: run name -> (overrides, description shown in report tables)
RUNS = {
    # ---- 1. Model comparison: same full recipe, different backbones
    "cmp_resnet50": (_r(backbone="resnet50"), "ResNet-50"),
    "cmp_densenet121": (_r(backbone="densenet121"), "DenseNet-121"),
    "cmp_effb0": (_r(backbone="efficientnet_b0"), "EfficientNet-B0"),
    "cmp_effb2": (_r(backbone="efficientnet_b2"), "EfficientNet-B2"),
    "cmp_convnext_tiny": (_r(backbone="convnext_tiny"), "ConvNeXt-Tiny"),
    # ---- 2. Cumulative ablation ladder (each step adds one component)
    "abl_0_plain": (
        _r(backbone=LADDER_BACKBONE, norm="global", use_controls=False, aug=False, head="softmax", cell_film=False),
        "Plain: global norm, softmax, no controls, no aug",
    ),
    "abl_1_platenorm": (
        _r(backbone=LADDER_BACKBONE, norm="plate", use_controls=False, aug=False, head="softmax", cell_film=False),
        "+ per-plate normalisation",
    ),
    "abl_2_controls": (
        _r(backbone=LADDER_BACKBONE, norm="plate", use_controls=True, aug=False, head="softmax", cell_film=False),
        "+ control wells as extra classes",
    ),
    "abl_3_aug": (
        _r(backbone=LADDER_BACKBONE, norm="plate", use_controls=True, aug=True, head="softmax", cell_film=False),
        "+ augmentation",
    ),
    "abl_4_arcface": (
        _r(backbone=LADDER_BACKBONE, norm="plate", use_controls=True, aug=True, head="arcface", cell_film=False),
        "+ ArcFace head",
    ),
    "abl_5_film": (
        _r(backbone=LADDER_BACKBONE, norm="plate", use_controls=True, aug=True, head="arcface", cell_film=True),
        "+ cell-type FiLM (full recipe)",
    ),
    # ---- 3. Normalisation variants on the full recipe
    "norm_image": (_r(backbone=LADDER_BACKBONE, norm="image"), "Per-image normalisation"),
    "norm_negctrl": (_r(backbone=LADDER_BACKBONE, norm="neg_control"), "Negative-control normalisation"),
}

# abl_5_film and cmp_effb2 are the same configuration when LADDER_BACKBONE == efficientnet_b2
GROUPS = {
    "comparison": [k for k in RUNS if k.startswith("cmp_")],
    "ablation": [k for k in RUNS if k.startswith("abl_")],
    "normalisation": ["abl_3_aug", "norm_image", "norm_negctrl"],
}


def make_config(name: str | None = None, profile: str = "quick", **overrides) -> dict:
    """name: a key of RUNS, or None for a custom run (then pass run=... and description=... as overrides)."""
    cfg = copy.deepcopy(BASE)
    cfg.update(PROFILES[profile])
    cfg["profile"] = profile
    if name is not None:
        cfg.update(copy.deepcopy(RUNS[name][0]))
        cfg["run"], cfg["description"] = name, RUNS[name][1]
    cfg.update(overrides)
    cfg.setdefault("run", "custom")
    cfg.setdefault("description", cfg["run"])
    return cfg
