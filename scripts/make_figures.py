"""Builds every figure and table for the report and slides from real run outputs.

Reads:  runs/<run>/results.json, runs/<run>/log.csv, runs/<run>/val_predictions.csv, and the competition CSVs.
Writes: reports/figures/*.png and reports/tables/*.csv|.md
A figure or table is only produced when its inputs exist, so nothing is ever drawn from missing data.

usage: python scripts/make_figures.py --runs runs --data <data root or zip> --out reports
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rxrx.config import GROUPS, RUNS  # noqa: E402
from rxrx.data import CELL_TYPES, _digits, describe, load_metadata  # noqa: E402
from rxrx.io import ImageSource  # noqa: E402

# categorical palette (fixed order) + text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


def pct(x):
    return f"{100 * x:.2f}%"


def load_runs(runs_dir: Path) -> dict:
    out = {}
    for d in sorted(runs_dir.glob("*/results.json")):
        r = json.loads(d.read_text())
        log = d.parent / "log.csv"
        r["_log"] = pd.read_csv(log) if log.exists() else None
        pred = d.parent / "val_predictions.csv"
        r["_pred"] = pred if pred.exists() else None
        out[r["run"]] = r
    return out


def save_table(df: pd.DataFrame, out: Path, name: str):
    df.to_csv(out / "tables" / f"{name}.csv", index=False)
    (out / "tables" / f"{name}.md").write_text(df.to_markdown(index=False))


def hbar(ax, labels, values, color=C[0], fmt=pct):
    y = np.arange(len(labels))
    ax.barh(y, values, color=color, height=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", color=INK, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.2 if len(values) and max(values) > 0 else 1)


# ----------------------------------------------------------------------------- EDA (needs only the data)
def eda(src: ImageSource, out: Path):
    labeled, test = load_metadata(src)
    describe(labeled, test)
    tr = labeled[(labeled.split == "train") & ~labeled.is_control]
    # 1. wells per cell type, train vs test
    cnt = pd.DataFrame({"train": tr.groupby("cell_type").size(), "test": test.groupby("cell_type").size()}).reindex(CELL_TYPES).fillna(0).astype(int)
    exps = pd.DataFrame({"train_experiments": tr.groupby("cell_type").experiment.nunique(),
                         "test_experiments": test.groupby("cell_type").experiment.nunique()}).reindex(CELL_TYPES).fillna(0).astype(int)
    t = cnt.join(exps).reset_index()
    t.columns = ["Cell type", "Train wells", "Test wells", "Train exps", "Test exps"]
    save_table(t, out, "dataset_summary")
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(CELL_TYPES))
    ax.bar(x - 0.2, cnt["train"], 0.38, color=C[0], label="train wells")
    ax.bar(x + 0.2, cnt["test"], 0.38, color=C[1], label="test wells")
    ax.set_xticks(x, CELL_TYPES)
    ax.set_ylabel("treatment wells")
    ax.set_title("Wells per cell type")
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "figures" / "eda_wells_per_celltype.png")
    plt.close(fig)

    # 2. siRNA class balance
    per_class = tr.groupby("sirna").size()
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.hist(per_class.values, bins=np.arange(per_class.min() - 0.5, per_class.max() + 1.5), color=C[0], rwidth=0.9)
    ax.set_xlabel("training wells per siRNA")
    ax.set_ylabel("number of siRNAs")
    ax.set_title(f"Class balance ({per_class.size} siRNAs)")
    fig.savefig(out / "figures" / "eda_class_balance.png")
    plt.close(fig)

    # 3. batch effect: mean intensity per experiment and channel, before and after plate normalisation
    try:
        ps = src.read_csv("pixel_stats.csv")
    except Exception:
        print("pixel_stats.csv missing: skipping batch-effect figure")
        ps = None
    if ps is not None:
        if not {"experiment", "plate"} <= set(ps.columns):
            parts = ps.id_code.str.rsplit("_", n=2, expand=True)
            ps["experiment"], ps["plate"] = parts[0], parts[1]
        ps["experiment"] = ps["experiment"].astype(str)
        ps["plate"] = _digits(ps["plate"].rename("plate"))
        ps["channel"] = _digits(ps["channel"].rename("channel"))
        ps["cell_type"] = ps.experiment.str.split("-").str[0]
        g = ps.groupby(["experiment", "plate", "channel"])["mean"]
        ps["mean_platenorm"] = (ps["mean"] - g.transform("mean")) / g.transform("std").replace(0, 1)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=False)
        for ax, col, title in [(axes[0], "mean", "Raw image mean (channel 1)"),
                               (axes[1], "mean_platenorm", "After per-plate normalisation (channel 1)")]:
            d = ps[ps.channel == 1]
            order = sorted(d.experiment.unique(), key=lambda e: (e.split("-")[0], int(e.split("-")[1])))
            data = [d.loc[d.experiment == e, col].values for e in order]
            bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
            for patch, e in zip(bp["boxes"], order):
                patch.set_facecolor(C[CELL_TYPES.index(e.split("-")[0].upper())])
                patch.set_edgecolor(INK2)
            for m in bp["medians"]:
                m.set_color(INK)
            ax.set_xticks(range(1, len(order) + 1), order, rotation=90, fontsize=6)
            ax.set_title(title)
            ax.grid(axis="x", visible=False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=C[i]) for i in range(4)]
        axes[1].legend(handles, CELL_TYPES, loc="upper right", fontsize=8)
        fig.savefig(out / "figures" / "eda_batch_effect.png")
        plt.close(fig)

    # 4. example images as RGB composites (standard RxRx1 channel colouring)
    rgb_map = {0: ([19, 0, 249], 51), 1: ([42, 255, 31], 107), 2: ([255, 0, 25], 64),
               3: ([45, 255, 252], 191), 4: ([250, 0, 253], 89), 5: ([254, 255, 40], 191)}
    ex = tr.groupby("cell_type").head(1).sort_values("cell_type")
    fig, axes = plt.subplots(1, len(ex), figsize=(3 * len(ex), 3.2))
    for ax, (_, r) in zip(np.atleast_1d(axes), ex.iterrows()):
        img = src.read_6ch("train", r.experiment, r.plate, r.well, 1).astype(np.float32)
        rgb = np.zeros(img.shape[1:] + (3,), np.float32)
        for c, (col, hi) in rgb_map.items():
            rgb += np.clip(img[c] / hi, 0, 1)[..., None] * np.array(col, np.float32)[None, None] / 255.0
        ax.imshow(np.clip(rgb / 3.0 * 1.6, 0, 1))
        ax.set_title(f"{r.cell_type}\n{r.experiment} · {r.sirna_raw}", fontsize=9)
        ax.axis("off")
    fig.savefig(out / "figures" / "eda_example_images.png")
    plt.close(fig)

    # 5. channel montage for one well
    r = ex.iloc[0]
    img = src.read_6ch("train", r.experiment, r.plate, r.well, 1)
    names = ["w1 Hoechst (nucleus)", "w2 ConA (ER)", "w3 Phalloidin (actin)", "w4 Syto14 (nucleoli/RNA)",
             "w5 MitoTracker (mito)", "w6 WGA (Golgi/membrane)"]
    fig, axes = plt.subplots(1, 6, figsize=(15, 2.9))
    for i, ax in enumerate(axes):
        ax.imshow(img[i], cmap="gray", vmax=np.percentile(img[i], 99.5))
        ax.set_title(names[i], fontsize=8)
        ax.axis("off")
    fig.savefig(out / "figures" / "eda_channels.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- results
ACC_COLS = [
    ("acc_site1_noTTA", "1 site"),
    ("acc_2sites_noTTA", "+ 2 sites"),
    ("acc_2sites_TTA", "+ TTA (8x)"),
    ("acc_2sites_TTA_groupmask", "+ plate-group mask"),
    ("acc_2sites_TTA_groupmask_hungarian", "+ Hungarian"),
]


def results_figs(runs: dict, out: Path):
    # --- model comparison
    cmp = [runs[k] for k in GROUPS["comparison"] if k in runs]
    if cmp:
        t = pd.DataFrame([{
            "Model": RUNS[r["run"]][1], "Params (M)": round(r["n_params_M"], 1),
            "Train time (min)": round(r["train_time_min"], 1),
            "Val acc (raw)": pct(r["acc_2sites_TTA"]),
            "Val acc (final)": pct(r["acc_2sites_TTA_groupmask_hungarian"]),
        } for r in cmp])
        save_table(t, out, "model_comparison")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
        hbar(axes[0], [RUNS[r["run"]][1] for r in cmp], [r["acc_2sites_TTA"] for r in cmp], C[0])
        axes[0].set_title("Validation accuracy, model only (2 sites + TTA)")
        hbar(axes[1], [RUNS[r["run"]][1] for r in cmp], [r["acc_2sites_TTA_groupmask_hungarian"] for r in cmp], C[2])
        axes[1].set_title("After plate post-processing")
        fig.savefig(out / "figures" / "model_comparison.png")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        for i, r in enumerate(cmp):
            lg = r["_log"]
            if lg is None or "val_acc" not in lg:
                continue
            name = RUNS[r["run"]][1]
            axes[0].plot(lg.epoch + 1, lg.train_loss, color=C[i], lw=2, label=name)
            axes[1].plot(lg.epoch + 1, lg.val_acc, color=C[i], lw=2, label=name, marker="o", ms=4)
            axes[1].annotate(name, (lg.epoch.iloc[-1] + 1, lg.val_acc.iloc[-1]), fontsize=8, color=INK,
                             xytext=(4, 0), textcoords="offset points", va="center")
        axes[0].set(title="Training loss", xlabel="epoch")
        axes[1].set(title="Validation accuracy per epoch (2 sites, no TTA)", xlabel="epoch")
        axes[0].legend(fontsize=8)
        fig.savefig(out / "figures" / "training_curves.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for i, r in enumerate(cmp):
            ax.scatter(r["n_params_M"], r["acc_2sites_TTA"], s=60, color=C[i], edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(RUNS[r["run"]][1], (r["n_params_M"], r["acc_2sites_TTA"]), xytext=(6, 4),
                        textcoords="offset points", fontsize=8, color=INK)
        ax.set(xlabel="parameters (millions)", ylabel="val accuracy (raw)", title="Accuracy vs model size")
        fig.savefig(out / "figures" / "acc_vs_params.png")
        plt.close(fig)

    # --- training-side ablation ladder
    abl = [runs[k] for k in GROUPS["ablation"] if k in runs]
    if abl:
        rows = []
        prev = None
        for r in abl:
            a = r["acc_2sites_TTA"]
            rows.append({"Step": RUNS[r["run"]][1], "Val acc (raw)": pct(a),
                         "Δ vs previous": "" if prev is None else f"{100 * (a - prev):+.2f} pp",
                         "Val acc (final)": pct(r["acc_2sites_TTA_groupmask_hungarian"])})
            prev = a
        save_table(pd.DataFrame(rows), out, "ablation_training")
        fig, ax = plt.subplots(figsize=(8, 0.55 * len(abl) + 1))
        hbar(ax, [RUNS[r["run"]][1] for r in abl], [r["acc_2sites_TTA"] for r in abl], C[0])
        ax.set_title("Ablation: adding one component at a time (val accuracy, 2 sites + TTA)")
        fig.savefig(out / "figures" / "ablation_training.png")
        plt.close(fig)

    # --- inference-side ablation on the best run
    # single models evaluated on all cell types (excludes ensembles and cell-type specialists)
    scored = [r for r in runs.values() if all(k in r for k, _ in ACC_COLS) and not r.get("cell_types")]
    if scored:
        best = max(scored, key=lambda r: r["acc_2sites_TTA_groupmask_hungarian"])
        vals = [best[k] for k, _ in ACC_COLS]
        t = pd.DataFrame({"Inference step": [n for _, n in ACC_COLS], "Val acc": [pct(v) for v in vals],
                          "Δ vs previous": [""] + [f"{100 * (b - a):+.2f} pp" for a, b in zip(vals, vals[1:])]})
        save_table(t, out, "ablation_inference")
        fig, ax = plt.subplots(figsize=(8, 3.2))
        hbar(ax, [n for _, n in ACC_COLS], vals, C[2])
        ax.set_title(f"Ablation: inference steps ({RUNS.get(best['run'], (None, best['run']))[1]})")
        fig.savefig(out / "figures" / "ablation_inference.png")
        plt.close(fig)

        # per cell type, raw vs final
        if all(f"acc_raw_{c}" in best for c in CELL_TYPES):
            fig, ax = plt.subplots(figsize=(6.5, 3.2))
            x = np.arange(4)
            raw = [best[f"acc_raw_{c}"] for c in CELL_TYPES]
            fin = [best[f"acc_final_{c}"] for c in CELL_TYPES]
            ax.bar(x - 0.2, raw, 0.38, color=C[0], label="model only")
            ax.bar(x + 0.2, fin, 0.38, color=C[2], label="+ plate post-processing")
            for xi, v in zip(x, raw):
                ax.text(xi - 0.2, v, pct(v), ha="center", va="bottom", fontsize=7, color=INK)
            for xi, v in zip(x, fin):
                ax.text(xi + 0.2, v, pct(v), ha="center", va="bottom", fontsize=7, color=INK)
            ax.set_xticks(x, CELL_TYPES)
            ax.set_ylabel("val accuracy")
            ax.set_title("Accuracy per cell type (best run)")
            ax.legend(fontsize=8)
            ax.grid(axis="x", visible=False)
            fig.savefig(out / "figures" / "per_celltype.png")
            plt.close(fig)
            save_table(pd.DataFrame({"Cell type": CELL_TYPES, "Model only": [pct(v) for v in raw],
                                     "Final": [pct(v) for v in fin]}), out, "per_celltype")

        # confidence vs correctness
        if best["_pred"] is not None:
            p = pd.read_csv(best["_pred"])
            p["correct"] = p.pred_raw == p.sirna
            bins = np.linspace(0, 1, 11)
            p["bin"] = pd.cut(p.conf_raw, bins, include_lowest=True)
            g = p.groupby("bin", observed=True).agg(conf=("conf_raw", "mean"), acc=("correct", "mean"), n=("correct", "size"))
            fig, ax = plt.subplots(figsize=(4.6, 3.6))
            ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="perfect calibration")
            ax.plot(g.conf, g.acc, color=C[0], lw=2, marker="o", ms=5, label="model")
            ax.set(xlabel="predicted confidence", ylabel="observed accuracy", title="Calibration (best run, raw)")
            ax.legend(fontsize=8)
            fig.savefig(out / "figures" / "calibration.png")
            plt.close(fig)

    # --- normalisation variants
    nv = [(k, n) for k, n in [("abl_5_film", "Per-plate (all wells)"), ("norm_negctrl", "Per-plate (negative controls)"),
                              ("norm_image", "Per-image")] if k in runs]
    if len(nv) >= 2:
        save_table(pd.DataFrame({"Normalisation": [n for _, n in nv],
                                 "Val acc (raw)": [pct(runs[k]["acc_2sites_TTA"]) for k, _ in nv],
                                 "Val acc (final)": [pct(runs[k]["acc_2sites_TTA_groupmask_hungarian"]) for k, _ in nv]}),
                   out, "normalisation")
        fig, ax = plt.subplots(figsize=(7, 2.4))
        hbar(ax, [n for _, n in nv], [runs[k]["acc_2sites_TTA"] for k, _ in nv], C[0])
        ax.set_title("Normalisation strategy (full recipe, val accuracy raw)")
        fig.savefig(out / "figures" / "normalisation.png")
        plt.close(fig)

    # --- everything in one table
    allrows = [{"Run": k, "Description": r["description"], "Backbone": r["backbone"], "Profile": r["profile"],
                **{n: pct(r[c]) for c, n in ACC_COLS if c in r}} for k, r in runs.items()]
    if allrows:
        save_table(pd.DataFrame(allrows), out, "all_runs")


def pipeline_diagram(out: Path):
    """Method overview (no data needed)."""
    steps = [
        ("6-channel image\n512x512, 2 sites", C[0]),
        ("Per-plate\nnormalisation", C[0]),
        ("Augment\ncrop, D4, intensity", C[0]),
        ("CNN backbone\n6-ch stem (ImageNet)", C[2]),
        ("Cell-type FiLM\nscale + shift", C[2]),
        ("Embedding 512-d\n+ ArcFace head", C[2]),
        ("2 sites x 8 TTA\naverage", C[1]),
        ("Plate-group\nassignment", C[1]),
        ("Hungarian\n1 siRNA per well", C[1]),
    ]
    fig, ax = plt.subplots(figsize=(13, 2.2))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, (t, c) in enumerate(steps):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((i + 0.06, 0.2), 0.84, 0.6, boxstyle="round,pad=0.02,rounding_size=0.06",
                                                        facecolor=c, alpha=0.15, edgecolor=c, linewidth=1.5))
        ax.text(i + 0.48, 0.5, t, ha="center", va="center", fontsize=8, color=INK)
        if i < len(steps) - 1:
            ax.annotate("", (i + 1.06, 0.5), (i + 0.9, 0.5), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
    for x0, x1, lab, c in [(0, 3, "Data", C[0]), (3, 6, "Model (training)", C[2]), (6, 9, "Inference + post-processing", C[1])]:
        ax.text((x0 + x1) / 2, 0.93, lab, ha="center", fontsize=9, fontweight="bold", color=INK)
    fig.savefig(out / "figures" / "pipeline.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    pipeline_diagram(out)
    if a.data:
        eda(ImageSource(a.data), out)
    runs = load_runs(Path(a.runs))
    print(f"found {len(runs)} finished runs: {list(runs)}")
    results_figs(runs, out)
    lb = Path(a.runs) / "leaderboard.json"
    if lb.exists():
        save_table(pd.DataFrame(json.loads(lb.read_text())), out, "leaderboard")
    print("figures:", sorted(p.name for p in (out / "figures").glob("*.png")))
    print("tables:", sorted(p.name for p in (out / "tables").glob("*.csv")))


if __name__ == "__main__":
    main()
