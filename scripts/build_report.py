"""Builds the written report (.docx) and the slide deck (.pptx) from reports/figures, reports/tables and runs/.

Every number in both documents is read from run outputs. Where a run has not been done yet, the documents say
"PENDING" in red instead of showing a number, so an unfinished report can never pass for a finished one.

usage: python scripts/build_report.py --runs runs --reports reports [--author "Name"] [--course "ADL"]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rxrx.config import BASE, GROUPS, PROFILES, RUNS  # noqa: E402
from rxrx.data import CELL_TYPES  # noqa: E402

PENDING = "PENDING"


def pct(x):
    return PENDING if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}%"


def pp(x):
    return PENDING if x is None else f"{100 * x:+.2f} pp"


# ----------------------------------------------------------------------------- facts derived from results
class Results:
    def __init__(self, runs_dir: Path, reports: Path):
        self.runs = {}
        for f in sorted(runs_dir.glob("*/results.json")):
            r = json.loads(f.read_text())
            self.runs[r["run"]] = r
        self.fig = reports / "figures"
        self.tab = reports / "tables"
        lb = runs_dir / "leaderboard.json"
        self.leaderboard = json.loads(lb.read_text()) if lb.exists() else None

    def table(self, name):
        p = self.tab / f"{name}.csv"
        return pd.read_csv(p, dtype=str).fillna("") if p.exists() else None

    def figure(self, name):
        p = self.fig / f"{name}.png"
        return p if p.exists() else None

    def get(self, run, key):
        return self.runs.get(run, {}).get(key)

    def best(self, keys=None, metric="acc_2sites_TTA_groupmask_hungarian", need=()):
        """Best run on all cell types; cell-type specialists are never picked (their accuracy covers one cell type)."""
        cands = [r for k, r in self.runs.items() if (keys is None or k in keys) and r.get(metric) is not None
                 and not r.get("cell_types") and all(r.get(n) is not None for n in need)]
        return max(cands, key=lambda r: r[metric]) if cands else None

    def final(self):
        """The final reported system: the best final_* run (ensemble or single), else the best run overall."""
        fin = {k: r for k, r in self.runs.items() if k.startswith("final_")}
        return self.best(list(fin)) if fin else self.best()

    # --- observations: sentences built only from numbers that exist
    def obs_comparison(self):
        rs = [self.runs[k] for k in GROUPS["comparison"] if k in self.runs]
        if len(rs) < 2:
            return [f"{PENDING}: run the model-comparison group to fill this section."]
        name = lambda r: RUNS[r["run"]][1]
        by = sorted(rs, key=lambda r: r["acc_2sites_TTA"], reverse=True)
        b, w = by[0], by[-1]
        out = [f"{name(b)} reached the highest model-only validation accuracy ({pct(b['acc_2sites_TTA'])}), "
               f"{100 * (b['acc_2sites_TTA'] - w['acc_2sites_TTA']):.2f} pp above the weakest model, {name(w)} "
               f"({pct(w['acc_2sites_TTA'])})."]
        fb = max(rs, key=lambda r: r["acc_2sites_TTA_groupmask_hungarian"])
        out.append(f"After plate post-processing the best model is {name(fb)} at "
                   f"{pct(fb['acc_2sites_TTA_groupmask_hungarian'])}; post-processing changes accuracy by "
                   + ", ".join(f"{name(r)} {pp(r['acc_2sites_TTA_groupmask_hungarian'] - r['acc_2sites_TTA'])}" for r in rs) + ".")
        small = min(rs, key=lambda r: r["n_params_M"])
        big = max(rs, key=lambda r: r["n_params_M"])
        if big["acc_2sites_TTA"] > small["acc_2sites_TTA"]:
            verdict = "more accurate than"
        elif big["acc_2sites_TTA"] < small["acc_2sites_TTA"]:
            verdict = "less accurate than"
        else:
            verdict = "as accurate as"
        out.append(f"The largest model ({name(big)}, {big['n_params_M']:.1f} M parameters) was {verdict} the smallest "
                   f"({name(small)}, {small['n_params_M']:.1f} M parameters).")
        fast = min(rs, key=lambda r: r["train_time_min"])
        out.append(f"Fastest to train: {name(fast)} ({fast['train_time_min']:.0f} min for {fast['epochs']} epochs).")
        return out

    def obs_ablation(self):
        ks = [k for k in GROUPS["ablation"] if k in self.runs]
        if len(ks) < 2:
            return [f"{PENDING}: run the ablation group to fill this section."]
        out = []
        deltas = []
        for a, b in zip(ks, ks[1:]):
            d = self.runs[b]["acc_2sites_TTA"] - self.runs[a]["acc_2sites_TTA"]
            deltas.append((d, RUNS[b][1]))
        deltas.sort(reverse=True)
        out.append(f"The largest single gain in the training recipe came from '{deltas[0][1].lstrip('+ ')}' ({pp(deltas[0][0])}).")
        neg = [(d, n) for d, n in deltas if d < 0]
        if neg:
            out.append("Steps that lowered model-only accuracy in this setting: "
                       + "; ".join(f"'{n.lstrip('+ ')}' ({pp(d)})" for d, n in neg)
                       + ". These are single runs, so differences below roughly 0.5 pp may be noise.")
        first, last = self.runs[ks[0]], self.runs[ks[-1]]
        out.append(f"From the plain baseline to the full recipe, model-only accuracy went from {pct(first['acc_2sites_TTA'])} "
                   f"to {pct(last['acc_2sites_TTA'])} ({pp(last['acc_2sites_TTA'] - first['acc_2sites_TTA'])}).")
        return out

    def obs_inference(self):
        b = self.best(need=("acc_site1_noTTA",))
        if b is None:
            return [f"{PENDING}: needs at least one finished run."]
        steps = [("acc_site1_noTTA", "one site"), ("acc_2sites_noTTA", "averaging both sites"), ("acc_2sites_TTA", "8x TTA"),
                 ("acc_2sites_TTA_groupmask", "the plate-group mask"), ("acc_2sites_TTA_groupmask_hungarian", "Hungarian matching")]
        out = [f"On the best run ({RUNS.get(b['run'], (0, b['run']))[1]}), " + "; ".join(
            f"{n} {pp(b[k2] - b[k1])}" for (k1, _), (k2, n) in zip(steps, steps[1:])) + "."]
        out.append(f"Total inference-side gain: {pp(b['acc_2sites_TTA_groupmask_hungarian'] - b['acc_site1_noTTA'])}.")
        if b.get("plate_group_assignment_correct") is not None:
            out.append(f"The plate-to-group assignment was correct for {pct(b['plate_group_assignment_correct'])} of validation plates.")
        ct = {c: b.get(f"acc_final_{c}") for c in CELL_TYPES if b.get(f"acc_final_{c}") is not None}
        if ct:
            lo, hi = min(ct, key=ct.get), max(ct, key=ct.get)
            out.append(f"Hardest cell type: {lo} ({pct(ct[lo])}); easiest: {hi} ({pct(ct[hi])}).")
        return out

    def obs_norm(self):
        ks = [("abl_5_film", "per-plate (all wells)"), ("norm_negctrl", "per-plate (negative controls)"), ("norm_image", "per-image")]
        have = [(k, n) for k, n in ks if k in self.runs]
        if len(have) < 2:
            return [f"{PENDING}: run the normalisation group to fill this section."]
        b = max(have, key=lambda kn: self.runs[kn[0]]["acc_2sites_TTA"])
        return [f"Best normalisation: {b[1]} ({pct(self.runs[b[0]]['acc_2sites_TTA'])} model-only). "
                + "Others: " + ", ".join(f"{n} {pct(self.runs[k]['acc_2sites_TTA'])}" for k, n in have if k != b[0]) + "."]


# ----------------------------------------------------------------------------- shared text
TITLE = "Learning Genetic Perturbations from Cell Images Despite Batch Effects"
SUBTITLE = "Kaggle: Recursion Cellular Image Classification (RxRx1)"

PROBLEM = [
    "Recursion Pharmaceuticals released RxRx1 as a NeurIPS 2019 Kaggle competition. Human cells are grown in "
    "384-well plates. In each well one gene is silenced with a small interfering RNA (siRNA), the cells are stained "
    "with six fluorescent dyes, and two fields of view (sites) are imaged per well.",
    "Task: given the six-channel images of a well, predict which of 1,108 siRNAs was applied. The metric is "
    "multi-class accuracy over the test wells.",
    "Why it is hard: the same siRNA looks different from one experimental batch to the next (batch effects caused by "
    "reagents, timing, imaging), the test set consists of entirely new experiments, there are four different cell types "
    "(HUVEC, RPE, HepG2, U2OS), and many siRNAs cause only subtle morphological changes. Each training experiment "
    "provides roughly one well per siRNA, so the model must learn biology rather than batch-specific appearance.",
]

CHANNELS = [("w1", "Hoechst", "nucleus"), ("w2", "Concanavalin A", "endoplasmic reticulum"),
            ("w3", "Phalloidin", "actin cytoskeleton"), ("w4", "Syto14", "nucleoli and cytoplasmic RNA"),
            ("w5", "MitoTracker", "mitochondria"), ("w6", "Wheat germ agglutinin", "Golgi and plasma membrane")]

METHOD = [
    ("Six-channel input with an ImageNet backbone",
     "The pretrained RGB stem is expanded to six input channels (timm repeats and rescales the pretrained filters), so "
     "ImageNet features are reused while every fluorescence channel is kept."),
    ("Per-plate normalisation against batch effects",
     "Every image is standardised per channel with the mean and standard deviation of its own plate (from "
     "pixel_stats.csv). This removes plate- and experiment-level intensity shifts before the network sees the data. "
     "Variants that use only the negative-control wells, or each image on its own, are compared in the ablation."),
    ("Control wells as extra training classes",
     "Positive and negative control wells (31 classes) from the training and test plates have public labels. They are "
     "added as extra classes, which gives the model labelled examples from the test experiments themselves."),
    ("Cell-type conditioning (FiLM)",
     "The pooled features are scaled and shifted with a learned vector per cell type: f' = f * (1 + gamma[c]) + beta[c], "
     "initialised to identity. One shared model can then specialise its features for each cell type. Optional "
     "per-cell-type fine-tuning produces specialist models that are ensembled with the generalist."),
    ("ArcFace metric-learning head",
     "A 512-d embedding is classified with an additive angular margin: logit_y = s * cos(theta_y + m), s = 30, m = 0.3 "
     "(margin warmed up over the first epochs). This pulls embeddings of one siRNA together across batches and "
     "pushes different siRNAs apart, which suits a fine-grained, 1,108-class problem."),
    ("Augmentation",
     "Random resized crops (60-100% area), the 8 symmetries of the square (cells have no orientation), and per-channel "
     "intensity jitter that imitates residual batch variation. One of the two sites is sampled at random per step."),
    ("Both sites and test-time augmentation",
     "At test time the softmax over the 1,108 siRNAs is averaged over both sites and all 8 dihedral transforms."),
    ("Plate structure post-processing",
     "The siRNAs fall into 4 fixed groups of 277; each plate of an experiment holds exactly one group, each siRNA once. "
     "For every test experiment the plate-to-group assignment with the highest total log-probability (out of all 24 "
     "permutations) is chosen, impossible siRNAs are masked, and the Hungarian algorithm assigns each well a distinct "
     "siRNA of its plate. The group structure is computed only from training experiments."),
]

LIMITATIONS = [
    "Each configuration was trained once (single seed); differences of a few tenths of a percentage point are within run-to-run noise.",
    "Comparison and ablation runs use a shorter, lower-resolution schedule (the 'quick' profile) than the final model, "
    "so absolute numbers are lower than the final model's; the ranking is what matters there.",
    "Validation holds out one experiment per cell type (the last one in time). This mirrors the test set's new-experiment "
    "setting but is a small sample, especially for U2OS.",
    "The plate-group post-processing exploits the competition's experimental design. It is valid for this benchmark but "
    "would not transfer to a screen with a different plate layout.",
]

REFERENCES = [
    "Recursion Pharmaceuticals. RxRx1 / Recursion Cellular Image Classification, Kaggle and NeurIPS 2019 competition.",
    "Sypetkowski M. et al. RxRx1: A Dataset for Evaluating Experimental Batch Correction Methods. CVPR Workshops 2023.",
    "Deng J. et al. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. CVPR 2019.",
    "Perez E. et al. FiLM: Visual Reasoning with a General Conditioning Layer. AAAI 2018.",
    "Tan M., Le Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019.",
    "Huang G. et al. Densely Connected Convolutional Networks. CVPR 2017.",
    "He K. et al. Deep Residual Learning for Image Recognition. CVPR 2016.",
    "Liu Z. et al. A ConvNet for the 2020s. CVPR 2022.",
    "Kuhn H. W. The Hungarian Method for the Assignment Problem. Naval Research Logistics Quarterly, 1955.",
    "Wightman R. PyTorch Image Models (timm). GitHub, 2019.",
]


def hyperparam_rows():
    q, f = {**BASE, **PROFILES["quick"]}, {**BASE, **PROFILES["full"]}
    rows = [("Image size", q["img_size"], f["img_size"]), ("Epochs", q["epochs"], f["epochs"]),
            ("Batch size", q["batch_size"], f["batch_size"]), ("Optimiser", "AdamW", "AdamW"),
            ("Learning rate (backbone / head)", f"{q['lr']:g} / {q['lr'] * q['head_lr_mult']:g}", f"{f['lr']:g} / {f['lr'] * f['head_lr_mult']:g}"),
            ("Schedule", "1 epoch warmup + cosine", "1 epoch warmup + cosine"), ("Weight decay", q["weight_decay"], f["weight_decay"]),
            ("ArcFace s / m", f"{q['arc_s']:g} / {q['arc_m']:g}", f"{f['arc_s']:g} / {f['arc_m']:g}"),
            ("Embedding size", q["emb_dim"], f["emb_dim"]), ("Precision", "bf16 autocast", "bf16 autocast"),
            ("Validation experiments", ", ".join(q["val_experiments"]), ", ".join(f["val_experiments"]))]
    return pd.DataFrame(rows, columns=["Setting", "Comparison / ablation runs", "Final model"]).astype(str)


def final_rows(R: Results, include_specialists=True):
    rows = []
    for k, r in R.runs.items():
        if k.startswith("final_") and (include_specialists or not r.get("cell_types")):
            scope = f" (evaluated on {', '.join(r['cell_types'])} only)" if r.get("cell_types") else ""
            rows.append([r.get("description", k) + scope, pct(r.get("acc_2sites_TTA")), pct(r.get("acc_2sites_TTA_groupmask_hungarian"))])
    if not rows:
        rows = [["Final model (512 px) and ensemble", PENDING, PENDING]]
    return pd.DataFrame(rows, columns=["System", "Val acc (model only)", "Val acc (final)"])


# ----------------------------------------------------------------------------- DOCX
def build_docx(R: Results, path: Path, author: str, course: str):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)

    def para(text, bold=False, italic=False, size=None, align=None):
        p = doc.add_paragraph()
        parts = str(text).split(PENDING)
        for i, part in enumerate(parts):
            run = p.add_run(part)
            run.bold, run.italic = bold, italic
            if size:
                run.font.size = Pt(size)
            if i < len(parts) - 1:
                r2 = p.add_run(PENDING)
                r2.bold = True
                r2.font.color.rgb = RGBColor(0xC0, 0x1C, 0x1C)
        if align:
            p.alignment = align
        return p

    def bullets(items):
        for it in items:
            p = doc.add_paragraph(style="List Bullet")
            parts = str(it).split(PENDING)
            for i, part in enumerate(parts):
                p.add_run(part)
                if i < len(parts) - 1:
                    r2 = p.add_run(PENDING)
                    r2.bold = True
                    r2.font.color.rgb = RGBColor(0xC0, 0x1C, 0x1C)

    fig_no = [0]
    tab_no = [0]

    def figure(name, caption, width=6.3):
        p = R.figure(name)
        fig_no[0] += 1
        if p is None:
            para(f"[Figure {fig_no[0]} {PENDING}: {caption}]", italic=True)
            return
        doc.add_picture(str(p), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(f"Figure {fig_no[0]}. {caption}", italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)

    def table(df, caption):
        tab_no[0] += 1
        para(f"Table {tab_no[0]}. {caption}", italic=True, size=9)
        if df is None:
            para(f"[{PENDING}]", italic=True)
            return
        t = doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        for i, c in enumerate(df.columns):
            t.rows[0].cells[i].text = str(c)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
        doc.add_paragraph()

    # title page
    para(TITLE, bold=True, size=22, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(SUBTITLE, size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(f"{course} project report", size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    if author:
        para(author, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(dt.date.today().strftime("%d %B %Y"), size=11, align=WD_ALIGN_PARAGRAPH.CENTER)

    fin = R.final()
    doc.add_heading("Abstract", 1)
    para("We classify six-channel fluorescence microscopy images of human cells into 1,108 genetic perturbations "
         "(siRNAs) from the RxRx1 benchmark, where the main obstacle is batch effects between experiments. Our pipeline "
         "combines per-plate normalisation, an ImageNet-pretrained CNN adapted to six channels, cell-type conditioning, "
         "an ArcFace metric-learning head, two-site test-time augmentation and a plate-structure assignment step. We "
         "compare five backbones and ablate every component on held-out experiments. "
         f"The final system reaches {pct(fin.get('acc_2sites_TTA_groupmask_hungarian') if fin else None)} validation "
         f"accuracy ({pct(fin.get('acc_2sites_TTA') if fin else None)} before post-processing).")

    doc.add_heading("1. Problem statement", 1)
    for t in PROBLEM:
        para(t)

    doc.add_heading("2. Dataset and exploratory analysis", 1)
    para("Each well is imaged at two sites; every site has six 512x512 greyscale images, one per stain:")
    table(pd.DataFrame(CHANNELS, columns=["Channel", "Stain", "Labels"]), "Fluorescence channels.")
    table(R.table("dataset_summary"), "Treatment wells and experiments per cell type (from the competition CSVs).")
    figure("eda_channels", "The six channels of one well (site 1).")
    figure("eda_example_images", "One well per cell type, shown as an RGB composite of the six channels.")
    figure("eda_wells_per_celltype", "Treatment wells per cell type in train and test.", 4.8)
    figure("eda_class_balance", "Number of training wells per siRNA.", 4.8)
    figure("eda_batch_effect", "Batch effect: raw channel-1 intensity varies strongly between experiments (left); "
           "per-plate normalisation aligns the distributions (right). Colours mark cell type.")

    doc.add_heading("3. Method", 1)
    figure("pipeline", "Overview of the pipeline.")
    for h, t in METHOD:
        doc.add_heading(h, 2)
        para(t)

    doc.add_heading("4. Experimental setup", 1)
    para("Validation holds out the last training experiment of every cell type (HEPG2-07, HUVEC-16, RPE-07, U2OS-03), "
         "so validation, like the test set, consists of experiments the model never saw. Accuracy is measured on the "
         "treatment wells of these experiments. All runs use seed 42 on one NVIDIA H100 MIG slice.")
    table(hyperparam_rows(), "Training settings.")

    doc.add_heading("5. Model comparison", 1)
    para("Five backbones were trained with the identical full recipe on the quick schedule.")
    table(R.table("model_comparison"), "Backbone comparison on held-out experiments. 'Raw' = 2 sites + TTA; 'final' adds plate post-processing.")
    figure("model_comparison", "Validation accuracy per backbone.")
    figure("training_curves", "Training loss and per-epoch validation accuracy.")
    figure("acc_vs_params", "Accuracy against model size.", 4.6)
    doc.add_heading("Observations", 2)
    bullets(R.obs_comparison())

    doc.add_heading("6. Ablation study", 1)
    doc.add_heading("6.1 Training components (cumulative)", 2)
    para("Starting from a plain classifier, one component is added per step on a fixed backbone.")
    table(R.table("ablation_training"), "Cumulative ablation of training components.")
    figure("ablation_training", "Accuracy as components are added.")
    bullets(R.obs_ablation())
    doc.add_heading("6.2 Normalisation strategy", 2)
    table(R.table("normalisation"), "Normalisation variants with otherwise identical training.")
    figure("normalisation", "Normalisation variants.", 5.5)
    bullets(R.obs_norm())
    doc.add_heading("6.3 Inference steps", 2)
    table(R.table("ablation_inference"), "Inference-side ablation on the best run.")
    figure("ablation_inference", "Effect of each inference step.")
    figure("per_celltype", "Accuracy per cell type before and after post-processing.", 5.2)
    figure("calibration", "Calibration of the raw model probabilities.", 3.8)
    bullets(R.obs_inference())

    doc.add_heading("7. Final results", 1)
    table(final_rows(R), "Final system on the held-out validation experiments.")
    if R.leaderboard:
        table(pd.DataFrame(R.leaderboard).astype(str), "Kaggle leaderboard scores (late submission).")
    else:
        para(f"Kaggle leaderboard score: {PENDING} (submit runs/submission/submission.csv and record it in runs/leaderboard.json).")
    ar = R.table("all_runs")
    if ar is not None:
        ar = ar.drop(columns=[c for c in ("Description", "Profile") if c in ar.columns])
    table(ar, "All runs (validation accuracy after each inference step; run names as in Sections 5-6).")

    doc.add_heading("8. Discussion and limitations", 1)
    bullets(LIMITATIONS)
    doc.add_heading("9. Conclusion", 1)
    para("Batch effects dominate RxRx1. Normalising against each plate, conditioning on cell type, learning a "
         "margin-based embedding and, above all, using the known plate design at inference are what turn a generic "
         "image classifier into a usable one. The ablations above quantify each of these contributions on experiments "
         "the model never saw. Future work: pseudo-labelling of confident test wells, larger backbones at full "
         "resolution, and multi-seed runs to put error bars on the ablation.")
    doc.add_heading("References", 1)
    for i, r in enumerate(REFERENCES, 1):
        para(f"[{i}] {r}", size=9)
    doc.save(path)


# ----------------------------------------------------------------------------- PPTX
def build_pptx(R: Results, path: Path, author: str, course: str):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    NAVY, ACCENT, INK, MUTED, RED, BG = (RGBColor(0x14, 0x2B, 0x4C), RGBColor(0x25, 0x7D, 0xE0), RGBColor(0x19, 0x19, 0x19),
                                          RGBColor(0x66, 0x66, 0x66), RGBColor(0xC0, 0x1C, 0x1C), RGBColor(0xF6, 0xF8, 0xFB))
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    W, H = prs.slide_width, prs.slide_height
    blank = prs.slide_layouts[6]
    n = [0]

    def text(slide, x, y, w, h, s, size=16, bold=False, color=INK, align=PP_ALIGN.LEFT):
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = align
        parts = str(s).split(PENDING)
        for i, part in enumerate(parts):
            r = p.add_run()
            r.text = part
            r.font.size, r.font.bold, r.font.color.rgb = Pt(size), bold, color
            if i < len(parts) - 1:
                r2 = p.add_run()
                r2.text = PENDING
                r2.font.size, r2.font.bold, r2.font.color.rgb = Pt(size), True, RED
        return tb

    def bullets(slide, x, y, w, h, items, size=16):
        tb = slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        for i, it in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(8)
            parts = ("•  " + str(it)).split(PENDING)
            for j, part in enumerate(parts):
                r = p.add_run()
                r.text = part
                r.font.size, r.font.color.rgb = Pt(size), INK
                if j < len(parts) - 1:
                    r2 = p.add_run()
                    r2.text = PENDING
                    r2.font.size, r2.font.bold, r2.font.color.rgb = Pt(size), True, RED
        return tb

    def slide(title, kicker=None):
        s = prs.slides.add_slide(blank)
        bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
        bg.fill.solid()
        bg.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        bg.line.fill.background()
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT
        bar.line.fill.background()
        if kicker:
            text(s, Inches(0.6), Inches(0.3), Inches(12), Inches(0.4), kicker.upper(), 12, True, ACCENT)
        text(s, Inches(0.6), Inches(0.6), Inches(12), Inches(0.9), title, 30, True, NAVY)
        n[0] += 1
        text(s, W - Inches(1.2), H - Inches(0.5), Inches(0.9), Inches(0.3), str(n[0]), 10, False, MUTED, PP_ALIGN.RIGHT)
        return s

    def picture(s, name, x, y, w=None, h=None):
        p = R.figure(name)
        if p is None:
            box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w or Inches(6), h or Inches(3))
            box.fill.solid()
            box.fill.fore_color.rgb = BG
            box.line.color.rgb = MUTED
            text(s, x, y + (h or Inches(3)) / 2 - Inches(0.3), w or Inches(6), Inches(0.6),
                 f"{PENDING}: figure '{name}' appears after the runs", 14, False, MUTED, PP_ALIGN.CENTER)
            return
        from PIL import Image
        iw, ih = Image.open(p).size
        if w is not None and h is not None:  # fit inside the box, keep aspect
            if iw / ih > w / h:
                h2 = int(w * ih / iw)
                s.shapes.add_picture(str(p), x, y + (h - h2) // 2, width=w)
            else:
                w2 = int(h * iw / ih)
                s.shapes.add_picture(str(p), x + (w - w2) // 2, y, height=h)
        else:
            s.shapes.add_picture(str(p), x, y, width=w, height=h)

    def table(s, df, x, y, w, size=12):
        if df is None:
            text(s, x, y, w, Inches(0.5), f"{PENDING}: table appears after the runs", 14, False, MUTED)
            return
        rows, cols = len(df) + 1, len(df.columns)
        t = s.shapes.add_table(rows, cols, x, y, w, Inches(0.4) * rows).table
        for j, c in enumerate(df.columns):
            cell = t.cell(0, j)
            cell.text = str(c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, RGBColor(0xFF, 0xFF, 0xFF)
        for i, (_, row) in enumerate(df.iterrows(), 1):
            for j, v in enumerate(row):
                cell = t.cell(i, j)
                cell.text = str(v)
                cell.fill.solid()
                cell.fill.fore_color.rgb = BG if i % 2 else RGBColor(0xFF, 0xFF, 0xFF)
                for p in cell.text_frame.paragraphs:
                    for r in p.runs:
                        r.font.size, r.font.color.rgb = Pt(size), RED if str(v) == PENDING else INK

    fin = R.final()
    # 1 title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    text(s, Inches(0.9), Inches(2.2), Inches(11.5), Inches(1.6), TITLE, 40, True, RGBColor(0xFF, 0xFF, 0xFF))
    text(s, Inches(0.9), Inches(3.9), Inches(11.5), Inches(0.6), SUBTITLE, 20, False, RGBColor(0xC9, 0xD8, 0xEE))
    text(s, Inches(0.9), Inches(5.4), Inches(11.5), Inches(0.5),
         " · ".join(x for x in [author, f"{course} project", dt.date.today().strftime("%B %Y")] if x), 16, False,
         RGBColor(0xC9, 0xD8, 0xEE))
    n[0] += 1

    s = slide("Predict the gene knocked down in each well", "Problem statement")
    bullets(s, Inches(0.6), Inches(1.7), Inches(6.6), Inches(5), [
        "Input: 6-channel fluorescence images, 2 sites per well, 512x512 px",
        "Output: one of 1,108 siRNAs; metric = accuracy",
        "4 cell types: HUVEC, RPE, HepG2, U2OS",
        "Test set = entirely new experiments",
        "Core difficulty: batch effects are often larger than the biological signal"], 18)
    picture(s, "eda_example_images", Inches(7.4), Inches(1.9), Inches(5.6), Inches(4.5))

    s = slide("Six stains, four cell types, 1,108 classes", "Dataset")
    picture(s, "eda_channels", Inches(0.6), Inches(1.6), Inches(12.1), Inches(2.4))
    table(s, R.table("dataset_summary"), Inches(0.6), Inches(4.3), Inches(7.2), 13)
    picture(s, "eda_class_balance", Inches(8.2), Inches(4.2), Inches(4.6), Inches(2.6))

    s = slide("The same biology looks different in every experiment", "Challenge: batch effects")
    picture(s, "eda_batch_effect", Inches(0.6), Inches(1.6), Inches(12.1), Inches(4.4))
    text(s, Inches(0.6), Inches(6.2), Inches(12), Inches(0.8),
         "Raw intensities shift between experiments; per-plate normalisation aligns them before training.", 16, False, MUTED)

    s = slide("Pipeline: normalise, embed, then use the plate design", "Method")
    picture(s, "pipeline", Inches(0.6), Inches(1.6), Inches(12.1), Inches(2.1))
    bullets(s, Inches(0.6), Inches(4.0), Inches(12), Inches(3), [
        "Per-plate channel standardisation + control wells as 31 extra classes",
        "ImageNet CNN with a 6-channel stem, cell-type FiLM, 512-d embedding, ArcFace (s=30, m=0.3)",
        "Inference: 2 sites x 8 dihedral TTA, best plate-to-group assignment, Hungarian matching per plate"], 17)

    s = slide("Two ideas that matter most", "Method details")
    bullets(s, Inches(0.6), Inches(1.7), Inches(6), Inches(5), [
        "ArcFace: logit_y = s·cos(θ_y + m)",
        "Forces a margin between siRNAs on the unit sphere",
        "Embeddings of one siRNA cluster across batches",
        "Margin warmed up over 3 epochs for stability"], 17)
    bullets(s, Inches(6.9), Inches(1.7), Inches(6), Inches(5), [
        "Plate design: 4 groups x 277 siRNAs",
        "Each plate holds one group, each siRNA once",
        "Pick the best of 24 group-to-plate assignments per experiment",
        "Hungarian algorithm: a distinct siRNA for every well"], 17)

    s = slide("Hold out unseen experiments, as in the test set", "Experimental setup")
    table(s, hyperparam_rows(), Inches(0.6), Inches(1.6), Inches(12.1), 12)

    s = slide("Backbone comparison", "Results · models")
    table(s, R.table("model_comparison"), Inches(0.6), Inches(1.6), Inches(6.4), 12)
    picture(s, "model_comparison", Inches(7.2), Inches(1.6), Inches(5.8), Inches(2.6))
    bullets(s, Inches(0.6), Inches(4.6), Inches(12.2), Inches(2.6), R.obs_comparison()[:3], 14)

    s = slide("Training dynamics", "Results · models")
    picture(s, "training_curves", Inches(0.6), Inches(1.6), Inches(8.2), Inches(4.8))
    picture(s, "acc_vs_params", Inches(9.0), Inches(1.9), Inches(4.0), Inches(3.4))

    s = slide("Ablation: what each training component adds", "Ablation · training")
    picture(s, "ablation_training", Inches(0.6), Inches(1.6), Inches(7.4), Inches(4.6))
    bullets(s, Inches(8.3), Inches(1.8), Inches(4.7), Inches(5), R.obs_ablation(), 14)

    s = slide("Ablation: normalisation and inference", "Ablation · inference")
    table(s, R.table("ablation_inference"), Inches(0.6), Inches(1.6), Inches(6.2), 12)
    picture(s, "ablation_inference", Inches(7.0), Inches(1.6), Inches(6.0), Inches(2.6))
    picture(s, "normalisation", Inches(7.0), Inches(4.4), Inches(6.0), Inches(2.2))
    bullets(s, Inches(0.6), Inches(4.6), Inches(6.2), Inches(2.6), R.obs_inference()[:2] + R.obs_norm(), 13)

    s = slide("Per cell type and calibration", "Analysis")
    picture(s, "per_celltype", Inches(0.6), Inches(1.6), Inches(7.0), Inches(4.4))
    picture(s, "calibration", Inches(8.0), Inches(1.6), Inches(4.8), Inches(4.4))

    s = slide("Final results", "Results")
    fr = final_rows(R, include_specialists=False)
    table(s, fr, Inches(0.6), Inches(1.6), Inches(12.1), 14)
    lb = pd.DataFrame(R.leaderboard).astype(str) if R.leaderboard else pd.DataFrame(
        [["Kaggle late submission", PENDING, PENDING]], columns=["Submission", "Public LB", "Private LB"])
    table(s, lb, Inches(0.6), Inches(1.9) + Inches(0.45) * (len(fr) + 1), Inches(12.1), 14)
    text(s, Inches(0.6), Inches(5.6), Inches(12), Inches(1.0),
         f"Final validation accuracy: {pct(fin.get('acc_2sites_TTA_groupmask_hungarian') if fin else None)}", 26, True, NAVY)

    s = slide("Takeaways", "Conclusion")
    bullets(s, Inches(0.6), Inches(1.7), Inches(12), Inches(3.5), [
        "Batch effects, not model capacity, are the main obstacle in RxRx1",
        "Normalising per plate and conditioning on cell type make features comparable across experiments",
        "A margin-based embedding suits 1,108 fine-grained classes",
        "Exploiting the plate design at inference turns good rankings into correct assignments"], 18)
    text(s, Inches(0.6), Inches(5.3), Inches(12), Inches(0.4), "Limitations", 16, True, NAVY)
    bullets(s, Inches(0.6), Inches(5.7), Inches(12), Inches(1.6), [
        "Single seed per configuration; ablation and comparison runs on a shorter, 256 px schedule",
        "Plate-group post-processing is specific to this benchmark's design"], 14)
    prs.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--author", default="")
    ap.add_argument("--course", default="Advanced Deep Learning")
    a = ap.parse_args()
    reports = Path(a.reports)
    reports.mkdir(parents=True, exist_ok=True)
    R = Results(Path(a.runs), reports)
    build_docx(R, reports / "RxRx1_report.docx", a.author, a.course)
    build_pptx(R, reports / "RxRx1_slides.pptx", a.author, a.course)
    print(f"runs found: {len(R.runs)}  ->  {reports / 'RxRx1_report.docx'}, {reports / 'RxRx1_slides.pptx'}")


if __name__ == "__main__":
    main()
