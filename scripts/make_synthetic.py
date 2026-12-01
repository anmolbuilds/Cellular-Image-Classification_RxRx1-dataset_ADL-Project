"""Builds a tiny fake RxRx1 with the same file layout, CSV schema and plate structure as the real data.

Only used to smoke-test the code on a machine without the real data or a GPU. Nothing produced from it is a result.
usage: python scripts/make_synthetic.py OUT_DIR [--size 32]
"""
import argparse
import string
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--size", type=int, default=32)
p.add_argument("--drop", type=float, default=0.0, help="fraction of treatment wells to leave out (missing wells)")
p.add_argument("--string-labels", action="store_true", help="write labels as 'sirna_N' like the 2019 re-release")
a = p.parse_args()
out = Path(a.out)
rng = np.random.default_rng(0)

WELLS = [f"{r}{c:02d}" for r in string.ascii_uppercase[1:15] for c in range(2, 24)]  # B02..O23 = 308 wells
assert len(WELLS) == 308
groups = rng.permutation(1108).reshape(4, 277)  # 4 siRNA groups of 277
proto = rng.normal(0, 1, (1139, 6)).astype(np.float32)  # class-specific channel signature

train_exps = ["HEPG2-01", "HEPG2-02", "HUVEC-01", "HUVEC-02", "RPE-01", "RPE-02", "U2OS-01", "U2OS-02"]
test_exps = ["HEPG2-08", "HUVEC-17"]
rows = {"train": [], "test": [], "train_controls": [], "test_controls": []}
stats = []
for split, exps in [("train", train_exps), ("test", test_exps)]:
    for ei, exp in enumerate(exps):
        rot = rng.integers(0, 4)
        batch = rng.normal(0, 8, 6)  # experiment-level intensity shift = batch effect
        for plate in range(1, 5):
            g = groups[(plate - 1 + rot) % 4]
            labels = np.concatenate([rng.permutation(g), np.arange(1108, 1139)])
            wells = rng.permutation(WELLS)
            for well, s in zip(wells, labels):
                if s < 1108 and rng.random() < a.drop:
                    continue
                idc = f"{exp}_{plate}_{well}"
                if s >= 1108:
                    rows[f"{split}_controls"].append(dict(id_code=idc, experiment=exp, plate=plate, well=well, sirna=int(s),
                                                          well_type="negative_control" if s == 1138 else "positive_control"))
                else:
                    r = dict(id_code=idc, experiment=exp, plate=plate, well=well)
                    if split == "train":
                        r["sirna"] = int(s)
                    rows[split].append(r)
                d = out / split / exp / f"Plate{plate}"
                d.mkdir(parents=True, exist_ok=True)
                for site in (1, 2):
                    for ch in range(6):
                        img = rng.normal(40 + batch[ch] + 10 * proto[s, ch], 10, (a.size, a.size)).clip(0, 255).astype(np.uint8)
                        cv2.imwrite(str(d / f"{well}_s{site}_w{ch+1}.png"), img)
                        stats.append(dict(id_code=idc, experiment=exp, plate=plate, well=well, site=site, channel=ch + 1,
                                          mean=img.mean(), std=img.std(), median=np.median(img), min=img.min(), max=img.max()))
lab = (lambda v: f"sirna_{v}") if a.string_labels else (lambda v: v)
for k, v in rows.items():
    df = pd.DataFrame(v)
    if "sirna" in df:
        if a.string_labels and k.endswith("controls"):
            # re-release style: negative control 'UNTREATED', positive controls reuse numbers in the treatment range
            df["sirna"] = [("UNTREATED" if s == 1138 else f"sirna_{s - 1108 + 600}") for s in df["sirna"]]
        else:
            df["sirna"] = df["sirna"].map(lab)
    df.to_csv(out / f"{k}.csv", index=False)
st = pd.DataFrame(stats)
if a.string_labels:  # re-release style pixel_stats id_code: HEPG2_01_1_B02_1
    st["id_code"] = (st.experiment.str.replace("-", "_") + "_" + st.plate.astype(str) + "_" + st.well + "_" + st.site.astype(str))
st.to_csv(out / "pixel_stats.csv", index=False)
pd.DataFrame({"id_code": [r["id_code"] for r in rows["test"]], "sirna": lab(0)}).to_csv(out / "sample_submission.csv", index=False)
print("synthetic data written to", out)
