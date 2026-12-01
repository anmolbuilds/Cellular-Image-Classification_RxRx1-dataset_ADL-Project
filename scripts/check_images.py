"""Checks that every image file listed by the CSVs exists and is non-empty (fast: no decoding).

Tells apart "a handful of images are missing in the dataset" (handled automatically: the other site of the
well is used) from "the extraction is incomplete" (re-download).
usage: python scripts/check_images.py --data DATA_DIR [--workers 32]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rxrx.data import load_metadata  # noqa: E402
from rxrx.io import ImageSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    root = Path(a.data)
    if root.suffix == ".zip":
        raise SystemExit("point --data at the extracted folder")
    labeled, test = load_metadata(ImageSource(root))
    wells = pd.concat([labeled, test])[["split", "experiment", "plate", "well"]].drop_duplicates()
    paths = [(r.split, r.experiment, r.plate, r.well, s, c,
              root / ImageSource.image_rel(r.split, r.experiment, r.plate, r.well, s, c))
             for r in wells.itertuples() for s in (1, 2) for c in range(1, 7)]

    def ok(p):
        try:
            return os.path.getsize(p) > 0
        except OSError:
            return False

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(ok, (p[-1] for p in paths), chunksize=2000))
    bad = pd.DataFrame([p[:6] for p, r in zip(paths, res) if not r],
                       columns=["split", "experiment", "plate", "well", "site", "channel"])
    n = len(paths)
    print(f"files expected {n}, missing/empty {len(bad)} ({100 * len(bad) / n:.3f}%)")
    if len(bad):
        sites = bad.drop_duplicates(["split", "experiment", "plate", "well", "site"])
        per_well = sites.groupby(["split", "experiment", "plate", "well"]).size()
        print(f"sites affected {len(sites)}; wells with one site unusable {(per_well == 1).sum()}, "
              f"with both sites unusable {(per_well == 2).sum()}")
        print("by experiment:", sites.groupby("experiment").size().sort_values(ascending=False).head(15).to_dict())
        bad.to_csv(root.parent / "missing_images.csv", index=False)
        print(f"list written to {root.parent / 'missing_images.csv'}")
    if len(bad) / n > 0.001:
        print("VERDICT: more than 0.1% of files missing -> the extraction looks incomplete. Re-extract or re-download.")
    elif len(bad):
        print("VERDICT: a few files missing -> fine, the loader uses the other site of those wells.")
    else:
        print("VERDICT: all files present.")


if __name__ == "__main__":
    main()
