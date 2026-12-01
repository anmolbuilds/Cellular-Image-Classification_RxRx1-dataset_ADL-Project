#!/usr/bin/env bash
# Download RxRx1 from Kaggle with the official API and extract it.
# Needs: ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token), chmod 600,
#        and the competition rules accepted once in the browser:
#        https://www.kaggle.com/competitions/recursion-cellular-image-classification/rules
# usage: bash scripts/download_kaggle.sh [DATA_DIR] [--keep-zip]
set -euo pipefail
DATA_DIR="${1:-data}"
COMP=recursion-cellular-image-classification
mkdir -p "$DATA_DIR"

if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_USERNAME:-}" ] && [ -z "${KAGGLE_API_TOKEN:-}" ]; then
  echo "No Kaggle credentials: put kaggle.json in ~/.kaggle/ (chmod 600)"; exit 1
fi
[ -f "$HOME/.kaggle/kaggle.json" ] && chmod 600 "$HOME/.kaggle/kaggle.json"

echo "Checking access to the competition files..."
if ! kaggle competitions files "$COMP" > /dev/null; then
  echo "Kaggle refused. Accept the rules at https://www.kaggle.com/competitions/$COMP/rules and retry."; exit 1
fi

if [ ! -f "$DATA_DIR/train.csv" ]; then
  # zip (~46 GB) + extracted files (~46 GB) exist together until the zip is deleted
  FREE_GB=$(df -Pk "$DATA_DIR" | awk 'NR==2 {print int($4/1024/1024)}')
  echo "Free space in $DATA_DIR: ${FREE_GB} GB (needs ~100 GB during extraction)"
  if [ "$FREE_GB" -lt 100 ]; then echo "Not enough disk. Point DATA at a bigger disk."; exit 1; fi
  kaggle competitions download "$COMP" -p "$DATA_DIR"      # ~46 GB
  echo "Extracting..."
  unzip -q -n "$DATA_DIR/$COMP.zip" -d "$DATA_DIR"
  # older layout: nested train.zip / test.zip
  for z in train test; do
    if [ -f "$DATA_DIR/$z.zip" ]; then
      first=$(unzip -Z1 "$DATA_DIR/$z.zip" | head -1)
      case "$first" in "$z/"*) dest="$DATA_DIR" ;; *) dest="$DATA_DIR/$z" ;; esac
      unzip -q -n "$DATA_DIR/$z.zip" -d "$dest" && rm "$DATA_DIR/$z.zip"
    fi
  done
  [ "${2:-}" = "--keep-zip" ] || rm -f "$DATA_DIR/$COMP.zip"
fi

echo "Verifying..."
python - "$DATA_DIR" <<'PY'
import sys, pathlib, pandas as pd
d = pathlib.Path(sys.argv[1])
for f in ["train.csv", "test.csv", "train_controls.csv", "test_controls.csv", "pixel_stats.csv"]:
    assert (d / f).exists(), f"missing {f}"
tr, te = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
n_png = sum(1 for _ in (d / "train").rglob("*.png")) + sum(1 for _ in (d / "test").rglob("*.png"))
print(f"train wells {len(tr)}, test wells {len(te)}, PNG files {n_png}")
r = tr.iloc[0]
p = d / "train" / r.experiment / f"Plate{r.plate}" / f"{r.well}_s1_w1.png"
assert p.exists(), f"unexpected layout, {p} not found"
print("Data OK")
PY
