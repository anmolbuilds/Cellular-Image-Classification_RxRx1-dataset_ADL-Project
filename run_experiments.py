"""Run the experiment groups used in the report, then (optionally) the final model and the submission.

Every run writes runs/<name>/{config.json, log.csv, best.pt, results.json, val_predictions.csv}.
Finished runs are skipped and interrupted runs resume from runs/<name>/last.pt, so this command can simply
be re-run after a disconnect.

examples:
  python run_experiments.py --data data --cache cache --group comparison
  python run_experiments.py --data data --cache cache --group ablation normalisation
  python run_experiments.py --data data --cache cache --runs cmp_effb2 --profile quick
  python run_experiments.py --data data --cache cache --final efficientnet_b2 --submit
"""
import argparse
import json
import time
from pathlib import Path

from rxrx.config import GROUPS, RUNS, make_config
from rxrx.data import CELL_TYPES
from rxrx.engine import train_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="extracted competition folder or the Kaggle zip")
    ap.add_argument("--cache", default=None, help="image cache from scripts/build_cache.py (optional, faster)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--group", nargs="*", default=[], choices=list(GROUPS))
    ap.add_argument("--runs", nargs="*", default=[], choices=list(RUNS))
    ap.add_argument("--profile", default="quick")
    ap.add_argument("--final", default=None, metavar="BACKBONE",
                    help="train the final model (full profile, held-out validation) with this backbone")
    ap.add_argument("--specialists", action="store_true", help="also fine-tune one model per cell type from the final model")
    ap.add_argument("--submit", action="store_true", help="write submission.csv from the final model(s)")
    ap.add_argument("--override", default="{}", help='JSON dict of config overrides, e.g. \'{"epochs": 2}\'')
    a = ap.parse_args()
    ov = json.loads(a.override)

    names = list(dict.fromkeys([r for g in a.group for r in GROUPS[g]] + a.runs))  # unique, keep order
    queue = names + ([f"final_{a.final}"] if a.final else []) + (
        [f"final_{a.final}_{ct}" for ct in CELL_TYPES] if a.final and a.specialists else [])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "queue.json").write_text(json.dumps({"runs": queue, "started": time.time()}))
    for name in names:
        train_run(make_config(name, a.profile, **ov), a.data, a.out, cache_dir=a.cache)

    ckpts = []
    if a.final:
        cfg = make_config(None, "full", **{"backbone": a.final, "run": "final_" + a.final,
                                           "description": f"Final model: {a.final}, 512px, full recipe", **ov})
        train_run(cfg, a.data, a.out, cache_dir=a.cache)
        base = Path(a.out) / cfg["run"] / "best.pt"
        ckpts.append(str(base))
        if a.specialists:
            for ct in CELL_TYPES:
                spec = dict(backbone=a.final, epochs=8, lr=1e-4, warmup_epochs=0, margin_warmup_epochs=0)
                spec.update(ov)
                spec.update(run=f"final_{a.final}_{ct}", description=f"{ct} specialist fine-tuned from the final model",
                            cell_types=[ct], init_from=str(base))
                sc = make_config(None, "full", **spec)
                train_run(sc, a.data, a.out, cache_dir=a.cache)
                ckpts.append(str(Path(a.out) / sc["run"] / "best.pt"))
            from rxrx.submit import evaluate_ensemble
            evaluate_ensemble(ckpts, a.data, a.out, cfg["val_experiments"], a.cache, name=f"final_{a.final}_ensemble",
                              description="Final model + 4 cell-type specialists")
    if a.submit:
        from rxrx.submit import make_submission
        if not ckpts:
            raise SystemExit("--submit needs --final")
        make_submission(ckpts, a.data, Path(a.out) / "submission", cache_dir=a.cache)
        print("Upload runs/submission/submission.csv to Kaggle (late submission) and record the scores in "
              "runs/leaderboard.json, e.g. [{\"Submission\": \"final\", \"Public LB\": 0.0, \"Private LB\": 0.0}]")


if __name__ == "__main__":
    main()
