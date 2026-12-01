"""Training loop, evaluation and result logging for one run."""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import CELL_TYPES, RxDataset, describe, load_metadata, plate_stats
from .infer import predict_site_probs, well_probs
from .io import open_source
from .loader import make_loader
from .leak import find_plate_groups, postprocess
from .model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def write_progress(out: Path, **kw):
    """runs/<run>/progress.json, read by the notebook's progress bars."""
    kw["updated"] = time.time()
    tmp = out / "progress.json.tmp"
    tmp.write_text(json.dumps(kw))
    tmp.replace(out / "progress.json")


def get_stats(src, norm, labeled):
    return plate_stats(src, norm, labeled) if norm in ("plate", "neg_control") else None


def split_data(labeled, cfg):
    val_exps = set(cfg["val_experiments"] or [])
    tr = labeled[~labeled.experiment.isin(val_exps)]
    if not cfg["use_controls"]:
        tr = tr[~tr.is_control]
    if cfg["cell_types"]:
        tr = tr[tr.cell_type.isin(cfg["cell_types"])]
    va = labeled[labeled.experiment.isin(val_exps) & ~labeled.is_control]
    if cfg["cell_types"]:
        va = va[va.cell_type.isin(cfg["cell_types"])]
    if cfg.get("max_eval_wells"):
        va = va.groupby("experiment").head(cfg["max_eval_wells"])
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def evaluate(model, va, src, cfg, stats, device, groups, tta=8):
    """All inference-side ablations on the validation wells. Returns (metrics dict, per-well dataframe)."""
    sp = predict_site_probs(model, va, src, cfg, stats, device, tta=tta)
    y = va.sirna.values
    m = {}
    variants = {
        "site1_noTTA": well_probs(sp, "s1", False),
        "2sites_noTTA": well_probs(sp, "both", False),
        "2sites_TTA": well_probs(sp, "both", True),
    }
    for k, p in variants.items():
        m[f"acc_{k}"] = float((p.argmax(1) == y).mean())
    pp = postprocess(variants["2sites_TTA"], va, groups)
    m["acc_2sites_TTA_groupmask"] = float((pp["plate_group_mask"] == y).mean())
    m["acc_2sites_TTA_groupmask_hungarian"] = float((pp["plate_group_mask+hungarian"] == y).mean())
    # was the plate->group assignment right?
    true_g = {}
    for (e, p), d in va.groupby(["experiment", "plate"]):
        g = groups[d.sirna.values]
        if (g >= 0).any():
            true_g[(e, p)] = np.bincount(g[g >= 0]).argmax()
    m["plate_group_assignment_correct"] = float(np.mean([pp["_plate_group"].get(k) == g for k, g in true_g.items()])) if true_g else float("nan")
    per = va[["id_code", "experiment", "plate", "well", "sirna", "cell_type"]].copy()
    per["pred_raw"] = variants["2sites_TTA"].argmax(1)
    per["pred_final"] = pp["plate_group_mask+hungarian"]
    per["conf_raw"] = variants["2sites_TTA"].max(1)
    for ct in CELL_TYPES:
        d = per[per.cell_type == ct]
        if len(d):
            m[f"acc_raw_{ct}"] = float((d.pred_raw == d.sirna).mean())
            m[f"acc_final_{ct}"] = float((d.pred_final == d.sirna).mean())
    return m, per


def train_run(cfg: dict, data_root: str, out_root: str = "runs", device=None, eval_tta=8, cache_dir=None) -> dict:
    out = Path(out_root) / cfg["run"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        print(f"[{cfg['run']}] already finished, loading results")
        return json.loads((out / "results.json").read_text())
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    seed_everything(cfg["seed"])
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    src = open_source(data_root, cache_dir, cfg["img_size"])
    labeled, test = load_metadata(src)
    describe(labeled, test)
    stats = get_stats(src, cfg["norm"], labeled)
    tr, va = split_data(labeled, cfg)
    # siRNA groups from training experiments only (no information from the held-out experiments)
    groups = find_plate_groups(labeled[~labeled.experiment.isin(cfg["val_experiments"] or [])], verbose=True)
    print(f"[{cfg['run']}] train wells {len(tr)}  val wells {len(va)}  device {device}")

    train_ds = RxDataset(tr, src, cfg["norm"], stats, cfg["img_size"], train=True, aug=cfg["aug"])
    shuffle_gen = torch.Generator()  # re-seeded every epoch, so a resumed run does not replay epoch 0's order
    dl = make_loader(train_ds, cfg["batch_size"], shuffle=True, drop_last=True, num_workers=cfg["num_workers"],
                     pin_memory=device.type == "cuda", generator=shuffle_gen, worker_init_fn=_worker_init)
    model = build_model(cfg, pretrained=cfg["pretrained"])
    if cfg.get("init_from"):
        sd = torch.load(cfg["init_from"], map_location="cpu")["model"]
        print(f"[{cfg['run']}] init from {cfg['init_from']}: {model.load_state_dict(sd, strict=False)}")
    model.to(device).to(memory_format=torch.channels_last)
    head_params = list(model.head.parameters()) + list(model.neck.parameters())
    if cfg["cell_film"]:
        head_params += list(model.gamma.parameters()) + list(model.beta.parameters())
    hp_ids = {id(p) for p in head_params}
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if id(p) not in hp_ids], "lr": cfg["lr"]},
            {"params": head_params, "lr": cfg["lr"] * cfg["head_lr_mult"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    steps_per_epoch = min(len(dl), cfg["max_steps_per_epoch"] or len(dl))
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))
    )
    use_amp = cfg["amp"] and device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)  # bf16 needs no scaling
    crit = nn.CrossEntropyLoss()
    net = nn.DataParallel(model) if device.type == "cuda" and torch.cuda.device_count() > 1 else model

    start_epoch, best, log = 0, -1.0, []
    run_start = time.time()
    if (out / "last.pt").exists():  # resume after a crash / session timeout
        ck = torch.load(out / "last.pt", map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print(f"[{cfg['run']}] resumed at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["epochs"]):
        if cfg["head"] == "arcface":
            mw = cfg["margin_warmup_epochs"]
            model.head.set_margin(cfg["arc_m"] * min(1.0, (epoch + 1) / max(mw, 1)))
        shuffle_gen.manual_seed(cfg["seed"] * 1000 + epoch)
        net.train()
        t0, n_seen = time.time(), 0
        tot_loss = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        write_progress(out, phase="train", epoch=epoch, epochs=cfg["epochs"], step=0, steps=steps_per_epoch,
                       epoch_start=t0, run_start=run_start, start_epoch=start_epoch)
        for step, (x, y, cell, _) in enumerate(dl):
            if step >= steps_per_epoch:
                break
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y, cell = y.to(device), cell.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = net(x, cell, y)
            loss = crit(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.detach() * len(y)  # stays on the GPU: no sync every step
            n_seen += len(y)
            correct += (logits.argmax(1) == y).sum()
            if step % 20 == 0:
                write_progress(out, phase="train", epoch=epoch, epochs=cfg["epochs"], step=step + 1,
                               steps=steps_per_epoch, epoch_start=t0, run_start=run_start, start_epoch=start_epoch)
            if step % 100 == 0:
                el = time.time() - t0
                eta = el / (step + 1) * (steps_per_epoch - step - 1)
                print(f"  ep {epoch} step {step}/{steps_per_epoch} loss {loss.item():.3f}  "
                      f"elapsed {el / 60:.1f} min, epoch ETA {eta / 60:.1f} min", flush=True)
        train_time = time.time() - t0
        tot_loss, correct = tot_loss.item(), correct.item()
        row = dict(epoch=epoch, train_loss=tot_loss / max(n_seen, 1), train_acc_margin=correct / max(n_seen, 1),
                   lr=opt.param_groups[0]["lr"], epoch_time_s=train_time, img_per_s=n_seen / train_time)
        if len(va):  # quick per-epoch validation: both sites, no TTA, no post-processing
            write_progress(out, phase="validating", epoch=epoch, epochs=cfg["epochs"], step=steps_per_epoch,
                           steps=steps_per_epoch, epoch_start=t0, run_start=run_start, start_epoch=start_epoch)
            sp = predict_site_probs(model, va, src, cfg, stats, device, tta=1)
            p = well_probs(sp, "both", False)
            row["val_acc"] = float((p.argmax(1) == va.sirna.values).mean())
            row["val_loss"] = float(-np.log(p[np.arange(len(va)), va.sirna.values] + 1e-12).mean())
        log.append(row)
        print(f"[{cfg['run']}] " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        score = row.get("val_acc", epoch)
        if score >= best:
            best = score
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "log": log}, out / "last.pt")
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)

    results = {"run": cfg["run"], "description": cfg["description"], "profile": cfg["profile"],
               "backbone": cfg["backbone"], "cell_types": cfg["cell_types"], "img_size": cfg["img_size"],
               "n_params_M": sum(p.numel() for p in model.parameters()) / 1e6,
               "train_wells": len(tr), "val_wells": len(va), "epochs": cfg["epochs"],
               "train_time_min": sum(r["epoch_time_s"] for r in log) / 60, "best_epoch_val_acc": best}
    if len(va):
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["model"])
        write_progress(out, phase="final evaluation (2 sites x 8 TTA)", epoch=cfg["epochs"] - 1, epochs=cfg["epochs"],
                       step=steps_per_epoch, steps=steps_per_epoch, epoch_start=time.time(), run_start=run_start, start_epoch=start_epoch)
        metrics, per = evaluate(model, va, src, cfg, stats, device, groups, tta=eval_tta)
        results.update(metrics)
        per.to_csv(out / "val_predictions.csv", index=False)
    json.dump(results, open(out / "results.json", "w"), indent=2)
    write_progress(out, phase="done", epoch=cfg["epochs"] - 1, epochs=cfg["epochs"], step=steps_per_epoch,
                   steps=steps_per_epoch, epoch_start=time.time(), run_start=run_start, start_epoch=start_epoch)
    (out / "last.pt").unlink(missing_ok=True)  # keep disk usage down; best.pt is kept
    print(json.dumps(results, indent=2))
    return results
