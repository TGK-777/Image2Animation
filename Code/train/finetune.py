"""Fine-tune ViTPose-base (a Transformer) on labelled stylised characters.

  python Code/train/finetune.py --train <labels.jsonl ...> --val <labels.jsonl ...> --out <run folder> --steps 1890
Keeps the epoch with the best validation PCK@0.05. With --steps, runs on data sets of different sizes get
the same number of training steps.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common as C  # noqa: E402


def score(model, samples):
    preds = C.predict_vitpose(model, samples)
    out = {}
    for thr in (0.05, 0.1):
        hits, vis = C.pck(preds, samples, thr)
        out[f"pck@{thr}"] = round(float(hits.sum() / vis.sum()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps", type=int, help="total training steps; overrides --epochs")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = [s for f in a.train for s in C.load_jsonl(f)]
    val = [s for f in a.val for s in C.load_jsonl(f)]
    loader = torch.utils.data.DataLoader(C.Dataset(train, augment=True), batch_size=a.batch, shuffle=True,
                                         num_workers=6, drop_last=True, persistent_workers=True)
    if a.steps:
        a.epochs = max(1, round(a.steps / len(loader)))
    model = C.load_vitpose()
    # The head adapts fast; the pretrained backbone moves ten times slower.
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone")]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr / 10}, {"params": head, "lr": a.lr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 10, a.lr], total_steps=a.epochs * len(loader),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler()
    history = [{"epoch": 0, **score(model, val)}]
    print(f"train {len(train)}  val {len(val)}  before training: {history[0]}", flush=True)
    best = history[0]["pck@0.05"]
    model.save_pretrained(out / "best")  # kept if no epoch beats the starting point
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, hm, w, _, _ in loader:
            x, hm, w = x.cuda(non_blocking=True), hm.cuda(non_blocking=True), w.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(pixel_values=x).heatmaps
            loss = (((pred.float() - hm) ** 2).mean((2, 3)) * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        row = {"epoch": epoch, "loss": round(total / len(loader), 6), **score(model, val),
               "seconds": round(time.time() - t0)}
        history.append(row)
        print(row, flush=True)
        if row["pck@0.05"] > best:
            best = row["pck@0.05"]
            model.save_pretrained(out / "best")
        (out / "history.json").write_text(json.dumps({"args": vars(a), "train_samples": len(train),
                                                      "val_samples": len(val), "history": history}, indent=1))


if __name__ == "__main__":
    main()
