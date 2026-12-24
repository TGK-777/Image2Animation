"""Train the body-part network on 3D characters, where the right part of every pixel is known.

  python Code/train/part_net.py train --name parts1 --epochs 4
  python Code/train/part_net.py test  --name parts1          held-out characters, against the rule without training
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".work" / "cache" / "torch"))
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("pipeline", "synth3d", "motion")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import looks  # noqa: E402
import skeleton_map  # noqa: E402

# torch is imported inside train() and test() only: the helper processes that prepare the pictures do not need it, and on
# Windows every process that loads it takes about 4 GB of memory.
PAIRS, RUNS = ROOT / ".work" / "data" / "pairs", ROOT / ".work" / "runs"
NAMES = ("torso", "head", "uarm_l", "farm_l", "uarm_r", "farm_r", "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r")


def rows(split):
    out = []
    for x in open(PAIRS / split / "labels.jsonl", encoding="utf-8"):
        r = json.loads(x)
        out += [(split, r["id"], k, r[f"{k}_kp"], r["view"]) for k in ("src", "tgt")]
    return out


def turned(kp: dict, rng, upper: float, lower: float) -> dict:
    """The same skeleton with every arm and leg turned by some degrees: a drawing model does not hit the asked pose exactly."""
    out = {k: np.array(v, float) for k, v in kp.items()}
    for s in "lr":
        for chain in (("sho", "elb", "wri"), ("hip", "knee", "ank", "toe")):
            j = [f"{s}_{c}" for c in chain]
            for i, amount in ((0, upper), (1, lower)):
                a = np.radians(rng.normal(0, amount))
                turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                for k in j[i + 1:]:
                    out[k] = out[j[i]] + turn @ (out[k] - out[j[i]])
    return out


def item(job) -> tuple:
    """(picture and skeleton picture, 6 channels uint8; label map). With train=True: disturbed the way real input is."""
    (split, n, kind, kp, _), train = job
    cv2.setNumThreads(1)
    d = PAIRS / split
    rgb = cv2.imread(str(d / f"{n:06d}_{kind}.png"))[..., ::-1].astype(np.float32)
    lab = cv2.imread(str(d / f"{n:06d}_{kind}_parts.png"), 0)
    H, W = lab.shape
    kp = {k: np.array(v, float) for k, v in kp.items()}
    if train:
        rng = np.random.default_rng()
        tall = max(np.ptp(np.nonzero(lab)[0]), 50) if lab.any() else 300
        # The skeleton will come from a joint finder, which is never exact.
        err = rng.choice([0.003, 0.010, 0.022]) * tall
        kp = {k: v + rng.normal(0, err, 2) for k, v in kp.items()}
        if rng.random() < 0.45:  # so the picture says where a limb is, and the skeleton only which limb it is
            kp = turned(kp, rng, 11, 8)
        if rng.random() < 0.12:
            k = rng.choice(["l_elb", "r_elb", "l_wri", "r_wri", "l_knee", "r_knee", "l_ank", "r_ank"])
            kp[k] = kp[k] + rng.normal(0, 0.06 * tall, 2)
        back = np.array(looks.KEYS[rng.integers(len(looks.KEYS))], np.float32) if rng.random() < 0.6 else rng.uniform(0, 255, 3).astype(np.float32)
        rgb = np.where((lab == 0)[..., None], back, rgb)
        rgb = (rgb - 128) * rng.uniform(0.75, 1.25) + 128 + rng.uniform(-22, 22, 3).astype(np.float32)
        if rng.random() < 0.25:
            rgb = cv2.GaussianBlur(rgb, (0, 0), rng.uniform(0.4, 1.6))
        if rng.random() < 0.25:
            rgb = rgb + rng.normal(0, rng.uniform(2, 14), rgb.shape).astype(np.float32)
        rgb = rgb.clip(0, 255)
    rgb, sk = np.ascontiguousarray(rgb).round().astype(np.uint8), skeleton_map.draw(kp, (W, H))
    if train:  # other sizes and places
        s, t = rng.uniform(0.7, 1.12), rng.uniform(-0.08, 0.08, 2) * (W, H)
        A = np.array([[s, 0, (1 - s) * W / 2 + t[0]], [0, s, (1 - s) * H / 2 + t[1]]], np.float32)
        rgb = cv2.warpAffine(rgb, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=[float(v) for v in rgb[2, 2]])
        sk = cv2.warpAffine(sk, A, (W, H), flags=cv2.INTER_LINEAR)
        lab = cv2.warpAffine(lab, A, (W, H), flags=cv2.INTER_NEAREST)
    return np.dstack([rgb, sk]), lab


def batches(items, size, epochs, workers, start=0):
    """Prepared batches of all epochs, in a new random order every epoch, from batch number `start` on. At most a few wait in memory."""
    order = [i for e in range(epochs) for i in np.random.default_rng(e).permutation(len(items))[: len(items) // size * size]][start * size:]
    room, over = threading.Semaphore(6 * size), []

    def jobs():
        for i in order:
            room.acquire()
            if over:
                return
            yield items[i], True

    with mp.get_context("spawn").Pool(workers) as pool:
        try:
            x, y = [], []
            for a, b in pool.imap_unordered(item, jobs()):
                room.release()
                x.append(a), y.append(b)
                if len(x) == size:
                    yield np.stack(x), np.stack(y)
                    x, y = [], []
        finally:  # also after an error in the training: the thread that hands out work must not wait for ever
            over.append(True)
            room.release()


def overlap_loss(p, y):
    """1 - the mean overlap (Dice) of the 12 body parts. p: (B, C, H, W) numbers of the network; y: (B, H, W) the true parts."""
    import torch
    q, y = p.softmax(1), y.flatten()
    right = torch.zeros(p.shape[1], device=p.device).index_add(0, y, q.gather(1, y.view(len(p), 1, *p.shape[2:])).flatten())
    size = torch.bincount(y, minlength=p.shape[1]).float()
    return 1 - ((2 * right + 1) / (q.sum((0, 2, 3)) + size + 1))[1:].mean()


def train(a):
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.nn.functional as F
    import part_model as M
    if a.cap:  # beside other jobs on the card: stop with an error rather than take their room
        torch.cuda.set_per_process_memory_fraction(a.cap * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    data = rows("train")
    each = len(data) // a.batch
    net = M.PartNet(pretrained=True).cuda().to(memory_format=torch.channels_last)
    if a.cap:
        net.save_memory()
    total = a.epochs * each
    opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=total, pct_start=0.08)
    weight = torch.ones(M.CLASSES).cuda()
    weight[0] = 0.3
    log, t0, n = open(run / "log.jsonl", "a"), time.time(), 0
    last, pause = run / "last.pt", run / "pause"
    if last.exists():
        s = torch.load(last, map_location="cuda")
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), sched.load_state_dict(s["sched"])
        n = s["step"]
        print("continuing from step", n, flush=True)
    print(f"{len(data)} pictures, {total} steps", flush=True)

    def learn(x, y):
        opt.zero_grad(set_to_none=True)
        x = torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float().div_(255).to(memory_format=torch.channels_last)
        y = torch.from_numpy(y).cuda().long()
        with torch.autocast("cuda", torch.bfloat16):
            p = net(x)
        p = p.float()
        ce = F.cross_entropy(p, y, weight=weight, label_smoothing=0.02)
        loss = ce + 0.5 * overlap_loss(p, y)
        loss.backward()
        return loss.detach(), ce.detach()

    for x, y in batches(data, a.batch, a.epochs, a.workers, n):
        done = None
        try:
            done = learn(x, y)
        except torch.OutOfMemoryError:
            pass  # what the failed step holds is only let go after this block
        if done is None:  # under a tight limit the free room can be in pieces: give it all back and do the step again
            print("tidying the card's memory at step", n, flush=True)
            opt.zero_grad(set_to_none=True), gc.collect(), torch.cuda.empty_cache()
            done = learn(x, y)
        loss, ce = done
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), sched.step()
        n += 1
        if n % 50 == 0:
            r = {"step": n, "of": total, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4), "minutes": round((time.time() - t0) / 60, 1),
                 "card_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1)}
            log.write(json.dumps(r) + "\n"), log.flush(), print(r, flush=True)
        if n % each == 0:
            torch.save({"net": net.state_dict(), "epoch": n // each, "pictures": len(data)}, run / "best.pt")
        asked = n % 25 == 0 and pause.exists()
        if (n % 250 == 0 or asked) and n < total:
            torch.save({"step": n, "net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
        if asked:
            print("asked to pause at step", n, flush=True)
            sys.exit(0)
    print("finished", flush=True)


def test(a):
    import part_model as M
    import parts as RULE
    net = M.load(RUNS / a.name / "best.pt")
    items = rows("test")[: a.n]
    inter, union = np.zeros((3, 2, 13)), np.zeros((3, 2, 13))
    rng = np.random.default_rng(11)
    for one in items:
        split, n, kind, kp, view = one
        x, y = item((one, False))
        rgb, sk = np.ascontiguousarray(x[..., :3]), np.ascontiguousarray(x[..., 3:])
        view = 0 if kind == "src" or view == "front" else 1
        ours = M.predict(net, rgb, sk, y > 0)
        rule = RULE.from_skeleton(np.dstack([rgb, (y > 0).astype(np.uint8) * 255]), (y > 0).astype(np.uint8), {k: np.array(v) for k, v in kp.items()})
        off = M.predict(net, rgb, skeleton_map.draw(turned({k: np.array(v, float) for k, v in kp.items()}, rng, 11, 8), y.shape[::-1]), y > 0)
        for m, p in enumerate((rule, ours, off)):
            for c in range(1, 13):
                inter[m, view, c] += ((p == c) & (y == c)).sum()
                union[m, view, c] += ((p == c) | (y == c)).sum()
    iou = inter / np.maximum(union, 1)
    out = {"pictures": len(items), "split": "characters never seen in training",
           **{f"{who}_{v}": {"mean_iou": round(float(iou[m, k, 1:].mean()), 4), **{NAMES[c - 1]: round(float(iou[m, k, c]), 3) for c in range(1, 13)}}
              for m, who in enumerate(("rule_without_training", "network", "network_limbs_11_degrees_off")) for k, v in enumerate(("front", "side"))}}
    f = ROOT / "Results" / "parts" / f"{a.name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["train", "test"])
    ap.add_argument("--name", default="parts1")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cap", type=float, default=0, help="never take more than this many GB of the card")
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    {"train": train, "test": test}[a.job](a)
