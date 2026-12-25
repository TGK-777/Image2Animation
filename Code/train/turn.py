"""Teach FLUX.2 [klein] to draw the same character from another side and in a wanted pose (a LoRA).

  python Code/train/turn.py cache --split train       pictures -> latents, once
  python Code/train/turn.py train --name turn1 --steps 4000
  python Code/train/turn.py facts --name turn1        steps, hours, memory -> Results/turn/training.json
  python Code/train/turn.py rounding --name turn1     what is lost when the training is added into rounded weights -> Results/turn/rounding.json
  python Code/train/turn.py check --name turn1        error on held-out characters at every 500 steps -> Results/turn/heldout_loss.json
  python Code/train/turn.py look  --name turn1        pictures of held-out characters, with the 4-step model

Training pairs: Code/synth3d/pairs.py. Characters of the test split are never in the training pairs.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import sys
import threading
import time

import cv2
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("pipeline", "synth3d", "motion")]
import klein as K  # noqa: E402

PAIRS, RUNS = ROOT / ".work" / "data" / "pairs", ROOT / ".work" / "runs"
W, H = K.SIZE
h, w = H // 16, W // 16


def read(p):
    im = cv2.imread(str(p))
    if im is None:
        raise FileNotFoundError(p)
    return im[..., ::-1]


def half(m):
    return cv2.resize(m, (W // 2, H // 2), interpolation=cv2.INTER_AREA)


def labels(split):
    f = PAIRS / split / "labels.jsonl"
    return sorted((json.loads(x) for x in open(f, encoding="utf-8")), key=lambda r: r["id"])


def cache(split: str, batch: int = 4):
    d = PAIRS / split
    rows = labels(split)
    f, done_f = d / "latents.f16", d / "latents.json"
    per = 128 * (2 * h * w + (h // 2) * (w // 2))
    have = json.loads(done_f.read_text()) if done_f.exists() else {"ids": [], "view": []}
    known = set(have["ids"])
    for g, size in ((f, per * 2), (d / "latents_on.u8", h * w)):  # a run that was cut off may have left a piece at the end
        if g.exists() and g.stat().st_size != len(known) * size:
            with open(g, "r+b") as x:
                x.truncate(len(known) * size)
    rows = [r for r in rows if r["id"] not in known]
    print(f"{split}: {len(known)} already done, {len(rows)} to do", flush=True)
    vae, t0 = K.Vae(), time.time()

    def item(r):
        n = f"{r['id']:06d}"
        parts = cv2.imread(str(d / f"{n}_tgt_parts.png"), 0)
        on = cv2.resize((cv2.dilate(parts, np.ones((9, 9), np.uint8)) > 0).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA) > 25
        return read(d / f"{n}_src.png"), read(d / f"{n}_tgt.png"), half(read(d / f"{n}_map.png")), on

    with open(f, "ab") as out, open(d / "latents_on.u8", "ab") as out_on, cf.ThreadPoolExecutor(8) as ex:
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            src, tgt, pose, on = map(np.stack, zip(*ex.map(item, chunk)))
            z = [vae.encode(x).half().cpu().numpy().reshape(len(chunk), -1) for x in (src, tgt, pose)]
            block = np.concatenate(z, 1)
            assert block.shape[1] == per
            block.tofile(out), on.astype(np.uint8).tofile(out_on)
            have["ids"] += [r["id"] for r in chunk]
            have["view"] += [r["view"] for r in chunk]
            if i // batch % 100 == 99:
                out.flush(), out_on.flush()
                done_f.write_text(json.dumps(have))
            if i // batch % 100 == 0:
                print(f"{i + len(chunk)}/{len(rows)} {(i + len(chunk)) / (time.time() - t0):.1f} per second", flush=True)
    done_f.write_text(json.dumps(have))


class Data:
    def __init__(self, split):
        d = PAIRS / split
        self.meta = json.loads((d / "latents.json").read_text())
        n = len(self.meta["ids"])
        self.z = np.memmap(d / "latents.f16", np.float16, "r").reshape(n, -1)
        self.on = np.memmap(d / "latents_on.u8", np.uint8, "r").reshape(n, -1)
        self.n = n

    def get(self, idx):
        a = 128 * h * w
        z = torch.from_numpy(np.stack([self.z[i] for i in idx]).astype(np.float32))
        cut = (z[:, :a].reshape(-1, 128, h, w), z[:, a:2 * a].reshape(-1, 128, h, w), z[:, 2 * a:].reshape(-1, 128, h // 2, w // 2))
        return *cut, torch.from_numpy(np.stack([self.on[i] for i in idx]).astype(np.float32)), [self.meta["view"][i] for i in idx]


def noise_level(n, mu, g):
    """Mostly noisy pictures: that is where the shape and the pose are decided, and where the 4-step model works."""
    s = torch.sigmoid(torch.randn(n, generator=g))
    s = math.exp(mu) * s / (1 + (math.exp(mu) - 1) * s)
    u = torch.rand(n, generator=g)
    return torch.where(torch.rand(n, generator=g) < 0.15, u, s).clamp(0.005, 1.0)


def train(a):
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    if a.cap:  # a job beside others on the card: stop with an error rather than push them out
        torch.cuda.set_per_process_memory_fraction(a.cap * 1e9 / torch.cuda.get_device_properties(0).total_memory)
    text = {k: K.text_embedding(p).to("cuda") for k, p in K.PROMPTS.items()}
    data = Data(a.split)
    net = K.load_net_from_file(K.BASE) if a.file else K.load_net(K.BASE, small=a.small, stream=a.stream)
    params = K.add_lora(net, a.rank)
    named = {n: p for n, p in net.named_parameters() if n.endswith((".down", ".up"))}
    net.enable_gradient_checkpointing()
    if a.keep:
        twice, kept = net._gradient_checkpointing_func, [*net.transformer_blocks, *net.single_transformer_blocks][-a.keep:]
        net._gradient_checkpointing_func = lambda block, *x: block(*x) if any(block is k for k in kept) else twice(block, *x)
    net.train()
    ahead = K.Ahead(net) if a.file else None
    # the trained numbers, their averages and the optimizer's memory live in main memory; only a working copy is on the card
    names = list(named)
    master = [named[n].detach().cpu().clone().requires_grad_() for n in names]
    opt = torch.optim.AdamW(master, lr=a.lr, betas=(0.9, 0.99), weight_decay=1e-3)
    step, slow = 0, {n: p.detach().clone() for n, p in zip(names, master)}
    last = run / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cpu")
        step = s["step"]
        for n, p in zip(names, master):
            p.data.copy_(s["lora"][n])
            named[n].data.copy_(s["lora"][n])
        slow = dict(s["slow"])
        opt.load_state_dict(s["opt"])
        print("continuing from step", step, flush=True)
    (run / "settings.json").write_text(json.dumps({**vars(a), "pairs": data.n, "parameters": sum(p.numel() for p in params),
                                                   "prompts": K.PROMPTS}, indent=1))
    img_ids, txt_ids = K.places()
    tokens = h * w
    mu = K.shift_mu(tokens, 28)
    g = torch.Generator().manual_seed(1000 + step)
    rng = np.random.default_rng(1000 + step)
    order = []
    f = run / "log.jsonl"
    if f.exists():  # what came after the last saved state is done again
        f.write_text("".join(x + "\n" for x in f.read_text(encoding="utf-8").splitlines() if json.loads(x)["step"] <= step), encoding="utf-8")
    log = open(f, "a", encoding="utf-8")
    t0, seen, total = time.time(), 0, 0.0
    alive = [time.time()]
    threading.Thread(target=watch, args=(alive,), daemon=True).start()
    print(f"{data.n} pairs, {sum(p.numel() for p in params) / 1e6:.1f} M trained numbers, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the card", flush=True)
    while step < a.steps:
        lr = a.lr * min(1, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for q in opt.param_groups:
            q["lr"] = lr
        for _ in range(a.accumulate):
            if len(order) < a.batch:
                order = rng.permutation(data.n).tolist() + order
            idx = [order.pop() for _ in range(a.batch)]
            src, tgt, pose, on, view = data.get(idx)
            src, tgt, pose, on = (x.cuda(non_blocking=True) for x in (src, tgt, pose, on))
            x0 = K.pack(tgt)
            eps = torch.randn(x0.shape, generator=g).cuda()
            s = noise_level(len(idx), mu, g).cuda()
            xt = (1 - s[:, None, None]) * x0 + s[:, None, None] * eps
            inp = torch.cat([xt, K.pack(src), K.pack(pose)], 1).to(torch.bfloat16)
            if ahead:
                ahead.way = 1
            v = net(hidden_states=inp, timestep=s.to(torch.bfloat16), guidance=None, encoder_hidden_states=torch.cat([text[k] for k in view]),
                    txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0][:, :tokens].float()
            err = ((v - (eps - x0)) ** 2).mean(-1)
            weight = 0.25 + 0.75 * on
            loss = (err * weight).sum() / weight.sum()
            if ahead:
                ahead.way = -1
            (loss / a.accumulate).backward()
            total, seen = total + loss.item(), seen + 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for n, p in zip(names, master):
            p.grad = named[n].grad.cpu()
            named[n].grad = None
        opt.step()
        step, alive[0] = step + 1, time.time()
        keep = min(0.998, (step + 1) / (step + 10))
        with torch.no_grad():
            for n, p in zip(names, master):
                named[n].copy_(p)
                slow[n].lerp_(p, 1 - keep)
        if a.cap:
            torch.cuda.empty_cache()  # under a tight cap: no small free pieces left over from the last step
        if step <= 3:
            print(f"step {step}: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB needed, {torch.cuda.max_memory_reserved() / 1e9:.2f} GB taken", flush=True)
        if step % 25 == 0:
            rec = {"step": step, "loss": round(total / seen, 5), "lr": lr, "seconds": round(time.time() - t0, 1),
                   "card_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            log.write(json.dumps(rec) + "\n"), log.flush()
            print(rec, flush=True)
            total, seen = 0.0, 0
        short = free_commit() < a.leave
        pause = short or (run / "pause").exists()
        ready = step % a.save == 0 or step == a.steps or pause
        if ready:
            K.save_lora({n: v for n, v in slow.items()}, run / f"step{step:05d}.safetensors", {"step": step, "rank": a.rank})
        if ready or step % 50 == 0:
            torch.save({"step": step, "lora": {n: p.detach() for n, p in zip(names, master)}, "slow": slow, "opt": opt.state_dict()},
                       last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
        if pause:
            print("memory is short, saved" if short else "asked to pause", "at step", step, flush=True)
            sys.exit(75 if short else 0)
    print("finished at step", step, flush=True)


def watch(alive: list, minutes: float = 3):
    """When other programs fill the card, everything on it can stand still without an error. Then stop; the last state is saved."""
    while True:
        time.sleep(10)
        if time.time() - alive[0] > 60 * minutes:
            print(f"no step for {minutes} minutes, stopping", flush=True)
            os._exit(3)


def free_commit() -> float:
    """GB that Windows can still promise to programs. When it runs out, other programs on this computer crash."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("ram", "ram_free", "commit", "commit_free", "virt", "virt_free", "ext")]
    if not hasattr(ctypes, "windll"):
        return 1e9
    m = Status()
    m.size = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.commit_free / 1e9


def newest(name):
    return sorted((RUNS / name).glob("step*.safetensors"))[-1]


@torch.no_grad()
def check(a):
    """Does it learn or does it memorise? The same pairs and the same noise for every saved step: held-out characters against
    characters from the training pairs. Nothing is chosen with these numbers: the last step is the one that is used."""
    text = {k: K.text_embedding(p).to("cuda") for k, p in K.PROMPTS.items()}
    net = K.load_net_from_file(K.BASE) if a.file else K.load_net(K.BASE, small=a.small)
    K.add_lora(net, a.rank)
    named = {n: p for n, p in net.named_parameters() if n.endswith((".down", ".up"))}
    ahead = K.Ahead(net, ring=True) if a.file else None
    img_ids, txt_ids = K.places()
    tokens, mu = h * w, K.shift_mu(h * w, 28)
    sets, like = {}, []
    for split in ("test", "train"):
        data, rng = Data(split), np.random.default_rng(0)
        by_id = {r["id"]: (r["view"], r["pose"], r["style"]) for r in labels(split)}
        kind = [by_id[i] for i in data.meta["ids"]]
        if split == "test":
            idx = rng.choice(data.n, min(a.n, data.n), replace=False)
            like = [kind[i] for i in idx]
        else:  # for every held-out pair a training pair of the same view, pose and drawing style
            left = {k: rng.permutation([i for i, q in enumerate(kind) if q == k]).tolist() for k in set(like)}
            idx = [left[k].pop() for k in like if left[k]]
        g = torch.Generator().manual_seed(0)
        sets[split] = [(*data.get([i]), noise_level(1, mu, g), torch.randn((1, tokens, 128), generator=g)) for i in idx]
    files = {int(f.stem[4:]): f for f in (RUNS / a.name).glob("step*.safetensors")}
    steps = [0] + [s for s in sorted(files) if s % a.every == 0 or s == max(files)]
    res = {"pairs": a.n, "steps": steps, "held_out": [], "training": [], "what": "mean squared error of the predicted flow, figure counted 4 times the background"}
    for st in steps:
        lora = K.load_lora(files[st]) if st else None
        for n, p in named.items():
            p.copy_(lora[n]) if lora else p.zero_()
        for split, key in (("test", "held_out"), ("train", "training")):
            e = []
            for src, tgt, pose, on, view, sig, eps in sets[split]:
                src, tgt, pose, on, sig, eps = (x.cuda() for x in (src, tgt, pose, on, sig, eps))
                x0 = K.pack(tgt)
                xt = (1 - sig[:, None, None]) * x0 + sig[:, None, None] * eps
                if ahead:
                    ahead.way = 1
                v = net(hidden_states=torch.cat([xt, K.pack(src), K.pack(pose)], 1).to(torch.bfloat16), timestep=sig.to(torch.bfloat16), guidance=None,
                        encoder_hidden_states=text[view[0]], txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0][:, :tokens].float()
                weight = 0.25 + 0.75 * on
                e.append((((v - (eps - x0)) ** 2).mean(-1) * weight).sum().item() / weight.sum().item())
            res[key].append(round(float(np.mean(e)), 5))
        print(st, res["held_out"][-1], res["training"][-1], flush=True)
    f = ROOT / "Results" / "turn" / "heldout_loss.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))


def facts(a):
    """What the training was, read from its own log -> Results/turn/training.json."""
    run = RUNS / a.name
    s = json.loads((run / "settings.json").read_text())
    log = [json.loads(x) for x in open(run / "log.jsonl", encoding="utf-8")]
    ends = [r for r, n in zip(log, log[1:] + [None]) if n is None or n["seconds"] < r["seconds"]]  # the clock starts again in every session
    whole = sum(r["step"] - b for r, b in zip(log, [0] + [r["step"] for r in log]) if r["card_gb"] > 8)  # --keep: 16 bits; otherwise 8
    res = {"run": a.name, "steps": log[-1]["step"], "steps_with_16_bit_weights": whole, "batch": s["batch"], "accumulate": s["accumulate"], "pairs": s["pairs"], "trained_numbers": s["parameters"],
           "rank": s["rank"], "learning_rate": s["lr"], "hours": round(sum(r["seconds"] for r in ends) / 3600, 2), "sessions": len(ends),
           "card_gb": max(r["card_gb"] for r in log), "loss": [[r["step"], r["loss"]] for r in log]}
    f = ROOT / "Results" / "turn" / "training.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res))
    print({k: v for k, v in res.items() if k != "loss"})


def rounding(a):
    """How much of the training would be left if it were added into the weights, as is usual -> Results/turn/rounding.json."""
    from safetensors import safe_open
    lora = pathlib.Path(a.lora) if a.lora else newest(a.name)
    change = K.load_lora(lora)
    layers = sorted({n.rsplit(".", 1)[0] for n in change})
    where = {}
    for f in (K.FAST / "transformer").glob("*.safetensors"):
        with safe_open(f, "pt") as t:
            where |= dict.fromkeys(t.keys(), f)
    kept, wrong, size, small = {"8": 0.0, "16": 0.0}, {"8": 0.0, "16": 0.0}, 0.0, []
    looked = layers[:: max(1, len(layers) // a.n)]
    for n in looked:
        with safe_open(where[n + ".weight"], "pt") as t:
            w = t.get_tensor(n + ".weight").to(torch.bfloat16)
        d = change[n + ".up"] @ change[n + ".down"]
        rest = lambda x: (lambda q, s: q.to(torch.float32) * s.float())(*K.in_8_bits(x))
        before = rest(w)
        size += (d * d).sum().item()
        small.append((d.abs().mean() / w.float().abs().mean()).item())
        for bits, e in (("8", rest(before + d) - before), ("16", (w.float() + d).to(torch.bfloat16).float() - w.float())):
            kept[bits] += (e * d).sum().item()
            wrong[bits] += ((e - d) ** 2).sum().item()
    res = {"step": int("".join(c for c in lora.stem if c.isdigit()) or 0), "layers": len(looked), "of": len(layers),
           "change_to_weight": round(float(np.median(small)), 4),
           **{f"kept_{b}_bit": round(kept[b] / size, 3) for b in kept}, **{f"wrong_{b}_bit": round((wrong[b] / size) ** 0.5, 3) for b in wrong}}
    f = ROOT / "Results" / "turn" / "rounding.json"
    f.write_text(json.dumps(res, indent=1))
    print(res)


def look(a):
    """Front picture | skeleton | drawn by the model | true picture, for held-out characters."""
    rows = labels("test")[: a.n]
    vae = K.Vae()
    d = PAIRS / "test"
    trip = [(read(d / f"{r['id']:06d}_src.png"), read(d / f"{r['id']:06d}_map.png"), read(d / f"{r['id']:06d}_tgt.png")) for r in rows]
    src = torch.cat([vae.encode(t[0][None]) for t in trip])
    pose = torch.cat([vae.encode(half(t[1])[None]) for t in trip])
    text = {k: K.text_embedding(p) for k, p in K.PROMPTS.items()}
    net = K.load_net(K.BASE if a.base else K.FAST, small=a.small)
    if a.name != "none":
        f = pathlib.Path(a.lora) if a.lora else newest(a.name)
        print("weights", f)
        K.wear_lora(net, K.load_lora(f), a.strength)
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        z = K.sample(net, text[r["view"]], src[i:i + 1], pose[i:i + 1], K.first_noise(a.seed), steps=a.steps_draw)
        out.append(vae.decode(z)[0])
    print(f"{(time.time() - t0) / len(rows):.2f} s per picture")
    cells = [cv2.resize(np.hstack([t[0], t[1], o, t[2]]), None, fx=0.32, fy=0.32, interpolation=cv2.INTER_AREA) for t, o in zip(trip, out)]
    rows_ = [np.hstack(cells[i:i + 3]) for i in range(0, len(cells) - 2, 3)]
    f = RUNS / (a.name if a.name != "none" else "") / f"look_{'base' if a.base else 'fast'}_{a.tag}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(f), np.vstack(rows_)[..., ::-1])
    print(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["cache", "train", "facts", "rounding", "check", "look", "text"])
    ap.add_argument("--split", default="train")
    ap.add_argument("--name", default="turn1")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accumulate", type=int, default=2)
    ap.add_argument("--save", type=int, default=250)
    ap.add_argument("--small", action="store_true", help="keep the frozen weights in 8 bits (4 GB less)")
    ap.add_argument("--stream", action="store_true", help="keep the frozen weights in main memory (under 5 GB of the card, slower)")
    ap.add_argument("--file", action="store_true", help="leave the frozen weights in a file: about 4 GB of the card and no main memory for them")
    ap.add_argument("--keep", type=int, default=0, help="so many blocks keep their results on the card instead of being computed twice (about 0.5 GB each)")
    ap.add_argument("--leave", type=float, default=6, help="save and stop when Windows has less than this many GB left for all programs")
    ap.add_argument("--cap", type=float, default=0, help="never take more than this many GB of the card")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--steps_draw", type=int, default=4)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--lora")
    ap.add_argument("--tag", default="0")
    a = ap.parse_args()
    if a.job == "cache":
        cache(a.split)
    elif a.job == "text":
        for k, p in {**K.PROMPTS, "empty": ""}.items():
            print(k, tuple(K.text_embedding(p).shape))
    else:
        {"train": train, "facts": facts, "rounding": rounding, "check": check, "look": look}[a.job](a)
