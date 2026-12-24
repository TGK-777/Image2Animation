"""Pictures of the same 3D character from the front and from the side, with the exact joints and body parts.

  python Code/synth3d/pairs.py --split train --n 8000 --workers 8
  python Code/synth3d/pairs.py --split test --n 200

Writes .work/data/pairs/<split>/: <id>_src.png (front view), <id>_tgt.png (wanted picture), <id>_map.png (skeleton of
the wanted picture), <id>_src_parts.png, <id>_tgt_parts.png and one line per pair in labels.jsonl.
Characters of the test split are never used for training (the split goes by the file name).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
if __name__ == "__main__" or os.environ.get("PAIRS_WORKER"):
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # each worker would reserve memory for 32 threads
        os.environ.setdefault(k, "1")
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("synth3d", "motion", "pipeline")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import bvh  # noqa: E402
import character as C  # noqa: E402
import looks  # noqa: E402
import skeleton_map  # noqa: E402
from bvh import J  # noqa: E402
from library import open_pose, person  # noqa: E402

SIZE = (576, 704)
GROUND = 670
AVATARS = ROOT / ".work" / "data" / "avatars"
OUT = ROOT / ".work" / "data" / "pairs"


def is_test(path: pathlib.Path) -> bool:
    return zlib.crc32(f"{path.parent.name}/{path.stem}".encode()) % 100 < 10


def files(split: str) -> list:
    """All CC0 characters of a split."""
    return [p for p in sorted(AVATARS.glob("*/*.vrm")) if is_test(p) == (split == "test")]


def standing(rng) -> np.ndarray:
    """The way characters are usually drawn: from the front, arms a little away from the body."""
    a, b = rng.uniform(8, 60, 2) if rng.random() < 0.3 else [rng.uniform(8, 60)] * 2
    e = rng.uniform(0, 25, 2) if rng.random() < 0.6 else rng.uniform(10, 95, 2)
    f = rng.normal(0, 8, 2)
    l = rng.uniform(1, 13)
    return person(lean=rng.normal(0, 3), twist=rng.normal(0, 6), nod=rng.normal(0, 4), toe_out=rng.uniform(0, 40),
                  arms=((f[0], a, e[0]), (f[1], b, e[1])), legs=((rng.normal(0, 4), l, rng.uniform(0, 6)),
                                                                (rng.normal(0, 4), l + rng.normal(0, 2), rng.uniform(0, 6))))


def pool() -> np.ndarray:
    """Upright frames of all recorded clips, 10 per second."""
    f = OUT / "pool.npy"
    if not f.exists():
        out = []
        for p in sorted((ROOT / ".work/data/motion/cmu").glob("*.bvh")):
            x = bvh.load(p)["pos"][::3]
            up = (x[:, J["pelvis"], 1] > 0.6) & (x[:, J["neck"], 1] - x[:, J["pelvis"], 1] > 0.35)
            out.append(x[up])
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, np.concatenate(out).astype(np.float32))
    return np.load(f)


def reshape(ch: C.Character, rng, hand=False) -> C.Character:
    """The same character with other proportions: head, torso, arms and legs get their own length and thickness.

    hand: the proportions of children's drawings, with large heads and arms and legs as thin as a line."""
    u = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    head, arm_l, arm_t, leg_l, leg_t = u(0.85, 1.7), u(0.8, 1.2), u(0.8, 1.35), u(0.55, 1.2), u(0.8, 1.35)
    tor_l, tor_w, palm, foot = u(0.8, 1.2), u(0.85, 1.25), u(0.85, 1.4), u(0.85, 1.35)
    if hand:
        head, arm_l, leg_l, tor_l, tor_w = u(0.95, 2.3), u(0.6, 1.25), u(0.45, 1.25), u(0.6, 1.2), u(0.5, 1.3)
        if rng.random() < 0.6:
            arm_t = u(0.12, 0.8)
            leg_t, palm, foot = arm_t * u(0.8, 1.5), u(0.5, 1.2), u(0.5, 1.1)
    S = np.tile(np.eye(3), (len(ch.parent), 1, 1))
    at = {n: b for b, n in ch.bone.items()}
    child = {b: c for b, c, _, _ in C._LIMBS}
    torso = np.diag([tor_w, tor_l, tor_w])
    for i in ch.order:
        b, p = at.get(i), ch.parent[i]
        above = S[p] if p >= 0 else np.eye(3)
        if b in ("hips", "spine", "chest", "upperChest", "neck", "leftShoulder", "rightShoulder"):
            S[i] = torso
        elif b == "head":
            S[i] = head * np.eye(3)
        elif b in ("leftHand", "rightHand"):
            S[i] = palm * np.eye(3)
        elif b in ("leftFoot", "rightFoot"):
            S[i] = foot * np.eye(3)
        elif b in child and child[b] in ch.bone:
            d = ch.rest[ch.bone[child[b]]] - ch.rest[i]
            d = d / max(np.linalg.norm(d), 1e-9)
            l, t = (arm_l, arm_t) if "Arm" in b else (leg_l, leg_t)
            S[i] = t * (np.eye(3) - np.outer(d, d)) + l * np.outer(d, d)
        else:
            S[i] = above
    pos = ch.rest.copy()
    for i in ch.order:
        p = ch.parent[i]
        if p >= 0:
            pos[i] = pos[p] + S[p] @ (ch.rest[i] - ch.rest[p])
    V, N, inv = np.zeros_like(ch.verts), np.zeros_like(ch.verts), np.linalg.inv(S)
    for c in range(ch.joints.shape[1]):
        j, w = ch.joints[:, c], ch.weights[:, c:c + 1]
        V += w * (pos[j] + np.einsum("vab,vb->va", S[j], ch.verts - ch.rest[j]))
        N += w * np.einsum("vba,vb->va", inv[j], ch.normals)
    low, k = V[:, 1].min(), 1 / np.ptp(V[:, 1])
    shift = np.array([0, low, 0])
    out = C.Character(**{**ch.__dict__, "verts": (V - shift) * k, "rest": (pos - shift) * k,
                         "normals": N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)})
    h = ch.bone["head"]
    out.head = {"centre": (pos[h] + S[h] @ (ch.head["centre"] - ch.rest[h]) - shift) * k, "size": ch.head["size"] * head * k}
    out.toe_reach = {s: foot * k * v for s, v in ch.toe_reach.items()}
    return out


def view_of(ch, body, yaw, height, raise_px=0.0, supersample=2):
    """Pose a character, stand it on the floor and draw it."""
    V, N, kp = C.pose(ch, body, J)
    drop = np.percentile(V[:, 1], 0.05)
    V = V - [0, drop, 0]
    kp = {k: v - [0, drop, 0] for k, v in kp.items()}
    a = np.radians(yaw)
    x = V @ np.array([np.sin(a), 0, np.cos(a)])
    return V, N, kp, x.min(), x.max(), V[:, 1].max()


def render_pair(ch, src, tgt, height, rng=None, raise_px=0.0):
    """src, tgt: (body, yaw). Both pictures get the same scale and the same floor."""
    a = view_of(ch, *src, height)
    b = view_of(ch, *tgt, height)
    scale = min(height, (SIZE[0] - 26) / max(a[4] - a[3], b[4] - b[3]), (GROUND - 14) / a[5], (GROUND - raise_px - 14) / b[5])
    out = []
    for v, yaw, lift in ((a, src[1], 0.0), (b, tgt[1], raise_px)):
        room = max(0, SIZE[0] - (v[4] - v[3]) * scale - 24) / 2
        shift = 0 if rng is None else float(np.clip(rng.normal(0, 10), -room, room))
        centre = SIZE[0] / 2 - (v[3] + v[4]) / 2 * scale + shift
        out.append(C.draw(ch, v[0], v[1], v[2], yaw, SIZE, scale, GROUND - lift, centre))
    return out, scale


def worn(rgb: np.ndarray, rng) -> np.ndarray:
    """What a phone camera does to a picture: a little blur, noise and JPEG."""
    x = cv2.GaussianBlur(rgb, (0, 0), rng.uniform(0.3, 1.5)).astype(np.float32) + rng.normal(0, rng.uniform(0, 5), rgb.shape[:2])[..., None]
    ok, buf = cv2.imencode(".jpg", x.clip(0, 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 95))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]


def one(ch, rng, bodies, split="train", hand=0.0):
    """One training example: arrays and labels. hand: how often it looks drawn by hand on paper."""
    by_hand = hand > 0 and rng.random() < hand
    if rng.random() < (0.85 if by_hand else 0.65 if split == "train" else 0.3):
        ch = reshape(ch, rng, by_hand)
    src = (standing(rng), rng.normal(0, 7)) if rng.random() < 0.78 else (bodies[rng.integers(len(bodies))], rng.normal(0, 14))
    r, lift = rng.random(), 0.0
    if r < 0.45:
        tgt, view, kind = (open_pose("side", rng), 90.0), "side", "open"
    elif r < 0.80:
        tgt, view, kind = (bodies[rng.integers(len(bodies))], 90.0), "side", "motion"
    elif r < 0.90:
        tgt, view, kind = (open_pose("front", rng), 0.0), "front", "open"
    else:
        tgt, view, kind = (bodies[rng.integers(len(bodies))], 0.0), "front", "motion"
    if kind == "motion" and rng.random() < 0.25:
        lift = float(rng.uniform(5, 70))
    drawn, scale = render_pair(ch, src, tgt, float(rng.uniform(430, 612)), rng, lift)
    if min(d["alpha"].mean() for d in drawn) < 0.02:
        raise ValueError("almost empty picture")
    st = looks.sample_hand(rng) if by_hand else looks.sample(rng)
    colours = looks.palette(drawn, st["colours"], int(rng.integers(1 << 30)))
    colours = looks._recolour(colours[None], st["hue"], st["sat"], st["gain"])[0]
    pics = [looks.paint(d, st, colours, rng) for d in drawn]
    key = looks.key_colour(pics, rng)
    src = looks.on_colour(pics[0], key)
    if hand > 0 and rng.random() < 0.35:
        src = worn(src, rng)
    return {"src": src, "tgt": looks.on_colour(pics[1], key), "map": skeleton_map.draw(pics[1]["kp"], SIZE),
            "src_parts": pics[0]["parts"], "tgt_parts": pics[1]["parts"],
            "label": {"view": view, "pose": kind, "style": st["kind"], "key": list(key), "scale": round(scale, 2),
                      "src_kp": {k: [round(v, 2) for v in p] for k, p in pics[0]["kp"].items()},
                      "tgt_kp": {k: [round(v, 2) for v in p] for k, p in pics[1]["kp"].items()}}}


_cache: dict = {}


def work(job):
    split, i, path, seed, out, hand = job
    try:
        if path not in _cache:
            if len(_cache) >= 3:
                _cache.clear()
            _cache[path] = C.load(path)
        if "bodies" not in work.__dict__:
            work.bodies = pool().astype(float)
        ch = _cache[path]
        if "CC0" not in ch.licence.upper():
            return None
        e = one(ch, np.random.default_rng([seed, i]), work.bodies, split, hand)
    except Exception as err:  # a broken file must not stop the run; it is reported at the end
        return {"id": i, "error": f"{type(err).__name__}: {err}"[:150], "character": path}
    out = pathlib.Path(out)
    for k in ("src", "tgt", "map"):
        cv2.imwrite(str(out / f"{i:06d}_{k}.png"), e[k][..., ::-1])
    for k in ("src_parts", "tgt_parts"):
        cv2.imwrite(str(out / f"{i:06d}_{k}.png"), e[k])
    return {"id": i, "character": f"{pathlib.Path(path).parent.name}/{pathlib.Path(path).stem}", **e["label"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hand", type=float, default=0.0, help="share of pairs that look drawn by hand on paper")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = pathlib.Path(a.out) if a.out else OUT / a.split
    out.mkdir(parents=True, exist_ok=True)
    pool()
    chars = files(a.split)
    rng = np.random.default_rng([a.seed, a.start])
    # Equal turns for every character, in random order; neighbours share a character so that files are read once.
    turns = [chars[k] for r in range(a.n // len(chars) + 1) for k in rng.permutation(len(chars))][:a.n]
    jobs = [(a.split, a.start + i, str(p), a.seed, str(out), a.hand) for i, p in enumerate(turns)]
    t0, bad, done = time.time(), {}, 0
    print(f"{a.split}: {len(chars)} characters, {a.n} pairs", flush=True)
    with open(out / "labels.jsonl", "a", encoding="utf-8") as f:
        if a.workers <= 1:
            results = map(work, jobs)
        else:
            import multiprocessing as mp
            os.environ["PAIRS_WORKER"] = "1"
            results = mp.Pool(a.workers).imap_unordered(work, jobs, chunksize=4)
        for r in results:
            done += 1
            if r is None or "error" in r:
                k = r["error"] if r else "licence"
                bad.setdefault(k, set()).add(r["character"] if r else "")
                continue
            f.write(json.dumps(r) + "\n")
            if done % 200 == 0:
                print(f"{done}/{a.n}, {done / (time.time() - t0):.1f} per second", flush=True)
    print(f"finished {done} in {time.time() - t0:.0f} s; not made: { {k: len(v) for k, v in bad.items()} }", flush=True)


if __name__ == "__main__":
    main()
