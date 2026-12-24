"""Cut named, looping motions out of recorded clips and keep them in one small file (motions.npz, in git).

  python Code/motion/library.py            rebuild motions.npz from .work/data/motion (Code/data/fetch.py motion)

A motion is an array (frames, 20 joints, 3): forward, up, left, in leg lengths, 30 frames per second.
"cycle": the best single repeat is searched for in the clip. "once": a fixed piece that starts and ends standing.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bvh  # noqa: E402
from bvh import J  # noqa: E402

RAW = HERE.parents[1] / ".work" / "data" / "motion"
FILE = HERE / "motions.npz"

# name: (clip, kind, allowed frames or None, (shortest, longest) cycle in seconds or None, words for the picker)
CMU = {
    "walk": ("07_01", "cycle", None, (0.8, 1.4), "a person walking"),
    "run": ("09_01", "cycle", None, (0.5, 0.9), "a person running fast"),
    "jump": ("118_05", "once", (30, 116), None, "a person jumping up"),
    "wave": ("141_16", "once", (0, 74), None, "a friendly person waving hello"),
    "punch": ("144_20", "once", (60, 100), None, "a fighter punching"),
    "dance": ("141_12", "cycle", (30, 125), (0.8, 3.0), "a person dancing"),
    "macarena": ("143_35", "once", (18, 285), None, "a person dancing"),
    "chicken_dance": ("143_34", "cycle", (15, 170), (0.8, 5.0), "a silly dance"),
    "jumping_jacks": ("22_16", "cycle", None, (0.8, 2.2), "a person doing jumping jacks"),
    "zombie": ("104_41", "cycle", (75, 320), (1.0, 3.2), "a zombie with stretched arms"),
    "sneak": ("120_08", "cycle", (55, 250), (1.0, 3.6), "a sneaking thief or ninja"),
    "march": ("138_01", "cycle", (45, 180), (0.9, 2.2), "a marching soldier"),
    "macho": ("91_33", "cycle", (60, 600), (0.9, 2.4), "a strong tough man"),
    "sad": ("91_13", "cycle", (60, 660), (0.9, 2.4), "a sad tired person"),
    "happy": ("142_08", "cycle", (60, 700), (0.8, 2.0), "a happy cheerful person"),
    "chicken": ("137_08", "cycle", (60, 420), (0.8, 3.0), "a chicken"),
}


def find_cycle(pos: np.ndarray, shortest: float, longest: float, fps=30, turn=None, speed=None):
    """(start, length) of the piece that repeats best: its end meets its start in pose and in movement."""
    X = pos[:, [J[n] for n in bvh.JOINTS if n != "top"]].reshape(len(pos), -1)
    V = np.gradient(X, axis=0) * fps * 0.15
    best = None
    for n in range(int(shortest * fps), min(int(longest * fps), len(pos) - 2) + 1):
        i = np.arange(0, len(pos) - n)
        cost = np.linalg.norm(X[i + n] - X[i], axis=1) + np.linalg.norm(V[i + n] - V[i], axis=1)
        # A cycle must hold two steps, not half of one: the feet have to change places.
        gap = pos[:, J["l_ank"], 0] - pos[:, J["r_ank"], 0]
        swing = np.array([min(gap[a:a + n].max(), -gap[a:a + n].min()) for a in i])
        cost = cost / np.maximum(swing, 0.05) ** 0.5
        if turn is not None:
            cost += 0.8 * np.array([np.abs(turn[a:a + n]).mean() for a in i])
        if speed is not None:
            cost += 0.5 * np.array([speed[a:a + n].std() for a in i])
        k = int(cost.argmin())
        if best is None or cost[k] < best[0]:
            best = (float(cost[k]), k, n)
    return best[1], best[2], best[0]


def close(piece: np.ndarray) -> np.ndarray:
    """Drop the last frame (it equals the first) and spread the leftover difference over the whole piece."""
    n = len(piece) - 1
    t = np.arange(n)[:, None, None] / n
    return piece[:-1] - t * (piece[-1] - piece[0])


def cut(name: str):
    clip, kind, frames, limits, _ = CMU[name]
    c = bvh.load(RAW / "cmu" / f"{clip}.bvh")
    a, b = frames or (0, len(c["pos"]) - 1)
    pos, turn, speed = c["pos"][a:b + 1], c["turn"][a:b + 1], c["speed"][a:b + 1]
    if kind == "cycle":
        moving = np.median(np.abs(speed)) > 0.25
        i, n, cost = find_cycle(pos, *limits, turn=turn, speed=speed if moving else None)
        pos, speed = pos[i:i + n + 1], speed[i:i + n + 1]
        note = f"frames {a + i}-{a + i + n}, seam {cost:.2f}"
    else:
        note = f"frames {a}-{b}"
    return close(pos), float(np.mean(speed)), note


def build():
    out, info = {}, {}
    for name in CMU:
        out[name], speed, note = cut(name)
        info[name] = {"clip": "CMU " + CMU[name][0], "kind": CMU[name][1], "speed": round(speed, 3),
                      "words": CMU[name][4], "frames": len(out[name])}
        print(f"{name:14s} {len(out[name]) / 30:.2f} s  speed {speed:.2f}  {note}")
    np.savez_compressed(FILE, info=json.dumps(info), **{k: v.astype(np.float32).round(4) for k, v in out.items()})


def load() -> tuple[dict, dict]:
    with np.load(FILE) as z:
        info = json.loads(str(z["info"]))
        return {k: z[k].astype(float) for k in info}, info


if __name__ == "__main__":
    build()
