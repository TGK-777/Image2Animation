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

# name: (clip, kind, allowed frames or None, (shortest, longest) cycle in seconds or None, words for people)
CMU = {
    "walk": ("07_01", "cycle", None, (0.8, 1.4), "walking"),
    "run": ("09_01", "cycle", None, (0.5, 0.9), "running fast"),
    "jump": ("118_05", "once", (30, 116), None, "a big jump"),
    "wave": ("141_16", "once", (0, 74), None, "waving hello"),
    "punch": ("144_20", "once", (60, 100), None, "boxing"),
    "dance": ("141_12", "cycle", (30, 125), (0.8, 3.0), "dancing the twist"),
    "macarena": ("143_35", "once", (18, 285), None, "dancing the Macarena"),
    "chicken_dance": ("143_34", "cycle", (15, 170), (0.8, 5.0), "the chicken dance"),
    "jumping_jacks": ("22_16", "cycle", None, (0.8, 2.2), "jumping jacks"),
    "sneak": ("120_08", "cycle", (55, 250), (1.0, 3.6), "sneaking"),
    "macho": ("91_33", "cycle", (60, 600), (0.9, 2.4), "walking like a tough man"),
}
# One actor walking in many ways (100STYLE): name -> (recording, words for people). The best repeat is searched for.
STYLE = {
    "old": ("Old_FW", "walking like an old person"), "cane": ("WalkingStickRight_FW", "walking with a stick"),
    "zombie": ("Zombie_FW", "walking like a zombie"), "robot": ("Robot_FW", "walking like a robot"),
    "dinosaur": ("Dinosaur_FW", "walking like a dinosaur"), "penguin": ("Penguin_FW", "walking like a penguin"),
    "cat": ("Cat_FW", "walking like a cat"), "chicken": ("Chicken_FW", "walking like a chicken"),
    "superman": ("Superman_FW", "walking like a flying hero"), "monk": ("Monk_FW", "walking like a monk"),
    "heavy": ("Heavyset_FW", "a heavy walk"), "march": ("March_FW", "marching"), "proud": ("Proud_FW", "a proud walk"),
    "strut": ("Strutting_FW", "strutting"), "sad": ("Depressed_FW", "a sad walk"), "happy": ("Elated_FW", "a joyful walk"),
    "drunk": ("Drunk_FW", "swaying"), "tiptoe": ("Tiptoe_FW", "walking on tiptoe"), "skip": ("Skip_FW", "skipping"),
    "high_knees": ("HighKnees_FW", "walking with high knees"), "big_steps": ("BigSteps_FW", "taking big steps"),
    "fairy": ("FairySteps_FW", "small light steps"), "angry": ("Angry_FW", "an angry walk"), "stiff": ("Stiff_FW", "a stiff walk"),
    "crouch": ("Crouched_FW", "walking crouched"), "gorilla": ("BeatChest_FW", "beating the chest"),
    "flap": ("Flapping_FW", "flapping the arms"), "aeroplane": ("Aeroplane_FW", "arms out like an aeroplane"),
    "roadrunner": ("Roadrunner_FW", "quick small steps"), "pockets": ("HandsInPockets_FW", "hands in the pockets"),
    "bouncy": ("BouncyLeft_FW", "a bouncy walk"), "wiggle": ("WiggleHips_FW", "wiggling the hips"),
    "rushed": ("Rushed_FW", "in a hurry"), "limp": ("LimpLeft_FW", "limping"), "dark": ("InTheDark_FW", "feeling the way in the dark"),
    "teapot": ("Teapot_FW", "a silly teapot walk"), "graceful": ("GracefulArms_FW", "graceful arms"), "wild": ("WildArms_FW", "wild arms"),
    "jog": ("Neutral_FR", "jogging"), "hero_run": ("Superman_FR", "running like a flying hero"),
}
# For a character with one leg: the actor holds the right leg up and hops on the left one.
ONE_LEG = {"hop": ("LeftHop_FW", "hopping on one leg"), "hop_fast": ("LeftHop_FR", "hopping fast on one leg")}
IDLE = {"idle": ("Neutral_ID", "standing and breathing")}
ALL = STYLE | ONE_LEG | IDLE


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


def cut_cmu(name: str):
    clip, kind, frames, limits, words = CMU[name]
    c = bvh.load(RAW / "cmu" / f"{clip}.bvh")
    a, b = frames or (0, len(c["pos"]) - 1)
    pos, turn, speed = c["pos"][a:b + 1], c["turn"][a:b + 1], c["speed"][a:b + 1]
    seam = None
    if kind == "cycle":
        moving = np.median(np.abs(speed)) > 0.25
        i, n, seam = find_cycle(pos, *limits, turn=turn, speed=speed if moving else None)
        pos, speed, a = pos[i:i + n + 1], speed[i:i + n + 1], a + i
    return close(pos), {"clip": f"CMU {clip}", "kind": kind, "speed": float(np.mean(speed)), "words": words, "start": a, "seam": seam}


def cut_style(name: str):
    clip, words = ALL[name]
    c = bvh.load(RAW / "100style" / f"{clip}.bvh")
    keep = slice(300, len(c["pos"]) - 90)  # the recording starts and ends with a T-pose
    pos, turn, speed = c["pos"][keep], c["turn"][keep], c["speed"][keep]
    if name in IDLE:
        i, n, seam = _still(pos, 60, 130)
    else:
        slow = 3.0 * (np.convolve(speed, np.ones(45) / 45, "same") < 0.5 * np.median(speed))  # standing pieces are not walking
        i, n, seam = find_cycle(pos, *((0.45, 0.95) if clip.endswith("FR") else (0.75, 2.6)), turn=np.abs(turn) + slow, speed=speed)
    x = close(pos[i:i + n + 1])
    return x, {"clip": f"100STYLE {clip}", "kind": "cycle", "speed": float(speed[i:i + n].mean()), "words": words, "start": 300 + i, "seam": seam}


def _still(pos, shortest, longest):
    """A piece of standing that ends as it began."""
    X = pos.reshape(len(pos), -1)
    best = min(((np.linalg.norm(X[i + n] - X[i]) + 0.5 * np.linalg.norm(X[i:i + n].std(0)), i, n)
                for n in range(shortest, longest, 10) for i in range(0, len(X) - n, 5)), key=lambda t: t[0])
    return best[1], best[2], float(best[0])


def build():
    out, info = {}, {}
    for name in [*CMU, *ALL]:
        if name not in CMU and not (RAW / "100style" / f"{ALL[name][0]}.bvh").exists():
            print("not downloaded:", name)
            continue
        out[name], i = cut_cmu(name) if name in CMU else cut_style(name)
        info[name] = i | {"speed": round(i["speed"], 3), "seam": None if i["seam"] is None else round(i["seam"], 2), "frames": len(out[name])}
        print(f"{name:14s} {len(out[name]) / 30:.2f} s  speed {i['speed']:.2f}  from frame {i['start']}  seam {info[name]['seam']}  {i['clip']}", flush=True)
    np.savez_compressed(FILE, info=json.dumps(info), **{k: v.astype(np.float32).round(4) for k, v in out.items()})


def load() -> tuple[dict, dict]:
    with np.load(FILE) as z:
        info = json.loads(str(z["info"]))
        return {k: z[k].astype(float) for k in info}, info


def _dir(swing, out, left):
    s, o = np.radians(swing), np.radians(out)
    return np.array([np.sin(s) * np.cos(o), -np.cos(s) * np.cos(o), (1 if left else -1) * np.sin(o)])


def person(lean=0.0, twist=0.0, arms=((0, 10, 5), (0, 10, 5)), legs=((0, 3, 0), (0, 3, 0)), nod=0.0, toe_out=8.0,
           foot=(0.0, 0.0)) -> np.ndarray:
    """A posed body from angles in degrees. arms, legs: (left, right), each (forward swing, sideways, bend)."""
    p = np.zeros((len(bvh.JOINTS), 3))
    up = np.array([np.sin(np.radians(lean)), np.cos(np.radians(lean)), 0])
    side = np.array([-np.sin(np.radians(twist)), 0, np.cos(np.radians(twist))])
    p[J["pelvis"]] = (0, 1, 0)
    p[J["neck"]] = p[J["pelvis"]] + 0.62 * up
    p[J["head"]] = p[J["neck"]] + 0.14 * up
    n = np.radians(lean * 0.4 - nod)
    p[J["top"]] = p[J["head"]] + 0.22 * np.array([np.sin(n), np.cos(n), 0])
    for i, s in enumerate(("l_", "r_")):
        sgn = 1 if i == 0 else -1
        p[J[s + "sho"]] = p[J["neck"]] + sgn * 0.21 * side
        sw, out, bend = arms[i]
        p[J[s + "elb"]] = p[J[s + "sho"]] + 0.33 * _dir(sw, out, i == 0)
        p[J[s + "wri"]] = p[J[s + "elb"]] + 0.28 * _dir(sw + bend, out * 0.8, i == 0)
        p[J[s + "hand"]] = p[J[s + "wri"]] + 0.1 * _dir(sw + bend, out * 0.8, i == 0)
        p[J[s + "hip"]] = p[J["pelvis"]] + sgn * 0.11 * np.array([0, 0, 1.0])
        sw, out, bend = legs[i]
        p[J[s + "knee"]] = p[J[s + "hip"]] + 0.5 * _dir(sw, out, i == 0)
        p[J[s + "ank"]] = p[J[s + "knee"]] + 0.5 * _dir(sw - bend, out, i == 0)
        t, pitch = np.radians(toe_out), np.radians(foot[i])
        p[J[s + "toe"]] = p[J[s + "ank"]] + 0.24 * np.array([np.cos(t) * np.cos(pitch), np.sin(pitch), sgn * np.sin(t)])
    return p


OPEN = {"side": dict(lean=2.0, arms=((38, 3, 8), (-38, 3, 8)), legs=((-20, 1, 4), (20, 1, 2)), toe_out=0.0),
        "front": dict(arms=((0, 42, 3), (0, 42, 3)), legs=((0, 9, 0), (0, 9, 0)), toe_out=10.0)}


def open_pose(view: str, rng=None) -> np.ndarray:
    """Arms and legs apart, nothing hidden: the best picture to cut a puppet from. rng: a little different each time."""
    k = OPEN[view]
    if rng is None:
        return person(**k)
    j = lambda t: tuple(v + rng.normal(0, 4) for v in t[:2]) + (max(0, t[2] + rng.normal(0, 4)),)
    return person(**{**k, "lean": k.get("lean", 0) + rng.normal(0, 2), "arms": tuple(map(j, k["arms"])), "legs": tuple(map(j, k["legs"]))})


if __name__ == "__main__":
    print(__doc__) if {"-h", "--help"} & set(sys.argv) else build()
