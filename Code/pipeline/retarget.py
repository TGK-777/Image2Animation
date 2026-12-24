"""Put a recorded motion on a particular character: the angles come from the recording, the lengths from the character.

The character is a skeleton in picture pixels (y grows downward): a dict of the joints in NAMES.
Views:
  side    the character is seen from the side and faces right
  front   the character faces us and the motion is seen from the front
  mixed   the character faces us, but legs (and arms, if they swing that way) are seen from the side. A drawing that has
          no side view can walk like this (idea: Smith et al. 2023, "twisted perspective").
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "motion"))
from bvh import J  # noqa: E402

LIMBS = (("sho", "elb", "wri"), ("hip", "knee", "ank", "toe"))
NAMES = ("pelvis", "neck", "head_c", "head_top") + tuple(
    f"{s}_{j}" for s in "lr" for j in ("sho", "elb", "wri", "hip", "knee", "ank", "toe"))


def lengths(sk: dict) -> dict:
    d = lambda a, b: float(np.linalg.norm(np.asarray(sk[a]) - np.asarray(sk[b])))
    out = {"torso": d("pelvis", "neck")}
    for s in "lr":
        for chain in LIMBS:
            for a, b in zip(chain, chain[1:]):
                out[f"{s}_{b}"] = d(f"{s}_{a}", f"{s}_{b}")
    return out


def even_out(L: dict) -> dict:
    """Left and right limbs of a drawing get the same length: a drawing's own error would become a limp."""
    out = dict(L)
    for j in ("elb", "wri", "knee", "ank", "toe"):
        out[f"l_{j}"] = out[f"r_{j}"] = (L[f"l_{j}"] + L[f"r_{j}"]) / 2
    return out


def swings_sideways(motion: np.ndarray, end: str, start: str) -> bool:
    """True if this limb moves more forward-back than left-right in the recording."""
    v = np.concatenate([motion[:, J[f"{s}_{end}"]] - motion[:, J[f"{s}_{start}"]] for s in "lr"])
    left = v[:, 2] * np.repeat([1, -1], len(motion))
    return v[:, 0].std() > left.std()


def _turned(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[0] - s * v[1], s * v[0] + c * v[1]], -1)


def retarget(motion: np.ndarray, sk: dict, view: str, ground: float, foot_height: float | None = None, L: dict | None = None):
    """Positions of the character's joints for every frame: {joint: (T, 2)}; "speed": pixels per frame along the ground.

    ground: the y of the floor in the picture. foot_height: from the sole to the ankle, in pixels.
    """
    L = dict(L or lengths(sk))
    leg = (L["l_knee"] + L["l_ank"] + L["r_knee"] + L["r_ank"]) / 2
    if view == "mixed":  # a foot drawn from the front, turned to the side, must not become a ski
        for s in "lr":
            L[f"{s}_toe"] = min(L[f"{s}_toe"], 0.26 * leg)
    foot_height = 0.12 * leg if foot_height is None else foot_height
    T = len(motion)
    flat = lambda v, axis: np.stack([v[..., axis], -v[..., 1]], -1)  # picture x and y of a 3D vector
    body = 0 if view == "side" else 2
    limb_axis = {"arm": body, "leg": body}
    if view == "mixed":
        limb_axis = {"arm": 0 if swings_sideways(motion, "wri", "sho") else 2,
                     "leg": 0 if swings_sideways(motion, "ank", "hip") else 2}
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    p = lambda n: motion[:, J[n]]
    still = int(np.argmin(np.abs(p("l_ank")[:, 2] - p("r_ank")[:, 2])))  # feet together: the standing frame

    out = {}
    spine = unit(flat(unit(p("neck") - p("pelvis")), body))
    out["neck"] = spine * L["torso"]  # everything is relative to the pelvis at first
    # The head keeps most of its own direction: half of the recorded nod, a third of the body's lean.
    nod = unit(p("top") - p("head"))
    nod = np.arctan2(nod[:, body], nod[:, 1])
    lean = np.arctan2(spine[:, 0], -spine[:, 1])
    tilt = 0.5 * (nod - np.median(nod)) + 0.35 * lean
    rest_neck, rest_pelvis = np.asarray(sk["neck"]), np.asarray(sk["pelvis"])
    c, s = np.cos(tilt), np.sin(tilt)
    turn = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    for h in ("head_c", "head_top"):
        out[h] = out["neck"] + np.einsum("tij,j->ti", turn, np.asarray(sk[h]) - rest_neck)

    # Shoulders and hips: the character's own offsets, moved by how far the recorded ones move.
    torso_len = np.linalg.norm(p("neck") - p("pelvis"), axis=1).mean()
    rest_dir = unit(rest_neck - rest_pelvis)
    a = np.arctan2(spine[:, 1], spine[:, 0]) - np.arctan2(rest_dir[1], rest_dir[0])
    c, s = np.cos(a), np.sin(a)
    lean_turn = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    for side in "lr":
        for joint, root, rest_root in (("sho", "neck", rest_neck), ("hip", "pelvis", rest_pelvis)):
            middle = (p(f"l_{joint}") + p(f"r_{joint}")) / 2
            rec = flat(p(f"{side}_{joint}") - middle, body) / torso_len * L["torso"]
            own = np.asarray(sk[f"{side}_{joint}"]) - rest_root
            base = out["neck"] if root == "neck" else np.zeros((T, 2))
            out[f"{side}_{joint}"] = base + np.einsum("tij,j->ti", lean_turn if root == "neck" else np.tile(np.eye(2), (T, 1, 1)), own) \
                + 0.6 * (rec - rec.mean(0))
        for kind, chain in (("arm", LIMBS[0]), ("leg", LIMBS[1])):
            for a_, b_ in zip(chain, chain[1:]):
                d = flat(unit(p(f"{side}_{b_}") - p(f"{side}_{a_}")), limb_axis[kind])
                size = np.linalg.norm(d, axis=1, keepdims=True)
                d = d / np.maximum(size, 1e-6)
                own = unit(np.asarray(sk[f"{side}_{b_}"], float) - np.asarray(sk[f"{side}_{a_}"], float))
                if kind == "leg" and limb_axis["leg"] == 2:
                    # Seen from the front the legs keep the stance of the drawing and add the recorded change.
                    if b_ == "toe":
                        d = np.tile(own, (T, 1))
                    else:
                        d = _turned(own, np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(d[still, 1], d[still, 0]))
                size = np.maximum(size, 0.55)  # art cannot be squeezed more than that
                if b_ == "toe" and view != "side":
                    size = np.ones_like(size)
                out[f"{side}_{b_}"] = out[f"{side}_{a_}"] + d * size * L[f"{side}_{b_}"]

    # Height: the lowest foot stands on the floor whenever a recorded foot does; in a jump it leaves the floor as high,
    # for its leg length, as the recorded person did.
    low = np.max([np.maximum(out[f"{s}_ank"][:, 1] + foot_height, out[f"{s}_toe"][:, 1] + 0.25 * foot_height) for s in "lr"], 0)
    rec_low = np.min([np.minimum(p(f"{s}_ank")[:, 1] - np.percentile(p(f"{s}_ank")[:, 1], 5), p(f"{s}_toe")[:, 1]
                                 - np.percentile(p(f"{s}_toe")[:, 1], 5)) for s in "lr"], 0)
    air = np.maximum(rec_low - 0.06, 0) * leg
    pelvis = np.stack([np.full(T, rest_pelvis[0]), ground - low - air], 1)
    # Sideways sway only when we see it.
    if body == 2:
        sway = p("pelvis")[:, 2] - p("pelvis")[:, 2].mean()
        pelvis[:, 0] += sway * leg
    out = {k: v + pelvis for k, v in out.items()} | {"pelvis": pelvis}

    # Speed over the ground: how fast the foot on the floor moves back.
    foot = np.stack([out[f"{s}_ank"] for s in "lr"], 1)
    step = np.roll(foot[..., 0], -1, 0) - foot[..., 0]
    on = foot[..., 1] >= foot[..., 1].max(1, keepdims=True) - 0.02 * leg
    on &= (air < 1e-6)[:, None]
    speed = -np.median(step[on]) if on.any() else 0.0
    out["speed"] = float(speed) if limb_axis["leg"] == 0 else 0.0
    out["air"] = air
    return out
