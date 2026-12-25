"""From the skeleton seen in the front picture to the skeleton of the same character seen from the side.

Heights and limb lengths carry over; how far the feet, the nose and the head reach forward is not visible from the
front. A small linear rule, fitted on 3D characters (python Code/pipeline/side_skeleton.py), fills that in. How far it is off
on characters it was not fitted on: python Code/pipeline/side_skeleton.py check
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "synth3d"), str(HERE.parent / "motion")]
import retarget as RT  # noqa: E402

FILE = HERE / "side_skeleton.json"
INPUTS = ("torso", "uarm", "farm", "thigh", "shin", "head_r", "head_up", "sho_w", "hip_w", "foot_h")
OUTPUTS = ("torso", "uarm", "farm", "thigh", "shin", "head_r", "head_dx", "head_up", "nose", "toe_dx", "toe_dy")


def measure_front(sk: dict, ground: float) -> tuple[np.ndarray, float]:
    """(lengths as parts of the height, height in pixels)."""
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    tall = ground - p["head_top"][1]
    both = lambda a, b: (d(f"l_{a}", f"l_{b}"), d(f"r_{a}", f"r_{b}"))
    # An arm that points at the viewer looks shorter than it is, never longer: trust the longer one.
    v = [d("pelvis", "neck"), max(both("sho", "elb")), max(both("elb", "wri")), np.mean(both("hip", "knee")), np.mean(both("knee", "ank")),
         d("head_c", "head_top"), p["neck"][1] - p["head_c"][1], abs(p["l_sho"][0] - p["r_sho"][0]), abs(p["l_hip"][0] - p["r_hip"][0]),
         ground - max(p["l_ank"][1], p["r_ank"][1])]
    return np.array(v) / tall, tall


def measure_side(sk: dict, tall: float) -> np.ndarray:
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    m = lambda a, b: (d(f"l_{a}", f"l_{b}") + d(f"r_{a}", f"r_{b}")) / 2
    toe = (p["l_toe"] - p["l_ank"] + p["r_toe"] - p["r_ank"]) / 2
    v = [d("pelvis", "neck"), m("sho", "elb"), m("elb", "wri"), m("hip", "knee"), m("knee", "ank"), d("head_c", "head_top"),
         p["head_c"][0] - p["neck"][0], p["neck"][1] - p["head_c"][1], d("head_c", "nose"), toe[0], toe[1]]
    return np.array(v) / tall


def predict(sk: dict, ground: float) -> tuple[dict, float]:
    """An upright side skeleton facing right (joints in pixels, pelvis at 0,0) and the height of the ankle."""
    rule = json.loads(FILE.read_text())
    x, tall = measure_front(sk, ground)
    # A drawn front view shows the feet a little from above, so its ankles are high over the lowest point. Seen from the
    # side they are not: the 3D characters have 0.05 of the height there. What is too much belongs to the shin.
    extra = 0.85 * max(0.0, x[INPUTS.index("foot_h")] - 0.05)
    x[INPUTS.index("foot_h")] -= extra
    x[INPUTS.index("shin")] += extra
    lo, hi = np.array(rule["low"]), np.array(rule["high"])
    y = np.array(rule["matrix"]) @ np.r_[np.clip(x, lo, hi), 1.0]
    y = dict(zip(OUTPUTS, np.clip(y, rule["out_low"], rule["out_high"]) * tall))
    y["toe_dx"] = min(y["toe_dx"], 0.13 * tall, 0.55 * (y["thigh"] + y["shin"]))
    out = {"pelvis": np.zeros(2), "neck": np.array([0, -y["torso"]])}
    out["head_c"] = out["neck"] + [y["head_dx"], -y["head_up"]]
    out["head_top"] = out["head_c"] + [0, -y["head_r"]]
    out["nose"] = out["head_c"] + [y["nose"], 0]
    for s in "lr":
        out[f"{s}_sho"], out[f"{s}_hip"] = out["neck"].copy(), out["pelvis"].copy()
        out[f"{s}_elb"] = out[f"{s}_sho"] + [0, y["uarm"]]
        out[f"{s}_wri"] = out[f"{s}_elb"] + [0, y["farm"]]
        out[f"{s}_knee"] = out[f"{s}_hip"] + [0, y["thigh"]]
        out[f"{s}_ank"] = out[f"{s}_knee"] + [0, y["shin"]]
        out[f"{s}_toe"] = out[f"{s}_ank"] + [y["toe_dx"], y["toe_dy"]]
    return out, float(np.clip(x[-1], 0.012, 0.12) * tall)


def add_nose(pose: dict, rest: dict) -> dict:
    """The nose turns with the head."""
    a = np.asarray(rest["head_top"], float) - rest["head_c"]
    b = pose["head_top"] - pose["head_c"]
    t = np.arctan2(b[..., 1], b[..., 0]) - np.arctan2(a[1], a[0])
    n = np.asarray(rest["nose"], float) - rest["head_c"]
    pose["nose"] = pose["head_c"] + np.stack([np.cos(t) * n[0] - np.sin(t) * n[1], np.sin(t) * n[0] + np.cos(t) * n[1]], -1)
    return pose


def in_pose(rest: dict, body: np.ndarray, view: str, ground: float, foot_height: float) -> dict:
    """The skeleton in one pose, standing on the floor: joint -> (x, y)."""
    m = add_nose(RT.retarget(body[None], rest, view, ground, foot_height), rest)
    return {k: v[0] for k, v in m.items() if isinstance(v, np.ndarray) and v.ndim == 2}


def measured(split: str):
    """(front measures, side measures, characters) of all pairs in the open pose."""
    import pairs as PR
    X, Y, names = [], [], set()
    for r in map(json.loads, open(HERE.parents[1] / ".work/data/pairs" / split / "labels.jsonl", encoding="utf-8")):
        if r["view"] == "side" and r["pose"] == "open":
            x, tall = measure_front(r["src_kp"], PR.GROUND)
            X.append(x), Y.append(measure_side(r["tgt_kp"], tall)), names.add(r["character"])
    X, Y = np.array(X), np.array(Y)
    return X, Y, len(names)


def check():
    """The rule on characters it has not seen -> Results/turn/side_rule.json"""
    rule, res = json.loads(FILE.read_text()), {}
    for split, key in (("train", "fitted"), ("test", "held_out")):
        X, Y, n = measured(split)
        off = np.median(np.abs(np.c_[X, np.ones(len(X))] @ np.array(rule["matrix"]).T - Y), 0) * 100
        res[key] = {"pairs": len(X), "characters": n, "median_error_percent_of_height": dict(zip(OUTPUTS, off.round(2).tolist()))}
    (HERE.parents[1] / "Results" / "turn" / "side_rule.json").write_text(json.dumps({"fitted_on": rule["fitted_on"], **res}, indent=1))
    print(json.dumps(res, indent=1))


def fit():
    X, Y, _ = measured("train")
    A = np.c_[X, np.ones(len(X))]
    keep = np.ones(len(X), bool)
    for _ in range(5):  # leave out the few odd characters
        M = np.linalg.solve(A[keep].T @ A[keep] + 1e-3 * np.eye(A.shape[1]), A[keep].T @ Y[keep]).T
        e = np.abs(A @ M.T - Y).max(1)
        keep = e < np.percentile(e, 92)
    q = lambda v, p: np.percentile(v, p, axis=0).round(5).tolist()
    FILE.write_text(json.dumps({"inputs": INPUTS, "outputs": OUTPUTS, "matrix": M.round(5).tolist(), "low": q(X, 0.5), "high": q(X, 99.5),
                                "out_low": q(Y, 0.5), "out_high": q(Y, 99.5), "fitted_on": int(len(X))}, indent=1))
    print(len(X), "pairs; typical error, % of height:", dict(zip(OUTPUTS, (np.median(np.abs(A @ M.T - Y), 0) * 100).round(2).tolist())))


if __name__ == "__main__":
    print(__doc__) if {"-h", "--help"} & set(sys.argv) else check() if sys.argv[1:] == ["check"] else fit()
