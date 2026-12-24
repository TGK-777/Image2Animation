"""The fixed synthetic test: 3D characters that no training ever saw, each with the true answers.

  python Code/synth3d/test_set.py --n 40

Per character in .work/data/test3d/<name>/: front.png (the only thing the system gets), side.png and front_open.png (true
open poses), <motion>_<view>.png (12 true frames of a recorded motion, side by side) and truth.json (joints of everything).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("synth3d", "motion", "pipeline")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import character as C  # noqa: E402
import library  # noqa: E402
import looks  # noqa: E402
import pairs as PR  # noqa: E402

OUT = ROOT / ".work" / "data" / "test3d"
MOTIONS = {"walk": "side", "run": "side", "jump": "side", "wave": "front", "march": "side"}
FRAMES = 12
STYLES = ("toon", "ink", "soft", "poster")


def rgba(p):
    return np.dstack([p["rgb"], p["alpha"] * 255]).round().clip(0, 255).astype(np.uint8)


def write(path, im):
    cv2.imwrite(str(path), im[..., [2, 1, 0, 3]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    motions, _ = library.load()
    chars = PR.files("test")
    order = np.random.default_rng(11).permutation(len(chars))
    names = []
    for k in order:
        if len(names) == a.n:
            break
        path = chars[k]
        rng = np.random.default_rng([11, k])
        try:
            ch = C.load(path)
            if "CC0" not in ch.licence.upper():
                continue
            bodies = {"front": (PR.standing(rng), 0.0), "side": (library.open_pose("side"), 90.0), "front_open": (library.open_pose("front"), 0.0)}
            for m, view in MOTIONS.items():
                x = motions[m]
                for i in range(FRAMES):
                    bodies[f"{m}/{i}"] = (x[int(i * len(x) / FRAMES)], 90.0 if view == "side" else 0.0)
            views = {n: PR.view_of(ch, b, yaw, 1) for n, (b, yaw) in bodies.items()}
            wide = max(v[4] - v[3] for v in views.values())
            tall = max(v[5] for v in views.values())
            scale = min(520.0, (PR.SIZE[0] - 20) / wide, (PR.GROUND - 100) / tall)
            lift = {m: _air(motions[m]) for m in MOTIONS}
            drawn = {}
            for n, v in views.items():
                up = 0.0
                if "/" in n:
                    m, i = n.split("/")
                    leg = np.linalg.norm(ch.rest[ch.bone["leftUpperLeg"]] - ch.rest[ch.bone["leftFoot"]]) * scale
                    up = lift[m][int(int(i) * len(motions[m]) / FRAMES)] * leg
                hips = v[2]["pelvis"] @ np.array([np.sin(np.radians(bodies[n][1])), 0, np.cos(np.radians(bodies[n][1]))])
                centre = PR.SIZE[0] / 2 - ((v[3] + v[4]) / 2 if "/" not in n else hips) * scale
                drawn[n] = C.draw(ch, v[0], v[1], v[2], bodies[n][1], PR.SIZE, scale, PR.GROUND - up, centre)
        except (ValueError, KeyError, IndexError, np.linalg.LinAlgError) as e:
            print("left out", path.name, type(e).__name__, e)
            continue
        st = looks.sample(rng) | {"kind": STYLES[len(names) % len(STYLES)], "hue": 0.0, "sat": 1.0, "gain": 1.0, "blur": 0.0, "wobble": 1.0}
        colours = looks.palette([drawn["front"], drawn["side"]], 10, 3)
        pics = {n: looks.paint(d, st, colours, rng) for n, d in drawn.items()}
        name = f"{path.parent.name}_{path.stem}"
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        for n in ("front", "side", "front_open"):
            write(d / f"{n}.png", rgba(pics[n]))
            cv2.imwrite(str(d / f"{n}_parts.png"), pics[n]["parts"])
        for m in MOTIONS:
            write(d / f"{m}_{MOTIONS[m]}.png", np.hstack([rgba(pics[f"{m}/{i}"]) for i in range(FRAMES)]))
        (d / "truth.json").write_text(json.dumps({"character": name, "licence": ch.licence, "style": st["kind"], "scale": scale, "motions": MOTIONS,
                                                  "frames": FRAMES, "joints": {n: {k: [round(float(c), 2) for c in p] for k, p in v["kp"].items()}
                                                                               for n, v in drawn.items()}}))
        names.append(name)
    (OUT / "list.json").write_text(json.dumps(names, indent=1))
    print(len(names), "characters")


def _air(motion):
    """How high above the floor the lower foot is, in leg lengths."""
    import retarget
    from bvh import J
    low = []
    for s in "lr":
        for j in ("ank", "toe"):
            y = motion[:, J[f"{s}_{j}"], 1]
            low.append(y - np.percentile(y, 5))
    return np.maximum(np.min(low, 0) - 0.06, 0)


if __name__ == "__main__":
    main()
