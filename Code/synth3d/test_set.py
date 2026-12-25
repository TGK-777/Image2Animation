"""The fixed synthetic test: 3D characters that no training ever saw, each with the true answers.

  python Code/synth3d/test_set.py
  python Code/synth3d/test_set.py --sisters      which test characters have the same body as a training character

Per character in .work/data/test3d/<name>/: front.png (the only thing the system gets), side.png and front_open.png (true
open poses), <motion>_<view>.png (12 true frames of a recorded motion, side by side) and truth.json (joints of everything).
walk_front.png is there for the old system, whose walk is seen from the front.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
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
WIDE = (896, 704)  # canvas of the motion frames; the hips are always in the middle
STYLES = ("toon", "ink", "soft", "poster")


def rgba(p):
    return np.dstack([p["rgb"], p["alpha"] * 255]).round().clip(0, 255).astype(np.uint8)


def write(path, im):
    cv2.imwrite(str(path), im[..., [2, 1, 0, 3]])


def make(job):
    k, path, only_front_walk = job
    motions, _ = library.load()
    rng = np.random.default_rng([11, zlib.crc32(path.stem.encode())])
    try:
        ch = C.load(path)
        if "CC0" not in ch.licence.upper():
            return None
        bodies = {"front": (PR.standing(rng), 0.0), "side": (library.open_pose("side"), 90.0), "front_open": (library.open_pose("front"), 0.0)}
        for m, view in MOTIONS.items():
            x = motions[m]
            for i in range(FRAMES):
                bodies[f"{m}/{i}"] = (x[int(i * len(x) / FRAMES)], 90.0 if view == "side" else 0.0)
        bodies |= {f"walk/front/{i}": (bodies[f"walk/{i}"][0], 0.0) for i in range(FRAMES)}
        views = {n: PR.view_of(ch, b, yaw, 1) for n, (b, yaw) in bodies.items()}
        across = {n: v[2]["pelvis"] @ np.array([np.sin(np.radians(bodies[n][1])), 0, np.cos(np.radians(bodies[n][1]))]) for n, v in views.items()}
        still = [v for n, v in views.items() if "/" not in n]
        reach = max(max(v[4] - across[n], across[n] - v[3]) for n, v in views.items() if n.count("/") == 1)
        scale = min(520.0, (PR.SIZE[0] - 20) / max(v[4] - v[3] for v in still), (WIDE[0] / 2 - 10) / reach, (PR.GROUND - 100) / max(v[5] for n, v in views.items() if n.count("/") < 2))
        leg = np.linalg.norm(ch.rest[ch.bone["leftUpperLeg"]] - ch.rest[ch.bone["leftFoot"]]) * scale

        def drawn(n):
            v = views[n]
            if "/" in n:
                m, i = n.split("/")[0], n.split("/")[-1]
                up = _air(motions[m])[int(int(i) * len(motions[m]) / FRAMES)] * leg
                return C.draw(ch, v[0], v[1], v[2], bodies[n][1], WIDE, scale, PR.GROUND - up, WIDE[0] / 2 - across[n] * scale)
            return C.draw(ch, v[0], v[1], v[2], bodies[n][1], PR.SIZE, scale, PR.GROUND, PR.SIZE[0] / 2 - (v[3] + v[4]) / 2 * scale)

        st = looks.sample(rng) | {"kind": STYLES[k % len(STYLES)], "hue": 0.0, "sat": 1.0, "gain": 1.0, "blur": 0.0, "wobble": 1.0}
        colours = looks.palette([drawn("front"), drawn("side")], 10, 3)
        name = f"{path.parent.name}_{path.stem}"
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        joints = {}

        def finished(n):  # one picture at a time: all of them together would need 5 GB
            x = drawn(n)
            joints[n] = {j: [round(float(c), 2) for c in q] for j, q in x["kp"].items()}
            return looks.paint(x, st, colours, rng)

        if only_front_walk:
            joints = json.loads((d / "truth.json").read_text())["joints"]
        else:
            for n in ("front", "side", "front_open"):
                pic = finished(n)
                write(d / f"{n}.png", rgba(pic))
                cv2.imwrite(str(d / f"{n}_parts.png"), pic["parts"])
            for m in MOTIONS:
                write(d / f"{m}_{MOTIONS[m]}.png", np.hstack([rgba(finished(f"{m}/{i}")) for i in range(FRAMES)]))
        write(d / "walk_front.png", np.hstack([rgba(finished(f"walk/front/{i}")) for i in range(FRAMES)]))
    except (ValueError, KeyError, IndexError, np.linalg.LinAlgError) as e:
        print("left out", path.name, type(e).__name__, e, flush=True)
        return None
    (d / "truth.json").write_text(json.dumps({"character": name, "licence": ch.licence, "style": st["kind"], "scale": scale, "motions": MOTIONS,
                                              "frames": FRAMES, "joints": joints}))
    return name


BONES = (("hips", "neck"), ("neck", "head"), ("leftUpperArm", "leftLowerArm"), ("leftLowerArm", "leftHand"), ("leftUpperLeg", "leftLowerLeg"),
         ("leftLowerLeg", "leftFoot"), ("leftUpperArm", "rightUpperArm"), ("leftUpperLeg", "rightUpperLeg"))


def body(path):
    """Bone lengths of a 3D character as shares of their sum, or None for files that no set uses."""
    try:
        ch = C.load(path)
        if "CC0" not in ch.licence.upper():
            return None
        v = np.array([np.linalg.norm(ch.rest[ch.bone[a]] - ch.rest[ch.bone[b]]) for a, b in BONES])
        return (v / v.sum()).tolist()
    except (ValueError, KeyError, IndexError, np.linalg.LinAlgError):
        return None


def sisters(workers: int):
    """Same body, other clothes: characters of one series fall into both parts of the split. Results/turn/sisters.json"""
    trained = {json.loads(x)["character"] for x in open(ROOT / ".work/data/pairs/train/labels.jsonl", encoding="utf-8")}
    train = [p for p in PR.files("train") if f"{p.parent.name}/{p.stem}" in trained]
    test = {f"{p.parent.name}_{p.stem}": p for p in PR.files("test")}
    names = json.loads((OUT / "list.json").read_text())
    with mp.get_context("spawn").Pool(workers) as pool:
        T = np.array([v for v in pool.map(body, train, chunksize=8) if v])
        mine = pool.map(body, [test[n] for n in names])
    same = {n: int((abs(T - np.array(v)).max(1) < 0.002).sum()) for n, v in zip(names, mine)}
    res = {"what": "training characters whose bone lengths are the same as those of the test character (each share within 0.2% of the sum)",
           "training_characters": len(T), "test_characters": len(names), "with_a_sister": {n: k for n, k in same.items() if k}}
    (ROOT / "Results" / "turn" / "sisters.json").write_text(json.dumps(res, indent=1))
    print(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sisters", action="store_true")
    ap.add_argument("--only_front_walk", action="store_true", help="add walk_front.png to a set that was made without it")
    a = ap.parse_args()
    if a.sisters:
        return sisters(a.workers)
    chars = sorted(PR.files("test"), key=lambda p: zlib.crc32(b"test" + p.stem.encode()))[: a.n]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        names = [n for n in pool.imap(make, [(k, p, a.only_front_walk) for k, p in enumerate(chars)]) if n]
    (OUT / "list.json").write_text(json.dumps(names, indent=1))
    print(len(names), "characters")


def _air(motion):
    """How high above the floor the lower foot is, in leg lengths."""
    from bvh import J
    low = []
    for s in "lr":
        for j in ("ank", "toe"):
            y = motion[:, J[f"{s}_{j}"], 1]
            low.append(y - np.percentile(y, 5))
    return np.maximum(np.min(low, 0) - 0.06, 0)


if __name__ == "__main__":
    main()
