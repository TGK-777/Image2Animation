"""How good is the drawn side view? Measured against the true side view of 3D characters no training ever saw.

  python Code/eval/turn_eval.py draw --who ours            (also: untrained)
  python Code/eval/turn_eval.py score

The system gets the front picture only: joints come from our joint finder, the side skeleton from the rule in
side_skeleton.py. Compared: "front picture left as it is" (what the old system animated), "untrained" (the same drawing
model without our training) and "ours".
Numbers: overlap of the silhouettes (IoU, higher is better), LPIPS (how different it looks, lower is better), and how
many joints found in the drawing are within 10% of the body box of the true ones (PCK@0.1).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".work" / "cache" / "torch"))
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

TEST, DRAWN = ROOT / ".work" / "data" / "test3d", ROOT / ".work" / "out" / "turn_eval"
LIMBS = ("l_sho", "l_elb", "l_wri", "r_sho", "r_elb", "r_wri", "l_hip", "l_knee", "l_ank", "r_hip", "r_knee", "r_ank")
COCO = dict(zip(LIMBS, (5, 7, 9, 6, 8, 10, 11, 13, 15, 12, 14, 16)))


def read(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return im[..., [2, 1, 0, 3]]


def draw(a):
    import animate_character as A
    names = json.loads((TEST / "list.json").read_text())[: a.n]
    out = DRAWN / a.who
    out.mkdir(parents=True, exist_ok=True)
    studio = A.Studio(a.lora)
    if a.who == "untrained":
        import turn_view as TV
        studio._turner = TV.Turner(None)
    t0 = time.time()
    for n in names:
        c = studio.read(TEST / n / "front.png")
        for view in ("side", "front"):
            sk = c["side_sk"] if view == "side" else c["open_sk"]
            pic = studio.turner.draw(A.TV.on_key(c["front"], c["key"]), [sk], view, a.seed)[0]
            rgba = A.TV.cut_out(pic, c["key"])
            cv2.imwrite(str(out / f"{n}_{view}.png"), rgba[..., [2, 1, 0, 3]])
        (out / f"{n}.json").write_text(json.dumps({"scale": c["scale"], "side": {k: v.tolist() for k, v in c["side_sk"].items()},
                                                   "front": {k: v.tolist() for k, v in c["open_sk"].items()}}))
    print(f"{a.who}: {len(names)} characters, {(time.time() - t0) / len(names):.1f} s each")


def align(rgba, true):
    """Same height, same floor, same middle: only shape and look are compared, not where the picture was placed."""
    def box(m):
        ys, xs = np.nonzero(m)
        return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    H, W = true.shape[:2]
    if (rgba[..., 3] > 127).sum() < 50:
        return np.zeros_like(true)
    x0, x1, y0, y1 = box(rgba[..., 3] > 127)
    X0, X1, Y0, Y1 = box(true[..., 3] > 127)
    s = (Y1 - Y0) / (y1 - y0)
    A = np.float32([[s, 0, (X0 + X1) / 2 - s * (x0 + x1) / 2], [0, s, Y1 - s * y1]])
    a = rgba[..., 3:].astype(np.float32) / 255
    pre = cv2.warpAffine(np.dstack([rgba[..., :3] * a, a * 255]).astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR)
    al = pre[..., 3:]
    return np.dstack([pre[..., :3] / np.maximum(al / 255, 1e-3), al]).clip(0, 255).astype(np.uint8), A


class Lpips:
    def __init__(self):
        import warnings
        warnings.filterwarnings("ignore")
        import lpips
        import torch
        self.torch, self.net = torch, lpips.LPIPS(net="alex", verbose=False)

    def __call__(self, a, b):
        """Two RGBA pictures on grey, cut to the true figure."""
        ys, xs = np.nonzero(b[..., 3] > 127)
        p = int(0.06 * np.ptp(ys))
        box = slice(max(0, ys.min() - p), ys.max() + p), slice(max(0, xs.min() - p), xs.max() + p)
        def t(im):
            al = im[..., 3:].astype(np.float32) / 255
            x = (im[..., :3] * al + 190 * (1 - al))[box]
            x = cv2.resize(x, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
            return self.torch.from_numpy(x.transpose(2, 0, 1)[None] / 127.5 - 1).float()
        with self.torch.no_grad():
            return float(self.net(t(a), t(b)))


def find_joints(model, rgba):
    import rig as R
    bgra = rgba[..., [2, 1, 0, 3]]
    mask = R.make_mask(bgra)
    kp, _ = model(R.on_white(bgra, mask), R.mask_bbox(mask))
    return {k: kp[i] for k, i in COCO.items()}


def pck(pred, true, thr=0.1):
    """In a side view left and right cannot be told apart on some characters, so a swapped pair of arms or legs counts as right."""
    t = np.array([true[k] for k in LIMBS])
    size = np.hypot(*np.ptp(t, axis=0))
    best = 0
    for group in (LIMBS[:6], LIMBS[6:]):
        g = lambda swap: sum(np.linalg.norm(np.array(pred[k if not swap else ("r" if k[0] == "l" else "l") + k[1:]]) - true[k]) <= thr * size for k in group)
        best += max(g(False), g(True))
    return best / len(LIMBS)


def score(a):
    from animate import VitPoseJoints
    names = json.loads((TEST / "list.json").read_text())[: a.n]
    model, sim = VitPoseJoints(ROOT / ".work/runs/vit_real_synth/best"), Lpips()
    methods = {"front picture left as it is": lambda n, v: read(TEST / n / "front.png")}
    for who in ("untrained", "ours"):
        if (DRAWN / who).exists():
            methods[who] = lambda n, v, who=who: read(DRAWN / who / f"{n}_{v}.png")
    methods["true picture (upper limit of the joint finder)"] = lambda n, v: read(TEST / n / ("side.png" if v == "side" else "front_open.png"))
    res = {}
    for m, get in methods.items():
        res[m] = {}
        for v in ("side", "front"):
            iou, lp, pc = [], [], []
            for n in names:
                true = read(TEST / n / ("side.png" if v == "side" else "front_open.png"))
                kp = json.loads((TEST / n / "truth.json").read_text())["joints"]["side" if v == "side" else "front_open"]
                pic, _ = align(get(n, v), true)
                x, y = pic[..., 3] > 127, true[..., 3] > 127
                iou.append((x & y).sum() / max((x | y).sum(), 1)), lp.append(sim(pic, true))
                pc.append(pck(find_joints(model, pic), {k: np.array(kp[k]) for k in LIMBS}))
            res[m][v] = {"silhouette_iou": round(float(np.mean(iou)), 4), "lpips": round(float(np.mean(lp)), 4), "pck@0.1": round(float(np.mean(pc)), 4),
                         "each": {n: [round(float(i), 3), round(l, 3), round(p, 3)] for n, i, l, p in zip(names, iou, lp, pc)}}
            print(m, v, {k: x for k, x in res[m][v].items() if k != "each"}, flush=True)
    f = ROOT / "Results" / "turn" / "synthetic_test.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"characters": len(names), "seed": a.seed, "methods": res}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["draw", "score"])
    ap.add_argument("--who", default="ours")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--lora")
    a = ap.parse_args()
    {"draw": draw, "score": score}[a.job](a)
