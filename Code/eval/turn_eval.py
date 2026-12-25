"""How good is the drawn side view?

  python Code/eval/turn_eval.py draw  --set synthetic --who ours     (also: --set real, --who untrained)
  python Code/eval/turn_eval.py score --set synthetic
  python Code/eval/turn_eval.py score --set real
  python Code/eval/turn_eval.py joints                               the joint finder on the 3D test characters

The system gets the front picture only: joints come from our joint finder, the side skeleton from the rule in
side_skeleton.py. Compared: "front picture left as it is" (what the old system animated), "untrained" (the same drawing
model without our training) and "ours".

synthetic: 3D characters no training ever saw, so the true side view is known.
  overlap of the silhouettes (IoU, higher is better), LPIPS (how different it looks, lower is better), and how many
  joints found in the drawing are within 10% of the body box of the true ones (PCK@0.1).
real: 40 drawings (real_set.py). Nobody knows their true side view, so two other questions are asked.
  pose      how many joints found in the new picture are where the skeleton asked for them (PCK@0.1)
  identity  is it still the same character? A picture model that knows nothing about our work (SigLIP 2) gets the new
            picture and all 40 originals and has to say which one it was made from (guessing: 1 in 40).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".work" / "cache" / "torch"))
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

TEST, REAL, DRAWN = ROOT / ".work" / "data" / "test3d", ROOT / ".work" / "data" / "real_test", ROOT / ".work" / "out" / "turn_eval"
LIMBS = ("l_sho", "l_elb", "l_wri", "r_sho", "r_elb", "r_wri", "l_hip", "l_knee", "l_ank", "r_hip", "r_knee", "r_ank")
SHOWN = {"team": "smoke_inputs", "cast": "cast"}  # characters for the figures only, in no measurement
MODEL = threading.Lock()  # several threads prepare pictures, one at a time uses a network
COCO = dict(zip(LIMBS, (5, 7, 9, 6, 8, 10, 11, 13, 15, 12, 14, 16)))


def read(p):
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return im[..., [2, 1, 0, 3]]


def pictures(which: str) -> dict:
    if which in SHOWN:
        return {p.stem: p for p in sorted((ROOT / "Data" / SHOWN[which]).glob("*.png"))}
    if which == "synthetic":
        return {n: TEST / n / "front.png" for n in json.loads((TEST / "list.json").read_text())}
    return {r["name"]: REAL / f"{r['name']}.png" for r in json.loads((REAL / "list.json").read_text())}


def folder(which: str, who: str) -> pathlib.Path:
    return DRAWN / (who if which == "synthetic" else f"{which}_{who}")


def keep(studio, c: dict, name: str, which: str, who: str, seed: int = 5):
    """Save the side view and the front view that the drawing model makes of one character, with the skeletons it was given."""
    import turn_view as TV
    out = folder(which, who)
    out.mkdir(parents=True, exist_ok=True)
    for view in ("side", "front"):
        sk = c["side_sk"] if view == "side" else c["open_sk"]
        pic = c.get(f"{view}_drawn")
        if pic is None:
            pic = studio.turner.draw(TV.on_key(c["front"], c["key"]), [sk], view, seed)[0]
        cv2.imwrite(str(out / f"{name}_{view}_drawn.png"), pic[..., ::-1])
        cv2.imwrite(str(out / f"{name}_{view}.png"), TV.cut_out(pic, c["key"], c["front"])[..., [2, 1, 0, 3]])
    (out / f"{name}.json").write_text(json.dumps({"scale": c["scale"], "side": {k: v.tolist() for k, v in c["side_sk"].items()},
                                                  "front": {k: v.tolist() for k, v in c["open_sk"].items()}}))
    cv2.imwrite(str(out / f"{name}_given.png"), c["front"][..., [2, 1, 0, 3]])


def drawn_before(c: dict, name: str, which: str, who: str):
    """Take the drawings that were saved, so that a change in the animation part can be measured without drawing again."""
    for view in ("side", "front"):
        f = folder(which, who) / f"{name}_{view}_drawn.png"
        if f.exists():
            c[f"{view}_drawn"] = cv2.imread(str(f))[..., ::-1]


def drawn_for(c: dict, path: pathlib.Path):
    """drawn_before for a picture file of one of the four sets."""
    path = pathlib.Path(path).resolve()
    for which in ("team", "cast", "real", "synthetic"):
        for name, p in pictures(which).items():
            if p.resolve() == path:
                return drawn_before(c, name, which, "ours")


def draw(a):
    import animate_character as A
    names = [(which, n, p) for which in (("real", "synthetic", *SHOWN) if a.set == "all" else (a.set,)) for n, p in list(pictures(which).items())[: a.n]]
    if a.missing:
        names = [x for x in names if not (folder(x[0], a.who) / f"{x[1]}.json").exists()]
    studio = A.Studio(a.lora)
    if a.who == "untrained":
        import turn_view as TV
        studio._turner = TV.Turner(None)
    t0 = time.time()
    for k, (which, n, path) in enumerate(names):
        keep(studio, studio.read(path), n, which, a.who, a.seed)
        print(which, n, f"{(time.time() - t0) / (k + 1):.1f} s each", flush=True)


def align(rgba, true):
    """Same height, same floor, same middle: only shape and look are compared, not where the picture was placed."""
    def box(m):
        ys, xs = np.nonzero(m)
        return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    H, W = true.shape[:2]
    if (rgba[..., 3] > 127).sum() < 50:
        return np.zeros_like(true), np.float32([[1, 0, 0], [0, 1, 0]])
    x0, x1, y0, y1 = box(rgba[..., 3] > 127)
    X0, X1, Y0, Y1 = box(true[..., 3] > 127)
    s = (Y1 - Y0) / (y1 - y0)
    A = np.float32([[s, 0, (X0 + X1) / 2 - s * (x0 + x1) / 2], [0, s, Y1 - s * y1]])
    a = rgba[..., 3:].astype(np.float32) / 255
    pre = cv2.warpAffine(np.dstack([rgba[..., :3] * a, a * 255]).astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR)
    al = pre[..., 3:]
    return np.dstack([pre[..., :3] / np.maximum(al / 255, 1e-3), al]).clip(0, 255).astype(np.uint8), A


class Lpips:
    def __init__(self, device="cpu"):
        import warnings
        warnings.filterwarnings("ignore")
        import lpips
        import torch
        self.torch, self.device, self.net = torch, device, lpips.LPIPS(net="alex", verbose=False).to(device)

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
        a, b = t(a), t(b)
        with MODEL, self.torch.no_grad():
            return float(self.net(a.to(self.device), b.to(self.device)))


def find_joints(model, rgba):
    import rig as R
    if (rgba[..., 3] > 127).sum() < 50:  # an empty picture: every joint at one point, which counts as wrong
        return {k: np.zeros(2) for k in COCO}
    bgra = rgba[..., [2, 1, 0, 3]]
    mask = R.make_mask(bgra)
    kp, _ = model(R.on_white(bgra, mask), R.mask_bbox(mask))
    return {k: kp[i] for k, i in COCO.items()}


def find_joints_many(model, pics: list, batch: int = 32) -> list:
    """find_joints for many pictures at once: the same numbers in a fraction of the time."""
    import rig as R
    import torch
    C, out, todo = model.C, [{k: np.zeros(2) for k in COCO} for _ in pics], []
    for i, rgba in enumerate(pics):
        if (rgba[..., 3] > 127).sum() < 50:
            continue
        bgra = rgba[..., [2, 1, 0, 3]]
        mask = R.make_mask(bgra)
        M = C.crop_matrix(R.mask_bbox(mask))
        crop = cv2.warpAffine(R.on_white(bgra, mask), M, (C.IN_W, C.IN_H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        todo.append((i, M, C.to_tensor(crop)))
    for s in range(0, len(todo), batch):
        part = todo[s:s + batch]
        with MODEL, torch.no_grad():
            maps = model.model(pixel_values=torch.stack([t for _, _, t in part]).to(model.device)).heatmaps.float().cpu().numpy()
        for (i, M, _), h in zip(part, maps):
            kp, _ = C.decode(h, M)
            out[i] = {k: kp[j] for k, j in COCO.items()}
    return out


def pck(pred, true, thr=0.1):
    """In a side view left and right cannot be told apart on some characters, so a swapped pair of arms or legs counts as right."""
    t = np.array([true[k] for k in LIMBS])
    size = np.hypot(*np.ptp(t, axis=0))
    best = 0
    for group in (LIMBS[:6], LIMBS[6:]):
        g = lambda swap: sum(np.linalg.norm(np.array(pred[k if not swap else ("r" if k[0] == "l" else "l") + k[1:]]) - true[k]) <= thr * size for k in group)
        best += max(g(False), g(True))
    return best / len(LIMBS)


def score_real(a):
    from animate import VitPoseJoints
    import film
    import torch
    from pick_motion import _load, _vector
    from PIL import Image
    names = list(pictures("real"))[: a.n]
    model = VitPoseJoints(ROOT / ".work/runs/vit_real_synth/best", a.device)
    proc, net = _load(a.device)[:2]

    def feature(rgba):
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        cut = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else rgba
        side = int(max(cut.shape[:2]) * 1.08)
        pic = np.zeros((side, side, 4), np.uint8)
        y, x = (side - cut.shape[0]) // 2, (side - cut.shape[1]) // 2
        pic[y:y + cut.shape[0], x:x + cut.shape[1]] = cut
        with torch.no_grad():
            v = _vector(net.get_image_features(**proc(images=Image.fromarray(film.over(pic, (255, 255, 255))), return_tensors="pt").to(a.device)))
        return (v / v.norm(dim=-1, keepdim=True))[0].float().cpu().numpy()

    res = {}
    for who in ("untrained", "ours"):
        d = folder("real", who)
        if not d.exists():
            continue
        given = np.stack([feature(read(d / f"{n}_given.png")) for n in names])
        res[who] = {}
        for v in ("side", "front"):
            pc, new = [], []
            for n in names:
                pic, sk = read(d / f"{n}_{v}.png"), json.loads((d / f"{n}.json").read_text())[v]
                new.append(feature(pic))
                pc.append(pck(find_joints(model, pic), {k: np.array(sk[k]) for k in LIMBS}) if (pic[..., 3] > 127).sum() > 50 else 0.0)
            sim = np.stack(new) @ given.T
            rank = (sim > np.diag(sim)[:, None]).sum(1)
            res[who][v] = {"pose_pck@0.1": round(float(np.mean(pc)), 4), "own_picture_found_first": round(float((rank == 0).mean()), 4),
                           "own_picture_in_first_3": round(float((rank < 3).mean()), 4),
                           "each": {n: [round(p, 3), int(r) + 1] for n, p, r in zip(names, pc, rank)}}
            print(who, v, {k: x for k, x in res[who][v].items() if k != "each"}, flush=True)
    f = ROOT / "Results" / "turn" / "real_test.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"drawings": len(names), "guessing": round(1 / len(names), 4), "seed": a.seed, "methods": res}, indent=1))


def joints(a):
    """The joint finder on pictures of 3D characters, where the true joints are known."""
    from animate import VitPoseJoints
    names = list(pictures("synthetic"))[: a.n]
    model, off = VitPoseJoints(ROOT / ".work/runs/vit_real_synth/best", a.device), []
    for n in names:
        kp = json.loads((TEST / n / "truth.json").read_text())["joints"]["front"]
        size = np.hypot(*np.ptp(np.array([kp[k] for k in LIMBS]), axis=0))
        f = find_joints(model, read(TEST / n / "front.png"))
        off.append([np.linalg.norm(f[k] - kp[k]) / size for k in LIMBS])
    out = {f"pck@{t}": round(float((np.array(off) <= t).mean()), 4) for t in (0.05, 0.1, 0.2)}
    res = {"characters": len(names), "joints": "12 joints of arms and legs, left and right must be right", **out}
    f = ROOT / "Results" / "turn" / "joints_synthetic.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    print(res)


def score(a):
    if a.set == "real":
        return score_real(a)
    from animate import VitPoseJoints
    names = json.loads((TEST / "list.json").read_text())[: a.n]
    model, sim = VitPoseJoints(ROOT / ".work/runs/vit_real_synth/best", a.device), Lpips(a.device)
    methods = {"front picture left as it is": lambda n, v: read(TEST / n / "front.png")}
    for who in ("untrained", "ours"):
        if folder("synthetic", who).exists():
            methods[who] = lambda n, v, who=who: read(folder("synthetic", who) / f"{n}_{v}.png")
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
    ap.add_argument("job", choices=["draw", "score", "joints"])
    ap.add_argument("--set", choices=["synthetic", "real", "team", "cast", "all"], default="synthetic", help="team, cast: for the figures only, not scored; all: draw every set")
    ap.add_argument("--missing", action="store_true", help="draw only what is not there yet, to go on after a break")
    ap.add_argument("--who", choices=["ours", "untrained"], default="ours")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--lora")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"draw": draw, "score": score, "joints": joints}[a.job](a)
