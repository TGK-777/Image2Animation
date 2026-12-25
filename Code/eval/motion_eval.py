"""Old system against new system, on the finished animations.

  python Code/eval/motion_eval.py make  --set synthetic     (3D characters no model saw; the true animation is known)
  python Code/eval/motion_eval.py make  --set real          (40 real drawings, Code/eval/real_set.py)
  python Code/eval/motion_eval.py score --set synthetic|real

Both systems get the same picture. Three more versions show where the quality comes from:
  flat      the new system without its side view: the recorded motions move the front picture itself, which is the idea of
            Smith et al. 2023 (Animated Drawings)
  untrained the new system with FLUX.2 [klein] as it was published, without our training (run it alone: --who untrained)
  perfect   (synthetic only) the new system with the true side picture and joints instead of the ones our model draws: the
            best the animation part could reach if the drawing were perfect
Two yardsticks: "still" is the given picture that does not move at all, "true" are the true frames of the 3D character.
All numbers are taken from the drawn frames, not from our own skeleton: a joint finder looks at each frame, for every
version alike.

  angle error      degrees between the arms, legs and torso in the frames and in the recorded motion (lower is better). The new
                   system is given this recording, the old one has a formula of its own: therefore its walk is compared from the
                   side and from the front, at the best time shift, and the better view counts
  overlap, LPIPS   against the true frames of the 3D character, in the view of the motion (synthetic set only)
  two motions      how different two motions of one character are, in degrees (a system with one fixed motion gives 0)
  legs             leg length as a share of the height, in the skeleton that the program made and in truth
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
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

import library  # noqa: E402
import retarget as RT  # noqa: E402
import turn_eval as TE  # noqa: E402
from bvh import J  # noqa: E402

SETS = {"synthetic": ROOT / ".work/data/test3d", "real": ROOT / ".work/data/real_test"}
OUT = ROOT / ".work" / "out" / "motion_eval"
MOTIONS = ("walk", "run", "jump", "wave")
FRONT = {"wave"}
N = 12
SEG = (("sho", "elb"), ("elb", "wri"), ("hip", "knee"), ("knee", "ank"))


def pictures(which: str) -> dict:
    d = SETS[which]
    if which == "synthetic":
        return {n: d / n / "front.png" for n in json.loads((d / "list.json").read_text())}
    return {r["name"]: d / f"{r['name']}.png" for r in json.loads((d / "list.json").read_text())}


def strip(frames: list) -> np.ndarray:
    return np.hstack([frames[int(i * len(frames) / N)] for i in range(N)])


def write(path, rgba):
    cv2.imwrite(str(path), rgba[..., [2, 1, 0, 3]])


def old_system(path, d, studio, info):
    """The old system exactly as it was: its own background removal, its own walk."""
    import animate as OLD
    from background import has_transparency, remove_background
    try:
        clean = path if has_transparency(path) else remove_background(path, d.parent / "cleaned")
        (d / "old").mkdir(exist_ok=True)
        r = OLD.animate(clean, d / "old", studio.joints)
        sheet = cv2.imread(str(d / "old" / f"{clean.stem}_sheet.png"), cv2.IMREAD_UNCHANGED)
        h, w = sheet.shape[0] // 3, sheet.shape[1] // 8
        fr = [sheet[(i // 8) * h:(i // 8 + 1) * h, (i % 8) * w:(i % 8 + 1) * w][..., [2, 1, 0, 3]] for i in range(24)]
        write(d / "old_walk.png", strip(fr))
        info["old"] = {"seconds": r["seconds"]}
    except Exception as e:  # a failure is a result: it is counted
        info["old"] = {"failed": f"{type(e).__name__}: {e}"[:200]}


def true_views(c, d, studio):
    """Puppets made of the true side and front pictures of a 3D test character."""
    import puppet as P
    joints = json.loads((d / "truth.json").read_text())["joints"]
    for view, file, kp in (("side", "side.png", "side"), ("front", "front_open.png", "front_open")):
        rgba, sk = TE.read(d / file), {k: np.array(v, float) for k, v in joints[kp].items()}
        labels = studio.label(rgba, sk, view)
        c["puppets"][view] = P.build(rgba, labels, sk, view)


class Saved:
    """Stands in for the drawing model with --reuse: every view must have been drawn already."""

    def draw(self, *_):
        raise RuntimeError("no saved drawing")


def make(a):
    import animate_character as A
    studio = A.Studio(a.lora, device=a.device)
    assert not {"new", "untrained"} <= set(a.who), "run the untrained drawing model alone: --who untrained"
    if a.reuse:
        studio._turner = Saved()
    elif "untrained" in a.who:
        studio._turner = A.TV.Turner(None)
    done, t0 = 0, time.time()
    k, of = map(int, a.part.split("/"))
    for name, path in [x for x in pictures(a.set).items() if not a.names or x[0] in a.names][: a.n][k - 1::of]:
        d = OUT / a.set / name
        d.mkdir(parents=True, exist_ok=True)
        saved = lambda: json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
        info = saved()
        if a.missing and all("failed" not in info.get(w, {"failed": 1}) for w in a.who):
            continue
        if "old" in a.who and "old" not in info:
            old_system(path, d, studio, info)
        for who in [w for w in ("new", "flat", "untrained", "perfect") if w in a.who]:
            t = time.time()
            try:
                c = studio.read(path)
                if a.reuse and who in ("new", "untrained"):
                    TE.drawn_before(c, name, a.set, "ours" if who == "new" else who)
                if who == "perfect" and a.set == "real":
                    break  # nobody knows the true side view of a drawing
                if who == "perfect":
                    c["puppets"] = {}
                    true_views(c, SETS[a.set] / name, studio)
                clips = {}
                for m in MOTIONS:
                    view = None if who != "flat" else "given" if m in FRONT else "mixed"
                    s = studio.perform(c, m, view)
                    write(d / f"{who}_{m}.png", strip(s["frames"]))
                    clips[m] = {k: s[k] for k in ("scale", "ground", "origin_x", "body_height", "mirrored")}
                info[who] = {"seconds": round(time.time() - t, 2), "clips": clips}
                if who in ("new", "untrained"):  # the drawn views themselves are measured by turn_eval.py
                    TE.keep(studio, c, name, a.set, "ours" if who == "new" else who)
                if who == "new":
                    cv2.imwrite(str(d / "steps.png"), A.steps_picture(c)[..., ::-1])
                    info[who] |= {"confidence": round(float(np.mean(c["scores"])), 3), "redrawn_front": not c.get("front_free", False)}
            except Exception as e:
                info[who] = {"failed": f"{type(e).__name__}: {e}"[:200]}
        info = saved() | {w: info[w] for w in a.who if w in info}  # another program may have added other versions meanwhile
        (d / "info.json").write_text(json.dumps(info, indent=1))
        done += 1
        print(name, {k: v.get("failed", f"{v.get('seconds')} s") for k, v in info.items()}, f"{(time.time() - t0) / done:.1f} s each", flush=True)


# ---------------------------------------------------------------- scoring

def split(path) -> list:
    im = TE.read(path)
    w = im.shape[1] // N
    return [im[:, i * w:(i + 1) * w] for i in range(N)]


def directions(kp: list) -> np.ndarray:
    """(frames, 9) angles in degrees: 4 limb parts of the left side, 4 of the right side, torso."""
    out = []
    for k in kp:
        p = {j: np.asarray(v, float) for j, v in k.items()}
        v = [p[f"{s}_{b}"] - p[f"{s}_{a}"] for s in "lr" for a, b in SEG]
        v.append((p["l_sho"] + p["r_sho"] - p["l_hip"] - p["r_hip"]) / 2)
        out.append([np.degrees(np.arctan2(x[1], x[0])) for x in v])
    return np.array(out)


def recorded(motion: np.ndarray, view: str) -> np.ndarray:
    ax = 0 if view == "side" else 2
    t = [int(i * len(motion) / N) for i in range(N)]
    return directions([{j: (motion[i, J[j], ax], -motion[i, J[j], 1]) for s in "lr" for j in (f"{s}_sho", f"{s}_elb", f"{s}_wri", f"{s}_hip", f"{s}_knee", f"{s}_ank")}
                       for i in t])


def gap(a, b):
    return np.abs((a - b + 180) % 360 - 180)


SWAP = np.array([4, 5, 6, 7, 0, 1, 2, 3, 8])


def angle_error(seen: np.ndarray, true: np.ndarray, side: bool, loop: bool = True) -> float:
    """Mean difference in degrees at the best time shift. From the side, left and right may be mixed up by the finder."""
    best = 1e9
    for k in range(N if loop else 1):
        t = np.roll(true, -k, 0)
        e = gap(seen, t)
        if side:
            f = gap(seen, t[:, SWAP])
            arms = np.minimum(e[:, [0, 1, 4, 5]].mean(1), f[:, [0, 1, 4, 5]].mean(1))
            legs = np.minimum(e[:, [2, 3, 6, 7]].mean(1), f[:, [2, 3, 6, 7]].mean(1))
            v = (4 * arms + 4 * legs + e[:, 8]) / 9
        else:
            v = e.mean(1)
        best = min(best, v.mean())
    return float(best)


def to_true(frames: list, true: list) -> list:
    """Same height, floor and middle as the true frames; one scale for the whole clip."""
    def box(im):
        ys, xs = np.nonzero(im[..., 3] > 127)
        return (0, 1, 0, 1) if len(ys) < 50 else (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1)
    a, b = np.array([box(f) for f in frames], float), np.array([box(f) for f in true], float)
    s = np.max(b[:, 3] - b[:, 2]) / max(np.max(a[:, 3] - a[:, 2]), 1)
    floor_a, floor_b = np.percentile(a[:, 3], 60), np.percentile(b[:, 3], 60)
    H, W = true[0].shape[:2]
    out = []
    for f, x, y in zip(frames, a, b):
        A = np.float32([[s, 0, (y[0] + y[1]) / 2 - s * (x[0] + x[1]) / 2], [0, s, floor_b - s * floor_a]])
        al = f[..., 3:].astype(np.float32) / 255
        q = cv2.warpAffine(np.dstack([f[..., :3] * al, al * 255]).astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR)
        out.append(np.dstack([q[..., :3] / np.maximum(q[..., 3:] / 255, 1e-3), q[..., 3:]]).clip(0, 255).astype(np.uint8))
    return out


def against_true(frames, true, sim, loop=True) -> dict:
    """Overlap and LPIPS with the true frames, at the best time shift."""
    f = to_true(frames, true)
    m, t = np.array([x[..., 3] > 127 for x in f]), np.array([x[..., 3] > 127 for x in true])
    def iou(k):
        q = np.roll(t, -k, 0)
        return ((m & q).sum((1, 2)) / np.maximum((m | q).sum((1, 2)), 1)).mean()
    ks = [iou(k) for k in range(N if loop else 1)]
    k = int(np.argmax(ks))
    return {"iou": float(ks[k]), "lpips": float(np.mean([sim(f[i], true[(i + k) % N]) for i in range(0, N, 3)]))}


def legs(which: str, name: str):
    """Leg length as a share of the height of the given picture: in the skeleton of the new system, and in truth (3D: the true
    side skeleton, which has the scale of the given picture; drawings: the joints that people marked)."""
    tall = lambda rgba: np.ptp(np.nonzero((rgba[..., 3] > 127).any(1))[0]) + 1
    leg = lambda p: float(np.mean([np.linalg.norm(np.subtract(p[f"{s}_{a}"], p[f"{s}_{b}"])) for s in "lr" for a, b in SEG[2:]]) * 2)
    f = TE.folder(which, "ours")
    if not (f / f"{name}.json").exists():
        return None
    made = json.loads((f / f"{name}.json").read_text())
    h = tall(TE.read(f / f"{name}_given.png"))
    if which == "synthetic":
        true = leg(json.loads((SETS[which] / name / "truth.json").read_text())["joints"]["side"]) / tall(TE.read(SETS[which] / name / "front.png"))
    else:
        marked = next(r for r in json.loads((SETS[which] / "list.json").read_text()) if r["name"] == name)["keypoints"]
        true = leg({k: marked[i] for k, i in TE.COCO.items()}) / (h / made["scale"])
    return [round(leg(made["side"]) / h, 4), round(true, 4)]


def score(a):
    from animate import VitPoseJoints
    finder, sim = VitPoseJoints(ROOT / ".work/runs/vit_real_synth/best", a.device), TE.Lpips(a.device)
    motions, _ = library.load()
    look = lambda frames: directions(TE.find_joints_many(finder, frames))
    view_of = lambda m: "front" if m in FRONT else "side"

    def one(name):
        d = OUT / a.set / name
        info = json.loads((d / "info.json").read_text())
        r = {k: {"failed": v["failed"]} if "failed" in v else {} for k, v in info.items()}

        def true_frames(m, view, flip=False):
            fr = split(SETS[a.set] / name / f"{m}_{view}.png")
            return [f[:, ::-1] for f in fr] if flip else fr

        def like_old(fr, seen):
            """A walk that nobody timed and that is seen from the front: both views, each at its best time shift."""
            v = {f"angle_error_{view}": angle_error(seen, recorded(motions["walk"], view), view == "side") for view in ("side", "front")}
            if a.set == "synthetic":
                v |= against_true(fr, true_frames("walk", "side"), sim)
                v |= {f"{k}_front": x for k, x in against_true(fr, true_frames("walk", "front"), sim).items()}
            return v

        if "old" in r and not r["old"]:
            fr = split(d / "old_walk.png")
            r["old"]["walk"] = like_old(fr, look(fr))
        cuts = [SETS[a.set] / name / "front.png"] if a.set == "synthetic" else [TE.folder(a.set, who) / f"{name}_given.png" for who in ("ours", "untrained")]
        fr = [TE.read([f for f in cuts if f.exists()][0])] * N
        seen = np.repeat(look(fr[:1]), N, 0)
        r["still"] = {"like_old": like_old(fr, seen)}
        for m in MOTIONS:
            v = view_of(m)
            r["still"][m] = {f"angle_error_{v}": angle_error(seen, recorded(motions[m], v), v == "side", False)}
            if a.set == "synthetic":
                r["still"][m] |= against_true(fr, true_frames(m, v), sim, False)
        for who in ("new", "flat", "untrained", "perfect"):
            if who not in r or r[who]:
                continue
            seen = {}
            for m in MOTIONS:
                view, flip = view_of(m), info[who]["clips"][m]["mirrored"]
                fr = split(d / f"{who}_{m}.png")
                seen[m] = look(fr)
                r[who][m] = {f"angle_error_{view}": angle_error(seen[m], recorded(RT.mirrored(motions[m]) if flip else motions[m], view), view == "side", False)}
                if a.set == "synthetic":
                    r[who][m] |= against_true(fr, true_frames(m, view, flip), sim, False)
            r[who]["two_motions"] = {f"walk/{m}": angle_error(seen["walk"], seen[m], True) for m in ("run", "jump")}
        if "new" in r and "failed" not in r["new"]:
            r["new"] |= {"legs": legs(a.set, name), "redrawn_front": info["new"]["redrawn_front"]}
        if a.set == "synthetic":  # what the finder itself gets wrong, on perfect frames
            seen = {m: look(true_frames(m, view_of(m))) for m in MOTIONS}
            r["true"] = {m: {f"angle_error_{v}": angle_error(seen[m], recorded(motions[m], v), v == "side", False)} for m in MOTIONS for v in [view_of(m)]}
            r["true"]["two_motions"] = {f"walk/{m}": angle_error(seen["walk"], seen[m], True) for m in ("run", "jump")}
        return r

    names, rows, t0 = list(pictures(a.set))[: a.n], {}, time.time()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for name, r in zip(names, pool.map(one, names)):
            rows[name] = r
            print(name, json.dumps({k: {m: {q: round(x, 2) for q, x in v.items()} if isinstance(v, dict) else v for m, v in s.items()} for k, s in r.items()}), flush=True)
    print(f"{(time.time() - t0) / len(names):.1f} s each")
    summary = {}
    for who in ("still", "old", "new", "flat", "untrained", "perfect", "true"):
        have = [r[who] for r in rows.values() if who in r]
        if not have:
            continue
        s = summary[who] = {}
        s["characters"] = len(have)
        s["failed"] = sum("failed" in h for h in have)
        for m in (*MOTIONS, "like_old", "two_motions"):
            keys = {k for h in have for k in h.get(m, {})}
            if keys:
                s[m] = {k: round(float(np.mean([h[m][k] for h in have if m in h])), 3) for k in sorted(keys)}
    f = ROOT / "Results" / "motion" / f"{a.set}.json" if a.n >= 1000 else OUT / f"{a.set}_first{a.n}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"set": a.set, "summary": summary, "characters": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["make", "score"])
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--names", nargs="+", help="make only these characters again")
    ap.add_argument("--part", default="1/1", help="2/3: the second of three programs that share the work")
    ap.add_argument("--reuse", action="store_true", help="take the drawings of the last run; needs no graphics card")
    ap.add_argument("--missing", action="store_true", help="skip characters that are already done, to go on after a break")
    ap.add_argument("--lora")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6, help="characters scored at the same time")
    ap.add_argument("--who", nargs="+", choices=["old", "new", "flat", "untrained", "perfect"], default=["old", "new", "flat", "perfect"])
    a = ap.parse_args()
    {"make": make, "score": score}[a.job](a)
