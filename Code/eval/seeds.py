"""Does the result hang on the random start of the drawing model? Every other number in this project was drawn with seed 5.

  python Code/eval/seeds.py draw --seeds 6 7        the side view of every real test drawing, drawn again
  python Code/eval/seeds.py score --seeds 5 6 7     the walk made from each, measured as in motion_eval.py
  python Code/eval/seeds.py look                    sheets with the walks of all seeds side by side, to judge by eye
  python Code/eval/seeds.py again                   does the same seed give the same pictures? (after speed.py)

Results/motion/seeds.json: degrees away from the recorded person, for every seed and drawing; seeds that are in the file already
stay there. Seed 5 takes the side views that motion_eval.py measured, as a check: the same numbers must come out. Only the walk is
made; it hangs on the side view alone. Results/motion/seeds_by_eye.json: which of these walks went wrong, written by hand. Results/motion/again.json: the pictures of the steps (cut-out, joints, side view, parts) of the
measurement against those made later by speed.py and by the live demo, share of the pixels that differ.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import turn_eval as TE  # noqa: E402

OUT, FILE, FIRST = ROOT / ".work" / "out" / "seeds", ROOT / "Results" / "motion" / "seeds.json", 5


def drawn(name: str, seed: int) -> pathlib.Path:
    return TE.folder("real", "ours") / f"{name}_side_drawn.png" if seed == FIRST else OUT / str(seed) / f"{name}_drawn.png"


def draw(a):
    import animate_character as A
    import turn_view as TV
    studio, t0, k = A.Studio(), time.time(), 0
    for name, path in list(TE.pictures("real").items())[: a.n]:
        left = [s for s in a.seeds if not drawn(name, s).exists()]
        if not left:
            continue
        c = studio.read(path)
        for s in left:
            f = drawn(name, s)
            f.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(f), studio.turner.draw(TV.on_key(c["front"], c["key"]), [c["side_sk"]], "side", s)[0][..., ::-1])
            k += 1
        print(name, left, f"{(time.time() - t0) / k:.1f} s each", flush=True)
        if time.time() - t0 > 60 * a.minutes:
            print("time is up; the same command goes on where it stopped")
            break


def one(job) -> tuple:
    """Error of the walk for one drawing and one seed."""
    name, path, seed, device, threads = job
    import animate_character as A
    import motion_eval as ME
    import torch
    if not hasattr(one, "studio"):  # once in every worker
        torch.set_num_threads(threads)
        cv2.setNumThreads(threads)
        one.studio = A.Studio(device=device)
    c = one.studio.read(path)
    c["side_drawn"] = cv2.imread(str(drawn(name, seed)))[..., ::-1]
    f = OUT / str(seed) / f"{name}_walk.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    ME.write(f, ME.strip(one.studio.perform(c, "walk")["frames"]))
    seen = ME.directions(TE.find_joints_many(one.studio.joints, ME.split(f)))
    return name, seed, ME.angle_error(seen, ME.recorded(one.studio.motions["walk"], "side"), True, False)


def score(a):
    names, f, t0 = list(TE.pictures("real").items())[: a.n], FILE if a.n >= 1000 else OUT / "first.json", time.time()
    old = json.loads(f.read_text()) if f.exists() else {"each": {}}
    each = {n: dict(old["each"].get(n, {})) for n, _ in names}
    with cf.ProcessPoolExecutor(a.workers) as pool:
        for name, seed, e in pool.map(one, [(n, str(p), s, a.device, max(1, a.threads // a.workers)) for n, p in names for s in a.seeds]):
            each[name][str(seed)] = round(e, 3)
            print(name, seed, round(e, 2), f"{time.time() - t0:.0f} s", flush=True)
    seeds = sorted({int(s) for e in each.values() for s in e})
    v = np.array([[each[n][str(s)] for s in seeds] for n, _ in names])
    res = {"what": "degrees away from the recorded person, walking, real drawings", "drawings": len(names), "seeds": seeds,
           "mean": {str(s): round(float(x), 3) for s, x in zip(seeds, v.mean(0))},
           "between_seeds": round(float((v.max(1) - v.min(1)).mean()), 3), "each": each}
    f.write_text(json.dumps(res, indent=1))
    print({k: x for k, x in res.items() if k != "each"})


def look(a):
    """Every drawing with three pictures of its walk from every seed, five drawings on a sheet."""
    import motion_eval as ME

    def cell(im, name=""):
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]) if im.shape[2] == 3 else im
        k = im[..., 3:] / 255
        im = cv2.resize((im[..., :3] * k + 255 * (1 - k)).astype(np.uint8), (round(im.shape[1] * 230 / im.shape[0]), 230), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, 26, 0, 0, max(12, 90 - im.shape[1]), cv2.BORDER_CONSTANT, value=(255, 255, 255))
        return cv2.putText(im, name, (2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 0, 0), 1, cv2.LINE_AA)

    names = list(TE.pictures("real").items())[: a.n]
    for k in range(0, len(names), 5):
        rows = [np.hstack([cell(cv2.imread(str(p))[..., ::-1], n)] + [cell(f, f"{n} seed {s}" if i == 0 else "") for s in a.seeds for i, f in enumerate(ME.split(OUT / str(s) / f"{n}_walk.png")[:9:3])]) for n, p in names[k:k + 5]]
        wide = max(r.shape[1] for r in rows)
        f = OUT / f"look_{k // 5}.png"
        cv2.imwrite(str(f), np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, wide - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows])[..., ::-1])
        print(f)


def again(a):
    out, differ = ROOT / ".work" / "out", {"the card alone": {}, "with 3 GB of the card": {}}
    for way, later in zip(differ, ("speed", "speed_small")):
        for f in sorted((out / later).glob("*/steps.png")):
            x, y = (cv2.imread(str(p)).astype(int) for p in (out / "motion_eval" / "real" / f.parent.name / "steps.png", f))
            differ[way][f.parent.name] = [int((x != y).any(-1).sum()), x[..., 0].size]
    both = [v for way in differ.values() for v in way.values()]
    res = {"what": "the same drawing given to the program twice, hours apart: pixels of steps.png that differ at all, and all its pixels",
           "runs": len(both), "exactly_the_same": sum(n == 0 for n, _ in both), "most": round(max(n / of for n, of in both), 4), "each": differ}
    (ROOT / "Results" / "motion" / "again.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["draw", "score", "look", "again"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[5, 6, 7])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--minutes", type=float, default=600, help="draw: stop after this time")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=24, help="score: processor threads for all workers together")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"draw": draw, "score": score, "look": look, "again": again}[a.job](a)
