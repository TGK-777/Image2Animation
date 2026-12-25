"""Characters with a missing arm or leg: does the animation leave them as they are?

  python Code/eval/limbs.py make      the test: 3D characters with limbs taken off, and real drawings without arms or legs
  python Code/eval/limbs.py run       every character twice: the program is told what is missing (--without), and it is not told
  python Code/eval/limbs.py look      sheets for judging by eye
  python Code/eval/limbs.py score     Results/motion/limbs.json, with what was seen on the sheets (Results/motion/limbs_by_eye.json)

3D: the first 12 test characters without a twin among the training characters; what is missing goes round in the order of
KINDS. The limb shrinks into its joint at the body, so the true side view without it is known too. A first round showed that an
only arm or leg on the far side comes apart. So the program now draws an only limb on the near side (skeleton_map.near_side), and
the four characters that showed it (FIRST_ROUND) gave their places to the next four of the list, which nobody had looked at.
Real: the drawings have no mark for missing limbs. The 1,136 test drawings that are not among the 40 of the animation test were
sorted by the length of their marked arms and legs; the 137 with the shortest or most uneven ones were looked at, and those that
clearly have no arms or no legs were taken, before any result was seen. None clearly has exactly one arm or one leg.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DATA, OUT, FILE, EYE = ROOT / ".work" / "data" / "limbs", ROOT / ".work" / "out" / "limbs", ROOT / "Results" / "motion" / "limbs.json", ROOT / "Results" / "motion" / "limbs_by_eye.json"
KINDS = ("right-arm", "left-leg", "arms", "legs", "left-arm", "right-leg")
FIRST_ROUND = ("100avatars-r2_136_SlugPerson", "100avatars-r1_021_Polydancer", "100avatars-r1_049_CaptainLobster", "100avatars-r1_080_Coffee")
REAL = {"arms": (468, 767, 418), "legs": (547, 1065, 339, 395, 509)}  # numbers in the list of test drawings that are not among the 40
WAYS = {"told": True, "not_told": False}
FOUND = {"arm_l": (7, 9), "arm_r": (8, 10), "leg_l": (13, 15, 17), "leg_r": (14, 16, 18)}  # places of these joints in the answer of the joint finder


def one_3d(job):
    """front.png (what the program gets), side.png (true side view in the open pose) and walk.png (12 true frames)."""
    k, name, word = job
    import animate_character as A
    import character as C
    import library
    import looks
    import pairs as PR
    import puppet as P
    import retarget as RT
    import skeleton_map
    import test_set as T
    from bvh import J
    limbs, rng, pose = A.LIMBS[word], np.random.default_rng([12, k]), C.pose
    ch = C.load({f"{p.parent.name}_{p.stem}": p for p in PR.files("test")}[name])

    def shorter(ch, person, index):
        V, N, kp = pose(ch, person, index)
        for n in limbs:
            w = ch.part_w[:, [part - 1 for part in P.LIMB[n][0]]].sum(1, keepdims=True)
            V = V + w * (kp[f"{n[-1]}_{'sho' if n[:3] == 'arm' else 'hip'}"] - V)
        return V, N, kp

    C.pose = shorter  # view_of poses the character through it
    try:
        motions, _ = library.load()
        front = (PR.view_of(ch, PR.standing(rng), 0.0, 1), 0.0)
        limbs = skeleton_map.near_side(limbs)  # from here on seen from the side
        legs = [n[-1] for n in ("leg_l", "leg_r") if n not in limbs]
        walk = motions["hop" if len(legs) == 1 else "walk"]
        if legs == ["r"]:
            walk = RT.mirrored(walk)
        up = np.maximum(np.min([walk[:, J[f"{s}_{j}"], 1] - np.percentile(walk[:, J[f"{s}_{j}"], 1], 5) for s in legs for j in ("ank", "toe")], 0) - 0.06, 0) if legs else np.zeros(len(walk))
        at = [int(i * len(walk) / T.FRAMES) for i in range(T.FRAMES)]
        still = {"front": front, "side": (PR.view_of(ch, library.open_pose("side"), 90.0, 1), 90.0)}
        frames = [PR.view_of(ch, walk[i], 90.0, 1) for i in at]
        reach = max(max(v[4] - v[2]["pelvis"][0], v[2]["pelvis"][0] - v[3]) for v in frames)
        scale = min(520.0, *((PR.SIZE[0] - 20) / (v[4] - v[3]) for v, _ in still.values()), (T.WIDE[0] / 2 - 10) / reach, (PR.GROUND - 100) / max(v[5] for v in [*frames, *(v for v, _ in still.values())]))
        leg = np.linalg.norm(ch.rest[ch.bone["leftUpperLeg"]] - ch.rest[ch.bone["leftFoot"]]) * scale
        drawn = {n: C.draw(ch, *v[:3], yaw, PR.SIZE, scale, PR.GROUND, PR.SIZE[0] / 2 - (v[3] + v[4]) / 2 * scale) for n, (v, yaw) in still.items()}
        st = looks.sample(rng) | {"kind": T.STYLES[k % len(T.STYLES)], "hue": 0.0, "sat": 1.0, "gain": 1.0, "blur": 0.0, "wobble": 1.0}
        colours = looks.palette(list(drawn.values()), 10, 3)
        d = DATA / f"{word}_{name}"
        d.mkdir(parents=True, exist_ok=True)
        for n, x in drawn.items():
            T.write(d / f"{n}.png", T.rgba(looks.paint(x, st, colours, rng)))
        T.write(d / "walk.png", np.hstack([T.rgba(looks.paint(C.draw(ch, *v[:3], 90.0, T.WIDE, scale, PR.GROUND - up[i] * leg, T.WIDE[0] / 2 - v[2]["pelvis"][0] * scale), st, colours, rng)) for v, i in zip(frames, at)]))
    finally:
        C.pose = pose
    return {"name": f"{word}_{name}", "kind": "synthetic", "without": word, "file": f"{word}_{name}/front.png"}


def make(a):
    twins = json.loads((ROOT / "Results/turn/sisters.json").read_text())["with_a_sister"]
    names = [n for n in json.loads((ROOT / ".work/data/test3d/list.json").read_text()) if n not in twins]
    spare = iter(range(a.n, len(names)))
    places = [next(spare) if n in FIRST_ROUND else k for k, n in enumerate(names[: a.n])]
    DATA.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        rows = pool.map(one_3d, [(i, names[i], KINDS[k % len(KINDS)]) for k, i in enumerate(places)], chunksize=1)
    folder = ROOT / ".work/data/amateur"
    others = {r["image"] for r in json.loads((ROOT / ".work/data/real_test/list.json").read_text())}
    free = [r for r in map(json.loads, open(folder / "test.jsonl", encoding="utf-8")) if r["image"] not in others]
    for word, numbers in REAL.items():
        for i in numbers:
            x, y, w, h = free[i]["bbox"]
            p, im = 0.08 * h, cv2.imread(str(folder / free[i]["image"]))  # the same crop as in real_set.py
            cv2.imwrite(str(DATA / f"{word}_drawing{i}.png"), im[max(0, int(y - p)):int(y + h + p), max(0, int(x - p)):int(x + w + p)])
            rows.append({"name": f"{word}_drawing{i}", "kind": "real", "without": word, "file": f"{word}_drawing{i}.png"})
    (DATA / "list.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "characters")


def characters() -> list:
    return json.loads((DATA / "list.json").read_text())


def run(a):
    import animate_character as A
    import motion_eval as ME
    studio, t0, k = A.Studio(), time.time(), 0
    for r in characters():
        for way, told in WAYS.items():
            d = OUT / way / r["name"]
            if (d / "walk.png").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            c = studio.read(DATA / r["file"], without=sorted(A.LIMBS[r["without"]]) if told else ())
            if (d / "drawn.png").exists():
                c["side_drawn"] = cv2.imread(str(d / "drawn.png"))[..., ::-1].copy()
            shows = {m: studio.perform(c, m) for m in ("run", "walk")}
            cv2.imwrite(str(d / "drawn.png"), c["side_drawn"][..., ::-1])
            cv2.imwrite(str(d / "steps.png"), A.steps_picture(c)[..., ::-1])
            ME.write(d / "side.png", c["side_rgba"])
            for m, s in shows.items():
                ME.write(d / f"{m}.png", ME.strip(s["frames"]))
            k += 1
            print(r["name"], way, f"{(time.time() - t0) / k:.1f} s each", flush=True)


def look(a):
    """The picture, then for both ways the side view and three pictures of the walk."""
    import film
    import motion_eval as ME

    def cell(im, text=""):
        im = film.over(im, (255, 255, 255)) if im.shape[2] == 4 else im
        im = cv2.resize(im, (round(im.shape[1] * 250 / im.shape[0]), 250), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, 24, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        return cv2.putText(im, text, (2, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 0), 1, cv2.LINE_AA)

    rows = []
    for r in (r for r in characters() if all((OUT / way / r["name"] / "walk.png").exists() for way in WAYS)):
        im = cv2.imread(str(DATA / r["file"]), cv2.IMREAD_UNCHANGED)
        cells = [cell(im[..., [2, 1, 0, 3][: im.shape[2]]], r["name"][:26])]
        for way in WAYS:
            d = OUT / way / r["name"]
            cells += [cell(cv2.imread(str(d / "drawn.png"))[..., ::-1], way)] + [cell(f) for f in ME.split(d / "walk.png")[:9:4]]
        rows.append(np.hstack(cells))
    for k in range(0, len(rows), 5):
        wide = max(x.shape[1] for x in rows[k:k + 5])
        f = OUT / f"look_{k // 5}.png"
        cv2.imwrite(str(f), np.vstack([cv2.copyMakeBorder(x, 0, 0, 0, wide - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in rows[k:k + 5]])[..., ::-1])
        print(f)


def score(a):
    """What the eye saw on the sheets, how much of the true side view is covered (3D characters), and how sure the joint finder was
    of joints that are not there: could the program have noticed by itself?"""
    import animate_character as A
    import turn_eval as TE
    seen, studio, each = json.loads(EYE.read_text(encoding="utf-8")), A.Studio(device=a.device), {}
    sure = {"missing": [], "there": []}
    for r in characters():
        e = each[r["name"]] = {"kind": r["kind"], "without": r["without"]}
        s = np.ravel(studio.read(DATA / r["file"])["scores"])
        for limb, joints in FOUND.items():
            sure["missing" if limb in A.LIMBS[r["without"]] else "there"].append(round(float(s[list(joints)].min()), 3))
        for way in WAYS:
            e[way] = dict(seen["each"][r["name"]][way])
            if r["kind"] == "synthetic":
                true = TE.read(DATA / r["name"] / "side.png")
                mine = TE.align(TE.read(OUT / way / r["name"] / "side.png"), true)[0][..., 3] > 127
                e[way]["overlap"] = round(float((mine & (true[..., 3] > 127)).sum() / (mine | (true[..., 3] > 127)).sum()), 3)
    res = {"what": "characters with a missing arm or leg; told: the program was given --without", "judge": seen["judge"], "rule": seen["rule"],
           "certainty_of_the_joint_finder": {k: {"limbs": len(v), "lowest": min(v), "median": round(float(np.median(v)), 3), "highest": max(v)} for k, v in sure.items()}, "each": each}
    for kind in ("real", "synthetic"):
        rows = [e for e in each.values() if e["kind"] == kind]
        res[kind] = {"characters": len(rows)} | {way: {"limbs_right": sum(e[way]["limbs_right"] for e in rows), "keep": sum(e[way]["verdict"] != "wrong" for e in rows)} for way in WAYS}
        if kind == "synthetic":
            for way in WAYS:
                res[kind][way]["overlap"] = round(float(np.mean([e[way]["overlap"] for e in rows])), 3)
    FILE.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "each"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["make", "run", "look", "score"])
    ap.add_argument("--n", type=int, default=12, help="number of 3D characters")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="cpu", help="for score")
    a = ap.parse_args()
    {"make": make, "run": run, "look": look, "score": score}[a.step](a)


if __name__ == "__main__":
    main()
