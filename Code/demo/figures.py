"""Figures for the README and the slides, made from the program's own data and outputs.

  python Code/demo/figures.py pairs            training pairs (3D characters, CC0)
  python Code/demo/figures.py motions          some of the recorded motions
  python Code/demo/figures.py prompts          every prompt that was sent, taken from the saved runs -> Results/prompts.json
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("pipeline", "motion", "synth3d")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import library  # noqa: E402
import retarget as RT  # noqa: E402
import side_skeleton as SS  # noqa: E402
import skeleton_map  # noqa: E402

OUT = ROOT / "Visuals"
INK, MUTED = (21, 27, 44), (85, 96, 114)


def font(size, bold=False):
    for f in (f"C:/Windows/Fonts/calibri{'b' if bold else ''}.ttf", f"DejaVuSans{'-Bold' if bold else ''}.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def write(im: np.ndarray, items: list) -> np.ndarray:
    """items: (text, x, y, size, bold, colour), x is the middle of the text."""
    p = Image.fromarray(im)
    d = ImageDraw.Draw(p)
    for text, x, y, size, bold, colour in items:
        d.text((x, y), text, font=font(size, bold), fill=colour, anchor="ma")
    return np.asarray(p)


def fit(im: np.ndarray, w: int, h: int, back=(255, 255, 255)) -> np.ndarray:
    k = min(w / im.shape[1], h / im.shape[0])
    x = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    out = np.full((h, w, 3), back, np.uint8)
    y0, x0 = h - x.shape[0], (w - x.shape[1]) // 2
    out[y0:y0 + x.shape[0], x0:x0 + x.shape[1]] = x[:h, :w]
    return out


def pairs(ids=None, seed=4, across=3, down=2):
    """Front picture, skeleton, side picture: what the drawing model learns from."""
    d = ROOT / ".work" / "data" / "pairs" / "train"
    rows = {r["id"]: r for r in map(json.loads, open(d / "labels.jsonl", encoding="utf-8"))}
    if ids is None:
        rng, ids, seen = np.random.default_rng(seed), [], set()
        for i in rng.permutation(sorted(rows)):
            r = rows[int(i)]
            if r["view"] == "side" and r["style"] not in seen and r["character"] not in {rows[j]["character"] for j in ids}:
                ids.append(int(i)), seen.add(r["style"])
            if len(ids) == across * down:
                break
    cw, ch, gap = 190, 232, 34
    im = np.full((down * (ch + 46) + 40, across * (3 * cw + gap) - gap, 3), 255, np.uint8)
    text = []
    for k, i in enumerate(ids):
        x0, y0 = (k % across) * (3 * cw + gap), 40 + (k // across) * (ch + 46)
        for j, n in enumerate(("src", "map", "tgt")):
            cell = cv2.imread(str(d / f"{i:06d}_{n}.png"))[..., ::-1]
            im[y0:y0 + ch, x0 + j * cw:x0 + (j + 1) * cw - 4] = cv2.resize(cell, (cw - 4, ch), interpolation=cv2.INTER_AREA)
        text.append((f"style: {rows[i]['style']}", x0 + 1.5 * cw, y0 + ch + 4, 20, False, MUTED))
        if k < across:
            text += [(t, x0 + (j + 0.5) * cw, 8, 21, True, INK) for j, t in enumerate(("front, given", "skeleton", "side, to learn"))]
    cv2.imwrite(str(OUT / "training_pairs.jpg"), write(im, text)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("pairs", ids)


def standard_person():
    """A neutral skeleton to show motions on."""
    leg, torso, arm, r = 104, 72, 72, 21
    front = {"pelvis": (0, 0), "neck": (0, -torso), "head_c": (0, -torso - 9 - r), "head_top": (0, -torso - 9 - 2 * r), "nose": (0, -torso - 9 - r)}
    for s, d in (("l", 1), ("r", -1)):
        front |= {f"{s}_sho": (20 * d, -torso + 4), f"{s}_elb": (24 * d, -torso + 4 + 0.52 * arm), f"{s}_wri": (27 * d, -torso + 4 + arm),
                  f"{s}_hip": (11 * d, 0), f"{s}_knee": (13 * d, leg / 2), f"{s}_ank": (14 * d, leg), f"{s}_toe": (22 * d, leg + 7)}
    front = {k: np.array(v, float) for k, v in front.items()}
    side, foot = SS.predict(front, leg + 9)
    return front, side, leg + 9, foot


def motions(names=("walk", "run", "jump", "wave", "march", "zombie", "penguin", "sneak", "robot", "dance", "punch", "jumping_jacks"), across=3, poses=5):
    front, side, ground, foot = standard_person()
    data, info = library.load()
    seen_from_front = {"wave", "dance", "jumping_jacks", "macarena"}
    cw, ch, step = 640, 300, 116
    down = int(np.ceil(len(names) / across))
    im, text = np.full((down * (ch + 44), across * cw, 3), 255, np.uint8), []
    for k, n in enumerate(names):
        view = "front" if n in seen_from_front else "side"
        sk = front if view == "front" else side
        m = SS.add_nose(RT.retarget(data[n], sk, view, ground, foot), sk)
        x0, y0 = (k % across) * cw, (k // across) * (ch + 44)
        for i in range(poses):
            t = int(i * len(data[n]) / poses)
            at = np.array([x0 + 76 + i * step, y0 + 284 - ground])
            pose = {j: v[t] + at - [sk["pelvis"][0], 0] for j, v in m.items() if isinstance(v, np.ndarray) and v.ndim == 2}
            layer = skeleton_map.draw(pose, im.shape[1::-1], 7)
            im = np.where(layer.any(2, keepdims=True), layer, im)
        text.append((info[n]["words"], x0 + cw / 2 - 12, y0 + ch - 6, 27, True, INK))
    cv2.imwrite(str(OUT / "recorded_motions.png"), cv2.resize(write(im, text), None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)[..., ::-1])


def prompts():
    """The prompts as they were saved with the pictures of the first version, and those of the drawing model."""
    import re
    src = (ROOT / "Code" / "synth" / "generate.py").read_text(encoding="utf-8")
    old = {}
    for name in ("sd15", "dreamshaper"):
        rows = [json.loads(x) for x in open(ROOT / ".work" / "data" / "synthetic" / name / "labels.jsonl", encoding="utf-8")]
        rows.sort(key=lambda r: r["file"])
        old[name] = {"pictures": len(rows), "withheld_by_the_safety_checker": sum(r["blocked"] for r in rows), "different_prompts": len({r["prompt"] for r in rows}),
                     "examples": [{k: r[k] for k in ("file", "seed", "prompt")} for r in rows[:3]]}
    joined = lambda pattern: "".join(re.findall(r'"([^"]*)"', re.search(pattern, src, re.S).group(1)))
    klein = (ROOT / "Code" / "pipeline" / "klein.py").read_text(encoding="utf-8")
    scope = {}
    exec(re.search(r"^PROMPTS = \{.*?^\}", klein, re.S | re.M).group(0), scope)
    res = {"first_version": {"used_for": "training pictures for the joint finder; the animation itself used no prompt", "template": joined(r"prompt = \((.*?)\)\n"), "negative_prompt": joined(r"NEGATIVE = \((.*?)\)\n"),
                             "settings": "20 steps, guidance 7.0, OpenPose ControlNet", "sets": old},
           "side_view": {"used_for": "drawing the side and front view, the same text for every picture", "model": "FLUX.2 [klein] 4B with our LoRA", **scope["PROMPTS"]}}
    (ROOT / "Results" / "prompts.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1)[:1500])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"pairs": pairs, "motions": motions, "prompts": prompts}[name]()
