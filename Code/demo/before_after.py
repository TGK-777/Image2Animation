"""Videos that show the old system and the new system on the same picture.

  python Code/demo/before_after.py pictures... --out .work/out/before_after
  python Code/demo/before_after.py pictures... --note "Does not work: the arms were not found"

Left the picture, in the middle the old system exactly as it was (one fixed walk for everybody), right the new system with
several recorded motions. Nothing is edited by hand: both sides are the direct output of the programs.
Also writes parade.mp4: all characters of the call walking over one floor, each at the speed of its own steps.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "motion", "synth3d", "eval")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import film  # noqa: E402

SIZE = (1280, 720)
INK, PAPER, SHEET, SKY, FLOOR = (43, 42, 51), (251, 246, 233), (255, 253, 246), (236, 242, 250), (206, 214, 226)
BOX = {"given": (24, 96, 300, 560), "old": (348, 96, 360, 560), "new": (732, 96, 524, 560)}  # x, y, width, height


def font(size: int, bold: bool = False):
    for f in (("trebucbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("trebuc.ttf", "segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def fit(im: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / im.shape[1], h / im.shape[0])
    return cv2.resize(im, (max(1, round(im.shape[1] * s)), max(1, round(im.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def board(picture: np.ndarray, title: str, note: str = "") -> np.ndarray:
    """Everything that does not move."""
    im = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(im)
    d.text((24, 22), title, INK, font(34, True))
    heads = {"given": "The picture", "old": "Before: the same walk for everyone", "new": "Now: recorded motion, fitted to its body"}
    for k, (x, y, w, h) in BOX.items():
        d.rounded_rectangle((x - 3, y - 3, x + w + 2, y + h + 2), 10, fill=SHEET, outline=INK, width=3)
        size = 22
        while d.textlength(heads[k], font(size, True)) > w:
            size -= 1
        d.text((x, y + h + 12), heads[k], INK, font(size, True))
    if note:
        d.text((SIZE[0] - 24, 30), note, (179, 38, 30), font(24, True), anchor="ra")
    out = np.array(im)
    x, y, w, h = BOX["given"]
    p = fit(picture, w - 20, h - 20)
    oy, ox = y + (h - p.shape[0]) // 2, x + (w - p.shape[1]) // 2
    out[oy:oy + p.shape[0], ox:ox + p.shape[1]] = p
    return out


def caption(text: str, width: int) -> np.ndarray:
    """RGBA label for the name of the motion."""
    f = font(26, True)
    w = int(ImageDraw.Draw(Image.new("RGB", (8, 8))).textlength(text, f)) + 28
    im = Image.new("RGBA", (min(w, width), 44), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, im.width - 1, 43), 9, fill=(255, 217, 90, 255), outline=INK + (255,), width=3)
    d.text((14, 6), text, INK + (255,), f)
    return np.array(im)


def old_show(path: pathlib.Path, work: pathlib.Path, joints, height: int) -> dict:
    """The old system on this picture; frames scaled to the wanted body height, 16 frames a second as it was."""
    import animate as OLD
    from background import has_transparency, remove_background
    work.mkdir(parents=True, exist_ok=True)
    clean = path if has_transparency(path) else remove_background(path, work / "cleaned")
    OLD.animate(clean, work, joints)
    im = cv2.imread(str(work / f"{clean.stem}_sheet.png"), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]]
    h, w = im.shape[0] // 3, im.shape[1] // 8
    fr = [im[(i // 8) * h:(i // 8 + 1) * h, (i % 8) * w:(i % 8 + 1) * w] for i in range(24)]
    ys, xs = np.nonzero(np.max([f[..., 3] for f in fr], 0) > 127)
    s = height / max(np.ptp(ys), 1)
    s = min(s, (BOX["old"][2] - 16) / w)
    fr = [cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR) for f in fr]
    return {"frames": fr, "speed": 0.0, "origin_x": fr[0].shape[1] / 2, "ground": (ys.max() + 1) * s, "body_height": np.ptp(ys) * s, "body_width": np.ptp(xs) * s * 0.6}


def paste(canvas: np.ndarray, box, pic: np.ndarray):
    x, y, w, h = box
    canvas[y:y + h, x:x + w] = pic


def clip(studio, path: pathlib.Path, work: pathlib.Path, title: str, note: str = "", motions=("auto",), seconds: float = 2.8):
    """Yields the pictures of one before/after video. Also returns the walk (for the parade) through studio.last."""
    c, shows, walk = studio.run(path, motions, saved=studio.saved)
    shows = [s for s in shows if s["motion"] != "idle"]
    height = 370
    try:
        old = old_show(path, work, studio.joints, height)
        before = list(film.scene(old["frames"], old, BOX["old"][2:], 1, SKY, FLOOR))
    except Exception as e:  # shown as it is: the old system gave nothing
        before = [np.full((BOX["old"][3], BOX["old"][2], 3), 240, np.uint8)]
        print("old system:", type(e).__name__, e)
    base = board(c["picture"], title, note)
    studio.last = {"name": c["name"], "walk": next((s for s in shows if s["motion"] == walk), shows[0]), "c": c, "shows": shows}
    t = 0
    for s in shows:
        small = studio.perform(c, s["motion"], s["view"], round(height / 0.9))
        label = caption(studio.info[s["motion"]]["words"], BOX["new"][2] - 20)
        n = max(1, round(seconds * 30 / len(small["frames"])))
        for pic in film.scene(small["frames"], small, BOX["new"][2:], n, SKY, FLOOR):
            out = base.copy()
            paste(out, BOX["new"], pic)
            paste(out, BOX["old"], before[int(t * 16 / 30) % len(before)])
            x, y = BOX["new"][0] + 12, BOX["new"][1] + 12
            a = label[..., 3:] / 255.0
            h, w = label.shape[:2]
            out[y:y + h, x:x + w] = label[..., :3] * a + out[y:y + h, x:x + w] * (1 - a)
            t += 1
            yield out


def parade(walks: list, size=(1920, 720), seconds: float = 14.0, height: int = 400):
    """All characters cross one floor. Each moves exactly as fast as its own feet push, so no foot slides."""
    W, H = size
    y0 = int(H * 0.88)
    back = np.empty((H, W, 3), np.float32)
    back[:y0], back[y0:] = SKY, FLOOR
    cv2.line(back, (0, y0), (W, y0), tuple(v - 34.0 for v in FLOOR), 3)
    gap = W / max(len(walks), 1)
    mean = np.mean([w["speed"] for w in walks])
    for t in range(int(seconds * 30)):
        pic = back.copy()
        for x in range(-2, W // 90 + 3):
            cx = int(round((x * 90 - mean * t) % (90 * (W // 90 + 3)) - 90))
            cv2.line(pic, (cx, y0 + 12), (cx - 26, H), tuple(v - 14.0 for v in FLOOR), 5, cv2.LINE_AA)
        for k, s in enumerate(walks):
            f = s["frames"][t % len(s["frames"])]
            h, w = f.shape[:2]
            total = W + 2 * w
            x = int(round((gap * (k + 0.5) + (s["speed"] - mean) * t - s["origin_x"] + w) % total - w))
            y = int(round(y0 - s["ground"])) + (k % 2) * 14
            a0, b0, a1, b1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if a1 > a0 and b1 > b0:
                pic[b0:b1, a0:a1] = film.over(f[b0 - y:b1 - y, a0 - x:a1 - x], pic[b0:b1, a0:a1])
        yield pic.clip(0, 255).astype(np.uint8)


def main():
    import animate_character as A
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pictures", nargs="+")
    ap.add_argument("--out", default=str(ROOT / ".work" / "out" / "before_after"))
    ap.add_argument("--motions", nargs="+", default=["auto"])
    ap.add_argument("--note", default="", help="a line in red, for examples that do not work")
    ap.add_argument("--titles", nargs="+", default=[])
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    ap.add_argument("--reuse", action="store_true", help="take the views that turn_eval.py draw has saved")
    ap.add_argument("--device", default="cuda", help="cpu: works with --reuse")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    studio, walks = A.Studio(a.lora, a.parts, device=a.device), []
    studio.saved = None
    if a.reuse:
        import turn_eval
        studio.saved = turn_eval.drawn_for
    for i, p in enumerate(map(pathlib.Path, a.pictures)):
        t = time.time()
        title = a.titles[i] if i < len(a.titles) else p.stem.replace("_", " ")
        film.mp4(clip(studio, p, out / "old" / p.stem, title, a.note, a.motions), out / f"{p.stem}.mp4", crf=20)
        walks.append(studio.perform(studio.last["c"], studio.last["walk"]["motion"], studio.last["walk"]["view"], 440))
        print(p.stem, [s["motion"] for s in studio.last["shows"]], f"{time.time() - t:.1f} s", flush=True)
    if len(walks) > 1:
        film.mp4(parade(walks), out / "parade.mp4", crf=20)


if __name__ == "__main__":
    main()
