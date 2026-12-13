"""A short video of the pipeline's steps, so a person can check the skeleton before trusting the walk.

Input picture -> background removed -> joints, one group at a time -> mesh -> walk with the skeleton -> walk.
A wrong joint is corrected in <name>_rig.json and the picture is run again with --keypoints.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rig import (L_ANK, L_EAR, L_ELB, L_EYE, L_HIP, L_KNEE, L_SHO, L_TOE, L_WRI, NOSE,
                 R_ANK, R_EAR, R_ELB, R_EYE, R_HIP, R_KNEE, R_SHO, R_TOE, R_WRI)

BG = (236, 238, 242)  # colours here are RGB
INK = (30, 34, 40)
GREY = (90, 96, 108)
LEFT, RIGHT, MID, UNSURE = (31, 105, 210), (226, 118, 0), (70, 74, 84), (214, 39, 40)
UNSURE_BELOW = 0.5  # the same limit as "low_confidence_joints" in summary.json
PANEL_H, TITLE_H, FOOT_H = 560, 78, 34

NAMES = {NOSE: "nose", L_SHO: "L shoulder", R_SHO: "R shoulder", L_ELB: "L elbow", R_ELB: "R elbow",
         L_WRI: "L wrist", R_WRI: "R wrist", L_HIP: "L hip", R_HIP: "R hip", L_KNEE: "L knee",
         R_KNEE: "R knee", L_ANK: "L ankle", R_ANK: "R ankle"}
GROUPS = (("head", (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)), ("shoulders", (L_SHO, R_SHO)),
          ("elbows and wrists", (L_ELB, R_ELB, L_WRI, R_WRI)), ("hips", (L_HIP, R_HIP)),
          ("knees and ankles", (L_KNEE, R_KNEE, L_ANK, R_ANK, L_TOE, R_TOE)))
LIMBS = ((L_SHO, R_SHO, MID), (L_HIP, R_HIP, MID),
         (L_SHO, L_ELB, LEFT), (L_ELB, L_WRI, LEFT), (L_HIP, L_KNEE, LEFT), (L_KNEE, L_ANK, LEFT), (L_ANK, L_TOE, LEFT),
         (R_SHO, R_ELB, RIGHT), (R_ELB, R_WRI, RIGHT), (R_HIP, R_KNEE, RIGHT), (R_KNEE, R_ANK, RIGHT),
         (R_ANK, R_TOE, RIGHT))


def _colour(joint: int):
    if joint == NOSE:
        return MID
    return LEFT if joint % 2 else RIGHT  # odd numbers are the character's left in this joint layout


def draw_skeleton(img: np.ndarray, kp: np.ndarray, scores: np.ndarray, visible) -> np.ndarray:
    """Bones and joints of the visible joints on an RGB image. A red ring marks a joint the model is unsure of."""
    out, seen = img.copy(), set(visible)
    r = max(4, img.shape[0] // 110)
    pt = lambda p: (int(round(p[0])), int(round(p[1])))
    lines = [(kp[a], kp[b], c) for a, b, c in LIMBS if a in seen and b in seen]
    if {L_SHO, R_SHO} <= seen:
        neck = (kp[L_SHO] + kp[R_SHO]) / 2
        if NOSE in seen:
            lines.append((neck, kp[NOSE], MID))
        if {L_HIP, R_HIP} <= seen:
            lines.append((neck, (kp[L_HIP] + kp[R_HIP]) / 2, MID))
    for a, b, c in lines:  # white underneath, so bones show on dark art
        cv2.line(out, pt(a), pt(b), (255, 255, 255), r + 3, cv2.LINE_AA)
        cv2.line(out, pt(a), pt(b), c, r - 1, cv2.LINE_AA)
    for j in sorted(seen):
        small = j in (L_EYE, R_EYE, L_EAR, R_EAR, L_TOE, R_TOE)
        rad = max(2, r // 2) if small else r
        cv2.circle(out, pt(kp[j]), rad + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, pt(kp[j]), rad, _colour(j), -1, cv2.LINE_AA)
        if scores[j] < UNSURE_BELOW:
            cv2.circle(out, pt(kp[j]), rad + 6, UNSURE, 3, cv2.LINE_AA)
    return out


def _on(bgra: np.ndarray, back: np.ndarray) -> np.ndarray:
    a = bgra[..., 3:4].astype(np.float32) / 255
    return (bgra[..., 2::-1] * a + back * (1 - a)).astype(np.uint8)


def _checker(h: int, w: int, cell: int = 16) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    return np.where((((ys // cell) + (xs // cell)) % 2 == 0)[..., None], (255, 255, 255), (214, 217, 224)).astype(np.uint8)


class _Video:
    def __init__(self, width: int):
        self.width = width
        self.frames: list[Image.Image] = []
        self.ms: list[int] = []
        self.big, self.small = ImageFont.load_default(size=22), ImageFont.load_default(size=15)

    def add(self, panel: np.ndarray, title: str, note: str, ms: int, labels=(), legend=False):
        """One frame: title and note on top, the picture in the middle, the colour legend below."""
        canvas = Image.new("RGB", (self.width, TITLE_H + PANEL_H + FOOT_H), BG)
        h, w = panel.shape[:2]
        x0, y0 = (self.width - w) // 2, TITLE_H + (PANEL_H - h) // 2
        canvas.paste(Image.fromarray(panel), (x0, y0))
        d = ImageDraw.Draw(canvas)
        d.text((self.width / 2, 24), title, font=self.big, fill=INK, anchor="mm")
        d.text((self.width / 2, 56), note, font=self.small, fill=GREY, anchor="mm")
        for text, (x, y), colour, to_the_right in labels:
            d.text((x0 + x + (16 if to_the_right else -16), y0 + y), text, font=self.small, fill=colour,
                   anchor="lm" if to_the_right else "rm", stroke_width=3, stroke_fill=(255, 255, 255))
        if legend:
            parts = (("blue: character's left", LEFT), ("orange: character's right", RIGHT), ("red ring: unsure", UNSURE))
            gap = 26
            x = (self.width - sum(d.textlength(t, font=self.small) for t, _ in parts) - gap * 2) / 2
            for text, colour in parts:
                d.text((x, TITLE_H + PANEL_H + FOOT_H / 2), text, font=self.small, fill=colour, anchor="lm")
                x += d.textlength(text, font=self.small) + gap
        self.frames.append(canvas)
        self.ms.append(ms)

    def save(self, path):
        # One palette for all frames: parts that do not move stay identical, so the file stays small.
        picks = self.frames[::max(1, len(self.frames) // 12)]
        montage = Image.new("RGB", (picks[0].width * len(picks), picks[0].height))
        for i, f in enumerate(picks):
            montage.paste(f, (i * f.width, 0))
        keys = (BG, INK, GREY, LEFT, RIGHT, MID, UNSURE, (255, 255, 255))  # kept exact
        found = montage.quantize(256 - len(keys), method=Image.Quantize.MEDIANCUT).getpalette()
        palette = Image.new("P", (1, 1))
        palette.putpalette(found[:3 * (256 - len(keys))] + [v for c in keys for v in c])
        frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=self.ms, loop=0)


def write(path, source, walk, poses, scores, verts, tris, *, background: str, fps: int = 16):
    """walk: BGRA frames; poses (T, 19, 2) and mesh verts are in the pixels of those frames; frame 0 is at rest."""
    fh, fw = walk[0].shape[:2]
    zoom = min(PANEL_H / fh, 620 / fw)
    size = (int(round(fw * zoom)), int(round(fh * zoom)))
    walk = [cv2.resize(f, size, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC) for f in walk]
    poses, verts = poses * zoom, verts * zoom
    plain = np.full((size[1], size[0], 3), BG, np.uint8)
    rest, kp = _on(walk[0], plain), poses[0]
    video = _Video(max(size[0] + 240, 640))

    original = Image.open(source).convert("RGBA")
    k = min((video.width - 40) / original.width, PANEL_H / original.height)
    original = original.resize((max(1, int(original.width * k)), max(1, int(original.height * k))), Image.LANCZOS)
    first = Image.alpha_composite(Image.new("RGBA", original.size, BG + (255,)), original).convert("RGB")
    video.add(np.asarray(first), "1. Input picture", "what the system is given", 1500)
    video.add(_on(walk[0], _checker(size[1], size[0])), "2. Background", background, 1500)

    mid_x = (kp[L_HIP, 0] + kp[R_HIP, 0]) / 2
    seen: list[int] = []
    for group, joints in GROUPS:
        seen += joints
        labels = [(NAMES[j], (kp[j, 0], kp[j, 1]), _colour(j), kp[j, 0] >= mid_x) for j in joints if j in NAMES]
        video.add(draw_skeleton(rest, kp, scores, seen), f"3. Joints: {group}", "is each dot in the right place?",
                  1300, labels, legend=True)

    body = list(NAMES)
    worst = min(body, key=lambda j: scores[j])
    note = "joints given by hand" if np.all(scores == 1) else f"least sure: {NAMES[worst]} (confidence {scores[worst]:.2f})"
    video.add(draw_skeleton(rest, kp, scores, seen), "3. Full skeleton: check it", note, 3000, legend=True)

    lines = rest.copy()
    for t in verts.round().astype(int)[tris]:
        cv2.polylines(lines, [t], True, (60, 110, 200), 1, cv2.LINE_AA)
    mesh = cv2.addWeighted(lines, 0.45, rest, 0.55, 0)  # thinned, so the drawing stays readable
    video.add(mesh, "4. Triangle mesh", "the drawing bends with the bones", 1500)

    ms = int(1000 / fps)
    for _ in range(2):
        for f, p in zip(walk, poses):
            video.add(draw_skeleton(_on(f, plain), p, scores, seen), "5. Walk, with the skeleton",
                      "front view", ms, legend=True)
    for _ in range(2):
        for f in walk:
            video.add(_on(f, plain), "5. Walk", "front view", ms)
    video.save(path)
