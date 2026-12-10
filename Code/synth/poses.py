"""Random humanoid skeletons (adult, cartoon and chibi proportions) and their OpenPose drawing.

The skeleton is drawn first and the image is generated from it, so every image comes with joint labels.
Keypoints: 19 = COCO-17 + toe tips (17 left, 18 right); left/right are the character's own.
"""
from __future__ import annotations

import cv2
import numpy as np

W, H = 512, 768
PROPORTIONS = {"adult": (0.13, 0.17), "cartoon": (0.20, 0.28), "chibi": (0.34, 0.44)}  # head / body height
VIEWS = ("front", "front_walk", "side_walk")


def _polar(origin, angle_deg, length):
    a = np.radians(angle_deg)  # 0 = straight down, positive = towards image right
    return origin + length * np.array([np.sin(a), np.cos(a)])


def sample_pose(rng: np.random.Generator, build: str, view: str) -> np.ndarray:
    kp = np.zeros((19, 2))
    body = H * rng.uniform(0.72, 0.84)
    top = (H - body) * rng.uniform(0.35, 0.65)
    head = body * rng.uniform(*PROPORTIONS[build])
    cx = W / 2 + rng.uniform(-25, 25)
    side = view == "side_walk"
    face = rng.choice([-1.0, 1.0]) if side else 0.0

    neck = np.array([cx, top + head * 1.05])
    rest = top + body - neck[1]
    torso, leg = rest * rng.uniform(0.40, 0.46), rest * rng.uniform(0.50, 0.55)
    sho_w = (0.06 if side else rng.uniform(0.30, 0.38)) * min(torso * 1.6, head * 2.2)
    sho_w = max(sho_w, 6.0)
    hip_w = max(sho_w * rng.uniform(0.55, 0.75), 5.0)
    mid_hip = neck + (0, torso)

    # Front view: the character's left side is on the image's right.
    for sign, sho, elb, wri, hip, knee, ank, toe, eye, ear in (
            (1, 5, 7, 9, 11, 13, 15, 17, 1, 3), (-1, 6, 8, 10, 12, 14, 16, 18, 2, 4)):
        kp[sho] = neck + (sign * sho_w, torso * 0.06)
        kp[hip] = mid_hip + (sign * hip_w, 0)
        arm = torso * rng.uniform(0.52, 0.62)
        if view == "side_walk":
            swing = face * sign * rng.uniform(10, 40)
            kp[elb] = _polar(kp[sho], swing, arm)
            kp[wri] = _polar(kp[elb], swing + face * rng.uniform(0, 35), arm * 0.92)
            thigh = -face * sign * rng.uniform(8, 32)
            kp[knee] = _polar(kp[hip], thigh, leg * 0.5)
            kp[ank] = _polar(kp[knee], thigh - face * rng.uniform(0, 30), leg * 0.46)
            kp[toe] = kp[ank] + (face * leg * 0.10, leg * 0.04)
        else:
            out = sign * rng.uniform(6, 55)
            kp[elb] = _polar(kp[sho], out, arm)
            kp[wri] = _polar(kp[elb], out * rng.uniform(0.2, 1.1), arm * 0.92)
            spread = sign * rng.uniform(0, 11)
            kp[knee] = _polar(kp[hip], spread, leg * 0.5)
            kp[ank] = _polar(kp[knee], spread * rng.uniform(0.3, 1.0), leg * 0.46)
            kp[toe] = kp[ank] + (sign * leg * 0.06, leg * 0.07)
    if view == "front_walk":
        knee, ank, toe = (13, 15, 17) if rng.random() < 0.5 else (14, 16, 18)
        up = leg * rng.uniform(0.06, 0.16)
        kp[knee] -= (0, up * 0.6)
        kp[ank] -= (0, up)
        kp[toe] -= (0, up)

    centre = neck - (0, head * 0.52)
    if side:
        kp[0] = centre + (face * head * 0.42, head * 0.05)
        kp[1] = kp[2] = centre + (face * head * 0.28, -head * 0.07)
        kp[3] = kp[4] = centre + (-face * head * 0.05, 0)
    else:
        kp[0] = centre + (0, head * 0.10)
        kp[1], kp[2] = centre + (head * 0.15, -head * 0.04), centre + (-head * 0.15, -head * 0.04)
        kp[3], kp[4] = centre + (head * 0.34, 0), centre + (-head * 0.34, 0)
    return kp


_ORDER = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]  # OpenPose-18 from COCO
_LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
          (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
_COLOURS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
            (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
            (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def draw_openpose(kp: np.ndarray) -> np.ndarray:
    """RGB conditioning image in the layout the OpenPose ControlNet was trained on."""
    pts = np.array([(kp[5] + kp[6]) / 2 if i is None else kp[i] for i in _ORDER])
    img = np.zeros((H, W, 3), np.uint8)
    for (a, b), col in zip(_LIMBS, _COLOURS):
        d = pts[b] - pts[a]
        length = float(np.linalg.norm(d))
        if length < 1:
            continue
        poly = cv2.ellipse2Poly(tuple(((pts[a] + pts[b]) / 2).astype(int)), (int(length / 2), 4),
                                int(np.degrees(np.arctan2(d[1], d[0]))), 0, 360, 1)
        cv2.fillConvexPoly(img, poly, col)
    img = (img * 0.6).astype(np.uint8)
    for p, col in zip(pts, _COLOURS):
        cv2.circle(img, tuple(p.astype(int)), 4, col, -1)
    return img
