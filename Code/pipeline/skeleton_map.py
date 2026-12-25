"""The picture of a skeleton that tells the drawing model which pose and which side we want."""
from __future__ import annotations

import cv2
import numpy as np

# Our right side is orange and pink, our left side blue and green. Order: far side first (we look at the right side).
BONES = (("l_sho", "l_elb", (30, 90, 250)), ("l_elb", "l_wri", (90, 170, 255)),
         ("l_hip", "l_knee", (20, 160, 60)), ("l_knee", "l_ank", (110, 220, 130)), ("l_ank", "l_toe", (190, 255, 190)),
         ("r_hip", "r_knee", (180, 30, 120)), ("r_knee", "r_ank", (240, 100, 190)), ("r_ank", "r_toe", (255, 190, 230)),
         ("l_sho", "r_sho", (150, 150, 150)), ("l_hip", "r_hip", (150, 150, 150)), ("neck", "pelvis", (150, 150, 150)),
         ("r_sho", "r_elb", (250, 110, 30)), ("r_elb", "r_wri", (255, 180, 110)))
HEAD = (250, 200, 60)
AFTER = {"arm": ("elb", "wri"), "leg": ("knee", "ank", "toe")}  # joints of a limb, without the one at the body


def without(kp: dict, limbs) -> dict:
    """The skeleton of a character that does not have these limbs (arm_l, arm_r, leg_l, leg_r)."""
    gone = {f"{n[-1]}_{j}" for n in limbs for j in AFTER[n[:3]]}
    return {k: v for k, v in kp.items() if k not in gone}


def near_side(limbs) -> tuple:
    """The missing limbs as we draw them from the side: the only arm or the only leg is the near one. As the far one it would lie
    half behind the body, and the drawing model does not keep to that: it draws the only arm in front."""
    return tuple(n if f"{n[:3]}_l" in limbs else f"{n[:3]}_l" for n in limbs)


def draw(kp: dict, size: tuple, width: float = 11.0) -> np.ndarray:
    """kp: joint -> (x, y) with NAMES of retarget.py and "nose"; bones of missing joints are left out. size: (W, H). Returns uint8 RGB."""
    W, H = size
    s = 2
    im = np.zeros((H * s, W * s, 3), np.uint8)
    pt = lambda n: tuple(int(round(v * s)) for v in kp[n])
    w = int(round(width * s))
    there = lambda bones: [b for b in bones if b[0] in kp and b[1] in kp]
    for a, b, colour in there(BONES[:-2]):
        cv2.line(im, pt(a), pt(b), colour, w, cv2.LINE_AA)
    c, top = np.array(kp["head_c"], float), np.array(kp["head_top"], float)
    r = max(4, int(round(np.linalg.norm(top - c) * s)))
    cv2.line(im, pt("neck"), pt("head_c"), (150, 150, 150), w, cv2.LINE_AA)
    cv2.circle(im, pt("head_c"), r, HEAD, max(2, w // 2), cv2.LINE_AA)
    cv2.line(im, pt("head_c"), pt("nose"), HEAD, w, cv2.LINE_AA)
    for a, b, colour in there(BONES[-2:]):
        cv2.line(im, pt(a), pt(b), colour, w, cv2.LINE_AA)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
