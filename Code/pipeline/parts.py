"""Which pixel belongs to which body part.

from_skeleton: no training; grows each part from its bone and stops at the edges of the drawing.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import watershed

from puppet import FARM_L, FARM_R, FOOT_L, FOOT_R, HEAD, SHIN_L, SHIN_R, THIGH_L, THIGH_R, TORSO, UARM_L, UARM_R

BONES = {UARM_L: ("l_sho", "l_elb"), FARM_L: ("l_elb", "l_wri"), UARM_R: ("r_sho", "r_elb"), FARM_R: ("r_elb", "r_wri"),
         THIGH_L: ("l_hip", "l_knee"), SHIN_L: ("l_knee", "l_ank"), FOOT_L: ("l_ank", "l_toe"),
         THIGH_R: ("r_hip", "r_knee"), SHIN_R: ("r_knee", "r_ank"), FOOT_R: ("r_ank", "r_toe")}


def skeleton_from_keypoints(kp: np.ndarray, mask: np.ndarray) -> dict:
    """19 detected points (17 COCO + toes) -> the named joints the puppet uses."""
    kp = np.asarray(kp, float)
    names = {"l_sho": 5, "r_sho": 6, "l_elb": 7, "r_elb": 8, "l_wri": 9, "r_wri": 10, "l_hip": 11, "r_hip": 12,
             "l_knee": 13, "r_knee": 14, "l_ank": 15, "r_ank": 16, "l_toe": 17, "r_toe": 18}
    sk = {k: kp[i] for k, i in names.items()}
    sk["pelvis"], sk["neck"] = (sk["l_hip"] + sk["r_hip"]) / 2, (sk["l_sho"] + sk["r_sho"]) / 2
    face = kp[:5].mean(0)
    x = int(np.clip(face[0], 0, mask.shape[1] - 1))
    w = max(3, int(0.15 * np.linalg.norm(kp[3] - kp[4]) + 2))
    column = np.nonzero(mask[: max(int(sk["neck"][1]), 2), max(x - w, 0): x + w].any(1))[0]
    top = column.min() if len(column) else 2 * face[1] - sk["neck"][1]
    chin = face[1] + 0.55 * (sk["neck"][1] - face[1])
    sk["head_top"] = np.array([face[0], float(top)])
    sk["head_c"] = np.array([face[0], (top + chin) / 2])
    sk["nose"] = kp[0]
    return sk


def only_character(mask: np.ndarray, sk: dict) -> np.ndarray:
    """Keep the pieces that belong to the figure with this skeleton; a neighbour's drawing on the same page goes.

    A piece stays if a bone passes through or next to it, or if it lies inside the outline around such pieces
    (eyes, buttons, a crown just above the head)."""
    H, W = mask.shape
    tall = max(max(v[1] for v in sk.values()) - sk["head_top"][1], 20)
    bones = np.zeros((H, W), np.uint8)
    pt = lambda k: (int(round(sk[k][0])), int(round(sk[k][1])))
    for a, b in [*BONES.values(), ("pelvis", "neck"), ("neck", "head_c"), ("head_c", "head_top"), ("l_sho", "r_sho"), ("l_hip", "r_hip")]:
        cv2.line(bones, pt(a), pt(b), 1, max(3, int(0.05 * tall)))
    cv2.circle(bones, pt("head_c"), max(3, int(0.8 * np.linalg.norm(sk["head_top"] - sk["head_c"]))), 1, -1)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    on = np.bincount(lab[(bones > 0) & (mask > 0)], minlength=n)
    main = [i for i in range(1, n) if on[i] > 0]
    if not main:
        return mask
    ys, xs = np.nonzero(np.isin(lab, main))
    hull = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
    hull = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=max(1, int(0.03 * tall)))
    inside = np.bincount(lab[(hull > 0) & (mask > 0)], minlength=n)
    keep = main + [i for i in range(1, n) if i not in main and inside[i] > 0.8 * stat[i, cv2.CC_STAT_AREA]]
    return np.isin(lab, keep).astype(mask.dtype)


def from_skeleton(rgba: np.ndarray, mask: np.ndarray, sk: dict) -> np.ndarray:
    H, W = mask.shape
    h = np.ptp(np.nonzero(mask)[0])
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    markers = np.zeros((H, W), np.int32)
    pt = lambda p: (int(round(p[0])), int(round(p[1])))
    # Torso: the box between shoulders and hips, pulled in a little.
    quad = np.array([sk["l_sho"], sk["r_sho"], sk["r_hip"], sk["l_hip"]])
    c = quad.mean(0)
    cv2.fillConvexPoly(markers, (c + (quad - c) * np.array([0.62, 0.9])).round().astype(np.int32), int(TORSO))
    r = 0.5 * np.linalg.norm(sk["head_top"] - sk["head_c"])
    cv2.circle(markers, pt(sk["head_c"]), max(2, int(r)), int(HEAD), -1)
    for label, (a, b) in BONES.items():
        a, b = np.asarray(sk[a]), np.asarray(sk[b])
        t0 = 0.3 if label in (UARM_L, UARM_R, THIGH_L, THIGH_R) else 0.12
        t1 = 1.25 if label in (FARM_L, FARM_R) else 0.95
        mid = [dt[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))] for x, y in (a + t * (b - a) for t in (0.4, 0.55, 0.7))]
        width = max(1, int(0.55 * min(np.median(mid), 0.05 * h)))
        cv2.line(markers, pt(a + t0 * (b - a)), pt(a + t1 * (b - a)), int(label), width)
    markers[~mask.astype(bool)] = 0
    grey = cv2.GaussianBlur(cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2LAB), (0, 0), max(0.8, h / 900)).astype(np.float32)
    edge = np.sqrt(sum(cv2.Sobel(grey[..., i], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(grey[..., i], cv2.CV_32F, 0, 1) ** 2 for i in range(3)))
    edge = np.minimum(edge, np.percentile(edge[mask > 0], 97))
    return watershed(edge, markers, mask=mask.astype(bool), compactness=0.0).astype(np.uint8)
