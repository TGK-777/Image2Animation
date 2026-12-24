"""Which pixel belongs to which body part.

from_skeleton: no training; grows each part from its bone and stops at the edges of the drawing.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.segmentation import felzenszwalb, watershed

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
    rows = np.nonzero(mask.any(1))[0]
    least = 0.02 * max(np.ptp(rows) if len(rows) else 0, 50)
    for s in "lr":  # two joints on the same spot would be a bone without a direction
        for a, b, c in (("sho", "elb", "wri"), ("hip", "knee", "ank"), ("knee", "ank", "toe")):
            for p, q, before in ((a, b, None), (b, c, a)):
                if np.linalg.norm(sk[f"{s}_{q}"] - sk[f"{s}_{p}"]) < least:
                    way = sk[f"{s}_{p}"] - sk[f"{s}_{before}"] if before else np.zeros(2)
                    way = way / np.linalg.norm(way) if np.linalg.norm(way) > 1e-6 else np.array([0.0, 1.0])
                    sk[f"{s}_{q}"] = sk[f"{s}_{p}"] + least * way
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


def _to_bone(points: np.ndarray, a, b) -> np.ndarray:
    """Distance of points (x, y) from a bone."""
    a, d = np.asarray(a, float), np.asarray(b, float) - np.asarray(a, float)
    t = np.clip(((points - a) @ d) / max(d @ d, 1e-6), 0, 1)
    return np.linalg.norm(points - a - t[:, None] * d, axis=1)


def tidy(labels: np.ndarray, sk: dict) -> np.ndarray:
    """A body part is one piece near its bone. Small islands take the label around them; what floats free goes to the
    nearest bone; cloth far from an arm or leg (a scarf, a cape) goes with the body."""
    out = labels.copy()
    ys, xs = np.nonzero(out)
    if len(ys) == 0:
        return out
    tall = np.ptp(ys) + 1
    pts = np.stack([xs, ys], 1).astype(float)
    lab = out[ys, xs]
    for n, (a, b) in BONES.items():
        k = lab == n
        if k.any():
            a, b = np.asarray(sk[a], float), np.asarray(sk[b], float)
            if n in (FARM_L, FARM_R):  # the hand goes on after the wrist
                b = a + 1.5 * (b - a)
            far = _to_bone(pts[k], a, b) > (0.13 if n in (UARM_L, FARM_L, UARM_R, FARM_R) else 0.16) * tall
            lab[np.nonzero(k)[0][far]] = TORSO
    out[ys, xs] = lab
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for _ in range(2):
        for n in range(1, 13):
            m, comp, stat, mid = cv2.connectedComponentsWithStats((out == n).astype(np.uint8), connectivity=8)
            if m <= 2:
                continue
            big = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
            for i in range(1, m):
                if i == big or stat[i, cv2.CC_STAT_AREA] > 0.35 * stat[big, cv2.CC_STAT_AREA]:
                    continue
                x, y, w, h = (int(v) for v in stat[i, :4])
                box = slice(max(0, y - 3), y + h + 3), slice(max(0, x - 3), x + w + 3)
                piece = (comp[box] == i).astype(np.uint8)
                near = out[box][(cv2.dilate(piece, ring) > 0) & (piece == 0) & (out[box] > 0)]
                if len(near) >= 3:
                    out[box][piece > 0] = np.bincount(near).argmax()
                elif n not in (HEAD, TORSO):
                    bones = {**BONES, HEAD: ("head_c", "head_top"), TORSO: ("pelvis", "neck")}
                    out[box][piece > 0] = min(bones, key=lambda q: _to_bone(mid[i][None], sk[bones[q][0]], sk[bones[q][1]])[0])
    return out


def snap(labels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Borders between parts follow the lines of the drawing: when most of an evenly coloured area belongs to one part,
    small leftovers of other parts in that area join it (the hem of a shirt that was given to the leg)."""
    seg = felzenszwalb(rgb, scale=120, sigma=0.7, min_size=40)
    seg = np.where(labels > 0, seg + 1, 0)
    n = int(seg.max()) + 1
    count = np.bincount((seg * 13 + labels).ravel(), minlength=n * 13).reshape(n, 13)[:, :13]
    count[0] = 0
    area = np.bincount(labels.ravel(), minlength=13)
    best, total = count[:, 1:].argmax(1) + 1, count[:, 1:].sum(1)
    clear = count[np.arange(n), best] > 0.6 * np.maximum(total, 1)
    move = clear[:, None] & (count < 0.3 * np.maximum(area, 1)[None])  # never most of an arm or leg
    return np.where(move[seg, labels] & (labels > 0), best[seg], labels).astype(labels.dtype)


def loose(labels: np.ndarray, sk: dict) -> np.ndarray:
    """What hangs beside an arm (a scarf, long hair) belongs to the body. What starts at the hand (a sword) stays with it."""
    from puppet import half_width
    out = labels.copy()
    if not labels.any():
        return out
    tall = np.ptp(np.nonzero(labels)[0]) + 1
    for s, (up, low) in (("l", (UARM_L, FARM_L)), ("r", (UARM_R, FARM_R))):
        sho, elb, wri = (np.asarray(sk[f"{s}_{j}"], float) for j in ("sho", "elb", "wri"))
        hand = elb + 1.4 * (wri - elb)
        arm = np.isin(labels, (up, low))
        ys, xs = np.nonzero(arm)
        if len(ys) < 50:
            continue
        wide = max(half_width(arm, sho, elb, 0.035 * tall), half_width(arm, elb, wri, 0.03 * tall))
        pts = np.stack([xs, ys], 1).astype(float)
        away = np.minimum(_to_bone(pts, sho, elb), _to_bone(pts, elb, hand)) > max(1.7 * min(wide, 0.06 * tall), 0.035 * tall)
        far = np.zeros_like(arm)
        far[ys[away], xs[away]] = True
        n, comp = cv2.connectedComponents(far.astype(np.uint8), connectivity=8)
        close = arm & ~far
        for i in range(1, n):
            piece = comp == i
            touch = np.nonzero((cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & close)
            if len(touch[0]) == 0:
                continue
            at = np.array([touch[1].mean(), touch[0].mean()])
            if np.linalg.norm(at - (wri + hand) / 2) > 0.55 * np.linalg.norm(wri - elb) + 0.02 * tall:
                out[piece] = TORSO
    return out


def refine(found: np.ndarray, rgb: np.ndarray, sk: dict, view: str) -> np.ndarray:
    """Everything the drawing itself tells about the parts that the network found."""
    x = snap(tidy(found, sk), rgb)
    x = cloth(loose(x, sk), rgb, sk, view)
    return tidy(snap(x, rgb), sk)


def cloth(labels: np.ndarray, rgb: np.ndarray, sk: dict, view: str) -> np.ndarray:
    """A robe, skirt or cape: the legs stand apart, yet the figure is closed between them. It hangs from the body, in one
    piece. Two legs that only touch each other are not cloth: they touch down to the feet and a line runs between them."""
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    leg = np.mean([np.linalg.norm(p[f"{s}_hip"] - p[f"{s}_knee"]) + np.linalg.norm(p[f"{s}_knee"] - p[f"{s}_ank"]) for s in "lr"])
    apart = (0.35 if view == "side" else 0.24) * leg
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.0).astype(float)

    def bone_x(s, y):
        return np.interp(y, [p[f"{s}_hip"][1], p[f"{s}_knee"][1], p[f"{s}_ank"][1]], [p[f"{s}_hip"][0], p[f"{s}_knee"][0], p[f"{s}_ank"][0]])

    ankle = int(min(p["l_ank"][1], p["r_ank"][1], labels.shape[0] - 1))
    rows, line, hem = [], 0, False
    for y in range(max(0, int(p["pelvis"][1] + 0.1 * leg)), ankle):
        a, b = sorted((bone_x("l", y), bone_x("r", y)))
        if b - a < apart:
            continue
        a, b = max(int(a), 0), int(b) + 1
        if (labels[y, a:b] > 0).mean() < 0.97:
            hem = ankle - y > 0.06 * leg
            break
        rows.append(y)
        w = grey[y, a:b]
        line += w[len(w) // 5: len(w) - len(w) // 5].min() < np.median(w) - 40
    if not rows or rows[-1] - rows[0] < 0.12 * leg or (not hem and line > 0.6 * len(rows)):
        return labels
    out = labels.copy()
    top = out[: rows[-1] + 1]
    top[np.isin(top, (THIGH_L, SHIN_L, THIGH_R, SHIN_R))] = TORSO
    return out


def holds(labels: np.ndarray, sk: dict, side: str) -> bool:
    """Is there something long in this hand? Then much of what moves with the forearm is far from it."""
    ys, xs = np.nonzero(labels == (FARM_L if side == "l" else FARM_R))
    if len(ys) < 30:
        return False
    tall = np.ptp(np.nonzero(labels)[0]) + 1
    a, b = np.asarray(sk[f"{side}_elb"], float), np.asarray(sk[f"{side}_wri"], float)
    return bool((_to_bone(np.stack([xs, ys], 1).astype(float), a, a + 1.4 * (b - a)) > 0.1 * tall).mean() > 0.2)


def arms_free(labels: np.ndarray, sk: dict) -> bool:
    """Can both arms of this picture be lifted off the body as they are? Each must be seen along its whole length, and the
    forearm must not lie across the chest or belly: what is behind it was never drawn."""
    H, W = labels.shape
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    core = np.array([p["l_sho"], p["r_sho"], p["r_hip"], p["l_hip"]])
    middle = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(middle, ((core - core.mean(0)) * np.array([0.7, 0.9]) + core.mean(0)).round().astype(np.int32), 1)
    for s, own in (("l", (UARM_L, FARM_L)), ("r", (UARM_R, FARM_R))):
        sho, elb, wri = (p[f"{s}_{j}"] for j in ("sho", "elb", "wri"))
        line = np.concatenate([sho + np.linspace(0.4, 1, 12)[:, None] * (elb - sho), elb + np.linspace(0, 1, 16)[:, None] * (wri - elb)])
        x, y = np.clip(line[:, 0].round().astype(int), 0, W - 1), np.clip(line[:, 1].round().astype(int), 0, H - 1)
        near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.02 * H) + 1,) * 2)  # a stick figure's arm is only a line
        if cv2.dilate(np.isin(labels, own).astype(np.uint8), near)[y, x].mean() < 0.7:
            return False
        low = labels == own[1]
        if low.sum() < 30 or (low & (middle > 0)).sum() > 0.25 * low.sum():
            return False
    return True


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
