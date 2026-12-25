"""Which pixel belongs to which body part.

from_skeleton: no training; grows each part from its bone and stops at the edges of the drawing.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import felzenszwalb, watershed

from puppet import CAPE, FARM_L, FARM_R, FOOT_L, FOOT_R, HEAD, SHIN_L, SHIN_R, THIGH_L, THIGH_R, TORSO, UARM_L, UARM_R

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


def snap(labels: np.ndarray, rgb: np.ndarray, odds: np.ndarray | None = None) -> np.ndarray:
    """Borders between parts follow the lines of the drawing: when most of an evenly coloured area belongs to one part,
    small leftovers of other parts in that area join it (the hem of a shirt that was given to the leg).

    odds: how likely the network finds each part (13, H, W). Where it rules the other part out, nothing changes: a sleeve and
    a jacket of one colour are one area, too."""
    seg = felzenszwalb(rgb, scale=120, sigma=0.7, min_size=40)
    seg = np.where(labels > 0, seg + 1, 0)
    n = int(seg.max()) + 1
    count = np.bincount((seg * 13 + labels).ravel(), minlength=n * 13).reshape(n, 13)[:, :13]
    count[0] = 0
    area = np.bincount(labels.ravel(), minlength=13)
    best, total = count[:, 1:].argmax(1) + 1, count[:, 1:].sum(1)
    clear = count[np.arange(n), best] > 0.6 * np.maximum(total, 1)
    move = clear[:, None] & (count < 0.3 * np.maximum(area, 1)[None])  # never most of an arm or leg
    to, change = best[seg], move[seg, labels] & (labels > 0)
    if odds is not None:
        change &= np.take_along_axis(odds, to[None].astype(np.int64), 0)[0] > 0.1
    return np.where(change, to, labels).astype(labels.dtype)


def _pieces(mask: np.ndarray) -> int:
    """How many pieces, without the small ones. A crack of a few pixels does not count."""
    near = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    area = np.bincount(cv2.connectedComponents(near, connectivity=8)[1][mask])
    return int((area > 0.1 * mask.sum()).sum())


def sharpen(labels: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """The border between two parts moves to the nearest line or change of colour in the drawing (the hem over a leg)."""
    if not labels.any():
        return labels
    r = max(2, int(round(0.014 * (np.ptp(np.nonzero(labels)[0]) + 1))))
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    lab = labels.astype(np.uint8)
    other = (cv2.dilate(lab, ball) != lab) | (cv2.erode(np.where(lab == 0, 255, lab).astype(np.uint8), ball) != lab)
    sure = np.where((labels > 0) & ~other, labels, 0).astype(np.int32)
    for n in range(1, 13):  # a part that is thinner than the uncertain zone stays as it is
        if (sure == n).sum() < 0.25 * (labels == n).sum():
            sure[labels == n] = n
    tone = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (0, 0), 0.8).astype(np.float32)
    edge = np.sqrt(sum(cv2.Sobel(tone[..., i], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(tone[..., i], cv2.CV_32F, 0, 1) ** 2 for i in range(3)))

    def borders():
        out = watershed(edge, sure, mask=labels > 0, compactness=12).astype(labels.dtype)
        # Where the drawing has no line to follow, the border would run ragged: smooth it.
        s, best = 0.35 * r, np.zeros(labels.shape, np.float32)
        soft = out.copy()
        for n in range(1, 13):
            v = cv2.GaussianBlur((out == n).astype(np.float32), (0, 0), max(s, 1.0))
            soft[v > best] = n
            best = np.maximum(best, v)
        return np.where(labels > 0, soft, 0).astype(labels.dtype)

    new = borders()
    broken = [arm for arm in ((UARM_L, FARM_L), (UARM_R, FARM_R)) if _pieces(np.isin(labels, arm)) == 1 and _pieces(np.isin(new, arm)) > 1]
    for n in sum(broken, ()):  # a thin arm with a big hand fell into two pieces: its thin stretch stays as it was
        sure[(labels == n) & (cv2.dilate((sure == n).astype(np.uint8), ball) == 0)] = n
    return borders() if broken else new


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


def legs(labels: np.ndarray, rgb: np.ndarray, sk: dict) -> np.ndarray:
    """Each thigh goes on into its own shin. When the drawn legs do not stand where the skeleton says, the network can give
    one leg the thigh of the other; the drawing itself shows which thigh ends in which shin."""
    thighs = np.isin(labels, (THIGH_L, THIGH_R))
    ring = np.ones((5, 5), np.uint8)
    start = [(cv2.dilate((labels == shin).astype(np.uint8), ring) > 0) & thighs for shin in (SHIN_L, SHIN_R)]
    if min(s.sum() for s in start) < 8:
        return labels
    middle = [np.array([v.mean() for v in np.nonzero(s)]) for s in start]
    if abs(middle[0][1] - middle[1][1]) < 0.05 * (np.ptp(np.nonzero(labels)[0]) + 1):  # one behind the other
        return labels
    lab = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (0, 0), 1.0).astype(np.float32)
    edge = np.sqrt(sum(cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) ** 2 for i in range(3)))
    own = watershed(edge, start[0] * 1 + (start[1] & ~start[0]) * 2, mask=thighs, compactness=4)
    new = np.where(own == 1, THIGH_L, np.where(own == 2, THIGH_R, labels)).astype(labels.dtype)
    ys, xs = np.nonzero(new == THIGH_L)  # the near thigh lies over the far one, all the way up to the hip
    if len(ys):
        knee, hip = middle[1][::-1], np.asarray(sk["r_hip"], float)
        near = _to_bone(np.stack([xs, ys], 1).astype(float), hip, knee) < 0.5 * np.ptp(np.nonzero(start[1])[1]) + 1
        new[ys[near], xs[near]] = THIGH_R
    wrong = [((labels == a) & (new == b)).sum() / max((new == b).sum(), 1) for a, b in ((THIGH_L, THIGH_R), (THIGH_R, THIGH_L))]
    return np.where(thighs, new, labels).astype(labels.dtype) if max(wrong) > 0.45 else labels


def settle(labels: np.ndarray, sk: dict, view: str = "side") -> dict:
    """The drawing model does not hit the asked joints exactly. Where two parts of a limb meet in the drawing, there is the joint."""
    new = {k: np.asarray(v, float).copy() for k, v in sk.items()}
    if not labels.any():
        return new
    tall = np.ptp(np.nonzero(labels)[0]) + 1
    ring = np.ones((5, 5), np.uint8)
    dist = lambda a, b: float(np.linalg.norm(a - b))
    if view == "side":  # the hips: the middle of the line where the legs leave the body; the trunk goes with them
        up, down = (cv2.dilate(np.isin(labels, q).astype(np.uint8), ring) > 0 for q in ((TORSO,), (THIGH_L, THIGH_R)))
        x = np.nonzero(up & down)[1]
        if len(x) > 20 and np.ptp(x) > 0.06 * tall:
            off = (x.min() + x.max()) / 2 - new["pelvis"][0]
            if 0.02 * tall < abs(off) < 0.09 * tall:
                for k in new:
                    new[k][0] += off

    def meet(a, b, wide):
        """The middle of the border between two parts, if most of the border can be seen."""
        A, B = labels == a, labels == b
        y, x = np.nonzero((cv2.dilate(A.astype(np.uint8), ring) > 0) & B | (cv2.dilate(B.astype(np.uint8), ring) > 0) & A)
        if len(y) < 8 or np.hypot(np.ptp(x), np.ptp(y)) < 1.3 * wide:
            return None
        return np.array([(x.min() + x.max()) / 2 + x.mean(), (y.min() + y.max()) / 2 + y.mean()]) / 2

    from puppet import half_width
    thick = {n: half_width(labels == n, np.asarray(sk[a], float), np.asarray(sk[b], float), 0.02 * tall) for n, (a, b) in BONES.items()}
    if view == "side":  # the far limb is as thick as the near one; if it looks thinner it is partly hidden, and so is the border of its parts
        for far, near in ((FARM_L, FARM_R), (SHIN_L, SHIN_R), (FOOT_L, FOOT_R)):
            thick[far] = max(thick[far], thick[near])
    for s in "lr":
        for kind, chain, own in (("arm", ("sho", "elb", "wri"), (UARM_L, FARM_L) if s == "l" else (UARM_R, FARM_R)),
                                 ("leg", ("hip", "knee", "ank", "toe"), (THIGH_L, SHIN_L, FOOT_L) if s == "l" else (THIGH_R, SHIN_R, FOOT_R))):
            j = [f"{s}_{c}" for c in chain]
            old = [np.asarray(sk[k], float) for k in j]
            moved = new[j[0]] - old[0] if kind == "leg" else np.zeros(2)
            for i in range(1, len(own)):  # knee, ankle, elbow
                at = meet(own[i - 1], own[i], thick[own[i]])
                asked = dist(old[i - 1], old[i])
                here = new[j[i - 1]] + old[i] - old[i - 1]  # the asked place, moved with the joint above
                if i == 1:
                    here = here - moved  # hips that move do not take the knees along
                if at is not None and 0.025 * tall < dist(at, here) < 0.13 * tall and 0.6 < dist(at, new[j[i - 1]]) / max(asked, 1e-6) < 1.5:
                    here = at  # smaller differences are the network's own error
                new[j[i]] = here
            if kind == "leg":
                new[j[3]] = new[j[2]] + old[3] - old[2]
                continue
            low = labels == own[1]
            new[j[2]] = new[j[1]] + old[2] - old[1]
            if low.sum() > 0.0004 * tall * tall and not holds(labels, new, s):
                y, x = np.nonzero(low)
                way = np.array([x.mean(), y.mean()]) - new[j[1]]
                if np.linalg.norm(way) > 0.25 * dist(old[1], old[2]):
                    at = new[j[1]] + way / np.linalg.norm(way) * dist(old[1], old[2])
                    if dist(at, new[j[2]]) > 0.025 * tall:
                        new[j[2]] = at
    return new


def refine(found: np.ndarray, rgb: np.ndarray, sk: dict, view: str, robe: bool = True, odds: np.ndarray | None = None) -> np.ndarray:
    """Everything the drawing itself tells about the parts that the network found. robe: legs under cloth join the body; that
    needs joints that are really on the legs. odds: see snap."""
    x = snap(tidy(found, sk), rgb, odds)
    x = loose(x, sk)
    if robe:
        x = cloth(trousers(x, sk), rgb, sk, view)
    x = tidy(snap(x, rgb, odds), sk)
    if view == "side":
        x = legs(x, rgb, sk)
    x = tidy(sharpen(x, rgb), sk)
    return cape(x, rgb, sk, view) if robe else x


def _around_legs(labels: np.ndarray, sk: dict) -> dict | None:
    """The figure from the hips down: where it opens between the legs (the hem), and by how much its outline jumps inwards there."""
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    H, W = labels.shape
    leg = np.mean([np.linalg.norm(p[f"{s}_hip"] - p[f"{s}_knee"]) + np.linalg.norm(p[f"{s}_knee"] - p[f"{s}_ank"]) for s in "lr"])
    if leg < 8:
        return None

    def bone(s, y):
        return np.interp(y, [p[f"{s}_hip"][1], p[f"{s}_knee"][1], p[f"{s}_ank"][1]], [p[f"{s}_hip"][0], p[f"{s}_knee"][0], p[f"{s}_ank"][0]])

    def outline(y):  # left and right end of the piece that holds the leg bones, without arms and head
        y = int(np.clip(y, 0, H - 1))
        on = (labels[y] > 0) & ~np.isin(labels[y], (HEAD, UARM_L, FARM_L, UARM_R, FARM_R))
        comp, ends = ndimage.label(on)[0], []
        for s in "lr":
            x, r = bone(s, y), max(3, 0.12 * leg)
            here = comp[int(max(0, x - r)): int(x + r) + 1]
            here = here[here > 0]
            if len(here):
                xs = np.nonzero(comp == np.bincount(here).argmax())[0]
                ends += [xs[0], xs[-1]]
        return (min(ends), max(ends)) if ends else (0, 0)

    top, ankle = int(max(0, p["pelvis"][1] + 0.1 * leg)), int(min(p["l_ank"][1], p["r_ank"][1], H - 1))
    hem = None
    for y in range(top, ankle):
        a, b = sorted((bone("l", y), bone("r", y)))
        if b - a > 0.1 * leg and (labels[y, int(max(a, 0)): int(b) + 1] > 0).mean() < 0.97:
            hem = y
            break
    d = 0.07 * leg
    at = hem if hem is not None else ankle
    above, below = (np.median([outline(at + side * d * f) for f in (0.6, 1.0, 1.4)], 0) for side in (-1, 1))
    wide = max(above[1] - above[0], 1.0)
    return {"leg": leg, "bone": bone, "outline": outline, "top": top, "hem": hem, "ankle": ankle, "wide": wide,
            "step": float((below[0] - above[0] + above[1] - below[1]) / wide)}


def _beside(rgb: np.ndarray, labels: np.ndarray, f: dict) -> tuple:
    """Above the hem: how much the colour beside the legs, or between them, differs from the colour on them; and that colour (Lab)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 2.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    r, out, mid = max(2, 0.04 * f["leg"]), [], []
    strip = lambda y, x: np.median(lab[y, int(max(0, x - r)): int(x + r) + 1], 0)
    for y in range(int(max(f["top"], f["hem"] - 0.35 * f["leg"])), int(f["hem"] - 0.02 * f["leg"])):
        ends, (a, b) = f["outline"](y), sorted((f["bone"]("l", y), f["bone"]("r", y)))
        for x, end in ((a, ends[0]), (b, ends[1])):
            if abs(end - x) > 0.18 * f["leg"] and (end < x) == (x == a):
                beside = strip(y, x + 0.7 * (end - x))
                out.append((np.linalg.norm(beside - strip(y, x)), beside))
        if b - a > 0.22 * f["leg"] and y > f["hem"] - 0.2 * f["leg"]:  # higher up the body itself is between the legs
            between = strip(y, (a + b) / 2)
            mid.append((min(np.linalg.norm(between - strip(y, x)) for x in (a, b)), between))
    best = (0.0, None)
    for found in (out, mid):
        if len(found) > 5 and (far := float(np.median([v[0] for v in found]))) > best[0]:
            best = far, np.median([v[1] for v in found], 0)
    return best


def trousers(labels: np.ndarray, sk: dict) -> np.ndarray:
    """Where one can see through between the legs, what lies around a leg's bone is that leg, also in wide or striped trousers
    that the network took for a skirt."""
    f = _around_legs(labels, sk)
    if f is None or f["hem"] is None:
        return labels
    H, W = labels.shape
    leg, hem, out = f["leg"], f["hem"], labels.copy()
    knee = {s: float(sk[f"{s}_knee"][1]) for s in "lr"}
    hips = float(np.clip((sk["l_hip"][1] + sk["r_hip"][1]) / 2, 0, H - 1))
    middle = (f["bone"]("l", hem) + f["bone"]("r", hem)) / 2
    rows = np.arange(hem + 2, f["ankle"])
    for s, thigh, shin in (("l", THIGH_L, SHIN_L), ("r", THIGH_R, SHIN_R)):
        on = [labels[y, int(np.clip(f["bone"](s, y), 0, W - 1))] == TORSO for y in rows[rows < knee[s] + 0.2 * leg]]
        if len(on) < 0.12 * leg or np.mean(on) < 0.5:
            continue
        for y in rows:
            x = int(np.clip(f["bone"](s, y), 0, W - 1))
            if labels[y, x] != TORSO:
                continue
            comp = ndimage.label(np.isin(labels[y], (TORSO, thigh, shin)))[0]
            piece = (comp == comp[x]) & (abs(np.arange(W) - x) < 0.22 * leg) & (labels[y] == TORSO)
            out[y, piece] = thigh if y < knee[s] else shin
        side = np.sign(f["bone"](s, hem) - middle) or 1
        for y in range(int(hips), hem + 2):  # above the opening the usual slant of a hip, from the crotch up to the outer side
            ends = f["outline"](y)
            edge = np.interp(y, [hips, hem], [ends[1] if side > 0 else ends[0], middle])
            piece = ((np.arange(W) - edge) * side > 0) & (labels[y] == TORSO)
            out[y, piece] = thigh
    return out


def cloth(labels: np.ndarray, rgb: np.ndarray, sk: dict, view: str) -> np.ndarray:
    """A robe or a long skirt goes with the body, and the feet walk under it. Its sign: the figure is closed between the legs
    down to a hem, and there its outline jumps inwards. Two legs that only touch each other have no such jump."""
    f = _around_legs(labels, sk)
    if f is None:
        return labels
    if f["hem"] is None:  # closed down to the feet: a gown that reaches the floor is wide there and has no line down its middle
        grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), 1.0).astype(float)
        rows = range(int(0.5 * (f["top"] + f["ankle"])), f["ankle"])
        line, wide = 0, []
        for y in rows:
            a, b = sorted((f["bone"]("l", y), f["bone"]("r", y)))
            ends = f["outline"](y)
            wide.append((ends[1] - ends[0] - (b - a)) / f["leg"])
            w = grey[y, int(max(a, 0)): int(b) + 1]
            line += len(w) > 9 and w[len(w) // 5: len(w) - len(w) // 5].min() < np.median(w) - 40
        hips = f["outline"](f["top"])
        if len(rows) < 5 or line > 0.4 * len(rows) or np.median(wide) < 0.45 or f["wide"] < 1.25 * (hips[1] - hips[0]):
            return labels
        hem = f["ankle"]
    elif f["hem"] - f["top"] < 0.08 * f["leg"] or f["step"] < (0.2 if f["hem"] - f["top"] > 0.25 * f["leg"] else 0.25) \
            or _beside(rgb, labels, f)[0] > 45:
        return labels
    else:
        hem = f["hem"]
    out = labels.copy()
    top = out[: hem + 1]
    top[np.isin(top, (THIGH_L, SHIN_L, FOOT_L, THIGH_R, SHIN_R, FOOT_R))] = TORSO
    for s, foot in (("l", FOOT_L), ("r", FOOT_R)):  # a corner of the skirt beside a foot and higher than it is no foot
        ys, xs = np.nonzero(out == foot)
        far = (ys < sk[f"{s}_ank"][1] - 0.1 * f["leg"]) & (abs(xs - f["bone"](s, ys)) > 0.22 * f["leg"])
        out[ys[far], xs[far]] = TORSO
    return out


def cape(labels: np.ndarray, rgb: np.ndarray, sk: dict, view: str = "front") -> np.ndarray:
    """A cape hangs behind the legs: the same hem, but beside the legs the colour is another one than on them. It becomes a part of
    its own (CAPE), and what the network gave wrongly to cape or leg is sorted out by the lines of the drawing. Seen from the side
    it hangs at the back: nothing before the middle of the body or before the foremost leg is cape."""
    f = _around_legs(labels, sk)
    if f is None or f["hem"] is None or f["hem"] - f["top"] < 0.17 * f["leg"] or f["step"] < (0.06 if view == "side" else 0.12):
        return labels
    other, tone = _beside(rgb, labels, f)
    if other <= 45:
        return labels
    paint = rgb[labels > 0].astype(int)
    if ((np.ptp(paint, axis=1) < 25) & ((paint.mean(1) > 215) | (paint.mean(1) < 90))).mean() > 0.85:
        return labels  # only lines on white: the legs are not darker than the body, they have more lines
    leg = f["leg"]
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    soft = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 3.0), cv2.COLOR_RGB2LAB).astype(np.float32)  # without the hatching in it
    # Its folds are darker and lighter than its middle, so the lightness counts less than the colour.
    like = np.minimum(*(np.linalg.norm((v - tone) * np.float32([0.4, 1, 1]), axis=-1) for v in (lab, soft))) < min(0.5 * other, 35)
    zone = (labels > 0) & (labels != HEAD)
    zone[: int(min(sk["l_sho"][1], sk["r_sho"][1]))] = False
    zone[int(f["hem"] + 0.12 * leg):] = False
    if view == "side":
        y = np.arange(len(labels))
        body = np.interp(y, [sk["neck"][1], sk["pelvis"][1]], [sk["neck"][0], sk["pelvis"][0]])
        front = np.where(y < sk["pelvis"][1], body, np.maximum(f["bone"]("l", y), f["bone"]("r", y)))
        zone &= np.arange(labels.shape[1])[None] < front[:, None]
    ys, xs = np.nonzero(zone)
    pts = np.stack([xs, ys], 1).astype(float)
    names = [n for n in BONES if n not in (FOOT_L, FOOT_R)]
    away = np.stack([_to_bone(pts, sk[BONES[n][0]], np.asarray(sk[BONES[n][0]], float) + (1.6 if n in (FARM_L, FARM_R) else 1.0)
                              * (np.asarray(sk[BONES[n][1]], float) - np.asarray(sk[BONES[n][0]], float))) for n in names])
    near = np.full(labels.shape, 1e9)
    near[ys, xs] = away.min(0)
    trunk = np.zeros(labels.shape, np.uint8)  # what is certainly body: between shoulders and hips
    core = np.array([sk["l_sho"], sk["r_sho"], sk["r_hip"], sk["l_hip"]], float)
    cv2.fillConvexPoly(trunk, ((core - core.mean(0)) * 0.8 + core.mean(0)).round().astype(np.int32), 1)
    seed = np.zeros(labels.shape, np.int32)
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    hang = (zone & like & (near > 0.05 * leg) & (trunk == 0)).astype(np.uint8)
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(0.04 * leg) + 1,) * 2)  # hatching on a leg is narrow, a cape is not
    seed[(cv2.morphologyEx(hang, cv2.MORPH_OPEN, ball) > 0) & ((near > 0.14 * leg) | (cv2.morphologyEx(hang, cv2.MORPH_OPEN, wide) > 0))] = 1
    seed[zone & ~like & (near < 0.05 * leg)] = 2
    seed[zone & (trunk > 0)] = 2
    legs = np.isin(labels, (THIGH_L, SHIN_L, THIGH_R, SHIN_R)) & zone & (near < 0.05 * leg) & ~like
    if legs.sum() > 50:  # what has the colour of the legs is no cape, also where it is far from their bones: belly and hip
        same = np.linalg.norm((soft - np.median(soft[legs], 0)) * np.float32([0.4, 1, 1]), axis=-1) < min(0.3 * other, 20)
        seed[cv2.morphologyEx((zone & ~like & same).astype(np.uint8), cv2.MORPH_OPEN, ball) > 0] = 2
    legs_seen = np.isin(labels, (THIGH_L, SHIN_L, THIGH_R, SHIN_R, TORSO)) & (seed == 2)
    if not legs_seen[f["top"]:].any():
        return labels
    edge = np.sqrt(sum(cv2.Sobel(lab[..., i], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(lab[..., i], cv2.CV_32F, 0, 1) ** 2 for i in range(3)))
    own = watershed(edge, seed, mask=zone, compactness=10)
    # A cape has one colour: a hand or a belly that was taken for a second piece of it is none.
    n, comp, stat, _ = cv2.connectedComponentsWithStats((own == 1).astype(np.uint8), connectivity=8)
    if n > 1:
        big = 1 + int(stat[1:, cv2.CC_STAT_AREA].argmax())
        tint = [np.median(soft[comp == i], 0) for i in range(n)]
        for i in range(1, n):
            if stat[i, cv2.CC_STAT_AREA] < 0.02 * stat[big, cv2.CC_STAT_AREA] or np.linalg.norm((tint[i] - tint[big]) * np.float32([0.4, 1, 1])) > 25:
                own[comp == i] = 0
    out = labels.copy()
    # Leg pixels that had been given to the body go to the nearest bone of a leg.
    of_leg = np.isin(names, (THIGH_L, SHIN_L, THIGH_R, SHIN_R))
    closest = np.array(names)[of_leg][away[of_leg].argmin(0)]
    lost = (own[ys, xs] == 2) & (labels[ys, xs] == TORSO) & (away[of_leg].min(0) < 0.16 * leg) & (ys > f["top"])
    out[ys[lost], xs[lost]] = closest[lost]
    arm = np.isin(labels, (UARM_L, FARM_L, UARM_R, FARM_R))
    out[(own == 1) & (~arm | like & (near > 0.08 * leg))] = CAPE  # the sleeve or the hand that lies on it stays whole
    hers = np.zeros(labels.shape, bool)
    if view == "side" and tone[0] > 100:
        # Around an arm, or behind the back, in another colour than the cape: what hangs together with it and is more like it than
        # like the nearest piece of that part, and the lines and scraps that are left between the two. Not for a dark cape: it has
        # the colour of the lines.
        flat = cv2.cvtColor(cv2.medianBlur(rgb, 5), cv2.COLOR_RGB2LAB).astype(np.float32)  # no printed dots, but thin strips
        gap = lambda a, b: np.linalg.norm((a - b) * np.float32([0.4, 1, 1]), axis=-1)
        line, cores = zone & (flat[..., 0] < 90), []
        for part in (UARM_L, FARM_L, UARM_R, FARM_R, TORSO):
            a, b = (np.asarray(sk[k], float) for k in (("neck", "pelvis") if part == TORSO else BONES[part]))
            mine, core = (out == part) & zone, np.zeros(labels.shape, bool)
            core[ys, xs] = _to_bone(pts, a, a + (1.3 if part in (FARM_L, FARM_R) else 1.0) * (b - a)) < 0.03 * leg
            core &= mine
            if core.sum() <= 10 or like[core].mean() >= 0.3:
                continue
            core &= gap(flat, tone) > 20  # its line may go on beyond the finger tips
            if core.sum() <= 10:
                continue
            i, j = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
            ink = line & ~core & (gap(flat, flat[i, j]) > 20)  # a dark glove is no line
            hers |= mine & ~core & ~ink & (gap(flat, tone) < gap(flat, flat[i, j]))
            cores.append((mine, core, ink))
        comp = cv2.connectedComponents((hers | line | (out == CAPE)).astype(np.uint8), connectivity=8)[1]
        hers &= np.isin(comp, np.unique(comp[out == CAPE]))
        for mine, core, ink in cores:
            comp = cv2.connectedComponents((mine & ~hers & ~ink).astype(np.uint8), connectivity=8)[1]
            main = cv2.morphologyEx(np.isin(comp, np.unique(comp[core])).astype(np.uint8), cv2.MORPH_CLOSE, ball, iterations=2)
            hers |= mine & (cv2.dilate(main, ball) == 0)
        out[hers] = CAPE
    hung = cv2.dilate((out == CAPE).astype(np.uint8), ball) > 0
    for part in (THIGH_L, SHIN_L, THIGH_R, SHIN_R):  # and scraps of it that had been given to a leg
        n, comp, stat, _ = cv2.connectedComponentsWithStats((out == part).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stat[i, cv2.CC_STAT_AREA] < 0.05 * stat[1:, cv2.CC_STAT_AREA].max() and (hung & (comp == i)).any():
                out[comp == i] = CAPE
    of_arm = np.isin(names, (UARM_L, FARM_L, UARM_R, FARM_R))
    sure = cv2.erode((arm & (out != CAPE)).astype(np.uint8), ball) > 0
    if sure.any():  # and a thumb that looks like the rest of the hand
        i, j = ndimage.distance_transform_edt(~sure, return_distances=False, return_indices=True)
        same = np.linalg.norm((soft - soft[i, j]) * np.float32([0.4, 1, 1]), axis=-1) < 20
        skin = (out[ys, xs] == CAPE) & (~like & same & ~hers)[ys, xs] & (away[of_arm].min(0) < 0.12 * leg)
        out[ys[skin], xs[skin]] = np.array(names)[of_arm][away[of_arm].argmin(0)][skin]
    return out


def holds(labels: np.ndarray, sk: dict, side: str) -> bool:
    """Is there something long in this hand? Then much of what moves with the forearm is far from it."""
    ys, xs = np.nonzero(labels == (FARM_L if side == "l" else FARM_R))
    if len(ys) < 30:
        return False
    tall = np.ptp(np.nonzero(labels)[0]) + 1
    a, b = np.asarray(sk[f"{side}_elb"], float), np.asarray(sk[f"{side}_wri"], float)
    return bool((_to_bone(np.stack([xs, ys], 1).astype(float), a, a + 1.4 * (b - a)) > 0.1 * tall).mean() > 0.2)


def arms_free(labels: np.ndarray, sk: dict, without=()) -> bool:
    """Can both arms of this picture be lifted off the body as they are? Each must be seen along its whole length, and the
    forearm must not lie across the chest or belly: what is behind it was never drawn. without: arms that do not exist."""
    H, W = labels.shape
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    core = np.array([p["l_sho"], p["r_sho"], p["r_hip"], p["l_hip"]])
    middle = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(middle, ((core - core.mean(0)) * np.array([0.7, 0.9]) + core.mean(0)).round().astype(np.int32), 1)
    for s, own in (("l", (UARM_L, FARM_L)), ("r", (UARM_R, FARM_R))):
        if f"arm_{s}" in without:
            continue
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
