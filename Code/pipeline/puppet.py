"""Turn one picture into a layered puppet and move it: arms, legs and body are separate layers with their own meshes.

The old rig bent one single sheet, so an arm that touched the body stayed glued to it and only tiny moves were
possible. Here every limb is cut out along its body-part map, the hidden parts behind it are filled in, and a limb
bends around its joints with interpolated angles, which keeps its thickness at any bend.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit
from scipy import ndimage

# Labels of the body-part map (the same as Code/synth3d/character.py, + 1; 0 is background).
TORSO, HEAD, UARM_L, FARM_L, UARM_R, FARM_R, THIGH_L, SHIN_L, FOOT_L, THIGH_R, SHIN_R, FOOT_R = range(1, 13)
CAPE = 13  # not from the network: parts.cape finds it
LIMB = {"arm_l": ((UARM_L, FARM_L), ("l_sho", "l_elb", "l_wri")), "arm_r": ((UARM_R, FARM_R), ("r_sho", "r_elb", "r_wri")),
        "leg_l": ((THIGH_L, SHIN_L, FOOT_L), ("l_hip", "l_knee", "l_ank", "l_toe")),
        "leg_r": ((THIGH_R, SHIN_R, FOOT_R), ("r_hip", "r_knee", "r_ank", "r_toe"))}
# Back to front. In the side view the character faces right, so its right side is the near one.
ORDER = {"side": ("arm_l", "cape", "leg_l", "leg_r", "body", "arm_r"), "mixed": ("arm_l", "cape", "leg_l", "leg_r", "body", "arm_r"),
         "front": ("cape", "hips", "leg_r", "leg_l", "body", "arm_r", "arm_l")}


@dataclass
class Layer:
    name: str
    tex: np.ndarray       # (H, W, 4) float32, colour multiplied by alpha, 0..1
    verts: np.ndarray     # (n, 2)
    tris: np.ndarray      # (m, 3), drawn in this order
    data: dict            # what the bending needs


@dataclass
class Puppet:
    layers: dict
    sk: dict              # joints at rest
    view: str
    ground: float
    foot_height: float
    parts: np.ndarray


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _spread(rgb: np.ndarray, known: np.ndarray, blur: float, steep: float = 1.0) -> np.ndarray:
    """Colours of the nearest known pixels everywhere, a little blurred outside the known area. steep: how much more a step up or
    down counts than one to the side. Clothes change from top to bottom: behind an arm the colour of the same height is right."""
    if not known.any():
        return rgb
    idx = ndimage.distance_transform_edt(~known, sampling=(steep, 1.0), return_distances=False, return_indices=True)
    out = rgb[idx[0], idx[1]]
    soft = cv2.GaussianBlur(out, (0, 0), max(blur, 0.5))
    return np.where(known[..., None], out, soft)


def _inside(mask: np.ndarray, depth: float) -> np.ndarray:
    """The mask without its rim (outlines and mixed edge colours); shallower where it is thin."""
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    local = ndimage.maximum_filter(dt, size=int(4 * depth) | 1)
    return dt > np.minimum(depth, 0.6 * local)


def _grey(rgb: np.ndarray) -> np.ndarray:
    return (rgb @ np.array([0.3, 0.59, 0.11], np.float32)).astype(np.float32)


def _lines(rgb: np.ndarray, where: np.ndarray, size: float, least: float = 0.12) -> np.ndarray:
    """The dark lines in an area: thinner than about twice `size` and darker than what is beside them."""
    grey, k = _grey(rgb), np.ones((2 * int(np.ceil(size)) + 1,) * 2, np.uint8)
    bright = cv2.dilate(np.where(where, grey, 0).astype(np.float32), k)
    return where & (grey <= cv2.erode(np.where(where, bright, 1).astype(np.float32), k) - least)


def _plain(rgb: np.ndarray, known: np.ndarray, size: float, ink=None) -> np.ndarray:
    """The known pixels without the lines of the drawing: what is filled in takes the colour between the lines."""
    plain = known & ~_lines(rgb, known, size)
    if ink is not None:  # also a piece of outline that lies alone
        plain &= _grey(rgb) > _grey(ink[0]) + 0.15
    return plain if plain.sum() > 0.25 * known.sum() else known


def _line_to_the_front(rgb: np.ndarray, parts: np.ndarray, solid: np.ndarray, width: float, view: str) -> tuple:
    """The line between two parts belongs to the one in front, with its whole width: an arm keeps its outline when it moves, and
    leaves none of it on the body. Crumbs of a line beside it get the colour around them. Returns (picture, parts)."""
    out, line, crumbs = parts.copy(), _lines(rgb, solid, 1.5 * width), np.zeros(parts.shape, bool)
    of = {**{n: v[0] for n, v in LIMB.items()}, "body": (TORSO, HEAD)}
    behind = np.isin(parts, sum(of.values(), ()))
    pen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(0.75 * width)) + 1,) * 2)
    for name in reversed([n for n in ORDER[view] if n in of]):  # from the front to the back
        own = np.isin(parts, of[name])
        behind &= ~own
        near = line & behind & (_away(own) < 1.4 * width + 1)
        if name == "body":  # the whole hem of a tunic, also where the edge of the part was found a little inside its line
            hem = np.isin(parts, [t for t in (THIGH_L, THIGH_R) if _hem(rgb, parts, solid, t, width)]) & (_away(own) < 2.0 * width + 1)
            near |= hem & line
            if near.any():  # where a leg that is itself only a dark line meets the hem, the two together look too thick for a line
                near |= hem & (_grey(rgb) < np.median(_grey(rgb)[near]) + 0.1)
            near |= hem & (cv2.morphologyEx((own | near).astype(np.uint8), cv2.MORPH_CLOSE, pen) > 0)
        near &= cv2.morphologyEx((own | near).astype(np.uint8), cv2.MORPH_OPEN, pen) > 0  # not the start of a line that leads away
        if own.any() and near.any():
            idx = ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True)
            out[near] = parts[idx[0], idx[1]][near]
            behind &= ~near
        if own.any():
            away = _away(own | near)
            n, comp = cv2.connectedComponents((line & behind).astype(np.uint8), connectivity=8)
            far = ndimage.maximum(away, comp, np.arange(n))
            crumbs |= (comp > 0) & (far[comp] < 3 * width + 2)
    if crumbs.any():
        known = solid & np.isin(parts, sum(of.values(), ())) & ~line
        rgb = np.where(crumbs[..., None], _spread(rgb, known, 0.5 * width), rgb) if known.any() else rgb
    return rgb, out


def _back(shape: np.ndarray, arm: np.ndarray, solid: np.ndarray, near: float) -> np.ndarray:
    """Seen from the side: where the back of the body is, for every row. Mostly the picture shows it. Where the near arm covers it,
    a curve goes on from the rows above to the rows below. NaN: no row below shows it."""
    x = np.full(len(shape), np.nan)
    for y in np.nonzero(shape.any(1))[0]:
        first = int(np.argmax(shape[y]))
        left = np.nonzero(arm[y, :first])[0]
        if not len(left) or not solid[y, left[-1]:first].all() or np.isnan(x).all():  # no arm there, or background in between
            x[y] = first
    seen = np.nonzero(~np.isnan(x))[0]

    def slope(rows, chord):
        rows = rows[~np.isnan(x[rows])]
        return float(np.clip(np.polyfit(rows, x[rows], 1)[0], -1, 1)) if len(rows) > 4 else chord
    for a, b in zip(seen, seen[1:]):
        if b - a > 1:
            k, h, t = int(near), b - a, np.arange(b - a + 1) / (b - a)
            chord = (x[b] - x[a]) / h
            m0, m1 = slope(np.arange(max(0, a - k), a), chord), slope(np.arange(b + 1, min(len(x), b + k)), chord)
            x[a:b + 1] = (2 * t ** 3 - 3 * t ** 2 + 1) * x[a] + (t ** 3 - 2 * t ** 2 + t) * h * m0 + (3 * t ** 2 - 2 * t ** 3) * x[b] + (t ** 3 - t ** 2) * h * m1
    return x


def _hem(rgb: np.ndarray, parts: np.ndarray, solid: np.ndarray, thigh: int, width: float) -> bool:
    """True if a drawn line runs between the body and this thigh: a tunic or a skirt ends there and covers the leg."""
    leg, body = (parts == thigh) & solid, (parts == TORSO) & solid
    border = leg & (_away(body) < 1.5)
    if border.sum() < 8:
        return False
    return float((_away(_lines(rgb, solid, 1.5 * width))[border] < 1.5 * width + 1).mean()) > 0.6


def _disc(shape, centre, r):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (x - centre[0]) ** 2 + (y - centre[1]) ** 2 <= r * r


def half_width(mask: np.ndarray, a, b, default: float) -> float:
    """Half the thickness of a limb: how far its middle line is from the edge."""
    if mask.sum() < 20:
        return default
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    v = []
    for t in np.linspace(0.25, 0.85, 9):
        x, y = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
        r = int(max(2, default))
        y0, x0 = max(int(y) - r, 0), max(int(x) - r, 0)
        w = dt[y0:int(y) + r + 1, x0:int(x) + r + 1]
        v.append(w.max() if w.size else 0)
    v = [x for x in v if x > 0]
    return float(np.median(v)) if v else default


def outline(rgb: np.ndarray, solid: np.ndarray, height: float):
    """The line this drawing is made with: (colour, width), or None for pictures without outlines and for stick figures."""
    dt = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
    inner = (dt > 0.03 * height) & (dt < 0.08 * height)
    if inner.sum() < 0.1 * solid.sum():
        return None
    grey = _grey(rgb)
    k = int(0.02 * height) | 1
    dark = cv2.erode(np.where(solid, grey, 1).astype(np.float32), np.ones((k, k), np.uint8))
    rim = solid & (dt < 1.5)
    line, body = np.median(dark[rim]), np.median(grey[inner])
    if line > body - 0.18:
        return None
    is_line = solid & (dt < 0.025 * height) & (grey < line + 0.4 * (body - line))
    if is_line.sum() < 50:
        return None
    return np.median(rgb[is_line], 0), float(np.clip(is_line.sum() / max(rim.sum(), 1), 1.2, 0.018 * height))


def _trace(colour: np.ndarray, shape: np.ndarray, where: np.ndarray, ink) -> np.ndarray:
    """Draw the missing outline along the rim of a shape, only inside `where` and only where there is no line yet."""
    tone, width = ink
    dt = cv2.distanceTransform(np.pad(shape, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    grey = np.where(shape, _grey(colour), 1).astype(np.float32)
    k = 2 * int(np.ceil(1.6 * width)) + 1
    there = cv2.erode(grey, np.ones((k, k), np.uint8)) < _grey(tone) + 0.15
    band = np.clip(width + 0.5 - dt, 0, 1) * (where & shape & ~there)
    band = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 0.6)[..., None]
    return colour * (1 - band) + tone.astype(np.float32) * band


def _twin(rgb, parts, labels, joints, other_labels, other_joints, reach, long=1.6):
    """The other arm (or leg) laid over the bones of this one: what it looks like where the picture hides it.
    Only the limb itself, not what its hand holds: long = how far beyond a bone's start, in lengths of the bone.
    Returns (colours, which bone's piece: 1, 2, ... or 0)."""
    H, W = parts.shape
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    colour, where = np.zeros(rgb.shape, np.float32), np.zeros((H, W), np.uint8)
    for k, other in enumerate(other_labels):
        a, d = joints[k], joints[k + 1] - joints[k]
        a2, d2 = other_joints[k], other_joints[k + 1] - other_joints[k]
        l, l2 = max(np.linalg.norm(d), 1e-6), max(np.linalg.norm(d2), 1e-6)
        u, u2 = d / l, d2 / l2
        along, across = (gx - a[0]) * u[0] + (gy - a[1]) * u[1], (gy - a[1]) * u[0] - (gx - a[0]) * u[1]
        qx = (a2[0] + along * l2 / l * u2[0] - across * u2[1]).astype(np.float32)
        qy = (a2[1] + along * l2 / l * u2[1] + across * u2[0]).astype(np.float32)
        there = cv2.remap((parts == other).astype(np.uint8), qx, qy, cv2.INTER_NEAREST) > 0
        there &= (np.abs(across) < reach) & (along < long * l) & (where == 0)
        colour[there] = cv2.remap(rgb, qx, qy, cv2.INTER_LINEAR)[there]
        where[there] = k + 1
    return colour, where


def _pair(rgb: np.ndarray, one: np.ndarray, other: np.ndarray, joints: np.ndarray, reach: float) -> bool:
    """Are these two arms alike? A glove on one hand only or a sword in it gives a no."""
    if one.sum() < 40 or other.sum() < 40:
        return other.sum() >= 40
    tone = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    ys, xs = np.nonzero(one)
    d = joints[2] - joints[1]
    t = np.clip(((xs - joints[1][0]) * d[0] + (ys - joints[1][1]) * d[1]) / max(d @ d, 1e-6), 0, 1.5)
    away = np.hypot(xs - joints[1][0] - t * d[0], ys - joints[1][1] - t * d[1]) > reach
    return bool(np.linalg.norm(tone[one].mean(0) - tone[other].mean(0)) < 18 and away.mean() < 0.12)


def _mesh(mask: np.ndarray, step: float):
    """Triangles of a regular grid that cover the mask."""
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(grown)
    if len(ys) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    x0, y0 = xs.min() - 1, ys.min() - 1
    nx, ny = int((xs.max() + 2 - x0) / step) + 2, int((ys.max() + 2 - y0) / step) + 2
    gx, gy = np.meshgrid(x0 + np.arange(nx) * step, y0 + np.arange(ny) * step)
    verts = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    cells = ndimage.maximum_filter(grown, size=int(step) + 3)
    cy = np.clip((y0 + (np.arange(ny - 1) + 0.5) * step).astype(int), 0, mask.shape[0] - 1)
    cx = np.clip((x0 + (np.arange(nx - 1) + 0.5) * step).astype(int), 0, mask.shape[1] - 1)
    keep = cells[np.ix_(cy, cx)] > 0
    r, c = np.nonzero(keep)
    a = r * nx + c
    tris = np.concatenate([np.stack([a, a + 1, a + nx], 1), np.stack([a + 1, a + nx + 1, a + nx], 1)])
    used = np.unique(tris)
    remap = np.full(len(verts), -1)
    remap[used] = np.arange(len(used))
    return verts[used], remap[tris]


def _away(mask: np.ndarray) -> np.ndarray:
    """How far every pixel is from the mask."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def grown_together(rgb: np.ndarray, solid: np.ndarray, parts: np.ndarray, r: float) -> bool:
    """Have the legs the colour of the body where they meet it (an animal, trousers)? Not so: a robot, bare legs under a skirt.
    A drawn line between the two counts a little against it. r: half the thickness of a leg."""
    trunk = parts == TORSO
    grey = _grey(rgb)
    lab = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2LAB)
    k, z = 2 * max(2, int(0.25 * r)) + 1, 2 * max(2, int(0.06 * r)) + 1
    plain = solid & (grey > cv2.blur(grey, (2 * k + 1,) * 2) - 0.12)
    darkest = cv2.erode(np.where(solid, lab[..., 0], 100).astype(np.float32), np.ones((z, z), np.uint8))

    def tone(m):  # mean colour of the pixels of m around every place, without the lines
        n = cv2.blur((m & plain).astype(np.float32), (k, k))
        return cv2.blur(lab * (m & plain)[..., None], (k, k)) / np.maximum(n, 1e-6)[..., None], n > 0.05
    body, there = tone(trunk)
    same, line = [], []
    for leg in (THIGH_L, THIGH_R):
        colour, here = tone(parts == leg)
        border = trunk & (_away(parts == leg) < 1.6) & (_away(~solid) > 0.2 * r) & here & there
        same.append((np.linalg.norm(colour - body, axis=2) < 16)[border])
        line.append((darkest < np.minimum(colour, body)[..., 0] - 20)[border])
    same, line = np.concatenate(same), np.concatenate(line)
    return len(same) > 9 and same.mean() - 0.25 * line.mean() > 0.33


def _along(verts, parts, labels, joints, r0: float, r1: float) -> list:
    """Place of each vertex along the limb, for the smooth bend at each joint."""
    H, W = parts.shape
    weights = []
    for k in range(1, len(joints) - 1):
        up, dn = joints[k - 1] - joints[k], joints[k + 1] - joints[k]
        nu, nd = max(np.linalg.norm(up), 1e-6), max(np.linalg.norm(dn), 1e-6)
        cut = dn / nd - up / nu  # the bend line splits the angle between the two bones
        n = np.linalg.norm(cut)
        cut = cut / n if n > 0.2 else dn / nd
        band = (0.75 * (r0 if k == 1 else r1)) + 1
        band = min(band, 0.45 * nu, 0.45 * nd) if k == 1 else min(band, 0.35 * nu)
        w = _smooth(((verts - joints[k]) @ cut) / (2 * band) + 0.5)
        # Away from the joint the body-part map decides: a staff in the hand moves with the forearm as one stiff piece.
        soft = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.5, 0.3 * r0))
        place = np.clip(verts.round().astype(int), 0, [W - 1, H - 1])
        lower = soft(np.isin(parts, labels[k:]))[place[:, 1], place[:, 0]]
        upper = soft(np.isin(parts, labels[:k]))[place[:, 1], place[:, 0]]
        known = lower + upper
        side = np.where(known > 0.02, lower / np.maximum(known, 1e-6), w)
        far = _smooth((np.linalg.norm(verts - joints[k], axis=1) - 1.6 * r0) / (0.8 * r0))
        weights.append((1 - far) * w + far * _smooth(side))
    return weights


def _hips(layers: dict, names: list, parts: np.ndarray, step: float):
    """Seen from the front a leg swings out sideways. Where it has grown together with the body, the zone between the two is
    one skin: it stays with the body at one end, moves with the leg at the other and is stretched in between."""
    H, W = parts.shape
    trunk = layers["body"].tex[..., 3] > 0.5
    legs = {n: (layers[n].tex[..., 3] > 0.5) & ~trunk for n in names}
    any_leg = np.logical_or.reduce(list(legs.values()))
    reach = 1.1 * max(layers[n].data["width"][0] for n in names)
    to_trunk, to = _away(trunk), {n: _away(m) for n, m in legs.items()}
    to_leg = np.minimum.reduce(list(to.values()))
    deep = np.full((H, W), reach, np.float32)  # how far down the skin goes: only a little where the two legs touch each other
    if len(names) == 2:
        deep = np.where(any_leg, np.clip(0.3 * reach + np.maximum(*to.values()), None, reach), reach)
    zone = (trunk & (to_leg < reach) & (parts != HEAD)) | (any_leg & (to_trunk < deep))
    tex = np.zeros((H, W, 4), np.float32)
    for n in names:
        tex = np.where((zone & legs[n])[..., None], layers[n].tex, tex)
        layers[n].tex[legs[n] & (to_trunk < 0.85 * deep)] = 0  # shown by the skin
    tex = np.where((zone & (layers["body"].tex[..., 3] > 0.02))[..., None], layers["body"].tex, tex)
    layers["body"].tex[trunk & (to_leg < 0.85 * reach) & (parts != HEAD)] = 0
    verts, tris = _mesh(tex[..., 3] > 0.05, step)
    at = np.clip(verts.round().astype(int), 0, [W - 1, H - 1])
    read = lambda m: m[at[:, 1], at[:, 0]]
    share = np.ones(len(verts))  # of the first leg; the crotch lies between both, further down each leg is on its own
    if len(names) == 2:
        share = _smooth(0.5 + (read(to[names[1]]) - read(to[names[0]])) / (2 * np.maximum(0.5 * reach - 1.6 * read(to_trunk), 1)))
    return Layer("hips", tex.astype(np.float32), verts, tris,
                 {"leg": _smooth(0.5 + read(to_trunk) / (2 * read(deep)) - read(to_leg) / (2 * reach)), "share": share,
                  "legs": [Layer(n, tex, verts, tris, {**layers[n].data, "weights": _along(verts, parts, LIMB[n][0], layers[n].data["joints"], *layers[n].data["width"])})
                           for n in names]})


def build(rgba: np.ndarray, parts: np.ndarray, sk: dict, view: str, shade_far: float = 0.86, without=()) -> Puppet:
    """rgba: uint8 (R, G, B, A) picture of the character; parts: label map; sk: joints in the same pixels.
    without: limbs (names of LIMB) that this character does not have; none is made up for it."""
    H, W = parts.shape
    alpha = rgba[..., 3].astype(np.float32) / 255
    rgb = rgba[..., :3].astype(np.float32) / 255
    solid = alpha > 0.5
    parts = np.where(alpha > 0.05, parts, 0)
    sk = {k: np.asarray(v, float) for k, v in sk.items()}
    height = np.ptp(np.nonzero(solid)[0])
    step = max(4.0, height / 90)
    ys = np.nonzero(solid & np.isin(parts, (FOOT_L, FOOT_R, SHIN_L, SHIN_R)))[0]
    ground = float(ys.max() if len(ys) else np.nonzero(solid)[0].max())
    foot_height = float(np.clip(ground - max(sk["l_ank"][1], sk["r_ank"][1]), 0.01 * height, 0.12 * height))
    layers = {}
    arm_r = 0.03 * height
    rim = max(2.0, 0.012 * height)
    ink = outline(rgb, solid, height)
    if ink is not None:
        rgb, parts = _line_to_the_front(rgb, parts, solid, ink[1], view)
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(r)) + 1,) * 2)) > 0

    thick = np.mean([half_width((parts == t) & solid, sk[f"{s}_hip"], sk[f"{s}_knee"], 0.035 * height) for s, t in (("l", THIGH_L), ("r", THIGH_R))])
    one_skin = view == "front" and grown_together(rgb, solid, parts, thick)
    for name, (labels, chain) in LIMB.items():
        if name in without:
            continue
        own = np.isin(parts, labels) & (alpha > 0.05)
        joints = np.stack([sk[c] for c in chain])
        r0 = half_width(np.isin(parts, labels[:1]) & solid, joints[0], joints[1], 0.035 * height)
        r1 = half_width(np.isin(parts, labels[1:2]) & solid, joints[1], joints[2], 0.7 * r0)
        if view == "side" and name.endswith("_l"):  # half hidden it looks thinner than it is: about as thick as the near one
            of, at = LIMB[name[:-1] + "r"][0], [sk[c] for c in LIMB[name[:-1] + "r"][1]]
            r0 = max(r0, 0.85 * half_width(np.isin(parts, of[:1]) & solid, at[0], at[1], r0))
            r1 = max(r1, 0.85 * half_width(np.isin(parts, of[1:2]) & solid, at[1], at[2], r1))
        limit = 0.62 * np.linalg.norm(joints[1] - joints[0]) + 2
        r0, r1 = min(r0, limit), min(r1, limit)
        behind = name.startswith("leg") or (name == "arm_l" and view in ("side", "mixed"))
        if name.startswith("arm"):
            arm_r = max(arm_r, r0)
        if not behind:
            # The round joint at the shoulder is copied from the picture, so nothing changes at rest. A scarf there stays behind.
            joint = _disc((H, W), joints[0], 0.95 * r0) & solid & (parts == TORSO)
            sleeve = _inside(own & solid, rim) & _disc((H, W), joints[0], 2.5 * r0)
            if joint.any() and sleeve.sum() > 20:
                tone = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
                joint &= (np.linalg.norm(tone - np.median(tone[sleeve], 0), axis=2) < 45) | (tone[..., 0] < 35)
            mask = own | joint
            colour = rgb
            a = np.where(own, alpha, np.where(mask, 1.0, 0.0))
        else:
            # This limb goes on under the body: a round top at the hip or shoulder, coloured like the limb. The rest of its
            # bones too, where something covers them: a shin behind a cape comes out when the leg swings.
            line = np.zeros((H, W), np.uint8)
            for k, r in ((0, r0), (1, r1)):
                cv2.line(line, tuple(int(v) for v in joints[k]), tuple(int(v) for v in joints[k + 1]), 1, max(1, int(1.8 * r)))
            top = _disc((H, W), joints[0], r0)
            before = ORDER[view][ORDER[view].index(name) + 1:]  # only what is drawn in front of it can hide it
            cover = np.isin(parts, sum((LIMB[n][0] if n in LIMB else {"cape": (CAPE,)}.get(n, (TORSO,)) for n in before), ()))
            seam = np.zeros((H, W), bool)
            if one_skin:
                top[:] = False
                cover &= parts != TORSO
            hidden = (top | ((line > 0) & cover)) & ~own
            if name.startswith("leg") and not one_skin:  # also a strip under the edge of the body, or a gap opens there when the leg turns
                strip = grow(own & solid, 0.45 * r0) & (parts == TORSO) & _disc((H, W), joints[0], 2.6 * r0 + 0.02 * height)  # not at the hem of a robe
                if view == "front":  # only straight on: a piece at the side would come out under the body
                    d = (joints[1] - joints[0]) / max(np.linalg.norm(joints[1] - joints[0]), 1e-6)
                    strip &= np.abs((np.arange(W) - joints[0][0]) * d[1] - (np.arange(H)[:, None] - joints[0][1]) * d[0]) < r0
                elif ink is not None and _hem(rgb, parts, solid, labels[0], ink[1]):
                    d = (joints[1] - joints[0]) / max(np.linalg.norm(joints[1] - joints[0]), 1e-6)  # as wide as the leg is at the hem
                    across = (np.arange(W) - joints[0][0]) * d[1] - (np.arange(H)[:, None] - joints[0][1]) * d[0]
                    at = across[own & solid & (_away(parts == TORSO) < max(0.5 * r0, 2.0))]
                    strip &= (across > np.percentile(at, 2) - 1) & (across < np.percentile(at, 98) + 1)
                else:
                    seam = strip & grow(~solid, 0.4 * r0)  # at the rim of the figure: the picture itself, with its line
                hidden = (hidden | strip) & (parts != CAPE)
            hidden &= ~((parts == 0) & ~_disc((H, W), joints[0], 0.8 * r0))
            known, source = _inside(own & solid, rim), rgb
            if view == "side" and name.endswith("_l"):  # the far arm and leg look like the near ones
                near = LIMB[name[:-1] + "r"]
                from parts import holds
                long = 1.6 if name == "leg_l" or holds(parts, sk, "r") else 2.6  # the whole hand, but not a sword in it
                twin = np.isin(parts, near[0])  # its outline is carried along, to leave it out where it would lie inside this limb
                edge = twin & (_away(~twin) < 2 * ink[1] + 1) & _lines(rgb, solid, 1.5 * ink[1]) if ink is not None else np.zeros((H, W), bool)
                look, piece = _twin(np.dstack([rgb, edge.astype(np.float32)]), parts, labels, joints, near[0], np.stack([sk[c] for c in near[1]]), 2.2 * r0, long)
                there, edge, look = piece > 0, look[..., 3] > 0.2, look[..., :3]
                if name == "arm_l" and (parts == labels[0]).sum() < 0.6 * (piece == 1).sum() \
                        and _pair(rgb, (parts == labels[1]) & solid, (parts == near[0][1]) & solid, joints, 2.2 * r0):
                    own, hidden = np.zeros_like(own), there.copy()  # most of its upper half is hidden: take the near arm whole
                there &= hidden | cover | (own & grow(cover, rim))  # also the line along which the picture cut this limb
                source = np.where(there[..., None], look, rgb)
                hidden |= there
                own = own & ~there
                known |= there
                n, comp = cv2.connectedComponents((own | hidden).astype(np.uint8), connectivity=8)  # nothing of it may hang in the air
                hidden &= np.isin(comp, np.unique(comp[own])) | ~own.any()
                if ink is not None:
                    known &= ~(edge & there & (_away(~(own | hidden)) > 2 * ink[1] + 1))
            mask = own | hidden
            colour = np.where((own | known | seam)[..., None], source, _spread(source, _plain(source, known, 0.02 * height, ink), 0.25 * r0))
            a = np.where(own | seam, alpha, np.where(hidden, 1.0, 0.0))
        if mask.sum() < 30:
            continue
        if ink is not None:  # where the limb was cut from the figure it gets the line that a separate limb would have
            rest = solid & ~own & ~(name.startswith("leg") & (parts == TORSO))  # a leg goes over into the body without a line
            cut = grow(rest, ink[1] + 1) & ~_disc((H, W), joints[0], 1.3 * r0)
            colour = _trace(colour, own & solid | mask & ~own, cut, ink)
        a = a.astype(np.float32)
        tex = np.dstack([colour * a[..., None], a]).astype(np.float32)
        verts, tris = _mesh(mask, step)
        weights = _along(verts, parts, labels, joints, r0, r1)
        layers[name] = Layer(name, tex, verts, tris, {"joints": joints, "chain": chain, "weights": weights, "width": (r0, r1)})
        if len(tris):  # nearer bones over farther ones: the forearm is drawn over the upper arm
            w = sum(weights)[tris].mean(1)
            layers[name].tris = tris[np.argsort(w, kind="stable")]

    # Body: torso and head, completed under the arms. Slivers left over from an arm's outline are dropped.
    body = np.isin(parts, (TORSO, HEAD)) & (alpha > 0.05)
    core = cv2.morphologyEx((body & solid).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=max(1, int(rim / 4)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    big = np.isin(lab, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.002 * solid.sum()])
    kept = body & (cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(rim / 2))) > 0)
    trunk = slice(*sorted(int(np.clip(sk[j][1], 0, H)) for j in ("neck", "pelvis")))
    if kept[trunk].any(1).sum() > 0.5 * body[trunk].any(1).sum():  # else the back itself is only a thin line: a stick figure
        body = kept
    closed = (body & solid).astype(np.uint8)
    hangs = parts == CAPE
    caped = hangs.sum() > 0.002 * solid.sum()
    n, comp, stat, _ = cv2.connectedComponentsWithStats((body & solid & (parts == TORSO)).astype(np.uint8), connectivity=8)
    if view == "side" and n > 1:  # the near arm covers a piece of the body and the hip: complete them to a rounded, unbroken shape
        size = stat[:, cv2.CC_STAT_AREA]  # the arm may cut the body in two; a corner of a cape is no part of it
        torso, whole = (size >= (1.0 if caped else 0.1) * size[1:].max())[comp] & (comp > 0), np.zeros((H, W), np.uint8)
        if caped:  # what is behind the arm is mostly cape
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(arm_r) + 1,) * 2)
            whole = cv2.morphologyEx(torso.astype(np.uint8), cv2.MORPH_CLOSE, k)
        else:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(0.7 * rim)) + 1,) * 2)  # a thin line along the arm is no back
            shape = torso | (cv2.morphologyEx((comp > 0).astype(np.uint8), cv2.MORPH_OPEN, k) > 0) | solid & np.isin(parts, (THIGH_L, THIGH_R))
            cv2.fillConvexPoly(whole, cv2.convexHull(cv2.findNonZero(shape.astype(np.uint8))), 1)
            start, end = np.argmax(whole, 1), np.where(whole.any(1), W - 1 - np.argmax(whole[:, ::-1], 1), -1)
            back = np.maximum(_back(shape, np.isin(parts, LIMB["arm_r"][0]), solid, 0.04 * height), start - 0.02 * height)
            x = np.arange(W)
            whole = np.where(np.isnan(back)[:, None], whole > 0, (x >= back[:, None]) & (x <= end[:, None])).astype(np.uint8)
        closed |= whole & np.isin(parts, LIMB["arm_r"][0]).astype(np.uint8)
    closed = ndimage.binary_fill_holes(closed > 0)
    near = cv2.dilate((body & solid).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                      iterations=max(1, int(0.12 * arm_r))) > 0
    front = sum((LIMB[n][0] for n in ORDER[view][ORDER[view].index("body") + 1:] if n in LIMB), ())
    legs = np.isin(parts, LIMB["leg_l"][0] + LIMB["leg_r"][0])  # these go on under the body themselves
    fill = (closed | near) & ~body & solid & ~legs & np.isin(parts, front + (0, TORSO, HEAD))  # only what is drawn in front hides it
    colour = np.where(body[..., None], rgb, _spread(rgb, _plain(rgb, _inside(body & solid, rim), 0.02 * height, ink), 0.35 * arm_r, steep=3.0))
    a = np.where(body, alpha, np.where(fill, 1.0, 0.0)).astype(np.float32)
    # Soften the border between filled and empty, which the picture never showed.
    soft = cv2.GaussianBlur(a, (0, 0), 1.0)
    a = np.where(fill, np.minimum(a, np.clip(soft * 1.6 - 0.3, 0, 1)), a)
    if ink is not None:
        colour = _trace(colour, a > 0.5, grow(fill, ink[1] + 1), ink)
    if view == "side" and legs.any():  # the thin ends of the body beside the legs go with the legs, which have them as well
        leg_r = max((layers[n].data["width"][0] for n in ("leg_l", "leg_r") if n in layers), default=0.0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(np.ceil(0.4 * leg_r)) + 1,) * 2)
        a[(a > 0) & (cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_OPEN, k) == 0) & (_away(legs) < 0.45 * leg_r)] = 0
    verts, tris = _mesh(a > 0.05, step)
    head_w = cv2.GaussianBlur((parts == HEAD).astype(np.float32), (0, 0), max(1.5, 0.012 * height))
    near_v = np.clip(verts.round().astype(int), 0, [W - 1, H - 1])
    # Outside the drawn pixels the blurred label fades, so compare it with the torso's.
    torso_w = cv2.GaussianBlur((parts == TORSO).astype(np.float32), (0, 0), max(1.5, 0.012 * height))
    hw, tw = head_w[near_v[:, 1], near_v[:, 0]], torso_w[near_v[:, 1], near_v[:, 0]]
    w = np.where(hw + tw > 1e-3, hw / np.maximum(hw + tw, 1e-3), verts[:, 1] < sk["neck"][1])
    tex = np.dstack([colour * a[..., None], a]).astype(np.float32)
    if len(tris):  # bent far forward the head lies over the body, not mixed with it
        tris = tris[np.argsort(w[tris].mean(1), kind="stable")]
    layers["body"] = Layer("body", tex, verts, tris, {"head": _smooth(w)})
    if one_skin and ("leg_l" in layers or "leg_r" in layers):
        layers["hips"] = _hips(layers, [n for n in ("leg_l", "leg_r") if n in layers], parts, step)
    if caped:  # it goes on behind the legs, from its left edge to its right one
        goes_on = np.zeros_like(hangs)
        for y in np.nonzero(hangs.any(1))[0]:
            x = np.nonzero(hangs[y])[0]
            goes_on[y, x[0]: x[-1] + 1] = True
        pts = cv2.findNonZero(hangs.astype(np.uint8)).reshape(-1, 2)
        if view == "side":  # it hangs from the shoulders, behind the near arm
            top = max(0, int(min(sk["neck"][1], sk["r_sho"][1]) - 0.08 * height))
            back = [(np.nonzero(r)[0][0], y + top) for y, r in enumerate(parts[top: int(sk["r_sho"][1] + 0.05 * height)] == TORSO) if r.any()]
            pts = np.int32([*pts, sk["r_sho"], sk["neck"], *back])
            goes_on |= np.isin(parts, LIMB["arm_r"][0])
        hull = np.zeros((H, W), np.uint8)  # and never beyond its own outline
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
        goes_on = (goes_on | grow(hangs, 0.05 * height)) & (hull > 0) & solid & ~hangs & ~np.isin(parts, (FOOT_L, FOOT_R))
        known = _inside(hangs & solid, 0.5 * rim)
        if known.any():  # goes on in its own colour, not in that of its lines
            off = np.linalg.norm(rgb - np.median(rgb[known], 0), axis=2)
            known &= off <= np.percentile(off[known], 70)
        hand = grow(np.isin(parts, (FARM_L, FARM_R)), 0.015 * height)  # the rim of a hand that lies on it stays with the hand
        colour = np.where((hangs & ~hand)[..., None], rgb, _spread(rgb, known & ~hand, 0.03 * height))
        a = np.where(hangs, alpha, np.where(goes_on, 1.0, 0.0)).astype(np.float32)
        verts, tris = _mesh(a > 0.05, step)
        layers["cape"] = Layer("cape", np.dstack([colour * a[..., None], a]).astype(np.float32), verts, tris, {"head": np.zeros(len(verts))})
    if view == "side":
        for name in ("arm_l", "leg_l"):  # the far side is a little darker, as in game sprites
            if name in layers:
                layers[name].tex[..., :3] *= shade_far
    return Puppet(layers, sk, view, ground, foot_height, parts)


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def bend(layer: Layer, sk: dict, pose: dict) -> np.ndarray:
    """New place of every vertex. pose: joint -> (x, y)."""
    v = layer.verts
    ang = lambda d: np.arctan2(d[1], d[0])
    if layer.name == "hips":
        w, share = layer.data["leg"][:, None], layer.data["share"][:, None]
        moved = [bend(x, sk, pose) for x in layer.data["legs"]]
        return w * (share * moved[0] + (1 - share) * moved[-1]) + (1 - w) * bend(Layer("body", layer.tex, v, layer.tris, {"head": np.zeros(len(v))}), sk, pose)
    if layer.name in ("body", "cape"):
        rest, now = sk["neck"] - sk["pelvis"], pose["neck"] - pose["pelvis"]
        turn = _wrap(ang(now) - ang(rest))
        stretch = np.clip(np.linalg.norm(now) / max(np.linalg.norm(rest), 1e-6), 0.4, 2.5)
        # What hangs below the hips (skirt, robe) does not tilt with the back but follows the legs a little.
        leg = max(np.linalg.norm(sk["l_ank"] - sk["l_hip"]), np.linalg.norm(sk["r_ank"] - sk["r_hip"]), 1.0)
        below = _smooth((v[:, 1] - sk["pelvis"][1]) / (0.5 * leg))
        rel = v - sk["pelvis"]
        out = pose["pelvis"] + np.einsum("nij,nj->ni", _rot(turn * (1 - below)), rel * np.array([1.0, 1.0])
                                         * np.stack([np.ones(len(v)), np.where(v[:, 1] < sk["pelvis"][1], stretch, 1.0)], 1))
        knees = sum((pose[f"{s}_knee"] - pose["pelvis"]) - (sk[f"{s}_knee"] - sk["pelvis"]) for s in "lr") / 2
        deep = np.clip((v[:, 1] - sk["pelvis"][1]) / leg, 0, 1)
        out[:, 0] += knees[0] * 0.9 * deep
        r0, r1 = sk["head_top"] - sk["neck"], pose["head_top"] - pose["neck"]
        head = pose["neck"] + (v - sk["neck"]) @ _rot(np.array(_wrap(ang(r1) - ang(r0)))).T
        w = layer.data["head"][:, None]
        return (1 - w) * out + w * head
    J0, chain = layer.data["joints"], layer.data["chain"]
    J1 = np.stack([pose[c] for c in chain])
    n = len(chain) - 1
    a0 = np.array([ang(J0[i + 1] - J0[i]) for i in range(n)])
    a1 = np.array([ang(J1[i + 1] - J1[i]) for i in range(n)])
    s = np.array([np.clip(np.linalg.norm(J1[i + 1] - J1[i]) / max(np.linalg.norm(J0[i + 1] - J0[i]), 1e-6), 0.3, 3.0) for i in range(n)])
    out = None
    for k in range(1, n):  # around joint k: from bone k-1 to bone k
        w = layer.data["weights"][k - 1]
        rest = a0[k - 1] + w * _wrap(a0[k] - a0[k - 1])
        d0, d1 = _wrap(a1[k - 1] - a0[k - 1]), _wrap(a1[k] - a0[k])
        # Bend the way the joint bends, not the long way round.
        delta = _wrap(d1 - d0)
        now = rest + d0 + w * delta
        q = np.einsum("nij,nj->ni", _rot(-rest), v - J0[k])
        q[:, 0] *= (1 - w) * s[k - 1] + w * s[k]
        p = J1[k] + np.einsum("nij,nj->ni", _rot(now), q)
        if out is None:
            out = p
        else:
            use = layer.data["weights"][k - 2] > 0.999
            out = np.where((use & (w > 0))[:, None], p, out)
    return out


@njit(cache=True, nogil=True)
def _paint(canvas, tex, src, dst, tris):
    H, W = canvas.shape[:2]
    h, w = tex.shape[:2]
    for t in range(len(tris)):
        i, j, k = tris[t]
        ax, ay, bx, by, cx, cy = dst[i, 0], dst[i, 1], dst[j, 0], dst[j, 1], dst[k, 0], dst[k, 1]
        det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(det) < 1e-9:
            continue
        x0, x1 = max(0, int(np.floor(min(ax, bx, cx) - 0.5))), min(W - 1, int(np.ceil(max(ax, bx, cx) - 0.5)))
        y0, y1 = max(0, int(np.floor(min(ay, by, cy) - 0.5))), min(H - 1, int(np.ceil(max(ay, by, cy) - 0.5)))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5 - ax, y + 0.5 - ay
                u = (px * (cy - ay) - py * (cx - ax)) / det
                v = (py * (bx - ax) - px * (by - ay)) / det
                if u < 0 or v < 0 or u + v >= 1:
                    continue
                sx = src[i, 0] + u * (src[j, 0] - src[i, 0]) + v * (src[k, 0] - src[i, 0]) - 0.0
                sy = src[i, 1] + u * (src[j, 1] - src[i, 1]) + v * (src[k, 1] - src[i, 1]) - 0.0
                fx, fy = np.floor(sx), np.floor(sy)
                tx, ty = sx - fx, sy - fy
                ix, iy = int(fx), int(fy)
                if ix < 0 or iy < 0 or ix >= w - 1 or iy >= h - 1:
                    continue
                a = (tex[iy, ix, 3] * (1 - tx) + tex[iy, ix + 1, 3] * tx) * (1 - ty) + \
                    (tex[iy + 1, ix, 3] * (1 - tx) + tex[iy + 1, ix + 1, 3] * tx) * ty
                if a <= 0.002:
                    continue
                for c in range(3):
                    s = (tex[iy, ix, c] * (1 - tx) + tex[iy, ix + 1, c] * tx) * (1 - ty) + \
                        (tex[iy + 1, ix, c] * (1 - tx) + tex[iy + 1, ix + 1, c] * tx) * ty
                    canvas[y, x, c] = s + canvas[y, x, c] * (1 - a)
                canvas[y, x, 3] = a + canvas[y, x, 3] * (1 - a)


def draw(p: Puppet, pose: dict, size, offset=(0.0, 0.0), scale: float = 1.0, supersample: int = 2) -> np.ndarray:
    """One frame, uint8 RGBA (straight alpha). offset is added to picture pixels before scaling."""
    W, H = size
    k = scale * supersample
    canvas = np.zeros((H * supersample, W * supersample, 4), np.float32)
    for name in ORDER[p.view]:
        layer = p.layers.get(name)
        if layer is None or len(layer.tris) == 0:
            continue
        now = (bend(layer, p.sk, pose) + np.asarray(offset)) * k
        _paint(canvas, layer.tex, layer.verts.astype(np.float64), now.astype(np.float64), layer.tris.astype(np.int64))
    if supersample > 1:
        canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    a = canvas[..., 3:4]
    return (np.dstack([canvas[..., :3] / np.maximum(a, 1e-4), a]) * 255).clip(0, 255).astype(np.uint8)


def animate(p: Puppet, moves: dict, height: int = 512, margin: float = 0.05, supersample: int = 2):
    """All frames of one motion in one common box. Returns (frames RGBA uint8, info with scale and joints)."""
    T = len(moves["pelvis"])
    joints = [k for k in moves if isinstance(moves[k], np.ndarray) and moves[k].ndim == 2]
    poses = [{k: moves[k][t] for k in joints} for t in range(T)]
    lo, hi = np.full(2, 1e9), np.full(2, -1e9)
    for q in poses:
        for name in p.layers:
            v = bend(p.layers[name], p.sk, q)
            if len(v):
                lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    ys, xs = np.nonzero(p.parts > 0)
    scale = height * (1 - 2 * margin) / max(np.ptp(ys), 1)  # the standing figure has the same height in every motion
    pad = margin * height / scale
    size = np.ceil((hi - lo + 2 * pad) * scale).astype(int)
    size += size % 2
    offset = pad - lo
    frames = [draw(p, q, tuple(int(x) for x in size), offset, scale, supersample) for q in poses]
    kp = {k: (np.stack([q[k] for q in poses]) + offset) * scale for k in joints}
    torso = np.nonzero(np.isin(p.parts, (TORSO, HEAD)))[1]
    return frames, {"scale": scale, "joints": kp, "ground": (p.ground + offset[1]) * scale, "speed": moves["speed"] * scale,
                    "origin_x": (float(p.sk["pelvis"][0]) + offset[0]) * scale, "body_height": float(np.ptp(ys) * scale),
                    "body_width": float((np.percentile(torso, 95) - np.percentile(torso, 5)) * scale) if len(torso) else 40.0,
                    "air": moves["air"] * scale}
