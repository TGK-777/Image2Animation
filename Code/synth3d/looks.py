"""Drawing styles for rendered characters: the same style, with the same settings, for every picture of a pair."""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

KEYS = ((255, 255, 255), (200, 200, 200), (128, 128, 128), (0, 200, 80), (255, 0, 255), (60, 130, 255), (255, 225, 60))
GROUP = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5])  # body, left arm, right arm, left leg, right leg


HAND = ("line", "scribble", "marker")  # like a drawing on paper: only lines, scribbled colour, felt-tip colour
PENS = ((20, 20, 24), (20, 20, 24), (70, 70, 78), (120, 118, 120), (28, 44, 150), (30, 90, 190), (190, 30, 40), (225, 80, 30), (200, 40, 130),
        (110, 40, 140), (20, 120, 60), (110, 60, 30))


def sample_hand(rng: np.random.Generator) -> dict:
    """Random settings of a drawing made by hand on paper."""
    st = sample(rng)
    kind = str(rng.choice(HAND, p=[0.45, 0.33, 0.22]))
    return st | {"kind": kind, "line": PENS[int(rng.integers(len(PENS)))], "width": float(rng.uniform(1.6, 6.5)), "colours": int(rng.integers(4, 9)),
                 "wobble": float(rng.uniform(1.0, 4.0)), "warp": float(rng.uniform(0, 9)), "turn": float(rng.uniform(0, np.pi)),
                 "gap": float(rng.uniform(5, 13)), "cover": float(rng.uniform(0.35, 0.85)), "paper": float(rng.uniform(0.9, 1.0))}


def sample(rng: np.random.Generator) -> dict:
    """Random settings of one style."""
    kind = rng.choice(["flat", "soft", "toon", "ink", "sketch", "crayon", "pixel", "poster"],
                      p=[0.10, 0.14, 0.26, 0.14, 0.08, 0.12, 0.08, 0.08])
    dark = rng.choice([0, 1, 2], p=[0.65, 0.2, 0.15])
    line = [(12, 12, 16), (60, 34, 24), (40, 44, 80)][dark]
    return {"kind": str(kind), "line": line, "width": float(rng.uniform(1.2, 4.6)), "ambient": float(rng.uniform(0.45, 0.8)),
            "light": rng.normal([-0.45, 0.65, 0.75], 0.2).tolist(), "steps": int(rng.integers(2, 4)),
            "hue": float(rng.uniform(-90, 90)) if rng.random() < 0.55 else 0.0, "sat": float(rng.uniform(0.7, 1.35)),
            "gain": float(rng.uniform(0.88, 1.15)), "colours": int(rng.integers(5, 14)), "block": int(rng.choice([4, 5, 6, 8])),
            "wobble": float(rng.uniform(0.6, 3.2)), "paper": float(rng.uniform(0.82, 1.0)), "blur": float(rng.uniform(0, 0.7))}


def _noise(rng, shape, cell):
    small = rng.random((max(2, int(shape[0] / cell) + 2), max(2, int(shape[1] / cell) + 2))).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def _recolour(rgb, hue, sat, gain):
    hsv = cv2.cvtColor(np.clip(rgb / 255, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
    hsv[..., 0] = (hsv[..., 0] + hue) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * gain, 0, 1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255


def palette(pictures: list, n: int, seed: int) -> np.ndarray:
    """The n main colours of all pictures of a pair together."""
    px = np.vstack([p["rgb"][p["alpha"]] for p in pictures])
    r = np.random.default_rng(seed)
    px = px[r.integers(0, len(px), 6000)].astype(np.float32)
    cv2.setRNGSeed(int(seed) % 2**31)
    _, _, c = cv2.kmeans(px, n, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    return c


def _nearest(rgb, colours):
    d = ((rgb[..., None, :] - colours) ** 2).sum(-1) if rgb.size < 3e6 else None
    if d is None:
        out = np.empty(rgb.shape[:-1], int)
        for i in range(0, rgb.shape[0], 64):
            out[i:i + 64] = ((rgb[i:i + 64, :, None] - colours) ** 2).sum(-1).argmin(-1)
        return colours[out]
    return colours[d.argmin(-1)]


def paint(p: dict, st: dict, colours: np.ndarray | None, rng: np.random.Generator) -> dict:
    """Draw one rendered view in a style. Returns {rgb float, alpha 0..1, parts} at output size."""
    s, kind = p["supersample"], st["kind"]
    hit, parts = p["alpha"].copy(), p["parts"].copy()
    rgb = _recolour(p["rgb"], st["hue"], st["sat"], st["gain"])
    n = p["normal"]
    light = np.array(st["light"])
    lit = np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    if kind in ("poster", "crayon", "sketch") and colours is not None:
        rgb = _nearest(cv2.bilateralFilter(rgb.astype(np.float32), 7, 30, 5), colours)
    if kind in ("soft", "pixel"):
        rgb = rgb * (st["ambient"] + (1 - st["ambient"]) * lit)[..., None]
    elif kind in ("toon", "poster"):
        rgb = rgb * (st["ambient"] + (1 - st["ambient"]) * np.ceil(lit * st["steps"] - 0.25).clip(0) / st["steps"])[..., None]
    elif kind == "sketch":
        rgb = 255 - (255 - rgb) * 0.12
    elif kind == "crayon":
        grain = _noise(rng, hit.shape, 3 * s) * 0.6 + _noise(rng, hit.shape, 1.2 * s) * 0.4
        rgb = rgb + (255 - rgb) * (0.6 * np.clip(grain - 0.35, 0, 1))[..., None]

    detail = None
    if kind in HAND:
        flat = _nearest(cv2.bilateralFilter(rgb.astype(np.float32), 9, 40, 7), colours)
        flat = np.dstack([cv2.medianBlur(flat[..., c].clip(0, 255).astype(np.uint8), 4 * s + 1) for c in range(3)]).astype(np.float32)
        paper = 255 * st["paper"] * np.array([1.0, 1.0, 0.985])
        k3 = np.ones((3, 3), np.uint8)
        body = cv2.erode(hit.astype(np.uint8), k3, iterations=2 * s) > 0
        change = body & ((cv2.dilate(flat, k3) - cv2.erode(flat, k3)).max(-1) > 55)
        dark = body & (flat @ np.array([0.3, 0.59, 0.11]) < 62)
        if change.sum() > 0.2 * hit.sum():
            change &= False
        detail = change | (dark if dark.sum() < 0.12 * hit.sum() else False)  # eyes, mouth, buttons, patterns
        if kind == "line":
            rgb = np.broadcast_to(paper, rgb.shape).copy()
        else:
            yy, xx = np.mgrid[0:hit.shape[0], 0:hit.shape[1]].astype(np.float32) / s
            turn = st["turn"] + 0.5 * GROUP[parts]
            wave = np.sin(2 * np.pi * (xx * np.cos(turn) + yy * np.sin(turn)) / st["gap"] + 5 * _noise(rng, hit.shape, 28 * s))
            if kind == "scribble":
                bare = np.clip((wave - (2 * st["cover"] - 1)) * 2.5, 0, 1)[..., None]
                rgb = flat * (1 - 0.9 * bare) + paper * 0.9 * bare
            else:
                rgb = flat * (0.93 + 0.07 * wave)[..., None] + 12

    if kind in ("toon", "ink", "sketch", "crayon", "pixel", *HAND):
        depth = np.where(hit, p["depth"], 0).astype(np.float32)
        k = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(depth, k) - cv2.erode(depth, k)
        inside = cv2.erode(hit.astype(np.uint8), k, iterations=2) > 0
        tall = np.ptp(np.nonzero(hit)[0]) / s
        g = GROUP[parts].astype(np.uint8)
        seam = (cv2.dilate(g, k) != cv2.erode(g, k)) & (jump > 0.006 * tall)
        edge = inside & ((jump > 0.02 * tall) | seam)
        rim = hit & ~(cv2.erode(hit.astype(np.uint8), k) > 0)
        w = st["width"] * (0.55 if kind == "pixel" else 1.0)
        fat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(round(w * s))) | 1,) * 2)
        thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(round(0.7 * w * s))) | 1,) * 2)
        ink = (cv2.dilate(rim.astype(np.uint8), fat) > 0) | (cv2.dilate(edge.astype(np.uint8), thin) > 0)
        if detail is not None:
            fine = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(round(0.45 * w * s))) | 1,) * 2)
            ink |= cv2.dilate(detail.astype(np.uint8), fine) > 0
        grown = hit | (cv2.dilate(rim.astype(np.uint8), fat) > 0)
        idx = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
        parts = np.where(grown, parts[idx[0], idx[1]], 0)
        strength = np.ones(hit.shape) if kind not in ("crayon", "line", "scribble") else np.clip(1.25 - 0.7 * _noise(rng, hit.shape, 2 * s), 0.4, 1)
        rgb = np.where((ink & grown)[..., None], rgb * (1 - strength[..., None]) + np.array(st["line"]) * strength[..., None], rgb)
        hit = grown
    a = hit.astype(np.float32)
    rgb = rgb.astype(np.float32) * a[..., None]

    move = None
    if kind in ("sketch", "crayon", "ink", *HAND) and st["wobble"] > 0:  # an unsteady hand
        h, w = a.shape
        amp = st["wobble"] * s * (1.0 if kind != "ink" else 0.4)
        ex, ey = ((_noise(rng, a.shape, 45 * s) - 0.5) * 2 * amp for _ in range(2))
        if st.get("warp"):  # shapes that are not quite right
            ex, ey = (e + (_noise(rng, a.shape, 150 * s) - 0.5) * 2 * st["warp"] * s for e in (ex, ey))
            move = ex, ey
        dx, dy = ex + np.arange(w, dtype=np.float32), ey + np.arange(h, dtype=np.float32)[:, None]
        dx, dy = dx.astype(np.float32), dy.astype(np.float32)
        rgb, a = cv2.remap(rgb, dx, dy, cv2.INTER_LINEAR), cv2.remap(a, dx, dy, cv2.INTER_LINEAR)
        parts = cv2.remap(parts.astype(np.uint8), dx, dy, cv2.INTER_NEAREST)

    H, W = a.shape[0] // s, a.shape[1] // s
    if kind == "pixel":
        b = st["block"]
        small = (int(np.ceil(W / b)), int(np.ceil(H / b)))
        a1 = cv2.resize(a, small, interpolation=cv2.INTER_AREA)
        c1 = cv2.resize(rgb, small, interpolation=cv2.INTER_AREA) / np.maximum(a1, 1e-3)[..., None]
        if colours is not None:
            c1 = np.where(c1.sum(-1, keepdims=True) < 130, np.array(st["line"], float), _nearest(c1, colours * st["ambient"] ** 0.5))
        up = lambda x: cv2.resize(x.astype(np.float32), (small[0] * b, small[1] * b), interpolation=cv2.INTER_NEAREST)[:H, :W]
        a = up((a1 > 0.45).astype(np.float32))
        rgb = up(c1) * a[..., None]
        parts = cv2.resize(parts.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    else:
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        parts = parts[s // 2::s, s // 2::s].astype(np.uint8)
        if st["blur"] > 0.35 and kind in ("soft", "flat", "toon"):
            a, rgb = cv2.GaussianBlur(a, (0, 0), st["blur"]), cv2.GaussianBlur(rgb, (0, 0), st["blur"])
    rgb = rgb / np.maximum(a, 1e-3)[..., None]
    missing = (a > 0.02) & (parts == 0)
    if missing.any() and (parts > 0).any():
        idx = ndimage.distance_transform_edt(parts == 0, return_distances=False, return_indices=True)
        parts = np.where(missing, parts[idx[0], idx[1]], parts)
    parts = np.where(a > 0.02, parts, 0).astype(np.uint8)
    out = {"rgb": np.clip(rgb, 0, 255), "alpha": np.clip(a, 0, 1), "parts": parts}
    if "kp" in p:  # the joints move with the drawing
        def at(e, x, y):
            return float(e[int(np.clip(y * s, 0, e.shape[0] - 1)), int(np.clip(x * s, 0, e.shape[1] - 1))]) / s
        out["kp"] = {k: (x, y) if move is None else (x - at(move[0], x, y), y - at(move[1], x, y)) for k, (x, y) in p["kp"].items()}
    return out


def key_colour(pictures: list, rng: np.random.Generator | None = None) -> tuple:
    """A background colour that the character itself does not have. White when possible."""
    px = np.vstack([p["rgb"][p["alpha"] > 0.9][::17] for p in pictures]).astype(np.float32)
    gap = [np.percentile(np.linalg.norm(px - np.array(k), axis=1), 3) for k in KEYS]
    good = [i for i, g in enumerate(gap) if g > 60]
    if not good:
        return KEYS[int(np.argmax(gap))]
    if rng is None:
        return KEYS[good[0]]
    w = np.array([3.0 if i == 0 else 1.0 for i in good])
    return KEYS[int(rng.choice(good, p=w / w.sum()))]


def on_colour(p: dict, key: tuple) -> np.ndarray:
    a = p["alpha"][..., None]
    return (p["rgb"] * a + np.array(key, float) * (1 - a)).round().clip(0, 255).astype(np.uint8)
