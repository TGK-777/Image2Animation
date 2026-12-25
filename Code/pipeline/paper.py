"""Cut a character out of a photo of a drawing on paper.

A network trained on photos of objects loses thin pencil lines and the empty paper inside them. Paper is easier than
that: even out the light, take everything that is darker or more colourful than the paper as ink, close small gaps,
and call everything that cannot be reached from the edge of the picture the character.
"""
from __future__ import annotations

import cv2
import numpy as np


def _shadow(rest: np.ndarray) -> np.ndarray:
    """How much light is left in a hard shadow, per pixel and colour (1 = no shadow). rest: the picture divided by its paper.

    The shadow of a phone or a hand, or the table beside the sheet, fills a corner of the photo and has the paper's own tint,
    only darker. Closing removes the thin lines on it and leaves its edge where it is."""
    h, w = rest.shape[:2]
    r, e = max(3, round(0.04 * max(h, w))), max(2, round(0.015 * max(h, w)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    soft = cv2.copyMakeBorder(cv2.GaussianBlur(rest, (0, 0), 1), r, r, r, r, cv2.BORDER_REPLICATE)
    near = np.clip(cv2.morphologyEx(soft, cv2.MORPH_CLOSE, k)[r:-r, r:-r], 0.05, 1)
    light = np.ones_like(near)
    for y, x in ((e, e), (e, w - 1 - e), (h - 1 - e, e), (h - 1 - e, w - 1 - e)):
        dark = 1 - near[y, x]
        if not 0.1 < dark.max() < 0.75 or np.ptp(dark) > 0.3:
            continue
        depth = (1 - near) @ dark / (dark @ dark)
        tint = np.linalg.norm(1 - near - depth[..., None] * dark, axis=2)
        _, lab = cv2.connectedComponents(((depth > 0.06) & (depth < 1.35) & (tint < 0.07)).astype(np.uint8))
        if lab[y, x]:
            light = np.where((lab == lab[y, x])[..., None], near, light)
    return light


def flatten(rgb: np.ndarray, shadows: bool = True) -> np.ndarray:
    """The drawing as if the paper were evenly lit and white (float RGB, 0..1)."""
    small = 300 / max(rgb.shape[:2])
    x = cv2.resize(rgb, None, fx=small, fy=small, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    h, w = x.shape[:2]
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = u / w * 2 - 1, v / h * 2 - 1
    A = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1).reshape(-1, 6)
    y = cv2.medianBlur((x * 255).astype(np.uint8), 3).reshape(-1, 3).astype(np.float32) / 255
    edge = (np.maximum(abs(u), abs(v)) > 0.8).reshape(-1)  # there is more paper near the edge of the picture
    # Paper is the light, smooth surface behind everything: a gentle curve through the light pixels.
    weight = np.where(edge, 1.0, 0.4) * (y.min(1) >= np.percentile(y.min(1), 40))
    for _ in range(12):
        M = np.linalg.lstsq(A * weight[:, None], y * weight[:, None], rcond=None)[0]
        r = (y - A @ M)
        spread = np.sqrt(np.average((r ** 2).mean(1), weights=weight + 1e-6))
        t = max(0.02, 1.2 * spread)
        weight = np.where(edge, 1.0, 0.4) * np.where((r > -t).all(1) & (abs(r) < 4 * t).all(1), 1.0, 0.004)
    paper = np.maximum((A @ M).reshape(h, w, 3), 0.25 * np.percentile(y, 90, axis=0)).astype(np.float32)
    full = rgb.astype(np.float32) / 255
    if shadows:
        light = _shadow(full / np.maximum(cv2.resize(paper, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0.1))
        if light.min() < 1:
            full /= light
            x = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA)
    # Folds and soft shadows: a local correction, but never more than 14%, so that painted areas stay painted.
    rest = (x / paper)
    grey = rest.min(2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    near = cv2.GaussianBlur(cv2.morphologyEx(np.clip(grey, 0, 1.1), cv2.MORPH_CLOSE, k), (0, 0), 6)
    paper = paper * np.clip(np.where(near > 0.80, near, 1.0), 0.86, 1.1)[..., None]
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 3), rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return np.clip(full / np.maximum(paper, 0.1), 0, 1)


def ink(flat: np.ndarray) -> np.ndarray:
    """How much ink each pixel has, 0..1: darkness and colour together."""
    dark = 1 - flat.min(2)
    colour = flat.max(2) - flat.min(2)
    return np.clip(np.maximum(dark, 1.3 * colour), 0, 1)


def is_paper(rgb: np.ndarray) -> bool:
    """A photo or scan of a drawing: most of the border is one light, colourless surface."""
    h, w = rgb.shape[:2]
    b = max(4, int(0.05 * min(h, w)))
    flat = flatten(rgb, shadows=False)
    border = np.zeros((h, w), bool)
    border[:b], border[-b:], border[:, :b], border[:, -b:] = True, True, True, True
    clean = ink(flat)[border] < 0.17
    return bool(clean.mean() > 0.6 and np.median(rgb[border].max(1)) > 70)


def _threshold(i: np.ndarray) -> float:
    """Above the noise and the faint lines of squared paper, below the pen."""
    t, _ = cv2.threshold((i * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    noise = np.percentile(i, 60)
    middle = np.median(i)
    grain = np.median(np.abs(i - middle))  # smooth paper allows a lower threshold, for faint pencil
    return float(np.clip(min(0.55 * t / 255 + 0.45 * noise, 0.3, max(middle + 9 * grain, 0.075)), noise + 0.05, 0.35))


def _faint(i: np.ndarray, t: float) -> np.ndarray:
    """Ink of a very faint pencil: weaker places count when they carry on a line that is sure."""
    soft = cv2.GaussianBlur(i, (0, 0), 1.6)
    middle = np.median(soft)
    grain = np.median(np.abs(soft - middle))
    n, lab, st, _ = cv2.connectedComponentsWithStats((soft > middle + 4.5 * grain).astype(np.uint8), connectivity=8)
    strong = np.unique(lab[(soft > 0.75 * t)])
    size = np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT])
    return np.isin(lab, [k for k in strong if k and size[k] > 0.02 * max(i.shape)]).astype(np.uint8)


def _drop_ruling(m: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Remove the thin parallel lines of ruled or squared paper: many, evenly placed, across the whole picture."""
    h, w = m.shape
    lines = cv2.HoughLinesP((m * 255).astype(np.uint8), 1, np.pi / 360, 120, minLineLength=int(0.5 * min(h, w)), maxLineGap=int(0.04 * min(h, w)))
    if lines is None:
        return m
    L = lines.reshape(-1, 4).astype(float)
    angle = np.degrees(np.arctan2(L[:, 3] - L[:, 1], L[:, 2] - L[:, 0])) % 180
    rule = np.zeros_like(m)
    for a0 in np.unique(np.round(angle / 3) * 3 % 180):
        same = np.minimum(abs(angle - a0), 180 - abs(angle - a0)) < 3
        n = np.array([-np.sin(np.radians(a0)), np.cos(np.radians(a0))])
        off = np.unique(np.round((L[same, :2] @ n) / (0.012 * h)))
        if len(off) >= 7:
            for x0, y0, x1, y1 in L[same]:
                cv2.line(rule, (int(x0), int(y0)), (int(x1), int(y1)), 1, 3)
    if not rule.any():
        return m
    pen = np.percentile(i[m > 0], 88)
    return np.where((rule > 0) & (i < 0.75 * pen), 0, m).astype(np.uint8)


def cut_out(rgb: np.ndarray, net_alpha: np.ndarray | None = None, size: int = 900) -> np.ndarray | None:
    """RGBA picture of the character with evenly white paper inside, or None when nothing was found.

    net_alpha: what the background network thinks (0..255). It knows painted bodies better, we know lines better."""
    s = min(1.0, size / max(rgb.shape[:2]))
    x = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    h, w = x.shape[:2]
    flat = flatten(x)
    i = cv2.GaussianBlur(ink(flat), (0, 0), 0.8)
    t = _threshold(i)
    rim = np.concatenate([x[:6].reshape(-1, 3), x[-6:].reshape(-1, 3), x[:, :6].reshape(-1, 3), x[:, -6:].reshape(-1, 3)])

    def figure(m):
        """(everything inside the outline of the ink m, how much of it is ink itself)."""
        if (abs(rim - np.median(rim, 0)).max(1) <= 8).mean() < 0.97:  # the lines of ruled paper would run through the rim, too
            m = _drop_ruling(m, i)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        m = np.isin(lab, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 2e-5 * h * w + 6]).astype(np.uint8)
        best = None
        for gap in (0.006, 0.012, 0.02, 0.03):  # close larger gaps only if the outline is still open
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(gap * h)) + 1,) * 2)
            shut = cv2.morphologyEx(np.pad(m, 40), cv2.MORPH_CLOSE, k)
            free = (1 - shut).astype(np.uint8)
            cv2.floodFill(free, None, (0, 0), 2)
            solid = (free != 2)[40:-40, 40:-40].astype(np.uint8)
            solid = np.maximum(cv2.erode(solid, k, iterations=1), m)
            c = _main(solid)
            if c is None:
                continue
            share = m[c > 0].sum() / c.sum()  # an open outline leaves almost only ink
            if best is None or c.sum() > 1.25 * best[0].sum():
                best = c, share
            if share < 0.5:
                break
        return best

    best = figure((i > t).astype(np.uint8))
    if t < 0.12:  # a pencil so faint that its outline has holes: follow the lines further down
        again = figure(_faint(ink(flat), t))
        if again and (best is None or again[0].sum() > 1.8 * best[0].sum()):
            best = again
    if best is None:
        return None
    c = best[0]
    digital = np.median(rim, 0).min() >= 249  # made on a computer, on plain white
    if net_alpha is not None:
        u = cv2.resize(net_alpha, (w, h), interpolation=cv2.INTER_AREA) / 255.0
        painted = ((i <= t) & (c > 0)).sum() < 0.35 * (c > 0).sum()  # not a line drawing, whose inside is paper
        both = _agree(c, u)
        c = c if both is None else both
        if painted and digital:
            c = _empty(c, abs(x.astype(int) - np.median(rim, 0)).max(2) <= 3, u)
    edge = np.clip((i - 0.5 * t) / (0.8 * t), 0, 1)
    a = np.where(cv2.erode(c, np.ones((3, 3), np.uint8)) > 0, 1.0, np.where(c > 0, np.maximum(edge, 0.5), 0))
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.6)
    if digital:
        white = x.astype(np.float32) / 255  # the colours are right as they are
    else:
        white = np.clip((flat - 0.12) / 0.80, 0, 1)  # paper to pure white, ink a little stronger
        drawn, line = 1 - white, (c > 0) & (i > t)
        if line.any() and np.percentile((1 - flat).max(2)[line], 85) < 0.2:  # hardly to be seen: only the grain of the paper is taken away
            drawn = np.clip(1 - flat - 0.6 * t, 0, 1)
        if line.any() and (strong := np.percentile(drawn.max(2)[line], 85)) < 0.6:  # a faint pencil gets the strength of a normal one
            white = 1 - np.clip(drawn * min(2.2 if strong > 0.12 else 9, 0.6 / max(strong, 0.01)), 0, 1)
    a = np.minimum(a, rim_share(255 * np.linalg.norm(1 - white, axis=2), a > 0.02))
    white = np.where(a[..., None] > 0, 1 - (1 - white) / np.maximum(a[..., None], 0.05), white)  # its own colour, without the paper in it
    return np.dstack([white * 255, a * 255]).clip(0, 255).round().astype(np.uint8)


def rim_share(far: np.ndarray, figure: np.ndarray) -> np.ndarray:
    """How much of each pixel at the very edge belongs to the figure. far: how far its colour is from the background's.

    An edge pixel is a mixture of the background and the line just inside it. Taken as it is, it would show as a light seam
    when an arm passes in front of the body."""
    deep = cv2.distanceTransform(np.pad(figure, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    share = np.ones(far.shape, np.float32)
    best = far.astype(np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            f, p = (cv2.warpAffine(v.astype(np.float32), M, far.shape[::-1]) for v in (far, deep))
            more = (f > best) & (p > deep + 0.4)  # only a line that lies farther inside
            best = np.where(more, f, best)
    rim = figure & (deep <= 2.3)
    share[rim] = (far / np.maximum(best, 1))[rim]
    return share


def open_gaps(rgba: np.ndarray, sk: dict, back, near: int = 10) -> np.ndarray:
    """A hand that touches the hip closes a ring, and the background that shows inside the ring is not the character.

    Such a piece has the background's colour and a drawn line all around it. It lies outside the trunk, no bone runs through it,
    and right beside it, on its outer side, is the arm. sk: joints in the pixels of rgba; back: the background's colour."""
    a, h, w = rgba[..., 3], *rgba.shape[:2]
    figure = a > 127
    rgb, back = rgba[..., :3].astype(np.float32), np.asarray(back, np.float32)
    away = abs(rgb - back).max(2)
    plain = figure & (away <= near)
    n, lab, st, _ = cv2.connectedComponentsWithStats(plain.astype(np.uint8), connectivity=4)
    p = {k: np.asarray(v, float) for k, v in sk.items()}
    core = np.array([p["l_sho"], p["r_sho"], p["r_hip"], p["l_hip"]])
    trunk = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(trunk, cv2.convexHull(((core - core.mean(0)) * 0.8 + core.mean(0)).round().astype(np.int32)), 1)
    line = lambda *q: np.concatenate([u + np.linspace(0, 1, 90)[:, None] * (v - u) for u, v in zip(q, q[1:])])
    inside = lambda at, q: at[np.clip(q[:, 1].round().astype(int), 0, h - 1), np.clip(q[:, 0].round().astype(int), 0, w - 1)].mean()
    tip = {s: p[f"{s}_wri"] + 0.35 * (p[f"{s}_wri"] - p[f"{s}_elb"]) for s in "lr"}
    arm = {s: line(p[f"{s}_sho"], p[f"{s}_elb"], p[f"{s}_wri"], tip[s]) for s in "lr"}
    bones = [*arm.values(), *(line(p[f"{s}_hip"], p[f"{s}_knee"], p[f"{s}_ank"]) for s in "lr")]
    tall = np.ptp(np.nonzero(figure)[0]) + 1
    drawn = cv2.dilate(away, np.ones((9, 9), np.uint8)) > 60

    def beside(piece, rows, limb, out):
        """Is this arm right beside the piece, on its side `out`? Its inner half is then about as thick as its outer half."""
        inner, outer = [], []
        for y in rows:
            xs = np.nonzero(piece[y])[0]
            edge = xs.max() if out > 0 else xs.min()
            x = limb[abs(limb[:, 1] - y) < 1.5, 0]
            x = x[(x - edge) * out > 0]
            if len(x):
                x = x[abs(x - edge).argmin()]
                on = figure[y, int(x):] if out > 0 else figure[y, : int(x) + 1][::-1]
                inner.append(abs(x - edge)), outer.append(len(on) if on.all() else on.argmin())
        return len(inner) > 0.6 * len(rows) and np.median(inner) < 1.8 * np.median(outer) + 0.01 * tall

    gone = np.zeros((h, w), bool)
    for k in range(1, n):
        x0, y0, ww, hh, area = st[k]
        if not 3e-4 * h * w < area < 0.08 * figure.sum() or hh < 0.04 * tall:
            continue
        piece = lab == k
        if trunk[piece].mean() > 0.15 or max(inside(piece, q) for q in bones) > 0.05:
            continue
        edge = piece & (cv2.erode(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        if drawn[edge].mean() < 0.85:  # a highlight on the body has no line around it
            continue
        for s in "lr":  # what goes on below the hand is a cape or a skirt
            if y0 + hh <= max(p[f"{s}_elb"][1], tip[s][1]) + 0.04 * tall \
                    and beside(piece, range(y0, y0 + hh), arm[s], np.sign(p[f"{s}_sho"][0] - p["neck"][0]) or 1):
                gone |= piece
    return _without(rgba, gone, back)


def trim(rgba: np.ndarray, back, near: int = 14) -> np.ndarray:
    """Take away the thin seam of bare background that is left outside the drawn outline (at most 0.5% of the height deep)."""
    out = rgba[..., 3] > 0
    plain = out & (abs(rgba[..., :3].astype(int) - np.asarray(back, int)).max(2) <= near)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max(2, round(0.005 * np.ptp(np.nonzero(out)[0])))):
        gone = plain & out & (cv2.erode(np.pad(out, 1).astype(np.uint8), cross)[1:-1, 1:-1] == 0)
        if not gone.any():
            break
        out = out & ~gone
    n, lab, st, _ = cv2.connectedComponentsWithStats((plain & out).astype(np.uint8), connectivity=4)
    seen = np.unique(lab[cv2.dilate((~out).astype(np.uint8), cross) > 0])  # small bits that go on deeper, as between the legs
    out &= ~np.isin(lab, [k for k in seen if k and st[k, cv2.CC_STAT_AREA] < 8e-4 * out.sum()])
    return _without(rgba, (rgba[..., 3] > 0) & ~out, back)


def _without(rgba: np.ndarray, gone: np.ndarray, back) -> np.ndarray:
    """Make pixels transparent; the new edge gets its own colour, without the background in it."""
    if not gone.any():
        return rgba
    rgb, back = rgba[..., :3].astype(np.float32), np.asarray(back, np.float32)
    alpha = np.where(gone, 0, rgba[..., 3]).astype(np.float32) / 255
    seam = cv2.dilate(gone.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0
    alpha = np.where(seam, np.minimum(alpha, rim_share(np.linalg.norm(rgb - back, axis=2), alpha > 0.02)), alpha)
    own = back + (rgb - back) / np.maximum(alpha[..., None], 0.05)
    return np.dstack([np.where((seam & (alpha > 0))[..., None], own, rgb), alpha * 255]).clip(0, 255).round().astype(np.uint8)


def _agree(c: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Add solid pieces the network is sure of when they belong to our figure; drop bare paper at the edge it denies."""
    h, w = c.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats((u > 0.7).astype(np.uint8), connectivity=8)
    for k in range(1, n):
        piece = lab == k
        if st[k, cv2.CC_STAT_AREA] > 1e-4 * h * w and c[piece].mean() > 0.25:
            c = np.maximum(c, piece.astype(np.uint8))
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(0.018 * h)) + 1,) * 2)
    bare = cv2.morphologyEx(((c > 0) & (u < 0.15)).astype(np.uint8), cv2.MORPH_OPEN, ball)  # thick, so no drawn line
    n, lab, st, _ = cv2.connectedComponentsWithStats(bare, connectivity=8)
    for k in range(1, n):
        if _touches(st[k], h, w):
            c = np.where(cv2.dilate((lab == k).astype(np.uint8), ball) > 0, np.where(u > 0.3, c, 0), c)
    return _main(c.astype(np.uint8)) if c.any() else c


def _empty(c: np.ndarray, plain: np.ndarray, u: np.ndarray) -> np.ndarray:
    """In a painted figure on a plain background, what has exactly the background's colour between an arm and the body is background:
    when it is open to the outside, or when it is closed in and the network does not see it as part of the figure either. (White
    clothes and beards are kept: they have some shade, or the network is sure of them.)"""
    h, w = c.shape
    ball = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(0.004 * h)) + 1,) * 2)  # no way in through thin gaps of a line
    wide = np.pad(cv2.erode(plain.astype(np.uint8), ball), 1, constant_values=1)
    cv2.floodFill(wide, None, (0, 0), 2)
    outside = (cv2.dilate((wide[1:-1, 1:-1] == 2).astype(np.uint8), ball) > 0) & plain & (c > 0)
    out = c.copy()
    if outside.sum() < 0.1 * (c > 0).sum():
        out[outside] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((plain & (out > 0)).astype(np.uint8), connectivity=4)
    for k in range(1, n):
        piece = lab == k
        if st[k, cv2.CC_STAT_AREA] > 1.5e-4 * h * w and np.median(u[piece]) < 0.3:
            out[piece] = 0
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _main(solid: np.ndarray) -> np.ndarray | None:
    """The character: the largest piece near the middle, then every piece that lies close to it (a hat, a loose leg)."""
    h, w = solid.shape
    n, lab, st, mid = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n < 2:
        return None

    def value(k):
        x, y, ww, hh, area = st[k]
        off = np.hypot((mid[k][0] - w / 2) / w, (mid[k][1] - h / 2) / h)
        return np.hypot(ww, hh) * (area ** 0.25) * (1.2 - off) * (0.65 ** _touches(st[k], h, w))

    k = max(range(1, n), key=value)
    out = lab == k
    left = {j for j in range(1, n) if j != k and st[j, cv2.CC_STAT_AREA] > 4e-5 * h * w and _touches(st[j], h, w) < 2}
    for _ in range(6):
        far = cv2.distanceTransform((~out).astype(np.uint8), cv2.DIST_L2, 5)
        add = set()
        for j in left:
            size = np.hypot(st[j, cv2.CC_STAT_WIDTH], st[j, cv2.CC_STAT_HEIGHT])
            reach = min(0.07 * h, 0.015 * h + 0.3 * size) * (0.3 if _touches(st[j], h, w) else 1)
            if far[lab == j].min() < reach:
                add.add(j)
        if not add:
            break
        out |= np.isin(lab, list(add))
        left -= add
    ys = np.nonzero(out)[0]
    return out.astype(np.uint8) if np.ptp(ys) > 0.15 * h else None


def _touches(st, h, w) -> int:
    """How many edges of the picture a piece touches."""
    x, y, ww, hh = st[:4]
    return int(x <= 1) + int(y <= 1) + int(x + ww >= w - 1) + int(y + hh >= h - 1)
