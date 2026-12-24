"""Rig one character image: mask -> joints -> bones -> triangle mesh -> biharmonic skinning weights."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

# 19-keypoint layout shared with Code/eval/motion_metrics.py: COCO-17 + toe tips at 17/18.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
L_TOE, R_TOE = 17, 18

BONE_NAMES = ("torso", "head", "uarm_l", "farm_l", "uarm_r", "farm_r",
              "thigh_l", "shin_l", "thigh_r", "shin_r")


def load_rgba(path) -> np.ndarray:
    """BGRA uint8. An image with no alpha channel is treated as having a plain background."""
    im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)  # imread cannot open Hebrew file names on Windows
    if im is None:
        raise ValueError(f"not a picture: {path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3:
        flood = im.copy()
        ff = np.zeros((im.shape[0] + 2, im.shape[1] + 2), np.uint8)
        for x, y in ((0, 0), (im.shape[1] - 1, 0), (0, im.shape[0] - 1), (im.shape[1] - 1, im.shape[0] - 1)):
            cv2.floodFill(flood, ff, (x, y), 0, (8,) * 3, (8,) * 3, cv2.FLOODFILL_MASK_ONLY | (255 << 8))
        alpha = 255 - ff[1:-1, 1:-1]
        im = np.dstack([im, alpha])
    return im


def make_mask(rgba: np.ndarray, thr: int = 160) -> np.ndarray:
    """Solid character pixels (soft glows have low alpha and are dropped); specks removed."""
    m = (rgba[..., 3] >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        big = stats[1:, cv2.CC_STAT_AREA].max()
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.01 * big]
        m = np.isin(lab, keep).astype(np.uint8)
    return m


def on_white(rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = (rgba[..., 3:4].astype(np.float32) / 255.0) * mask[..., None]
    return (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)


def mask_bbox(mask: np.ndarray, pad: float = 0.02) -> list[float]:
    ys, xs = np.nonzero(mask)
    p = pad * (ys.max() - ys.min())
    return [float(xs.min() - p), float(ys.min() - p), float(xs.max() + p), float(ys.max() + p)]


class PoseModel:
    """RTMW whole-body (zero-shot). The box comes from the alpha mask, so no person detector is needed."""

    def __init__(self, device: str = "cuda", mode: str = "balanced"):
        import torch  # noqa: F401  (loads the CUDA DLLs onnxruntime needs)
        import onnxruntime as ort
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        from rtmlib import Wholebody
        self.model = Wholebody(to_openpose=False, mode=mode, backend="onnxruntime", device=device).pose_model

    def __call__(self, bgr: np.ndarray, bbox: list[float]) -> tuple[np.ndarray, np.ndarray]:
        kp, sc = self.model(bgr, bboxes=[bbox])
        kp, sc = np.asarray(kp[0], float), np.asarray(sc[0], float)
        idx = list(range(17)) + [17, 20]  # COCO-WholeBody big toes
        return kp[idx], sc[idx]


def bone_segments(kp: np.ndarray, mask: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Rest-pose bone segments (start, end) from the 19 keypoints."""
    sho, hip = (kp[L_SHO] + kp[R_SHO]) / 2, (kp[L_HIP] + kp[R_HIP]) / 2
    face = kp[[NOSE, L_EYE, R_EYE]].mean(0)
    column = np.nonzero(mask[:, int(np.clip(face[0], 0, mask.shape[1] - 1))])[0]
    top = np.array([face[0], column.min() if column.size else face[1] - (sho[1] - face[1])], float)

    def tip(elbow, wrist):  # extend past the wrist so the hand belongs to the forearm
        return wrist + 0.35 * (wrist - elbow)

    return {
        "torso": (hip, sho),
        "head": (sho + 0.35 * (face - sho), top),
        "uarm_l": (kp[L_SHO], kp[L_ELB]), "farm_l": (kp[L_ELB], tip(kp[L_ELB], kp[L_WRI])),
        "uarm_r": (kp[R_SHO], kp[R_ELB]), "farm_r": (kp[R_ELB], tip(kp[R_ELB], kp[R_WRI])),
        "thigh_l": (kp[L_HIP], kp[L_KNEE]), "shin_l": (kp[L_KNEE], kp[L_ANK]),
        "thigh_r": (kp[R_HIP], kp[R_KNEE]), "shin_r": (kp[R_KNEE], kp[R_ANK]),
    }


def _constraint_points(kp, segs, step):
    """Points that are fixed to one bone: samples along each bone, plus the feet and shoulder/hip lines."""
    extra = {
        "torso": [(kp[L_SHO], kp[R_SHO], 0.25, 0.75), (kp[L_HIP], kp[R_HIP], 0.25, 0.75)],
        "shin_l": [(kp[L_ANK], kp[L_TOE], 0.2, 1.0)], "shin_r": [(kp[R_ANK], kp[R_TOE], 0.2, 1.0)],
    }
    pts, ids = [], []
    for b, name in enumerate(BONE_NAMES):
        for p0, p1, t0, t1 in [(*segs[name], 0.15, 0.85)] + extra.get(name, []):
            n = max(2, int(np.linalg.norm(p1 - p0) * (t1 - t0) / step) + 1)
            for t in np.linspace(t0, t1, n):
                pts.append(p0 + t * (p1 - p0))
                ids.append(b)
    return np.array(pts), np.array(ids)


@dataclass
class Rig:
    verts: np.ndarray      # (n, 2) rest vertex positions
    tris: np.ndarray       # (m, 3)
    weights: np.ndarray    # (n, bones)
    kp: np.ndarray         # (19, 2)
    scores: np.ndarray     # (19,)
    segments: dict
    height: float


def build_mesh(mask: np.ndarray, cpts: np.ndarray, step: float):
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(grown, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    border = []
    for c in contours:
        c = c[:, 0].astype(float)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        if arc[-1] < 3 * step * 0.6:
            continue
        s = np.arange(0, arc[-1], step * 0.6)
        border.append(np.c_[np.interp(s, arc, c[:, 0]), np.interp(s, arc, c[:, 1])])
    border = np.vstack(border)
    h, w = mask.shape
    inside = lambda p: grown[np.clip(p[:, 1].astype(int), 0, h - 1), np.clip(p[:, 0].astype(int), 0, w - 1)] > 0
    keep_c = inside(cpts)
    bones = cpts[keep_c]
    gx, gy = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step * 0.866))
    gx[1::2] += step / 2
    grid = np.c_[gx.ravel(), gy.ravel()]
    grid = grid[inside(grid)]
    grid = grid[cKDTree(np.vstack([border, bones])).query(grid)[0] > step * 0.45]
    verts = np.vstack([bones, border, grid])  # bone points first so their indices are known
    tris = Delaunay(verts).simplices
    # Test triangles against a looser outline: with the tight one, edge triangles on curves get dropped
    # and leave notches in the silhouette. The source alpha still decides what is visible.
    r = int(step / 2) * 2 + 1
    loose = cv2.dilate(grown, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    kept = lambda q: loose[np.clip(q[:, 1].astype(int), 0, h - 1), np.clip(q[:, 0].astype(int), 0, w - 1)] > 0
    p = verts[tris]
    ok = kept(p.mean(1))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        ok &= kept((p[:, i] + p[:, j]) / 2)
    tris = tris[ok]
    used = np.zeros(len(verts), bool)
    used[tris] = True
    remap = np.cumsum(used) - 1
    bone_vert = np.where(keep_c, np.cumsum(keep_c) - 1, -1)
    bone_vert = np.where((bone_vert >= 0) & used[np.maximum(bone_vert, 0)], remap[np.maximum(bone_vert, 0)], -1)
    return verts[used], remap[tris], bone_vert


def biharmonic_weights(verts, tris, bone_vert, bone_ids, segs, nose_y):
    """Solve (L M^-1 L) w = 0 per bone, with w fixed to 1 on that bone's points and 0 on the others."""
    n, nb = len(verts), len(BONE_NAMES)
    rows, cols, vals, area = [], [], [], np.zeros(n)
    p = verts[tris]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    dbl = np.maximum(np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]), 1e-6)  # twice the triangle area
    for k in range(3):
        i, j, o = tris[:, (k + 1) % 3], tris[:, (k + 2) % 3], tris[:, k]
        u, v = verts[i] - verts[o], verts[j] - verts[o]
        cot = 0.5 * (u * v).sum(1) / dbl
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [-cot, -cot, cot, cot]
        np.add.at(area, o, dbl / 6)
    L = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    Q = (L.T @ sparse.diags(1.0 / np.maximum(area, 1e-6)) @ L).tocsr()

    fixed = np.zeros(n, bool)
    W = np.zeros((n, nb))
    for v, b in zip(bone_vert, bone_ids):
        if v >= 0:
            fixed[v] = True
            W[v] = 0
            W[v, b] = 1

    # Hats and hair move rigidly with the head. Far from every bone, biharmonic weights extrapolate
    # and tear the art.
    head = BONE_NAMES.index("head")
    arms = [segs[n] for n in BONE_NAMES if n.startswith(("uarm", "farm"))]
    for v in np.nonzero(verts[:, 1] < nose_y)[0]:
        if _seg_dist(verts[v], *segs["head"]) <= min(_seg_dist(verts[v], *s) for s in arms):
            fixed[v] = True
            W[v] = 0
            W[v, head] = 1

    # Same for hands and feet: they are past the last joint, so they follow it rigidly.
    for name, start_name in (("farm_l", "farm_l"), ("farm_r", "farm_r"), ("shin_l", "shin_l"), ("shin_r", "shin_r")):
        start, end = segs[start_name]
        joint = start + (end - start) / 1.35 if name.startswith("farm") else end  # wrist or ankle
        length = max(float(np.linalg.norm(joint - start)), 1e-6)
        axis = (joint - start) / length
        rel = verts - joint
        along = rel @ axis
        across = np.linalg.norm(rel - along[:, None] * axis, axis=1)
        # Kept narrow so that clothing beside a hanging hand is not pulled along with it.
        past = (along > 0) & (along < 0.6 * length) & (across < (0.3 if name.startswith("farm") else 0.4) * length)
        fixed[past] = True
        W[past] = 0
        W[past, BONE_NAMES.index(name)] = 1

    # Pieces of the drawing with no bone inside (loose props) follow the nearest bone rigidly.
    adj = sparse.csr_matrix((np.ones(len(tris) * 3), (tris.ravel(), tris[:, [1, 2, 0]].ravel())), shape=(n, n))
    _, comp = connected_components(adj, directed=False)
    for c in np.unique(comp):
        members = np.nonzero(comp == c)[0]
        if not fixed[members].any():
            centre = verts[members].mean(0)
            dist = [_seg_dist(centre, *segs[name]) for name in BONE_NAMES]
            W[members] = 0
            W[members, int(np.argmin(dist))] = 1
            fixed[members] = True

    free = ~fixed
    if free.any():
        A = (Q[free][:, free] + sparse.identity(int(free.sum())) * 1e-9).tocsc()
        W[free] = splu(A).solve(-(Q[free][:, fixed] @ W[fixed]))
    W = np.clip(W, 0, 1)
    return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def _seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def build_rig(mask: np.ndarray, kp: np.ndarray, scores: np.ndarray) -> Rig:
    ys = np.nonzero(mask)[0]
    height = float(ys.max() - ys.min())
    step = max(6.0, height / 70)
    segs = bone_segments(kp, mask)
    cpts, cids = _constraint_points(kp, segs, step)
    verts, tris, bone_vert = build_mesh(mask, cpts, step)
    weights = biharmonic_weights(verts, tris, bone_vert, cids, segs, kp[NOSE, 1])
    return Rig(verts, tris, weights, kp, scores, segs, height)
