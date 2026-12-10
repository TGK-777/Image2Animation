"""Deform the mesh with the posed bones and redraw the original art on it."""
from __future__ import annotations

import cv2
import numpy as np

from rig import BONE_NAMES, Rig, bone_segments


def _frame(a, b):
    d = b - a
    n = max(float(np.linalg.norm(d)), 1e-6)
    d = d / n
    return np.array([[d[0], -d[1]], [d[1], d[0]]]), n


def deform(rig: Rig, pose: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Linear blend skinning. Each bone may rotate, move and shorten along its own axis."""
    posed = bone_segments(pose, mask)
    # The crown follows the head rigidly; it is read from the rest mask, not from the new pose.
    rest_head, new_head = rig.segments["head"], posed["head"]
    posed["head"] = (new_head[0], new_head[0] + (rest_head[1] - rest_head[0]))
    out = np.zeros_like(rig.verts)
    for i, name in enumerate(BONE_NAMES):
        (a0, a1), (b0, b1) = rig.segments[name], posed[name]
        R0, n0 = _frame(a0, a1)
        R1, n1 = _frame(b0, b1)
        local = (rig.verts - a0) @ R0
        local[:, 0] *= np.clip(n1 / n0, 0.6, 1.4)
        out += rig.weights[:, i:i + 1] * (local @ R1.T + b0)
    return out


def render(rgba: np.ndarray, mask: np.ndarray, rig: Rig, verts: np.ndarray, depth: np.ndarray,
           offset=(0, 0), size=None) -> np.ndarray:
    """Draw triangles back to front into a remap table, then sample the source once."""
    w, h = size or (rgba.shape[1], rgba.shape[0])
    map_x = np.full((h, w), -1, np.float32)
    map_y = np.full((h, w), -1, np.float32)
    dst = verts + np.asarray(offset, float)
    z = (rig.weights @ depth)[rig.tris].mean(1)
    for k in np.argsort(z, kind="stable"):
        tri = rig.tris[k]
        d, s = dst[tri], rig.verts[tri]
        x0, y0 = np.maximum(np.floor(d.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(d.max(0)).astype(int) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            continue
        T = np.array([d[1] - d[0], d[2] - d[0]]).T
        det = np.linalg.det(T)
        if abs(det) < 1e-6:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        bc = np.stack([xs - d[0, 0], ys - d[0, 1]], -1) @ np.linalg.inv(T).T
        inside = (bc[..., 0] >= -0.01) & (bc[..., 1] >= -0.01) & (bc.sum(-1) <= 1.01)
        src = s[0] + bc @ np.array([s[1] - s[0], s[2] - s[0]])
        map_x[ys[inside], xs[inside]] = src[..., 0][inside]
        map_y[ys[inside], xs[inside]] = src[..., 1][inside]
    # Premultiplied sampling keeps edges clean; soft glow outside the character is removed.
    near = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    a = rgba[..., 3].astype(np.float32) / 255 * near
    pre = np.dstack([rgba[..., :3].astype(np.float32) * a[..., None], a])
    out = cv2.remap(pre, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    alpha = out[..., 3:4]
    colour = np.where(alpha > 1e-3, out[..., :3] / np.maximum(alpha, 1e-3), 0)
    return np.dstack([colour, alpha * 255]).clip(0, 255).astype(np.uint8)


def overlay(rgba: np.ndarray, rig: Rig) -> np.ndarray:
    """Mesh, bones and joints on white, for slides and for checking by eye."""
    a = rgba[..., 3:4].astype(np.float32) / 255
    img = (rgba[..., :3] * a * 0.75 + 255 * (1 - a * 0.75)).astype(np.uint8)
    pts = rig.verts.astype(int)
    for t in rig.tris:
        cv2.polylines(img, [pts[t]], True, (190, 160, 120), 1, cv2.LINE_AA)
    r = max(3, int(rig.height / 160))
    for a0, a1 in rig.segments.values():
        cv2.line(img, tuple(a0.astype(int)), tuple(a1.astype(int)), (30, 30, 220), r, cv2.LINE_AA)
    for p, s in zip(rig.kp, rig.scores):
        cv2.circle(img, tuple(p.astype(int)), r + 2, (0, 160, 0) if s >= 0.5 else (0, 140, 255), -1, cv2.LINE_AA)
    return img
