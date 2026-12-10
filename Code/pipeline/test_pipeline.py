"""Checks on a drawn stick-person, so they need no model download. Run: python Code/pipeline/test_pipeline.py"""
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import rig as R  # noqa: E402
from motion import front_walk  # noqa: E402
from render import deform, render  # noqa: E402

KP = np.array([[200, 90], [210, 80], [190, 80], [222, 85], [178, 85], [245, 150], [155, 150], [275, 220], [125, 220],
               [295, 290], [105, 290], [228, 300], [172, 300], [232, 400], [168, 400], [236, 500], [164, 500],
               [250, 515], [150, 515]], float)


def figure():
    im = np.zeros((560, 400, 4), np.uint8)
    col = (60, 120, 200, 255)
    cv2.circle(im, (200, 90), 45, col, -1)
    cv2.rectangle(im, (155, 135), (245, 305), col, -1)
    for chain in ((5, 7, 9), (6, 8, 10), (11, 13, 15, 17), (12, 14, 16, 18)):
        for a, b in zip(chain, chain[1:]):
            cv2.line(im, tuple(KP[a].astype(int)), tuple(KP[b].astype(int)), col, 30)
    return im


def test_rig_and_walk():
    rgba = figure()
    mask = R.make_mask(rgba)
    rig = R.build_rig(mask, KP, np.ones(19))
    assert np.allclose(rig.weights.sum(1), 1), "weights must sum to 1"
    assert rig.weights.min() >= 0
    assert np.allclose(deform(rig, KP, mask), rig.verts, atol=1e-6), "the rest pose must not move the mesh"
    out = render(rgba, mask, rig, deform(rig, KP, mask), np.zeros(len(R.BONE_NAMES)))
    solid, redrawn = mask > 0, out[..., 3] > 128
    iou = (solid & redrawn).sum() / (solid | redrawn).sum()
    assert iou > 0.97, f"rest render differs from the input (IoU {iou:.3f})"
    poses, _ = front_walk(KP, rig.height, 24)
    lifted = poses[:, R.L_ANK, 1].min()
    assert lifted < KP[R.L_ANK, 1] - 0.05 * rig.height, "the left foot never lifts"
    assert np.allclose(poses[0, R.L_ANK], KP[R.L_ANK]), "the cycle must start on the ground"
    moved = deform(rig, poses[6], mask)
    foot = np.argmin(np.linalg.norm(rig.verts - KP[R.L_ANK], axis=1))
    other = np.argmin(np.linalg.norm(rig.verts - KP[R.R_ANK], axis=1))
    assert moved[foot, 1] < rig.verts[foot, 1] - 20, "lifted foot did not move up"
    assert abs(moved[other, 1] - rig.verts[other, 1]) < 5, "standing foot slid"
    print(f"ok: {len(rig.verts)} vertices, {len(rig.tris)} triangles, rest IoU {iou:.3f}")


if __name__ == "__main__":
    test_rig_and_walk()
