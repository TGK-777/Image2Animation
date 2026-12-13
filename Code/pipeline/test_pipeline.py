"""Checks on a drawn stick-person, so they need no model download. Run: python Code/pipeline/test_pipeline.py"""
import pathlib
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]

import process_video  # noqa: E402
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


def test_process_video(tmp_path):
    rgba = figure()
    mask = R.make_mask(rgba)
    scores = np.ones(19)
    scores[R.L_WRI] = 0.3  # one joint the model is unsure of
    rig = R.build_rig(mask, KP, scores)
    poses, depth = front_walk(KP, rig.height, 4)
    walk = [render(rgba, mask, rig, deform(rig, p, mask), d) for p, d in zip(poses, depth)]
    cv2.imwrite(str(tmp_path / "in.png"), rgba)
    process_video.write(tmp_path / "out.gif", tmp_path / "in.png", walk, poses, scores, rig.verts, rig.tris,
                        background="kept as given")
    with Image.open(tmp_path / "out.gif") as gif:
        assert gif.n_frames >= 10, "steps are missing from the video"
    plain = np.zeros((560, 400, 3), np.uint8)
    red = lambda j: (process_video.draw_skeleton(plain, KP, scores, [j]) == process_video.UNSURE).all(-1).any()
    assert red(R.L_WRI) and not red(R.R_WRI), "only the unsure joint gets a red ring"


if __name__ == "__main__":
    test_rig_and_walk()
    with tempfile.TemporaryDirectory() as d:
        test_process_video(pathlib.Path(d))
    print("ok: process video")
