"""One character image in, a walking animation out.

  python Code/pipeline/animate.py Data/smoke_inputs Results/walk
  python Code/pipeline/animate.py hero.jpg out          (a background is cut out automatically)
  python Code/pipeline/animate.py hero.png out --keypoints hero_joints.json   (hand-corrected joints)

Per character: <name>_walk.gif, <name>_sheet.png (transparent sprite sheet), <name>_rig.png, <name>_rig.json,
<name>_process.gif (every step, with the skeleton shown so a person can check it).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "eval")]

import motion_metrics  # noqa: E402
import process_video  # noqa: E402
import rig as R  # noqa: E402
from background import has_transparency, remove_background  # noqa: E402
from motion import front_walk  # noqa: E402
from render import deform, overlay, render  # noqa: E402


def animate(path: pathlib.Path, out: pathlib.Path, pose_model, keypoints=None, frames=24, fps=16,
            source: pathlib.Path | None = None) -> dict:
    """path is the picture to rig; source is the picture as it was given, if the background was cut from it."""
    t0 = time.time()
    source = source or path
    rgba = R.load_rgba(path)
    mask = R.make_mask(rgba)
    if keypoints is None:
        kp, scores = pose_model(R.on_white(rgba, mask), R.mask_bbox(mask))
    else:
        kp, scores = np.asarray(keypoints, float), np.ones(len(keypoints))
    rig = R.build_rig(mask, kp, scores)
    poses, depth = front_walk(kp, rig.height, frames)

    pad = int(0.06 * rig.height)
    size = (rgba.shape[1] + 2 * pad, rgba.shape[0] + 2 * pad)
    imgs = [render(rgba, mask, rig, deform(rig, poses[i], mask), depth[i], (pad, pad), size) for i in range(frames)]

    # Crop every frame to the same box around the character.
    union = np.max([f[..., 3] for f in imgs], axis=0)
    ys, xs = np.nonzero(union > 8)
    box = (slice(max(ys.min() - 8, 0), ys.max() + 9), slice(max(xs.min() - 8, 0), xs.max() + 9))
    imgs = [f[box] for f in imgs]
    scale = min(1.0, 640 / imgs[0].shape[0])
    imgs = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in imgs]

    name = path.stem
    cols = 8
    blank = np.zeros_like(imgs[0])
    grid = imgs + [blank] * (-len(imgs) % cols)
    sheet = np.vstack([np.hstack(grid[i:i + cols]) for i in range(0, len(grid), cols)])
    cv2.imwrite(str(out / f"{name}_sheet.png"), sheet)

    gif = []
    for f in imgs:
        a = f[..., 3:4].astype(np.float32) / 255
        rgb = (f[..., 2::-1] * a + np.array([236, 238, 242]) * (1 - a)).astype(np.uint8)
        gif.append(Image.fromarray(rgb))
    gif[0].save(out / f"{name}_walk.gif", save_all=True, append_images=gif[1:], duration=int(1000 / fps), loop=0)
    cv2.imwrite(str(out / f"{name}_rig.png"), overlay(rgba, rig))
    (out / f"{name}_rig.json").write_text(json.dumps({
        "keypoints": kp.round(1).tolist(), "scores": np.round(scores, 3).tolist(),
        "bones": list(R.BONE_NAMES), "vertices": len(rig.verts), "triangles": len(rig.tris),
        "frames": frames, "fps": fps}, indent=1))
    # Joints and mesh moved into the pixels of the cropped, scaled frames.
    shift = np.array([pad - box[1].start, pad - box[0].start], float)
    background = ("removed with U-2-Net" if source != path else
                  "already transparent in the input" if has_transparency(source) else "kept as given")
    process_video.write(out / f"{name}_process.gif", source, imgs, (poses + shift) * scale, scores,
                        (rig.verts + shift) * scale, rig.tris, background=background, fps=fps)

    cv, _ = motion_metrics.bone_length_cv(poses)
    return {"character": name, "mean_joint_confidence": round(float(scores.mean()), 3),
            "low_confidence_joints": int((scores < 0.5).sum()), "vertices": len(rig.verts),
            "triangles": len(rig.tris), "bone_length_cv": round(cv, 4),
            "loop_closure": round(motion_metrics.loop_closure(poses), 3),
            "jitter": round(motion_metrics.jitter(poses), 5), "seconds": round(time.time() - t0, 1)}


class VitPoseJoints:
    """Body joints from a (fine-tuned) ViTPose checkpoint; toe tips are placed just beyond the ankles."""

    def __init__(self, weights, device="cuda"):
        sys.path.insert(0, str(HERE.parent / "train"))
        import common as C
        self.C, self.device = C, device
        self.model = C.load_vitpose(weights, device).eval()

    def __call__(self, bgr, bbox):
        import torch
        C = self.C
        M = C.crop_matrix(bbox)
        crop = cv2.warpAffine(bgr, M, (C.IN_W, C.IN_H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        with torch.no_grad():
            hm = self.model(pixel_values=C.to_tensor(crop)[None].to(self.device)).heatmaps[0]
        kp, sc = C.decode(hm.float().cpu().numpy(), M)
        toes = [kp[a] + 0.22 * (kp[a] - kp[k]) for k, a in ((13, 15), (14, 16))]
        return np.vstack([kp, toes]), np.r_[sc, sc[[15, 16]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image file (PNG or JPG) or folder of images")
    ap.add_argument("--keep-background", action="store_true", help="do not cut out the background (input is already clean)")
    ap.add_argument("out")
    ap.add_argument("--keypoints", help="JSON file with 19 [x, y] joints (single image only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vitpose", help="use this ViTPose checkpoint for the joints instead of RTMW")
    a = ap.parse_args()
    src = pathlib.Path(a.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")) if src.is_dir() else [src]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cut = files
    if not a.keep_background:
        cut = [f if has_transparency(f) else remove_background(f, out / "cleaned") for f in files]
    manual = None
    if a.keypoints:
        data = json.loads(pathlib.Path(a.keypoints).read_text())
        manual = data["keypoints"] if isinstance(data, dict) else data
    model = None if manual else VitPoseJoints(a.vitpose, a.device) if a.vitpose else R.PoseModel(a.device)
    rows = [animate(c, out, model, manual, source=f) for f, c in zip(files, cut)]
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
