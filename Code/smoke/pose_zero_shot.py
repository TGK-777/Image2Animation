"""T1 (baseline B1): RTMPose-m body (COCO-17) and RTMW whole-body (DWPose-style), zero-shot, on game characters.

Usage: python pose_zero_shot.py IN_DIR OUT_DIR [--device cuda|cpu]
Writes <name>_pose.png (input | body | whole-body overlays) and results.json (keypoints, scores, persons found).
"""
import argparse
import json
import pathlib

import cv2
import numpy as np
from rtmlib import Body, Wholebody, draw_skeleton

DET = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip"
POSE = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
        "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")


def load(path):
    """RGBA → RGB on white; tiny sprites are upscaled (nearest) to at least 256 px so the detector sees them."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3:4].astype(np.float32) / 255.0
        im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    s = int(np.ceil(256 / max(im.shape[:2])))
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST) if s > 1 else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    body = Body(det=DET, det_input_size=(640, 640), pose=POSE, pose_input_size=(192, 256),
                backend="onnxruntime", device=a.device)
    whole = Wholebody(to_openpose=False, mode="balanced", backend="onnxruntime", device=a.device)
    results = {}
    for p in sorted(pathlib.Path(a.in_dir).glob("*.png")):
        if p.name.startswith("_"):
            continue
        img = load(p)
        kb, sb = body(img)
        kw, sw = whole(img)
        panels = [img, draw_skeleton(img.copy(), kb, sb, kpt_thr=0.3), draw_skeleton(img.copy(), kw, sw, kpt_thr=0.3)]
        cv2.imwrite(str(out / f"{p.stem}_pose.png"), np.hstack(panels))
        results[p.name] = {
            "persons_body": int(len(kb)), "persons_whole": int(len(kw)),
            "body_mean_score": float(np.mean(sb)) if len(sb) else 0.0,
            "whole_mean_score_body17": float(np.mean(sw[:, :17])) if len(sw) else 0.0,
            "body_keypoints": np.asarray(kb).round(1).tolist(), "body_scores": np.asarray(sb).round(3).tolist(),
        }
        r = results[p.name]
        print(f"{p.name}: persons {r['persons_body']}/{r['persons_whole']}, "
              f"mean score body {r['body_mean_score']:.2f}, whole(17) {r['whole_mean_score_body17']:.2f}")
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
