"""Shared pieces for pose training and evaluation: samples, crops, heatmaps, models, PCK.

A sample is a dict: image (path), keypoints (17x2, COCO order), vis (17), group (e.g. style).
"""
from __future__ import annotations

import json
import pathlib

import cv2
import numpy as np
import torch

IN_W, IN_H, HM_W, HM_H = 192, 256, 48, 64
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
GROUPS = {"face": range(0, 5), "shoulders_hips": (5, 6, 11, 12), "elbows_wrists": (7, 8, 9, 10),
          "knees_ankles": (13, 14, 15, 16)}
VITPOSE = "usyd-community/vitpose-base-simple"


def load_jsonl(path) -> list[dict]:
    """Read a label file; image paths are relative to the file's folder (synthetic: images/<file>)."""
    path = pathlib.Path(path)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("blocked"):
            continue
        img = path.parent / r["image"] if "image" in r else path.parent / "images" / r["file"]
        kp = np.asarray(r["keypoints"], np.float32)[:17]
        vis = np.asarray(r.get("vis", np.ones(17)), np.float32)[:17]
        out.append({"image": str(img), "keypoints": kp, "vis": vis, "bbox": r.get("bbox"),
                    "group": r.get("group") or r.get("style") or "all", "build": r.get("build")})
    return out


def box_from_keypoints(kp, vis, pad=0.12):
    pts = kp[vis > 0]
    lo, hi = pts.min(0), pts.max(0)
    p = pad * (hi - lo).max()
    return [lo[0] - p, lo[1] - 2 * p, hi[0] + p, hi[1] + p]


def crop_matrix(box, scale=1.0, rot=0.0, shift=(0.0, 0.0)) -> np.ndarray:
    """Affine from image pixels to the 192x256 network input."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 + shift[0] * w, (y0 + y1) / 2 + shift[1] * h
    h = max(h, w * IN_H / IN_W) * 1.1 * scale
    k = IN_H / h
    c, s = np.cos(np.radians(rot)) * k, np.sin(np.radians(rot)) * k
    return np.array([[c, -s, IN_W / 2 - c * cx + s * cy], [s, c, IN_H / 2 - s * cx - c * cy]], np.float32)


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))


def heatmaps(kp_in, vis, sigma=2.0):
    ys, xs = np.mgrid[0:HM_H, 0:HM_W].astype(np.float32)
    pts = kp_in / 4
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < HM_W) & (pts[:, 1] >= 0) & (pts[:, 1] < HM_H)
    w = (vis > 0) & inside
    hm = np.exp(-(((xs[None] - pts[:, 0, None, None]) ** 2 + (ys[None] - pts[:, 1, None, None]) ** 2)
                  / (2 * sigma ** 2))).astype(np.float32)
    return hm * w[:, None, None], w.astype(np.float32)


def decode(hm: np.ndarray, M: np.ndarray):
    """Heatmaps (17, 64, 48) -> image coordinates and peak values."""
    flat = hm.reshape(17, -1)
    idx = flat.argmax(1)
    pts = np.stack([idx % HM_W, idx // HM_W], 1).astype(np.float32)
    for k, (x, y) in enumerate(pts.astype(int)):
        if 0 < x < HM_W - 1 and 0 < y < HM_H - 1:
            pts[k] += 0.25 * np.sign([hm[k, y, x + 1] - hm[k, y, x - 1], hm[k, y + 1, x] - hm[k, y - 1, x]])
    inv = cv2.invertAffineTransform(M)
    return (pts * 4) @ inv[:, :2].T + inv[:, 2], flat.max(1)


class Dataset(torch.utils.data.Dataset):
    def __init__(self, samples, augment=False):
        self.samples, self.augment = samples, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = cv2.imread(s["image"], cv2.IMREAD_COLOR)
        kp, vis = s["keypoints"].copy(), s["vis"].copy()
        box = s["bbox"] or box_from_keypoints(kp, vis)
        scale, rot, shift = 1.0, 0.0, (0.0, 0.0)
        if self.augment:
            rng = np.random.default_rng()
            scale, rot = rng.uniform(0.75, 1.35), float(np.clip(rng.normal(0, 15), -35, 35))
            shift = tuple(rng.uniform(-0.08, 0.08, 2))
        M = crop_matrix(box, scale, rot, shift)
        crop = cv2.warpAffine(img, M, (IN_W, IN_H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        kp = kp @ M[:, :2].T + M[:, 2]
        if self.augment:
            if rng.random() < 0.5:
                crop = crop[:, ::-1]
                kp[:, 0] = IN_W - 1 - kp[:, 0]
                kp, vis = kp[FLIP], vis[FLIP]
            crop = np.clip(crop * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255)
            if rng.random() < 0.2:
                crop = np.repeat(crop.mean(2, keepdims=True), 3, 2)
        hm, w = heatmaps(kp.astype(np.float32), vis)
        return to_tensor(np.ascontiguousarray(crop).astype(np.uint8)), torch.from_numpy(hm), torch.from_numpy(w), M, i


def load_vitpose(weights=None, device="cuda"):
    from transformers import VitPoseForPoseEstimation
    model = VitPoseForPoseEstimation.from_pretrained(weights or VITPOSE)
    return model.to(device)


@torch.no_grad()
def predict_vitpose(model, samples, batch=32, device="cuda"):
    model.eval()
    preds = np.zeros((len(samples), 17, 2), np.float32)
    loader = torch.utils.data.DataLoader(Dataset(samples), batch_size=batch, num_workers=4)
    for x, _, _, M, idx in loader:
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out = model(pixel_values=x.to(device)).heatmaps
        for hm, m, i in zip(out.float().cpu().numpy(), M.numpy(), idx.numpy()):
            preds[i] = decode(hm, m)[0]
    return preds


def predict_rtmpose(samples, device="cuda"):
    """Zero-shot RTMPose-m body (a CNN baseline)."""
    import onnxruntime as ort
    if device == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    from rtmlib import RTMPose
    url = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
           "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")
    model = RTMPose(url, model_input_size=(192, 256), backend="onnxruntime", device=device)
    preds = np.zeros((len(samples), 17, 2), np.float32)
    for i, s in enumerate(samples):
        box = s["bbox"] or box_from_keypoints(s["keypoints"], s["vis"])
        kp, _ = model(cv2.imread(s["image"]), bboxes=[box])
        preds[i] = kp[0][:17]
    return preds


def pck(preds, samples, thr):
    """Correct if within thr * diagonal of the labelled joints' box. Returns (n, 17) hits and visibility."""
    hits, vis = np.zeros((len(samples), 17)), np.zeros((len(samples), 17))
    for i, s in enumerate(samples):
        v = s["vis"] > 0
        if v.sum() < 2:
            continue
        pts = s["keypoints"][v]
        diag = np.linalg.norm(pts.max(0) - pts.min(0))
        vis[i] = v
        hits[i] = (np.linalg.norm(preds[i] - s["keypoints"], axis=1) <= thr * diag) & v
    return hits, vis
