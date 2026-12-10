"""Turn a slice of Meta's Amateur Drawings (CC BY-NC 4.0) into train/val/test label files.

  python -I Code/data/amateur.py <annotations.json> <amateur_drawings.tar (may be cut short)> <out_dir>

Each drawing is cropped around the figure and shrunk to 512 px. The split is a hash of the file name,
so it does not change when more of the archive is downloaded.
"""
import argparse
import hashlib
import json
import pathlib
import tarfile
import zlib

import cv2
import numpy as np


def split_of(name: str) -> str:
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    return "test" if h < 15 else "val" if h < 22 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations")
    ap.add_argument("archive")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=10**9)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    data = json.loads(pathlib.Path(a.annotations).read_text())
    files = {im["id"]: im["file_name"] for im in data["images"]}
    by_file, repeated = {}, set()
    for ann in data["annotations"]:
        name = files[ann["image_id"]]
        (repeated if name in by_file else set()).add(name)
        by_file[name] = ann
    del data

    rows = {"train": [], "val": [], "test": []}
    skipped = {"no_label": 0, "unreadable": 0, "few_joints": 0, "duplicate": 0}
    seen = set()
    try:
        with tarfile.open(a.archive, "r|*") as tar:
            for member in tar:
                if not member.isfile() or not member.name.lower().endswith(".png"):
                    continue
                ann = by_file.get(member.name)
                if ann is None or member.name in repeated:
                    skipped["no_label"] += 1
                    continue
                raw = tar.extractfile(member).read()
                digest = hashlib.md5(raw).hexdigest()
                if digest in seen:
                    skipped["duplicate"] += 1
                    continue
                seen.add(digest)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    skipped["unreadable"] += 1
                    continue
                kp = np.array(ann["keypoints"], np.float32).reshape(-1, 3)
                vis = (kp[:, 2] > 0).astype(np.float32)
                if vis.sum() < 12:
                    skipped["few_joints"] += 1
                    continue
                x, y, w, h = ann["bbox"]
                pad = 0.08 * max(w, h)
                x0, y0 = int(max(x - pad, 0)), int(max(y - pad, 0))
                x1, y1 = int(min(x + w + pad, img.shape[1])), int(min(y + h + pad, img.shape[0]))
                crop = img[y0:y1, x0:x1]
                if min(crop.shape[:2]) < 64:
                    skipped["unreadable"] += 1
                    continue
                k = min(1.0, 512 / max(crop.shape[:2]))
                crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                stem = pathlib.PurePosixPath(member.name).stem
                if not stem.isalnum():
                    continue
                cv2.imwrite(str(out / "images" / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows[split_of(member.name)].append({
                    "image": f"images/{stem}.jpg", "group": "drawing",
                    "keypoints": ((kp[:, :2] - (x0, y0)) * k).round(1).tolist(), "vis": vis.tolist(),
                    "bbox": [round(float(v), 1) for v in ((x - x0) * k, (y - y0) * k,
                                                          (x + w - x0) * k, (y + h - y0) * k)]})
                n = sum(len(v) for v in rows.values())
                if n % 500 == 0:
                    print(n, "images", flush=True)
                if n >= a.limit:
                    break
    except (tarfile.ReadError, EOFError, zlib.error):
        print("reached the end of the partial archive")
    for split, items in rows.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    print({k: len(v) for k, v in rows.items()}, "skipped:", skipped)


if __name__ == "__main__":
    main()
