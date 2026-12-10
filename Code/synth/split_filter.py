"""Split a generated set 80/10/10 and drop training images that did not follow their skeleton.

  python Code/synth/split_filter.py <synthetic_dir>

The check is agreement between the conditioning skeleton and RTMPose (a different model family from the
one we train). The test split is NOT filtered, so the check cannot make the test set easier.
Writes train.jsonl, val.jsonl, test.jsonl and filter_report.json into the folder.
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402

MIN_AGREEMENT = 0.4  # share of joints within 0.2 x body diagonal


def split_of(file: str) -> str:
    # Hash of the file number: the same pose/prompt lands in the same split for every strategy.
    h = int(hashlib.md5(file.encode()).hexdigest(), 16) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    a = ap.parse_args()
    folder = pathlib.Path(a.folder)
    rows = [json.loads(x) for x in (folder / "labels.jsonl").read_text().splitlines()]
    blocked = sum(r["blocked"] for r in rows)
    rows = [r for r in rows if not r["blocked"] and (folder / "images" / r["file"]).exists()]
    samples = [{"image": str(folder / "images" / r["file"]), "keypoints": np.array(r["keypoints"][:17], np.float32),
                "vis": np.ones(17, np.float32), "bbox": None} for r in rows]
    hits, vis = C.pck(C.predict_rtmpose(samples), samples, 0.2)
    agreement = hits.sum(1) / vis.sum(1)

    parts = {"train": [], "val": [], "test": []}
    dropped = {"build": {}, "view": {}, "style": {}}
    for r, score in zip(rows, agreement):
        split = split_of(r["file"])
        bad = score < MIN_AGREEMENT
        for key in dropped:
            n, d = dropped[key].get(r[key], (0, 0))
            dropped[key][r[key]] = (n + 1, d + int(bad))
        if split == "test" or not bad:
            parts[split].append({**r, "group": r["style"], "agreement": round(float(score), 3)})
    for split, items in parts.items():
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items))
    report = {"generated": len(rows) + blocked, "blocked_by_safety_checker": blocked,
              "mean_agreement": round(float(agreement.mean()), 4),
              "share_below_threshold": round(float((agreement < MIN_AGREEMENT).mean()), 4),
              "split_sizes": {k: len(v) for k, v in parts.items()},
              "rejection_rate_by": {k: {g: round(d / n, 3) for g, (n, d) in sorted(v.items())}
                                    for k, v in dropped.items()}}
    (folder / "filter_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
