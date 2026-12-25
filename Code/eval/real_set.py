"""The fixed test on real drawings: 40 pictures taken at random from the test part of the Amateur Drawings dataset.

  python Code/eval/real_set.py

Rule, set before looking at any result: the drawing has all 17 joints marked, is at least 300 pixels tall, stands
upright, and is not among the 60 pictures that were looked at while the cut-out step was being written (those came from
seed 2026). No picture was added or removed by hand. The crop is the box marked in the dataset plus 8 percent.
The joint finder never saw these drawings (it was trained on the train part only).
"""
from __future__ import annotations

import json
import pathlib

import cv2
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / ".work" / "data" / "amateur", ROOT / ".work" / "data" / "real_test"
SEED, N = 13012027, 40


def fits(r) -> bool:
    k, v, (_, _, w, h) = np.array(r["keypoints"]), np.array(r["vis"]), r["bbox"]
    return v.min() >= 1 and h >= 300 and w / h < 1.6 and k[[15, 16], 1].min() > k[[11, 12], 1].max()


def main():
    rows = [r for r in map(json.loads, open(DATA / "test.jsonl", encoding="utf-8")) if fits(r)]
    seen = {rows[i]["image"] for i in np.random.default_rng(2026).permutation(len(rows))[:60]}
    order = [rows[i] for i in np.random.default_rng(SEED).permutation(len(rows))]
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for r in [r for r in order if r["image"] not in seen][:N]:
        im = cv2.imread(str(DATA / r["image"]))
        x, y, w, h = r["bbox"]
        p = 0.08 * h
        x0, y0 = max(0, int(x - p)), max(0, int(y - p))
        name = f"real{len(out):02d}"
        cv2.imwrite(str(OUT / f"{name}.png"), im[y0:int(y + h + p), x0:int(x + w + p)])
        out.append({"name": name, "image": r["image"], "crop": [x0, y0], "keypoints": (np.array(r["keypoints"]) - [x0, y0]).tolist()})
    (OUT / "list.json").write_text(json.dumps(out, indent=1))
    print(len(rows), "drawings fit the rule;", len(out), "chosen")


if __name__ == "__main__":
    print(__doc__) if {"-h", "--help"} & set(sys.argv) else main()
