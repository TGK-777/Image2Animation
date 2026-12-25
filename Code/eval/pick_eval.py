"""Does the program recognise what kind of character it sees? That decides which motions are chosen.

  python Code/eval/pick_eval.py --split val        used while writing the descriptions
  python Code/eval/pick_eval.py --split test       the number we report

Measured on generated pictures, because there the role is known: it stands in the prompt that made the picture.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code" / "pipeline"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import pick_motion as P  # noqa: E402

RIGHT = {"adventurer": {"adventurer"}, "knight in armour": {"knight or soldier"}, "wizard with a pointed hat": {"wizard or monk"},
         "ninja": {"ninja or thief"}, "robot": {"robot"}, "pirate": {"pirate"}, "farmer": {"ordinary person"}, "space explorer": {"robot"},
         "elf archer": {"adventurer"}, "student": {"ordinary person", "child"}, "chef": {"ordinary person"}, "superhero": {"superhero"},
         "witch": {"wizard or monk"}, "dwarf blacksmith": {"strong fighter", "old person"}, "skeleton warrior": {"zombie or monster"},
         "princess in a dress": {"princess or fairy"}}


def same_answer(seen: dict) -> float:
    """What a program scores that always gives the same answer, the one that is right most often."""
    return max(sum(n for role, n in seen.items() if t in RIGHT[role]) for t in set().union(*RIGHT.values())) / sum(seen.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    hit, seen, wrong = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
    for name in ("sd15", "dreamshaper"):
        d = ROOT / ".work/data/synthetic" / name
        roles = {r["file"]: r["role"] for r in map(json.loads, open(d / "labels.jsonl", encoding="utf-8"))}
        for r in map(json.loads, open(d / f"{a.split}.jsonl", encoding="utf-8")):
            f = pathlib.Path(r.get("image") or r.get("file")).name
            im = cv2.imread(str(d / "images" / f))[..., ::-1]
            t = P.pick(np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]), a.device)["type"]
            role = roles[f]
            seen[role] += 1
            hit[role] += t in RIGHT[role]
            if t not in RIGHT[role]:
                wrong[role][t] += 1
    total = sum(hit.values()) / sum(seen.values())
    res = {"split": a.split, "pictures": sum(seen.values()), "right": round(total, 4), "always_the_same_answer": round(same_answer(seen), 4),
           "roles": {r: {"pictures": seen[r], "right": round(hit[r] / seen[r], 3), "mistaken_for": dict(wrong[r].most_common(3))} for r in sorted(seen)}}
    print(json.dumps(res, indent=1))
    if a.split == "test":
        f = ROOT / "Results" / "motion" / "choice.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
