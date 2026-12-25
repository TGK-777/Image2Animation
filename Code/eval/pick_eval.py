"""Does the program recognise what kind of character it sees? That decides which motions are chosen.

  python Code/eval/pick_eval.py --split val        used while writing the descriptions
  python Code/eval/pick_eval.py --split test       the number we report
  python Code/eval/pick_eval.py --split real       the 40 real test drawings

Generated pictures: the role is known, it stands in the prompt that made the picture. Real drawings: nobody knows what the child
meant. Results/motion/kinds_by_eye.json holds the kinds that fit, written down before the program was asked.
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


def of_kinds(said: dict, fits: dict) -> dict:
    """said: drawing -> the program's answer, fits: drawing -> the kinds that would be right."""
    return {"drawings": len(said), "right": sum(t in fits[n] for n, t in said.items()),
            "always_the_same_answer": max(sum(k in fits[n] for n in said) for k in P.TYPES) if said else 0}


def real(a):
    """The program as a user runs it: the drawing is cut out first."""
    sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "eval", "synth3d", "motion")]
    import animate_character as A
    import turn_eval as TE
    folder = ROOT / "Results" / "motion"
    fits, studio, said = json.loads((folder / "kinds_by_eye.json").read_text())["kinds"], A.Studio(device=a.device), {}
    for name, path in TE.pictures("real").items():
        said[name] = P.pick(studio.read(path)["front"], a.device)["type"]
        print(name, said[name], "" if said[name] in fits[name] else f"<- not {' or '.join(fits[name])}", flush=True)
    person = {n for n in said if {"child", "ordinary person"} & set(fits[n])}
    res = {"all": of_kinds(said, fits), "people": of_kinds({n: t for n, t in said.items() if n in person}, fits),
           "others": of_kinds({n: t for n, t in said.items() if n not in person}, fits), "said": said}
    (folder / "choice_real.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "said"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.split == "real":
        return real(a)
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
