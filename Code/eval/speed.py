"""How long does one picture take, and how much of the graphics card does it need?

  python Code/eval/speed.py                   the card is free
  python Code/eval/speed.py --card_gb 3       beside other programs: the drawing model stays in a file and visits the card in pieces

The program runs exactly as a user runs it (motions chosen by itself; GIF, MP4, sprite sheet and page written), on the first
drawings of the real test list, one after the other. Results/motion/speed.json keeps one entry for each of the two ways.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval")]
STEPS = {"Cutting": "cut out, joints", "Choosing": "choose the motions", "Drawing": "side view", "Getting": "front view", "Moving": "all motions", "Writing": "write all files"}


def main_memory():
    """The most main memory this program has asked for so far, in GB."""
    import psutil
    m = psutil.Process().memory_info()
    return round(getattr(m, "peak_pagefile", m.rss) / 1e9, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=60, help="after this time no new picture is started; the file says how many were done")
    ap.add_argument("--card_gb", type=float, help="use no more than this")
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    ap.add_argument("--note", default="", help="what else the computer was doing; it is kept beside the numbers")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "Results" / "motion" / "speed.json", help="another file for a trial")
    a = ap.parse_args()
    if a.card_gb:
        os.environ["CARD_GB"] = str(a.card_gb)
    import torch
    import animate_character as A
    import turn_eval as TE
    t = time.time()
    studio = A.Studio(a.lora, a.parts)
    studio.warm()
    loading, each, spent, motions, films, out = time.time() - t, [], {}, [], [], ROOT / ".work" / "out" / ("speed_small" if a.card_gb else "speed")
    for name, path in list(TE.pictures("real").items())[: a.n]:
        marks = []
        c, shows, walk = studio.run(path, say=lambda w: marks.append((time.time(), w)))
        marks.append((time.time(), "Writing"))
        A.save(c, shows, out, 0, walk)
        marks.append((time.time(), ""))
        for (t0, w), (t1, _) in zip(marks, marks[1:]):
            k = next((v for q, v in STEPS.items() if w.startswith(q)), None)
            spent.setdefault(k or "other", {}).setdefault(name, 0)
            spent[k or "other"][name] += t1 - t0
        each.append(marks[-1][0] - marks[0][0])
        motions.append(len(shows))
        films.append(sum((out / c["name"] / f"{s['motion']}.mp4").exists() for s in shows))
        print(name, [s["motion"] for s in shows], f"{each[-1]:.1f} s", flush=True)
        if time.time() - t > 60 * a.minutes:
            break
    f = a.out
    res = json.loads(f.read_text()) if f.exists() else {}
    res["beside others" if a.card_gb else "card alone"] = {
        "card": torch.cuda.get_device_name(), "pictures": len(each), "motions": "standing, a walk, run, jump, wave and, for most characters, an action", "motions_each": motions, "films_each": films, "loading_seconds": round(loading, 1),
        "seconds_median": round(float(np.median(each)), 1), "seconds_each": [round(x, 1) for x in each],
        "steps_seconds_median": {k: round(float(np.median(list(v.values()))), 1) for k, v in spent.items()},
        "front_view_drawn_for": len(spent.get("front view", {})), "card_gb_most": round(torch.cuda.max_memory_reserved() / 1e9, 1), "main_memory_gb_most": main_memory(), **({"note": a.note} if a.note else {})}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
