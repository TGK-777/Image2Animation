"""A blind vote: people see the picture and two walking clips without names, the old system's and the new system's.

  python Code/eval/vote.py make                     writes one page: .work/out/vote/vote.html (open it, or send it to people)
  python Code/eval/vote.py count votes_*.json       counts the files that voters saved -> Results/motion/votes.json

Which characters are shown is not our choice: the first ones of the two fixed test lists (their order is random, made before
the new system existed). A character on which a system failed stays in, with what that system gave.
"""
from __future__ import annotations

import argparse
import base64
import collections
import glob
import io
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "synth3d", "motion", "eval", "demo")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import film  # noqa: E402

TEXT = {"lang": "en", "dir": "ltr", "title": "Which walk is better?", "start": "Start",
        "intro": "{n} characters, about three minutes. For each one you see the picture and two animations made from it. Choose the one that looks more like this character really walking.",
        "question": "Which one walks better?", "hint": "Tap the better one.", "given": "the picture", "left": "Left", "right": "Right", "same": "No difference",
        "thanks": "Thank you!", "file": "Write your name (or leave it empty) and save. Then send the small file to the team.", "name": "Your name", "save": "Save my answers",
        "saved": "Saved to your downloads. Please send that file to the team."}
SIZE = (420, 460)


def link(frames, ms):
    f = io.BytesIO()
    pics = [Image.fromarray(x) for x in frames]
    pics[0].save(f, "WEBP", save_all=True, append_images=pics[1:], duration=ms, loop=0, quality=72, method=4)
    return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode()


def make(a):
    import animate_character as A
    import before_after as B
    import motion_eval as ME
    text = TEXT | (json.loads(pathlib.Path(a.text).read_text(encoding="utf-8")) if a.text else {})
    studio, data = A.Studio(a.lora, a.parts, device=a.device), []
    blank = np.full((SIZE[1], SIZE[0], 3), 236, np.uint8)
    out = ROOT / ".work" / "out" / "vote"
    for which in ("real", "synthetic"):
        for name, path in list(ME.pictures(which).items())[: a.n]:
            item = {"name": name, "set": which}
            try:
                s = B.old_show(path, out / "old" / name, studio.joints, 330)
                item["old"] = link(list(film.scene(s["frames"], s, SIZE, 1, B.SKY, B.FLOOR)), 62)
            except Exception as e:
                print(name, "old system failed:", type(e).__name__, e)
                item["old"] = link([blank], 1000)
            try:
                c = studio.read(path)
                if a.reuse:
                    ME.TE.drawn_before(c, name, which, "ours")
                s = studio.perform(c, "walk", None, round(330 / 0.9))
                item["new"] = link(list(film.scene(s["frames"], s, SIZE, 1, B.SKY, B.FLOOR))[::2], 67)
            except Exception as e:
                print(name, "new system failed:", type(e).__name__, e)
                item["new"] = link([blank], 1000)
            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            im = film.over(im[..., [2, 1, 0, 3]], (255, 255, 255)) if im.shape[2] == 4 else im[..., ::-1]
            small = Image.fromarray(np.ascontiguousarray(im))
            small.thumbnail((360, 360))
            f = io.BytesIO()
            small.save(f, "JPEG", quality=85)
            item["picture"] = "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()
            data.append(item)
            print(which, name, flush=True)
    t = (pathlib.Path(__file__).with_suffix(".html")).read_text(encoding="utf-8")
    for k, v in {"__LANG__": text["lang"], "__DIR__": text["dir"], "__TEXT__": json.dumps(text, ensure_ascii=False), "__DATA__": json.dumps(data)}.items():
        t = t.replace(k, v)
    out.mkdir(parents=True, exist_ok=True)
    f = out / a.name
    f.write_text(t, encoding="utf-8")
    print(f, f"{f.stat().st_size / 1e6:.1f} MB")


def wilson(k, n):
    """95% range of a share."""
    if not n:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    m, w = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(m - w, 3), round(m + w, 3)]


def count(a):
    files = [f for p in a.files for f in glob.glob(p)]
    if not files:
        raise SystemExit("no vote files given")
    res = {"voters": len(files), "note": "one file per person, saved by the page of vote.py"}
    votes = [v for f in files for v in json.loads(pathlib.Path(f).read_text(encoding="utf-8"))["votes"]]
    for which in ("real", "synthetic"):
        c = collections.Counter(v["choice"] for v in votes if v["set"] == which)
        decided = c["new"] + c["old"]
        res[which] = {"votes": sum(c.values()), "new": c["new"], "old": c["old"], "no_difference": c["same"],
                      "new_share_of_decided": round(c["new"] / decided, 3) if decided else None, "range_95": wilson(c["new"], decided)}
    f = ROOT / "Results" / "motion" / "votes.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["make", "count"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--n", type=int, default=8, help="characters from each test list")
    ap.add_argument("--text", help="a JSON file with the page's sentences in another language")
    ap.add_argument("--name", default="vote.html")
    ap.add_argument("--reuse", action="store_true", help="take the views that turn_eval.py draw has saved")
    ap.add_argument("--device", default="cuda", help="cpu: works with --reuse")
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    a = ap.parse_args()
    {"make": make, "count": count}[a.job](a)
