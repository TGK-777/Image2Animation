"""All results in one page: Results/comparison.md. No number is typed by hand; README, slides and report use the same functions.

  python Code/eval/report.py              writes Results/comparison.md and fills the tables in README.md and Report.md

A table in a document stands between <!-- table:NAME --> and <!-- end -->, a single number between <!-- n:NAME --> and <!-- end -->.
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
R = ROOT / "Results"
WORDS = {"walk": "walking", "run": "running", "jump": "jumping", "wave": "waving"}
VIEW = {"walk": "side", "run": "side", "jump": "side", "wave": "front"}
WHO = {"old": "Old system", "flat": "Recorded motion on the front picture", "untrained": "New, drawing model not trained", "new": "New system",
       "perfect": "New, with the true side view", "true": "True frames"}
TURN = {"front picture left as it is": "Front picture as it is", "untrained": "FLUX.2 [klein], not trained", "ours": "FLUX.2 [klein], our training",
        "true picture (upper limit of the joint finder)": "True side view"}
NONE = "–"


def load(name):
    f = R / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def spread(v, n=10000):
    """95% range of the mean over resampled characters."""
    v = np.asarray(v, float)
    m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def num(x, d=1):
    return NONE if x is None or np.isnan(x) else f"{x:.{d}f}"


def pct(x, d=0):
    return NONE if x is None else f"{100 * x:.{d}f}%"


class Motion:
    """Results/motion/<which>.json, question by question."""

    def __init__(self, which):
        self.which, d = which, load(f"motion/{which}.json")
        self.ok = d is not None
        self.chars = d["characters"] if d else {}
        self.n = len(self.chars)

    def has(self, who):
        return any(who in c for c in self.chars.values())

    def value(self, c, who, m, k):
        """k: angle_error, movement, iou, lpips. The old walk is compared from the side and from the front; the better one counts."""
        v = c.get(who, {}).get(m)
        if v is None:
            return None
        if k == "angle_error":
            return min(v["angle_error_side"], v["angle_error_front"]) if who == "old" else v[f"angle_error_{VIEW[m]}"]
        return v.get(k)

    def each(self, who, m, k):
        return [x for c in self.chars.values() if (x := self.value(c, who, m, k)) is not None]

    def mean(self, who, m, k):
        v = self.each(who, m, k)
        return float(np.mean(v)) if v else None

    def made(self, who):
        return sum(who in c and "failed" not in c[who] for c in self.chars.values())

    def other(self, who, m):
        """Degrees between walking and motion m of the same character."""
        v = [c[who]["two_motions"][f"walk/{m}"] for c in self.chars.values() if "two_motions" in c.get(who, {})]
        return float(np.mean(v)) if v else None

    def better(self, who, than, m="walk", k="angle_error"):
        """How much closer 'who' is than 'than' on the same characters: (mean, low, high, wins, characters)."""
        p = [(a, b) for c in self.chars.values() if (a := self.value(c, than, m, k)) is not None and (b := self.value(c, who, m, k)) is not None]
        if not p:
            return None
        d = np.array([a - b for a, b in p]) * (-1 if k == "iou" else 1)
        return float(d.mean()), *spread(d), int((d > 0).sum()), len(d)

    def legs(self):
        """Leg length as a share of the body height, for every character."""
        v = [c["new"]["lengths"] for c in self.chars.values() if "lengths" in c.get("new", {})]
        return [float(np.mean([x[f"{q}_knee"] + x[f"{q}_ank"] for q in "lr"])) for x in v]


def speed(way="card alone"):
    """How long the whole program takes for one picture (speed.py)."""
    return (load("motion/speed.json") or {}).get(way)


def with_range(v, d=1):
    if not v:
        return NONE
    lo, hi = spread(v)
    return f"{np.mean(v):.{d}f} ({lo:.{d}f}–{hi:.{d}f})"


def movement(which):
    """Rows: questions. Columns: systems."""
    M = Motion(which)
    if not M.ok:
        return "Not measured yet.\n"
    who = [w for w in ("old", "flat", "untrained", "new", "perfect", "true") if M.has(w)]
    one = lambda w, m: w == "old" and m != "walk"
    rows = [["Characters that gave an animation"] + [f"{M.made(w)} of {M.n}" if w != "true" else NONE for w in who]]
    for m in WORDS:
        rows.append([f"{WORDS[m].capitalize()}: degrees away from the recorded person ↓"] + ["cannot do it" if one(w, m) else with_range(M.each(w, m, "angle_error")) for w in who])
    rows.append(["Walking: how much the limbs move (person = 1)"] + [num(M.mean(w, "walk", "movement"), 2) if w != "true" else "1.00" for w in who])
    if which == "synthetic":
        for m in WORDS:
            rows.append([f"{WORDS[m].capitalize()}: overlap with the true frames ↑"] + ["cannot do it" if one(w, m) else "1.00" if w == "true" else num(M.mean(w, m, "iou"), 2) for w in who])
        rows.append(["Walking: difference in look from the true frames (LPIPS) ↓"] + ["0" if w == "true" else num(M.mean(w, "walk", "lpips"), 3) for w in who])
    for m in ("run", "jump"):
        rows.append([f"Same character, walking against {WORDS[m]}: degrees apart"] + ["0, it has one motion" if w == "old" else NONE if w == "true" else num(M.other(w, m)) for w in who])
    return table([""] + [WHO[w] for w in who], rows)


def movement_words(which):
    M = Motion(which)
    if not M.ok:
        return ""
    out = ""
    for than, words in (("old", "the old system"), ("flat", "recorded motion on the front picture"), ("untrained", "the untrained drawing model")):
        b = M.better("new", than)
        if b:
            out += f"- Against {words}, on the same {b[4]} characters: the new walk is {b[0]:.1f} degrees closer to the recorded person (95% range {b[1]:.1f} to {b[2]:.1f}); closer on {b[3]} of {b[4]}.\n"
    legs = M.legs()
    if legs:
        out += f"- Every character gets its own skeleton: the legs are between {100 * min(legs):.0f}% and {100 * max(legs):.0f}% of the body height.\n"
    return out


def speed_words():
    """One paragraph on time and memory."""
    a, b = speed(), speed("beside others")
    if not a:
        return "Not measured yet.\n"
    steps = ", ".join(f"{k} {v:.0f}" for k, v in sorted(a["steps_seconds_median"].items(), key=lambda x: -x[1]) if v >= 0.5)
    out = (f"From the picture to six motions with GIF, MP4, sprite sheet and playable page: **{a['seconds_median']:.0f} seconds** (median of {a['pictures']} real drawings, "
           f"{a['card'].replace('NVIDIA GeForce ', '')}, up to {a['card_gb_most']:.1f} GB of the card), after {a['loading_seconds']:.0f} seconds for loading the models once. Seconds per step: {steps}.")
    if b:
        out += f" Beside other programs, with only {b['card_gb_most']:.1f} GB of the card: {b['seconds_median']:.0f} seconds."
    return out + "\n"


def turn_value(method, view, key, which="synthetic"):
    d = load(f"turn/{which}_test.json")
    return d["methods"][method][view][key] if d and method in d["methods"] else None


def turn_each(method, view, i):
    """i: 0 overlap, 1 LPIPS, 2 joints in place."""
    d = load("turn/synthetic_test.json")
    return [v[i] for v in d["methods"][method][view]["each"].values()] if d and method in d["methods"] else []


def turning_synthetic(view="side"):
    d = load("turn/synthetic_test.json")
    if not d:
        return "Not measured yet.\n"
    rows = [[TURN[m] if view == "side" else TURN[m].replace("side view", "front view"), with_range(turn_each(m, view, 0), 3), with_range(turn_each(m, view, 1), 3), pct(np.mean(turn_each(m, view, 2)), 1)] for m in d["methods"]]
    return table([f"{d['characters']} 3D characters", "Overlap with the true silhouette (IoU) ↑", "Difference in look (LPIPS) ↓", "Joints in the right place (PCK@0.1) ↑"], rows)


def turning_real(view="side"):
    d = load("turn/real_test.json")
    if not d:
        return "Not measured yet.\n"
    rows = [[TURN[m], pct(v[view]["pose_pck@0.1"], 1), pct(v[view]["own_picture_found_first"], 1), pct(v[view]["own_picture_in_first_3"], 1)] for m, v in d["methods"].items()]
    return table([f"{d['drawings']} real drawings", "Joints where the skeleton asked for them ↑", "Recognised as the same character: first of all " + str(d["drawings"]) + " ↑", "among the first three ↑"], rows)


def pieces():
    rows, m = [], load("pose_eval/metrics.json")
    if m:
        a = m["results"]["amateur"]
        rows.append([f"Joints, {m['sizes']['amateur']:,} real drawings", "PCK@0.1", f"{100 * a['real + synthetic']['pck@0.1']:.1f}%", f"untrained {100 * a['vitpose-b zero-shot']['pck@0.1']:.1f}%", "`pose_eval/metrics.json`"])
    j = load("turn/joints_synthetic.json")
    if j:
        rows.append([f"Joints, {j['characters']} 3D characters", "PCK@0.1", f"{100 * j['pck@0.1']:.1f}%", "", "`turn/joints_synthetic.json`"])
    for f in sorted((R / "parts").glob("*.json")) if (R / "parts").exists() else []:
        p = json.loads(f.read_text())
        rows.append([f"Body parts, {p['pictures']} pictures of 3D characters (front / side)", "mean IoU of 12 parts", f"{p['network_front']['mean_iou']:.2f} / {p['network_side']['mean_iou']:.2f}",
                     f"nearest bone, no training: {p['rule_without_training_front']['mean_iou']:.2f} / {p['rule_without_training_side']['mean_iou']:.2f}", f"`parts/{f.name}`"])
    c = load("motion/choice.json")
    if c:
        rows.append([f"Kind of character recognised, {c['pictures']} generated pictures", "right", f"{100 * c['right']:.1f}%", f"guessing {100 * c['by_guessing']:.1f}%", "`motion/choice.json`"])
    v = load("motion/votes.json")
    for k in ("real", "synthetic") if v else ():
        if v[k]["votes"]:
            rows.append([f"Blind vote, {k} pictures, {v['voters']} voters, {v[k]['votes']} votes", "chose the new walk", f"{100 * (v[k]['new_share_of_decided'] or 0):.0f}%",
                         f"95% range {100 * v[k]['range_95'][0]:.0f} to {100 * v[k]['range_95'][1]:.0f}%; no difference: {v[k]['no_difference']}", "`motion/votes.json`"])
    return table(["What", "Measure", "Ours", "Compared with", "File in `Results`"], rows)


def failures():
    """What went wrong on the test pictures, looked through by eye: Results/motion/failures.json."""
    f = load("motion/failures.json")
    if not f:
        return "Not looked through yet.\n"
    return f["count"] + "\n\n" + table(["What is seen", "Why"], [[i["what"], i["why"]] for i in f["items"]])


def pages() -> str:
    t = "# Results\n\nWritten by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.\n"
    t += "Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.\n\n"
    for which, title in (("real", "Finished animations, real drawings"), ("synthetic", "Finished animations, 3D characters that no training saw")):
        if Motion(which).ok:
            t += f"## {title}\n\n{movement(which)}\n{movement_words(which)}\nSource: `Results/motion/{which}.json`\n\n"
    t += ("The old walk was compared with the recording from the side and from the front, and the better of the two was counted for each character. "
          "\"True frames\" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.\n\n")
    if load("turn/synthetic_test.json"):
        t += f"## The side view, 3D characters\n\n{turning_synthetic()}\nThe front view with free arms:\n\n{turning_synthetic('front')}\nSource: `Results/turn/synthetic_test.json`\n\n"
    if load("turn/real_test.json"):
        t += (f"## The side view, real drawings\n\nNobody knows the true side view of a drawing, so two other questions were asked: is the pose the one that was asked for, and is it still the same character?\n\n"
              f"{turning_real()}\nFinding the original by guessing: {pct(load('turn/real_test.json')['guessing'], 1)}. Source: `Results/turn/real_test.json`\n\n")
    h = load("turn/heldout_loss.json")
    if h:
        t += "## Learning or memorising\n\nThe same pairs and the same noise at every saved step, " + f"{h['pairs']} pairs each.\n\n"
        t += table(["Training steps", *(f"{s:,}" for s in h["steps"])], [["Error on characters never trained on", *h["held_out"]], ["Error on training characters", *h["training"]]]) + "\nSource: `Results/turn/heldout_loss.json`\n\n"
    return t + f"## The other parts of the chain\n\n{pieces()}\n## Time and memory\n\n{speed_words()}"


def values() -> dict:
    """Single numbers for the text of the documents."""
    out = {}
    for w in ("real", "synthetic"):
        M = Motion(w)
        if not M.ok:
            continue
        for who in WHO:
            for m in WORDS:
                out[f"{w}.{who}.{m}.angle"], out[f"{w}.{who}.{m}.iou"] = num(M.mean(who, m, "angle_error")), num(M.mean(who, m, "iou"), 2)
            out[f"{w}.{who}.made"], out[f"{w}.{who}.movement"] = f"{M.made(who)} of {M.n}", num(M.mean(who, "walk", "movement"), 2)
        if M.legs():
            out[f"{w}.legs"] = f"{100 * min(M.legs()):.0f}% to {100 * max(M.legs()):.0f}%"
        for m in ("run", "jump"):
            if M.other("new", m) is not None:
                out[f"{w}.other.{m}"] = num(M.other("new", m))
        b = M.better("new", "old")
        if b:
            out[f"{w}.wins"] = f"{b[3]} of {b[4]}"
    for who in ("untrained", "ours"):
        for view in ("side", "front"):
            if turn_value(who, view, "silhouette_iou") is not None:
                out[f"turn.{who}.{view}.iou"], out[f"turn.{who}.{view}.lpips"] = num(turn_value(who, view, "silhouette_iou"), 2), num(turn_value(who, view, "lpips"), 3)
                out[f"turn.{who}.{view}.pck"] = pct(turn_value(who, view, "pck@0.1"))
            if turn_value(who, view, "pose_pck@0.1", "real") is not None:
                out[f"turnreal.{who}.{view}.pck"], out[f"turnreal.{who}.{view}.same"] = pct(turn_value(who, view, "pose_pck@0.1", "real")), pct(turn_value(who, view, "own_picture_found_first", "real"))
    for way, k in (("card alone", "speed"), ("beside others", "speed.small")):
        if speed(way):
            out[f"{k}.seconds"], out[f"{k}.gb"], out[f"{k}.loading"] = (f"{speed(way)['seconds_median']:.0f}", f"{speed(way)['card_gb_most']:.1f}", f"{speed(way)['loading_seconds']:.0f}")
    f = load("motion/failures.json")
    if f:
        out["failures"], out["failures_he"] = f["count"], f.get("count_he", "")
    return out


def fill(path: pathlib.Path):
    """Put the current tables and numbers between the marks of a document."""
    if not path.exists():
        return
    s = path.read_text(encoding="utf-8")
    tables = {"motion-real": lambda: movement("real") + "\n" + movement_words("real"), "motion-synthetic": lambda: movement("synthetic") + "\n" + movement_words("synthetic"),
              "turn-synthetic": turning_synthetic, "turn-real": turning_real, "pieces": pieces, "failures": failures, "speed": speed_words}
    s = re.sub(r"(<!-- table:([\w-]+) -->\n).*?(<!-- end -->)", lambda m: m.group(1) + "\n" + tables[m.group(2)]() + "\n" + m.group(3) if m.group(2) in tables else m.group(0), s, flags=re.S)
    v = values()
    s = re.sub(r"(<!-- n:([\w.-]+) -->).*?(<!-- end -->)", lambda m: m.group(1) + v.get(m.group(2), "not measured yet") + m.group(3), s, flags=re.S)
    path.write_text(s, encoding="utf-8")


def main():
    t = pages()
    (R / "comparison.md").write_text(t, encoding="utf-8")
    for f in ("README.md", "Report.md", "Explained.md", "Project Notes/explained_final_he.html", "Project Notes/presentation_guide_final_he.html"):
        fill(ROOT / f)
    print("written: Results/comparison.md")


if __name__ == "__main__":
    main()
