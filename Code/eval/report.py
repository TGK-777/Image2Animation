"""All results in one page: Results/comparison.md. The numbers come from the result files; README, slides and report use the same functions.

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
WHO = {"still": "Given picture, not moving", "old": "Old system", "flat": "Recorded motion on the front picture", "untrained": "New, drawing model not trained",
       "new": "New system", "perfect": "New, with the true side view and joints", "true": "True frames"}
TURN = {"front picture left as it is": "Front picture as it is", "untrained": "FLUX.2 [klein], not trained", "ours": "FLUX.2 [klein], our training",
        "true picture (upper limit of the joint finder)": "True side view"}
NONE = "–"
IN_DOCUMENT = False  # links in README.md and Report.md start one folder higher than those in Results/comparison.md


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
        """k: angle_error, iou, lpips; iou_front, lpips_front for "old" and for m = like_old. The old walk, and the still picture
        measured the old system's way (m = like_old), are compared from the side and from the front; the better one counts."""
        v = c.get(who, {}).get(m)
        if v is None:
            return None
        if k == "angle_error":
            return min(v["angle_error_side"], v["angle_error_front"]) if who == "old" or m == "like_old" else v[f"angle_error_{VIEW[m]}"]
        return v.get(k)

    def each(self, who, m, k, only=None):
        return [x for n, c in self.chars.items() if (only is None or n in only) and (x := self.value(c, who, m, k)) is not None]

    def mean(self, who, m, k, only=None):
        v = self.each(who, m, k, only)
        return float(np.mean(v)) if v else None

    def like_old(self, k="angle_error"):
        """The picture that does not move, measured the old system's way, on the characters that the old system could do."""
        return self.mean("still", "like_old", k, [n for n, c in self.chars.items() if self.value(c, "old", "walk", k) is not None])

    def made(self, who):
        return sum(who in c and "failed" not in c[who] for c in self.chars.values())

    def other(self, who, m):
        """Degrees between walking and motion m of the same character."""
        v = [c[who]["two_motions"][f"walk/{m}"] for c in self.chars.values() if "two_motions" in c.get(who, {})]
        return float(np.mean(v)) if v else None

    def better(self, who, than, m="walk", k="angle_error", than_m=None, than_k=None):
        """How much closer 'who' is than 'than' on the same characters: (mean, low, high, wins, characters)."""
        p = [(a, b) for c in self.chars.values() if (a := self.value(c, than, than_m or m, than_k or k)) is not None and (b := self.value(c, who, m, k)) is not None]
        if not p:
            return None
        d = np.array([a - b for a, b in p]) * (-1 if k.startswith("iou") else 1)
        return float(d.mean()), *spread(d), int((d > 0).sum()), len(d)

    def legs(self):
        """Leg length as a share of the height, for every character: [(in our skeleton, in truth)]."""
        return [c["new"]["legs"] for c in self.chars.values() if c.get("new", {}).get("legs")]

    def alone(self):
        """Characters without a sister: no character of the training pairs has the same body."""
        s = load("turn/sisters.json") if self.which == "synthetic" else None
        return [n for n in self.chars if n not in s["with_a_sister"]] if s else []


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
    who = [w for w in WHO if M.has(w)]
    one = lambda w, m: w == "old" and m != "walk"
    rows = [["The program ran to the end"] + [f"{M.made(w)} of {M.n}" if w not in ("still", "true") else NONE for w in who]]
    for m in WORDS:
        rows.append([f"{WORDS[m].capitalize()}: degrees away from the recorded person ↓"] + ["cannot do it" if one(w, m) else with_range(M.each(w, m, "angle_error")) for w in who])
    if which == "synthetic":
        for m in WORDS:
            rows.append([f"{WORDS[m].capitalize()}: overlap with the true frames ↑"] + ["cannot do it" if one(w, m) else "1.00" if w == "true" else num(M.mean(w, m, "iou"), 2) for w in who])
        rows.append(["Walking: difference in look from the true frames (LPIPS) ↓"] + ["0" if w == "true" else num(M.mean(w, "walk", "lpips"), 3) for w in who])
    for m in ("run", "jump"):
        rows.append([f"Same character, walking against {WORDS[m]}: degrees apart"] + ["0" if w == "still" else "0, it has one motion" if w == "old" else num(M.other(w, m)) for w in who])
    return table([""] + [WHO[w] for w in who], rows)


def said(b, better="closer to the recorded person", worse="further from the recorded person", unit=" degrees", d=1):
    """A comparison in words. Where the 95% range includes 0 it says so, whatever the mean is."""
    mean, lo, hi, wins, n = b
    if lo <= 0 <= hi:
        signed = [f"{v:+.{d}f}" if round(v, d) else f"{0:.{d}f}" for v in (mean, lo, hi)]  # 0.0, not -0.0
        return f"no clear difference ({signed[0]}{unit}, 95% range {signed[1]} to {signed[2]}; better on {wins} of {n})"
    lo, hi = sorted((abs(lo), abs(hi)))
    return f"{abs(mean):.{d}f}{unit} {better if mean > 0 else worse} (95% range {lo:.{d}f} to {hi:.{d}f}; better on {wins} of {n})"


def movement_words(which):
    M = Motion(which)
    if not M.ok:
        return ""
    out = ""
    for than, words in (("still", "the picture that does not move"), ("old", "the old system"), ("flat", "recorded motion on the front picture"), ("untrained", "the untrained drawing model")):
        b = M.better("new", than)
        if b:
            out += f"- The new walk against {words}: {said(b)}.\n"
            o = M.better("new", than, k="iou")
            if o:
                out += f"  Overlap with the true frames: {said(o, 'more', 'less', '', 2)}.\n"
            o = M.better("new", than, k="iou", than_k="iou_front") if than == "old" else None
            if o:
                out += f"  That is seen from the side. Each in the view that it draws (the old system from the front): {said(o, 'more', 'less', '', 2)}.\n"
    for m in ("run", "jump"):
        b = [M.better("new", than, m) for than in ("flat", "untrained")]
        if all(b):
            out += f"- {WORDS[m].capitalize()}, against recorded motion on the front picture: {said(b[0], 'closer', 'further')}; against the untrained drawing model: {said(b[1], 'closer', 'further')}.\n"
    b = M.better("old", "still", than_m="like_old")
    if b:
        out += (f"- The old walk against the picture that does not move, both measured the old system's way: {num(M.mean('old', 'walk', 'angle_error'))} and "
                f"{num(M.like_old())} degrees, {said(b)}.")
        if M.mean("old", "walk", "iou_front"):
            out += (f" Seen from the front, where the old system draws, it overlaps the true frames by {num(M.mean('old', 'walk', 'iou_front'), 2)}, "
                    f"the picture that does not move by {num(M.like_old('iou_front'), 2)}.")
        out += "\n"
    if M.legs():
        out += f"- Every character gets its own skeleton: {legs_words(M)}\n"
    f = verdicts() if which == "real" else None
    if f:
        out += (f"- Looked through by eye: {f['keep']} of {f['all']} keep their character and move ({f['right']} look right, {f['flaw']} have a flaw in one part), {f['wrong']} went wrong "
                f"({'[which and why](Report.md#6-where-it-fails)' if IN_DOCUMENT else '`Results/motion/failures.json`'}).\n")
    far = M.alone()
    if len(far) < M.n and far and M.mean("new", "walk", "iou") is not None:
        out += (f"- {M.n - len(far)} of the {M.n} characters have the body of a training character, in other clothes ([sisters.json](turn/sisters.json)). Without them the new walk is "
                f"{num(M.mean('new', 'walk', 'angle_error', far))} degrees off and overlaps the true frames by {num(M.mean('new', 'walk', 'iou', far), 2)}.\n").replace("](turn/", "](Results/turn/" if IN_DOCUMENT else "](turn/")
    return out


def legs_words(M):
    v = 100 * np.array(M.legs())
    truth = "the true ones" if M.which == "synthetic" else "the joints marked in the dataset"
    return (f"the legs take {v[:, 0].min():.0f}% to {v[:, 0].max():.0f}% of the height. Compared with {truth} they are {abs(v[:, 0] - v[:, 1]).mean():.1f} points off on average; "
            f"with one skeleton for everybody it would be {abs(v[:, 1] - v[:, 1].mean()).mean():.1f} points.")


def span(v):
    return f"{min(v)}" if min(v) == max(v) else f"{min(v)} to {max(v)}"


def speed_words():
    """One paragraph on time and memory."""
    a, b = speed(), speed("beside others")
    if not a:
        return "Not measured yet.\n"
    steps = ", ".join(f"{k} {v:.0f}" for k, v in sorted(a["steps_seconds_median"].items(), key=lambda x: -x[1]) if v >= 0.5)
    out = (f"From the picture to {span(a['motions_each'])} motions, {span(a['films_each'])} of them as GIF and MP4, all of them in a sprite sheet and a playable page: "
           f"**{a['seconds_median']:.1f} seconds** (median of {a['pictures']} real drawings, "
           f"{a['card'].replace('NVIDIA GeForce ', '')}, up to {a['card_gb_most']:.1f} GB of the card{', ' + format(a['main_memory_gb_most'], '.0f') + ' GB of main memory' if 'main_memory_gb_most' in a else ''}), after {a['loading_seconds']:.0f} seconds for loading the models once. Seconds per step: {steps}." + (f" Meanwhile: {a['note']}." if a.get("note") else ""))
    if b:
        out += (f"\n\nWith only {b['card_gb_most']:.1f} GB of the card" + (f" ({b['note']})" if b.get("note") else "") + ": "
                + (f"{b['seconds_median']:.0f} seconds for the one drawing that was tried" if b["pictures"] == 1 else f"{b['seconds_median']:.0f} seconds (median of {b['pictures']} drawings" + (f"; a first trial with one drawing took {b['first_trial']['seconds']:.0f}" if "first_trial" in b else "") + ")")
                + f", with {b['main_memory_gb_most']:.0f} GB of main memory.")
    return out + "\n"


def turn_value(method, view, key, which="synthetic"):
    d = load(f"turn/{which}_test.json")
    return d["methods"][method][view][key] if d and method in d["methods"] else None


def turn_each(method, view, i, only=None):
    """i: 0 overlap, 1 LPIPS, 2 joints in place."""
    d = load("turn/synthetic_test.json")
    return [v[i] for n, v in d["methods"][method][view]["each"].items() if only is None or n in only] if d and method in d["methods"] else []


def turning_words():
    """The gain of the training, character by character, and the same without the sisters of training characters."""
    a, b = turn_each("untrained", "side", 0), turn_each("ours", "side", 0)
    if not (a and b):
        return ""
    d = np.array(b) - a
    out = f"- Our training against none, on the same characters: overlap {said((d.mean(), *spread(d), int((d > 0).sum()), len(d)), 'higher', 'lower', '', 2)}.\n"
    s = load("turn/sisters.json")
    if s:
        far = [n for n in load("turn/synthetic_test.json")["methods"]["ours"]["side"]["each"] if n not in s["with_a_sister"]]
        out += (f"- {len(d) - len(far)} of the {len(d)} characters have the body of a training character, in other clothes. On the other {len(far)}: overlap "
                f"{np.mean(turn_each('ours', 'side', 0, far)):.2f} after our training, {np.mean(turn_each('untrained', 'side', 0, far)):.2f} without it.\n")
    return out


def turning_synthetic(view="side"):
    d = load("turn/synthetic_test.json")
    if not d:
        return "Not measured yet.\n"
    rows = [[TURN[m] if view == "side" else TURN[m].replace("side view", "front view"), with_range(turn_each(m, view, 0), 3), with_range(turn_each(m, view, 1), 3), pct(np.mean(turn_each(m, view, 2)), 1)] for m in d["methods"]]
    return table([f"{d['characters']} 3D characters", "Overlap with the true silhouette (IoU) ↑", "Difference in look (LPIPS) ↓", "Joints in the right place (PCK@0.1) ↑"], rows)


def turning_real_words():
    """Is the gain on real drawings clear? The same drawings with and without our training."""
    d = load("turn/real_test.json")
    if not d or not {"untrained", "ours"} <= set(d["methods"]):
        return ""
    a, b = (d["methods"][m]["side"]["each"] for m in ("untrained", "ours"))
    gain = lambda f: (lambda x: (x.mean(), *spread(x), int((x > 0).sum()), len(x)))(100 * np.array([f(b[n]) - f(a[n]) for n in a], float))
    out = f"- Our training against none, on the same drawings: joints {said(gain(lambda x: x[0]), 'higher', 'lower', ' points')}.\n"
    for k, words in ((1, "first of all"), (3, "among the first three")):
        n = [sum(x[1] <= k for x in m.values()) for m in (a, b)]
        mean, lo, hi, *_ = gain(lambda x, k=k: x[1] <= k)
        out += f"- Recognised {words}: {n[1]} drawings instead of {n[0]}, " + ("not a clear difference" if lo <= 0 <= hi else "a clear difference") + f" (95% range {lo:+.0f} to {hi:+.0f} points).\n"
    return out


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
                     f"our rule without training: {p['rule_without_training_front']['mean_iou']:.2f} / {p['rule_without_training_side']['mean_iou']:.2f}", f"`parts/{f.name}`"])
    c = load("motion/choice.json")
    if c:
        rows.append([f"Kind of character recognised, {c['pictures']} generated pictures", "right", f"{100 * c['right']:.1f}%", f"always the same answer: {100 * c['always_the_same_answer']:.1f}%", "`motion/choice.json`"])
    if c := (load("motion/choice_real.json") or {}).get("all"):
        rows.append([f"Kind of character recognised, {c['drawings']} real drawings", "right (kinds that fit, written down by eye)", f"{100 * c['right'] / c['drawings']:.1f}%",
                     f"always the same answer: {100 * c['always_the_same_answer'] / c['drawings']:.1f}%", "`motion/choice_real.json`"])
    v = load("motion/votes.json")
    for k in ("real", "synthetic") if v else ():
        if v[k]["votes"]:
            rng = f"95% range {100 * v[k]['range_95'][0]:.0f} to {100 * v[k]['range_95'][1]:.0f}%" if v[k]["range_95"] else "too few voters for a range"
            rows.append([f"Blind vote, {k} pictures, {v['voters']} voters, {v[k]['votes']} votes", "chose the new walk", f"{100 * (v[k]['new_share_of_decided'] or 0):.0f}%",
                         f"{rng}; no difference: {v[k]['no_difference']}", "`motion/votes.json`"])
    return table(["What", "Measure", "Ours", "Compared with", "File in `Results`"], rows)


def verdicts():
    """The judgement by eye of every real test drawing, counted: Results/motion/failures.json."""
    f = load("motion/failures.json")
    if not f:
        return None
    by = {k: [n for n, v in f["looked_at"].items() if v["verdict"] == w] for k, w in (("right", "right"), ("flaw", "flaw in one part"), ("wrong", "wrong"))}
    return {"names": by, "all": len(f["looked_at"]), **{k: len(v) for k, v in by.items()}, "keep": len(by["right"]) + len(by["flaw"]), "cut": len(set(f["cut_out_lost_a_part"]) & set(by["wrong"])),
            "warned": len(set(f["warned"]) & set(by["wrong"])), "warned_rest": len(set(f["warned"]) - set(by["wrong"])), "scrap": len(f["foreign_scrap_moves_along"])}


def verdict_words():
    f = verdicts()
    return (f"{f['keep']} of the {f['all']} real drawings keep their character and move: {f['right']} look right, {f['flaw']} have a flaw in one part. {f['wrong']} went wrong. "
            f"In {f['cut']} of the {f['wrong']} the cut-out had lost a part of the character. The program itself warned about {f['warned']} of the {f['wrong']}. "
            "Judged by the AI assistant that helped to build the system, not by people and not blind.")


def eye_and_measure():
    """Do the degrees agree with the eye? The new walk, averaged over the drawings with the same verdict."""
    M, f = Motion("real"), verdicts()
    if not (M.ok and M.has("new")):
        return ""
    each = {n: M.value(c, "new", "walk", "angle_error") for n, c in M.chars.items()}
    right, flaw, wrong = (float(np.mean([each[n] for n in f["names"][k]])) for k in ("right", "flaw", "wrong"))
    best = min(f["names"]["wrong"], key=each.get)
    place = 1 + sum(v < each[best] for v in each.values())
    return (("On average the measured degrees go with the eye" if right < flaw < wrong else "The degrees and the eye do not always agree")
            + f": the new walk is {num(right)} degrees away from the recorded person on the drawings that look right, {num(flaw)} on those with a flaw in one part and {num(wrong)} on those that went wrong. "
            f"For a single drawing the degrees say little: one that went wrong ({best}) is {num(each[best])} degrees off, place {place} of {len(each)}. They see how a figure moves, not whether it is still the same character.\n\n")


def failures():
    """What went wrong on the test pictures."""
    f, v = load("motion/failures.json"), verdicts()
    if not f:
        return "Not looked through yet.\n"
    r, first = f["rule"], next(iter(f["looks"].values()))
    return (verdict_words() + "\n\n"
            + "All four motions of every drawing were looked at, on white and on a coloured ground, where holes and torn pieces are seen. The rule:\n\n"
            + "".join(f"- **{k.capitalize()}:** {r[k]}.\n" for k in ("right", "flaw in one part", "went wrong"))
            + f"\nThe line between the first two is a matter of strictness: a sharp eye finds something small in nearly every result. In {v['scrap']} of the {v['flaw']} with a flaw a scrap of the page moves along "
            f"(its shadow, a strip of paper, a loose line); who calls these wrong too gets {v['wrong'] + v['scrap']} of {v['all']}. "
            f"This is a second, stricter look, made after an independent check of our texts. The first one had counted {first['right']} right, {first['flaw in one part']} with a flaw and {first['wrong']} wrong. "
            "The verdict on every drawing, with its reason, is in `Results/motion/failures.json`. A blind vote by people is prepared (`Code/eval/vote.py`) but not done yet.\n\n"
            + f"{v['cut']} of the {v['wrong']} went wrong in the cut-out. Of the others, three do not show a standing figure with arms and legs (a cup with loose hands, hair far bigger than its figure, a shape without limbs), "
            "on one page of an exercise book the ruled lines were taken for the drawing, in one faint pencil drawing the legs could not be told from the body, and one dinosaur got a second tail. "
            f"The warning (mean certainty of the joints below 0.5) also came for {v['warned_rest']} of the other {v['all'] - v['wrong']}. Of the {f['synthetic']['looked_at']} 3D characters {len(f['synthetic']['went_wrong']) if len(f['synthetic']['went_wrong']) > 1 else 'one'} went wrong by the same rule: "
            f"{next(iter(f['synthetic']['went_wrong'].values()))}. The most visible flaw of the others is that stiff bodies, such as a coffee cup, bend in the crouch before a jump.\n\n"
            + eye_and_measure() + table(["What is seen", "Why"], [[i["what"], i["why"]] for i in f["items"]]))


HOW = ("How to read the table.\n\n"
       "- **Degrees away from the recorded person:** the directions of upper arms, forearms, thighs, shins and trunk in the finished frames against the recording, averaged over 12 moments of the motion. "
       "From the side, left and right limbs may be exchanged, because the joint finder mixes them up there.\n"
       "- **Who is given what.** The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the "
       "character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift; for the degrees the better view counts.\n"
       "- **Degrees apart:** the same measure between two motions of one character, at the time shift where they are most alike.\n"
       "- **Overlap and LPIPS** are with frames seen from the side (waving: from the front) for every system, after both were brought to the same height and floor.\n"
       "- **True frames** are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.")


def pages() -> str:
    t = "# Results\n\nWritten by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.\n"
    t += "Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.\n\n"
    for which, title in (("real", "Finished animations, real drawings"), ("synthetic", "Finished animations, 3D characters that no training saw")):
        if Motion(which).ok:
            t += f"## {title}\n\n{movement(which)}\n{movement_words(which)}\nSource: `Results/motion/{which}.json`\n\n"
    t += HOW + "\n\n"
    if load("turn/synthetic_test.json"):
        t += f"## The side view, 3D characters\n\n{turning_synthetic()}\n{turning_words()}\nThe front view with free arms:\n\n{turning_synthetic('front')}\nSource: `Results/turn/synthetic_test.json`\n\n"
    if load("turn/real_test.json"):
        t += (f"## The side view, real drawings\n\nNobody knows the true side view of a drawing, so two other questions were asked: is the pose the one that was asked for, and is it still the same character?\n\n"
              f"{turning_real()}\n{turning_real_words()}\nFinding the original by guessing: {pct(load('turn/real_test.json')['guessing'], 1)}. Source: `Results/turn/real_test.json`\n\n")
    h = load("turn/heldout_loss.json")
    if h:
        t += "## Learning or memorising\n\nThe same pairs and the same noise at every saved step, " + f"{h['pairs']} pairs each.\n\n"
        t += table(["Training steps", *(f"{s:,}" for s in h["steps"])], [["Error on characters never trained on", *h["held_out"]], ["Error on training characters", *h["training"]]])
        t += "\nThe training pairs have the same views, poses and drawing styles as the others, but their characters were reshaped more often: compare each row with its own first number.\n"
        t += "Source: `Results/turn/heldout_loss.json`\n\n"
    return t + f"## The other parts of the chain\n\n{pieces()}\n## Is it luck?\n\n{seed_words()}\nSource: `Results/motion/seeds.json`, `Results/motion/seeds_by_eye.json`, `Results/motion/again.json`\n\n## A missing arm or leg\n\n{limb_words()}\nSource: `Results/motion/limbs.json`\n\n## Time and memory\n\n{speed_words()}"


def seed_verdicts() -> dict:
    """How many of the 40 walks went wrong with every seed, how many with all of them, and how many first failures another seed repaired."""
    f, d = load("motion/failures.json"), load("motion/seeds_by_eye.json")
    if not f or not d:
        return {}
    bad = {"5": {n for n, v in f["looked_at"].items() if v["verdict"] == "wrong"}} | {k: set(v) for k, v in d["went_wrong"].items()}
    return {k: len(v) for k, v in bad.items()} | {"always": len(set.intersection(*bad.values())), "repaired": len(bad["5"] - set.intersection(*bad.values()))}


def seed_words() -> str:
    """Is it luck? The real drawings with other random starts of the drawing model (seeds.py)."""
    d, v, g = load("motion/seeds.json"), seed_verdicts(), load("motion/again.json")
    if not d or len(d["seeds"]) < 2 or not v:
        return "Every result was drawn with one fixed random start (5); others were not measured yet.\n"
    first, *others = (str(s) for s in d["seeds"])
    return (table([f"{d['drawings']} real drawings, walking", f"Seed {first}, used for every other result", *(f"Seed {s}" for s in others)],
                  [["Degrees away from the recorded person ↓", *(num(d["mean"][s]) for s in (first, *others))],
                   ["Went wrong, judged by eye ↓", *(f"{v[s]} of {d['drawings']}" for s in (first, *others))]])
            + f"\n- A single drawing can come out better or worse: {num(d['between_seeds'])} degrees between its best and its worst walk, on average.\n"
            + f"- The same {v['always']} drawings went wrong all three times: there the reason lies in the picture or its cut-out, not in bad luck. Only {v['repaired']} of the {v[first]} first failures came out well enough with another seed (`Results/motion/seeds_by_eye.json`).\n"
            + (f"- The same seed gives nearly the same pictures: of {g['runs']} runs repeated hours later {g['exactly_the_same']} came out exactly the same, the others with at most {100 * g['most']:.1f}% of the pixels changed.\n" if g else ""))


def limb_words() -> str:
    """Characters with a missing arm or leg (limbs.py)."""
    d = load("motion/limbs.json")
    if not d:
        return "Not measured yet.\n"
    rows = []
    for k, what in (("real", "real drawings without arms or without legs"), ("synthetic", "3D characters with one or two limbs taken off")):
        r = d[k]
        rows.append([f"{r['characters']} {what}", *(f"{r[way][key]} of {r['characters']}" for way, key in (("not_told", "limbs_right"), ("told", "limbs_right"), ("told", "keep")))])
    c, s = d["certainty_of_the_joint_finder"], d["synthetic"]
    still, made_up = [e["told"]["still"] for e in d["each"].values() if not e["told"]["limbs_right"]], sum(not e["not_told"]["limbs_right"] for e in d["each"].values())
    return (table(["Judged by eye", "Right number of arms and legs, not told", "Right number of arms and legs, told", "Keeps its character and moves, told"], rows)
            + f"\n- Not told, the drawing model invented the missing arm or leg {made_up} times in {len(d['each'])}. Told, the number was still wrong {len(still)} times: {', '.join(still)}.\n"
            + f"- The drawn side view of the 3D characters overlaps the true one by {num(s['told']['overlap'], 2)} when the program was told what is missing, and by {num(s['not_told']['overlap'], 2)} when it was not.\n"
            + f"- Why the program does not decide it by itself: the joint finder also gives joints for limbs that are not there. It is less sure of them, but the two overlap: "
              f"{c['missing']['lowest']:.2f} to {c['missing']['highest']:.2f} for missing limbs, {c['there']['lowest']:.2f} to {c['there']['highest']:.2f} for the others (1 is certain).\n"
            + "- Judged by the AI assistant, not by people and not blind. Every verdict, with its reason: `Results/motion/limbs.json`.\n")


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
            out[f"{w}.{who}.made"] = f"{M.made(who)} of {M.n}"
        out[f"{w}.still.old_way"] = num(M.like_old())
        if M.mean("old", "walk", "iou_front") is not None:
            out[f"{w}.old.walk.iou_front"] = num(M.mean("old", "walk", "iou_front"), 2)
        if M.legs():
            v = 100 * np.array(M.legs())
            out[f"{w}.legs.low"], out[f"{w}.legs.high"] = f"{v[:, 0].min():.0f}%", f"{v[:, 0].max():.0f}%"
            out[f"{w}.legs"], out[f"{w}.legs.off"] = f"{v[:, 0].min():.0f}% to {v[:, 0].max():.0f}%", f"{abs(v[:, 0] - v[:, 1]).mean():.1f}"
            out[f"{w}.legs.same"] = f"{abs(v[:, 1] - v[:, 1].mean()).mean():.1f}"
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
            out[f"{k}.seconds"], out[f"{k}.gb"], out[f"{k}.loading"] = (f"{speed(way)['seconds_median']:.1f}", f"{speed(way)['card_gb_most']:.1f}", f"{speed(way)['loading_seconds']:.0f}")
    c, q = load("motion/choice.json"), load("turn/side_rule.json")
    if r := load("turn/rounding.json"):
        out["rounding.lost"], out["rounding.kept_16"] = f"{100 * (1 - r['kept_8_bit']):.0f}%", f"{100 * r['kept_16_bit']:.0f}%"
    if t := load("turn/training.json"):
        out["training.hours"], out["training.16"], out["training.8"] = f"{t['hours']:.1f}", f"{t['steps_with_16_bit_weights']:,}", f"{t['steps'] - t['steps_with_16_bit_weights']:,}"
    if c:
        out["choice.right"], out["choice.same"], out["choice.pictures"] = pct(c["right"]), pct(c["always_the_same_answer"]), str(c["pictures"])
    if q:
        e = [v for v in q["held_out"]["median_error_percent_of_height"].values()]
        out["side_rule.low"], out["side_rule.high"], out["side_rule.pairs"] = f"{min(e):.1f}%", f"{max(e):.1f}%", f"{q['fitted_on']:,}"
    if d := load("motion/choice_real.json"):
        for k, name in (("all", ""), ("others", "special_"), ("people", "people_")):
            out |= {f"choice_real.{name}right": str(d[k]["right"]), f"choice_real.{name}same": str(d[k]["always_the_same_answer"]), f"choice_real.{name}all": str(d[k]["drawings"])}
    if g := load("motion/again.json"):
        out |= {"again.runs": str(g["runs"]), "again.same": str(g["exactly_the_same"]), "again.most": f"{100 * g['most']:.1f}%"}
    if d := load("motion/seeds.json"):
        out |= {f"seeds.{k}": num(x) for k, x in d["mean"].items()} | {"seeds.between": num(d["between_seeds"])} | {f"seeds.wrong.{k}": str(x) for k, x in seed_verdicts().items()}
    if d := load("motion/limbs.json"):
        for k in ("real", "synthetic"):
            out[f"limbs.{k}.all"] = str(d[k]["characters"])
            out |= {f"limbs.{k}.{way}.{key}": str(d[k][way][key]) for way in ("told", "not_told") for key in ("limbs_right", "keep")}
    f = load("motion/failures.json")
    if f:
        v = verdicts()
        out["failures"] = verdict_words()
        out |= {f"failures.{k}": str(v[k]) for k in ("keep", "right", "flaw", "wrong", "all", "cut", "warned", "warned_rest", "scrap")}
    return out


def fill(path: pathlib.Path):
    """Put the current tables and numbers between the marks of a document."""
    global IN_DOCUMENT
    if not path.exists():
        return
    s, IN_DOCUMENT = path.read_text(encoding="utf-8"), True
    tables = {"motion-real": lambda: movement("real") + "\n" + movement_words("real"), "motion-synthetic": lambda: movement("synthetic") + "\n" + movement_words("synthetic"),
              "turn-synthetic": lambda: turning_synthetic() + "\n" + turning_words(), "how": lambda: HOW + "\n", "turn-real": lambda: turning_real() + "\n" + turning_real_words(), "pieces": pieces, "failures": failures, "speed": speed_words, "seeds": seed_words, "limbs": limb_words}
    s = re.sub(r"(<!-- table:([\w-]+) -->\n).*?(<!-- end -->)", lambda m: m.group(1) + "\n" + tables[m.group(2)]() + "\n" + m.group(3) if m.group(2) in tables else m.group(0), s, flags=re.S)
    v = values()
    s = re.sub(r"(<!-- n:([\w.-]+) -->).*?(<!-- end -->)", lambda m: m.group(1) + v.get(m.group(2), "not measured yet") + m.group(3), s, flags=re.S)
    path.write_text(s, encoding="utf-8")
    IN_DOCUMENT = False


def main():
    t = pages()
    (R / "comparison.md").write_text(t, encoding="utf-8")
    for f in ("README.md", "Report.md", "Explained.md", "Project Notes/explained_final_he.html", "Project Notes/presentation_guide_final_he.html"):
        fill(ROOT / f)
    print("written: Results/comparison.md")


if __name__ == "__main__":
    main()
