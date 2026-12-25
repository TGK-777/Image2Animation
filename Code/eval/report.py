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

    def made(self, who):
        return sum(who in c and "failed" not in c[who] for c in self.chars.values())

    def other(self, who, m):
        """Degrees between walking and motion m of the same character."""
        v = [c[who]["two_motions"][f"walk/{m}"] for c in self.chars.values() if "two_motions" in c.get(who, {})]
        return float(np.mean(v)) if v else None

    def better(self, who, than, m="walk", k="angle_error", than_m=None):
        """How much closer 'who' is than 'than' on the same characters: (mean, low, high, wins, characters)."""
        p = [(a, b) for c in self.chars.values() if (a := self.value(c, than, than_m or m, k)) is not None and (b := self.value(c, who, m, k)) is not None]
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
    b = M.better("old", "still", than_m="like_old")
    if b:
        out += (f"- The old walk against the picture that does not move, both measured the old system's way: {num(M.mean('old', 'walk', 'angle_error'))} and "
                f"{num(M.mean('still', 'like_old', 'angle_error'))} degrees, {said(b)}.")
        if M.mean("old", "walk", "iou_front"):
            out += (f" Seen from the front, where the old system draws, it overlaps the true frames by {num(M.mean('old', 'walk', 'iou_front'), 2)}, "
                    f"the picture that does not move by {num(M.mean('still', 'like_old', 'iou_front'), 2)}.")
        out += "\n"
    if M.legs():
        out += f"- Every character gets its own skeleton: {legs_words(M)}\n"
    far = M.alone()
    if len(far) < M.n and far and M.mean("new", "walk", "iou") is not None:
        out += (f"- {M.n - len(far)} of the {M.n} characters have the body of a training character, in other clothes ([sisters.json](turn/sisters.json)). Without them the new walk is "
                f"{num(M.mean('new', 'walk', 'angle_error', far))} degrees off and overlaps the true frames by {num(M.mean('new', 'walk', 'iou', far), 2)}.\n").replace("](turn/", "](Results/turn/" if IN_DOCUMENT else "](turn/")
    return out


def legs_words(M):
    v = 100 * np.array(M.legs())
    truth = "the true ones" if M.which == "synthetic" else "the joints that people marked"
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
           f"**{a['seconds_median']:.0f} seconds** (median of {a['pictures']} real drawings, "
           f"{a['card'].replace('NVIDIA GeForce ', '')}, up to {a['card_gb_most']:.1f} GB of the card{', ' + format(a['main_memory_gb_most'], '.0f') + ' GB of main memory' if 'main_memory_gb_most' in a else ''}), after {a['loading_seconds']:.0f} seconds for loading the models once. Seconds per step: {steps}." + (f" Meanwhile: {a['note']}." if a.get("note") else ""))
    if b:
        out += f" Beside other programs, with only {b['card_gb_most']:.1f} GB of the card: {b['seconds_median']:.0f} seconds."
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
    v = load("motion/votes.json")
    for k in ("real", "synthetic") if v else ():
        if v[k]["votes"]:
            rng = f"95% range {100 * v[k]['range_95'][0]:.0f} to {100 * v[k]['range_95'][1]:.0f}%" if v[k]["range_95"] else "too few voters for a range"
            rows.append([f"Blind vote, {k} pictures, {v['voters']} voters, {v[k]['votes']} votes", "chose the new walk", f"{100 * (v[k]['new_share_of_decided'] or 0):.0f}%",
                         f"{rng}; no difference: {v[k]['no_difference']}", "`motion/votes.json`"])
    return table(["What", "Measure", "Ours", "Compared with", "File in `Results`"], rows)


def eye_and_measure(f):
    """Do the degrees agree with the eye? The new walk, averaged over the drawings with the same verdict."""
    M, by = Motion("real"), {}
    for n, v in f.get("looked_at", {}).items():
        by.setdefault(v["verdict"], []).append(n)
    if not (M.ok and M.has("new") and len(by) == 3):
        return ""
    v = [M.mean("new", "walk", "angle_error", by[k]) for k in ("right", "flaw in one part", "wrong")]
    right, flaw, wrong = map(num, v)
    return (("The measured degrees agree with the eye. " if v == sorted(v) else "") + f"The new walk is {right} degrees away from the recorded person on the drawings that look right, "
            f"{flaw} on those with a flaw in one part and {wrong} on those that went wrong.\n\n")


def failures():
    """What went wrong on the test pictures, looked through by eye: Results/motion/failures.json."""
    f = load("motion/failures.json")
    if not f:
        return "Not looked through yet.\n"
    return f["count"] + "\n\n" + (f["more"] + "\n\n" if "more" in f else "") + eye_and_measure(f) + table(["What is seen", "Why"], [[i["what"], i["why"]] for i in f["items"]])


HOW = ("How to read the table. The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a "
       "recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording "
       "from the side and from the front, at the best time shift, and the better view counts. Overlap and LPIPS are with frames seen from the side (waving: from the front) for every system. "
       "\"True frames\" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.")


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
              f"{turning_real()}\nFinding the original by guessing: {pct(load('turn/real_test.json')['guessing'], 1)}. Source: `Results/turn/real_test.json`\n\n")
    h = load("turn/heldout_loss.json")
    if h:
        t += "## Learning or memorising\n\nThe same pairs and the same noise at every saved step, " + f"{h['pairs']} pairs each.\n\n"
        t += table(["Training steps", *(f"{s:,}" for s in h["steps"])], [["Error on characters never trained on", *h["held_out"]], ["Error on training characters", *h["training"]]])
        t += "\nThe training pairs have the same views, poses and drawing styles as the others, but their characters were reshaped more often: compare each row with its own first number.\n"
        t += "Source: `Results/turn/heldout_loss.json`\n\n"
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
            out[f"{w}.{who}.made"] = f"{M.made(who)} of {M.n}"
        out[f"{w}.still.old_way"] = num(M.mean("still", "like_old", "angle_error"))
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
            out[f"{k}.seconds"], out[f"{k}.gb"], out[f"{k}.loading"] = (f"{speed(way)['seconds_median']:.0f}", f"{speed(way)['card_gb_most']:.1f}", f"{speed(way)['loading_seconds']:.0f}")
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
    f = load("motion/failures.json")
    if f:
        out["failures"], out["failures_he"] = f["count"], f.get("count_he", "")
    return out


def fill(path: pathlib.Path):
    """Put the current tables and numbers between the marks of a document."""
    global IN_DOCUMENT
    if not path.exists():
        return
    s, IN_DOCUMENT = path.read_text(encoding="utf-8"), True
    tables = {"motion-real": lambda: movement("real") + "\n" + movement_words("real"), "motion-synthetic": lambda: movement("synthetic") + "\n" + movement_words("synthetic"),
              "turn-synthetic": lambda: turning_synthetic() + "\n" + turning_words(), "how": lambda: HOW + "\n", "turn-real": turning_real, "pieces": pieces, "failures": failures, "speed": speed_words}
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
