"""Collect the saved results in one page: Results/comparison.md. No number is typed by hand here.

  python Code/eval/report.py
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
R = ROOT / "Results"
WORDS = {"walk": "walking", "run": "running", "jump": "jumping", "wave": "waving"}


def load(name):
    f = R / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def spread(v, n=4000):
    """95% range of the mean over resampled characters."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(0)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def num(x, d=1):
    return "-" if x is None else f"{x:.{d}f}"


def movement(which, title):
    d = load(f"motion/{which}.json")
    if d is None:
        return ""
    rows, chars, s = [], d["characters"], d["summary"]
    get = lambda who, m, k: [c[who][m][k] for c in chars.values() if m in c.get(who, {}) and k in c[who][m]]
    mean = lambda who, m, k: float(np.mean(v)) if (v := get(who, m, k)) else None
    n, true, no = len(chars), bool(s["true"]["characters"]), "cannot do it"
    row = lambda text, old, new, flat, perfect="-": rows.append([text, old, new, flat] + ([perfect] if true else []))
    row("Characters that gave an animation", *(f"{n - s[w]['failed']} of {n}" for w in ("old", "new", "flat")))
    many = f"{sum(f != 'info' for f in np.load(ROOT / 'Code/motion/motions.npz').files)}, recorded from people"
    row("Motions it can make from one picture", "1, the same formula for everyone", many, many)
    old = [min(a, b) for a, b in zip(get("old", "walk", "angle_error_side"), get("old", "walk", "angle_error_front"))]
    for m, v in (("walk", "side"), ("run", "side"), ("jump", "side"), ("wave", "front")):
        k = f"angle_error_{v}"
        row(f"{WORDS[m].capitalize()}: difference from the recorded person, degrees", num(np.mean(old)) if m == "walk" else no, num(mean("new", m, k)), num(mean("flat", m, k)), num(mean("true", m, k)))
    row("How much the limbs move while walking (the person = 1)", *(num(mean(w, "walk", "movement"), 2) for w in ("old", "new", "flat")), "1.00")
    if true:
        for m in WORDS:
            row(f"{WORDS[m].capitalize()}: overlap with the true frames (1 = the same)", num(mean("old", m, "iou"), 2) if m == "walk" else no, num(mean("new", m, "iou"), 2), num(mean("flat", m, "iou"), 2), "1.00")
        row("Walking: how different it looks from the true frames (LPIPS, 0 = the same)", *(num(mean(w, "walk", "lpips"), 3) for w in ("old", "new", "flat")), "0.000")
    for m in ("run", "jump"):
        v = [np.mean([c[w]["two_motions"][f"walk/{m}"] for c in chars.values() if "two_motions" in c[w]] or [np.nan]) for w in ("new", "flat")]
        row(f"Same character, walking against {WORDS[m]}: difference, degrees", "0, it has one motion", num(v[0]), num(v[1]))
    out = f"## {title}\n\n" + table(["", "Old system", "New system", "New system without the side view"] + (["Perfect frames"] if true else []), rows)
    pairs = [(min(c["old"]["walk"]["angle_error_side"], c["old"]["walk"]["angle_error_front"]), c["new"]["walk"]["angle_error_side"])
             for c in chars.values() if "walk" in c["old"] and "walk" in c["new"]]
    if pairs:
        diff = np.array([a - b for a, b in pairs])
        lo, hi = spread(diff)
        out += (f"\nOn the same {len(pairs)} characters the new walk is {diff.mean():.1f} degrees closer to the recorded person than the old one "
                f"(95% range over characters: {lo:.1f} to {hi:.1f}); it is closer on {int((diff > 0).sum())} of {len(pairs)}.\n")
    out += "\nThe old walk was compared with the recording from the side and from the front, and the better of the two was counted for each character.\n"
    if true:
        out += "\"Perfect frames\" are drawings of the 3D character itself in the recorded motion: what is left there is the error of the joint finder, not of a system.\n"
    legs = [c["new"]["lengths"] for c in chars.values() if "lengths" in c["new"]]
    if legs:
        part = [np.mean([(v[f"{q}_knee"] + v[f"{q}_ank"]) for q in "lr"]) for v in legs]
        out += f"Every character gets its own skeleton: the legs are between {100 * min(part):.0f}% and {100 * max(part):.0f}% of the body height.\n"
    return out + f"\nSource: `Results/motion/{which}.json`\n\n"


def turning():
    out, d = "", load("turn/synthetic_test.json")
    names = {"front picture left as it is": "Front picture left as it is (old system)", "untrained": "FLUX.2 [klein] without our training",
             "ours": "FLUX.2 [klein] with our training", "true picture (upper limit of the joint finder)": "The true side view"}
    if d:
        rows = [[names[m], num(v["side"]["silhouette_iou"], 3), num(v["side"]["lpips"], 3), num(100 * v["side"]["pck@0.1"]) + "%"] for m, v in d["methods"].items()]
        out += f"## Front to side, {d['characters']} 3D characters that no training saw\n\n" + table(["", "Overlap with the true silhouette (IoU)", "How different it looks (LPIPS)", "Joints in the right place"], rows)
        out += "\nSource: `Results/turn/synthetic_test.json`\n\n"
    d = load("turn/real_test.json")
    if d:
        rows = [[names[m], num(100 * v["side"]["pose_pck@0.1"]) + "%", num(100 * v["side"]["own_picture_found_first"]) + "%", num(100 * v["side"]["own_picture_in_first_3"]) + "%"] for m, v in d["methods"].items()]
        out += f"## Front to side, {d['drawings']} real drawings\n\nNobody knows the true side view of a drawing, so two other questions were asked.\n\n"
        out += table(["", "Joints where the skeleton asked for them", "Its own original found first among all", "among the first three"], rows)
        out += f"\nFinding the original by guessing: {100 * d['guessing']:.1f}%. Source: `Results/turn/real_test.json`\n\n"
    return out


def rest():
    out = "## Parts of the chain\n\n"
    rows, m = [], load("pose_eval/metrics.json")
    if m:
        a = m["results"]["amateur"]
        rows.append([f"Joints found, {m['sizes']['amateur']:,} real drawings", "PCK@0.1", f"{100 * a['real + synthetic']['pck@0.1']:.1f}%", f"untrained {100 * a['vitpose-b zero-shot']['pck@0.1']:.1f}%", "`pose_eval/metrics.json`"])
    j = load("turn/joints_synthetic.json")
    if j:
        rows.append([f"Joints found, {j['characters']} 3D characters", "PCK@0.1", f"{100 * j['pck@0.1']:.1f}%", "", "`turn/joints_synthetic.json`"])
    for f in sorted((R / "parts").glob("*.json")) if (R / "parts").exists() else []:
        p = json.loads(f.read_text())
        rows.append([f"Body parts, {p['pictures']} pictures of 3D characters (front / side)", "mean IoU of 12 parts", f"{p['network_front']['mean_iou']:.2f} / {p['network_side']['mean_iou']:.2f}",
                     f"rule without training {p['rule_without_training_front']['mean_iou']:.2f} / {p['rule_without_training_side']['mean_iou']:.2f}", f"`parts/{f.name}`"])
    c = load("motion/choice.json")
    if c:
        rows.append([f"Kind of character recognised, {c['pictures']} generated pictures", "right", f"{100 * c['right']:.1f}%", f"guessing {100 * c['by_guessing']:.1f}%", "`motion/choice.json`"])
    v = load("motion/votes.json")
    if v:
        for k in ("real", "synthetic"):
            if v[k]["votes"]:
                rows.append([f"Blind vote, {k} pictures, {v['voters']} voters, {v[k]['votes']} votes", "chose the new walk", f"{100 * (v[k]['new_share_of_decided'] or 0):.0f}%",
                             f"95% range {100 * v[k]['range_95'][0]:.0f} to {100 * v[k]['range_95'][1]:.0f}%; no difference: {v[k]['no_difference']}", "`motion/votes.json`"])
    return out + table(["What", "Measure", "Ours", "Compared with", "File in `Results`"], rows)


def main():
    t = "# Old system against new system\n\nWritten by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.\n\n"
    t += movement("real", "Finished animations, 40 real drawings") + movement("synthetic", "Finished animations, 3D characters that no training saw")
    t += turning() + rest()
    (R / "comparison.md").write_text(t, encoding="utf-8")
    print(t)


if __name__ == "__main__":
    main()
