"""Compare pose models on the same test sets.

  python Code/eval/evaluate_pose.py --test amateur=<labels.jsonl> synth=<labels.jsonl> \
         --model ft_sd15=Results/runs/vit_sd15/best --out Results/pose_eval
RTMPose-m (CNN) and ViTPose-base (Transformer), both zero-shot, are always included.
Writes metrics.json, table.md, pck_chart.png and, per test set, errors_<set>.jpg (worst cases) and
typical_<set>.jpg (random cases), each also in a three-model _slide version.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "train"))
import common as C  # noqa: E402

THRESHOLDS = (0.05, 0.1, 0.2)
# Differences worth an error bar (first minus second), and the models shown in the slide-sized figures.
PAIRS = [("synthetic A", "vitpose-b zero-shot"), ("synthetic B", "vitpose-b zero-shot"),
         ("synthetic B", "synthetic A"), ("synthetic A+B", "synthetic B"), ("real + synthetic", "real drawings")]
SHOWN = ("vitpose-b zero-shot", "synthetic B", "real drawings")
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 5), (0, 6)]


def summarise(preds, samples):
    row = {}
    for thr in THRESHOLDS:
        hits, vis = C.pck(preds, samples, thr)
        row[f"pck@{thr}"] = float(hits.sum() / vis.sum())
    hits, vis = C.pck(preds, samples, 0.1)
    row["by_joint"] = {g: float(hits[:, list(i)].sum() / max(vis[:, list(i)].sum(), 1)) for g, i in C.GROUPS.items()}
    names = np.array([s["group"] for s in samples])
    row["by_group"] = {str(g): float(hits[names == g].sum() / max(vis[names == g].sum(), 1)) for g in np.unique(names)}
    per_image = hits.sum(1) / np.maximum(vis.sum(1), 1)
    row["share_images_mostly_wrong"] = float(np.mean(per_image < 0.5))
    swapped = preds[:, C.FLIP]
    sw_hits, _ = C.pck(swapped, samples, 0.1)
    row["images_better_if_left_right_swapped"] = float(np.mean(sw_hits.sum(1) > hits.sum(1) + 3))
    return row, per_image


def bootstrap(preds, samples, thr, other=None, rounds=2000):
    """95% range of PCK (or of the difference to `other`) over resampled test images; same resamples for both."""
    hits, vis = C.pck(preds, samples, thr)
    score = hits.sum(1)
    if other is not None:
        score = score - C.pck(other, samples, thr)[0].sum(1)
    count = vis.sum(1)
    pick = np.random.default_rng(0).integers(0, len(samples), (rounds, len(samples)))
    values = score[pick].sum(1) / count[pick].sum(1)
    return [float(score.sum() / count.sum()), *(float(v) for v in np.percentile(values, [2.5, 97.5]))]


def grid_image(samples, picked, predictions, test, names):
    rows = []
    for name in names:
        row = np.hstack([draw(samples[i], predictions[test, name][0][i]) for i in picked])
        (w, h), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(row, (0, 0), (w + 16, h + 16), (255, 255, 255), -1)
        cv2.putText(row, name, (8, h + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        rows.append(row)
    return np.vstack(rows)


def draw(sample, pred):
    img = cv2.imread(sample["image"])
    for pts, colour in ((sample["keypoints"], (0, 170, 0)), (pred, (0, 0, 230))):
        for a, b in SKELETON:
            if sample["vis"][a] > 0 and sample["vis"][b] > 0:
                cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), colour,
                         max(2, img.shape[0] // 250), cv2.LINE_AA)
    k = 320 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k)
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, 320 - h, 0, 320 - w, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True, help="name=labels.jsonl")
    ap.add_argument("--model", nargs="*", default=[], help="name=checkpoint_dir (fine-tuned ViTPose)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tests = {n: C.load_jsonl(p) for n, p in (x.split("=", 1) for x in a.test)}
    models = {"rtmpose-m zero-shot": None, "vitpose-b zero-shot": C.VITPOSE}
    models.update(dict(x.split("=", 1) for x in a.model))

    results, predictions = {}, {}
    for name, weights in models.items():
        model = C.load_vitpose(weights) if weights else None
        for test, samples in tests.items():
            preds = C.predict_vitpose(model, samples) if weights else C.predict_rtmpose(samples)
            row, per_image = summarise(preds, samples)
            results.setdefault(test, {})[name] = row
            predictions[test, name] = (preds, per_image)
            print(test, name, {k: round(v, 4) for k, v in row.items() if k.startswith("pck")}, flush=True)
        del model

    differences = {}
    for test, samples in tests.items():
        for name in models:
            results[test][name]["ci95@0.1"] = bootstrap(predictions[test, name][0], samples, 0.1)[1:]
        for a_name, b_name in PAIRS:
            if a_name in models and b_name in models:
                differences.setdefault(test, {})[f"{a_name} minus {b_name}"] = {
                    f"pck@{t}": bootstrap(predictions[test, a_name][0], samples, t, predictions[test, b_name][0])
                    for t in THRESHOLDS}
    (out / "metrics.json").write_text(json.dumps({"sizes": {t: len(s) for t, s in tests.items()},
                                                  "results": results, "differences": differences}, indent=1))
    lines = []
    for test, rows in results.items():
        lines += [f"## {test} ({len(tests[test])} images)", "",
                  "| model | PCK@0.05 | PCK@0.1 | PCK@0.2 | " + " | ".join(C.GROUPS) + " |",
                  "|---|" + "---|" * (3 + len(C.GROUPS))]
        for name, r in rows.items():
            cells = [r[f"pck@{t}"] for t in THRESHOLDS] + [r["by_joint"][g] for g in C.GROUPS]
            lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in cells) + " |")
        lines.append("")
        if test in differences:
            lines += ["Differences in percentage points, with the 95% range over resampled test images:", "",
                      "| difference | PCK@0.05 | PCK@0.1 | PCK@0.2 |", "|---|---|---|---|"]
            for pair, row in differences[test].items():
                lines.append(f"| {pair} | " + " | ".join(
                    f"{100 * d:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})" for d, lo, hi in row.values()) + " |")
            lines.append("")
    (out / "table.md").write_text("\n".join(lines), encoding="utf-8")

    fig, axes = plt.subplots(1, len(tests), figsize=(6 * len(tests), 4.5), squeeze=False)
    for ax, (test, rows) in zip(axes[0], results.items()):
        names = list(rows)
        for j, thr in enumerate(THRESHOLDS[:2]):
            ax.bar(np.arange(len(names)) + 0.4 * j, [rows[n][f"pck@{thr}"] for n in names], 0.4, label=f"PCK@{thr}")
        ax.set_xticks(np.arange(len(names)) + 0.2, names, rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(test)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pck_chart.png", dpi=160)

    # Same images for every model (green = label, red = prediction): the worst cases of the zero-shot
    # Transformer, and six random ones that show what a typical result looks like.
    for test, samples in tests.items():
        worst = np.argsort(predictions[test, "vitpose-b zero-shot"][1], kind="stable")[:6]
        typical = np.random.default_rng(0).choice(len(samples), min(6, len(samples)), replace=False)
        for kind, picked in (("errors", worst), ("typical", typical)):
            cv2.imwrite(str(out / f"{kind}_{test}.jpg"),
                        grid_image(samples, picked, predictions, test, list(models)), [cv2.IMWRITE_JPEG_QUALITY, 88])
            shown = [n for n in SHOWN if n in models]
            cv2.imwrite(str(out / f"{kind}_{test}_slide.jpg"),
                        grid_image(samples, picked, predictions, test, shown), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    main()
