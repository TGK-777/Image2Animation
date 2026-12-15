"""Figures for the slides and README: visual abstract and pipeline diagram.

  python Code/make_visuals.py
"""
import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "Visuals"


def on_white(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    a = np.where(im[..., 3:4] >= 160, im[..., 3:4], 0) / 255.0
    return (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)[..., ::-1]


def visual_abstract(name="char01_cartoon_adventurer"):
    sheet = cv2.imread(str(ROOT / "Results/walk" / f"{name}_sheet.png"), cv2.IMREAD_UNCHANGED)
    h, w = sheet.shape[0] // 3, sheet.shape[1] // 8
    frames = []
    for i in (3, 6, 15, 18):
        cell = sheet[(i // 8) * h:(i // 8 + 1) * h, (i % 8) * w:(i % 8 + 1) * w]
        a = cell[..., 3:4] / 255.0
        frames.append((cell[..., :3] * a + 255 * (1 - a)).astype(np.uint8)[..., ::-1])
    rig = cv2.imread(str(ROOT / "Results/walk" / f"{name}_rig.png"))[..., ::-1]
    panels = [("1. One image", on_white(ROOT / "Data/smoke_inputs" / f"{name}.png")),
              ("2. Joints, bones, mesh", rig), ("3. Walk cycle (4 of 24 frames)", np.hstack(frames))]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1, 3]})
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "visual_abstract.png", dpi=160)
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, text, colour):
        ax.add_patch(FancyBboxPatch((x, y), 2.35, 1.15, boxstyle="round,pad=0.08", fc=colour, ec="#333333"))
        ax.text(x + 1.175, y + 0.575, text, ha="center", va="center", fontsize=9.5)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "lw": 1.4})

    top = [("Random skeleton\n+ style prompt", "#e8eef7"), ("Stable Diffusion 1.5\n/ DreamShaper\n+ OpenPose ControlNet", "#d9e8d4"),
           ("Labelled synthetic\ncharacters", "#e8eef7"), ("Pose-agreement\nfilter (RTMPose)", "#e8eef7"),
           ("Fine-tune\nViTPose-B\n(Transformer)", "#f6dfc2")]
    bottom = [("Character image\n(background cut\nout by U-2-Net)", "#e8eef7"), ("Joint detection\n(fine-tuned ViTPose)", "#f6dfc2"),
              ("Triangle mesh +\nbiharmonic weights", "#e8eef7"), ("Front-view walk\ncycle", "#e8eef7"),
              ("Animation:\nGIF + sprite sheet", "#e8eef7")]
    for i, (text, colour) in enumerate(top):
        box(0.2 + 2.8 * i, 3.4, text, colour)
        if i:
            arrow(0.2 + 2.8 * i - 0.37, 3.97, 0.2 + 2.8 * i - 0.08, 3.97)
    for i, (text, colour) in enumerate(bottom):
        box(0.2 + 2.8 * i, 0.5, text, colour)
        if i:
            arrow(0.2 + 2.8 * i - 0.37, 1.07, 0.2 + 2.8 * i - 0.08, 1.07)
    arrow(12.5, 3.3, 4.6, 1.75)
    ax.text(0.2, 4.75, "Training (generative data)", fontsize=11, weight="bold")
    ax.text(0.2, 2.0, "Use", fontsize=11, weight="bold")
    fig.savefig(OUT / "pipeline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def results_simple():
    """One clean panel for the talk: PCK@0.1 on the real test drawings, with the 95% range."""
    import json
    real = json.loads((ROOT / "Results/pose_eval/metrics.json").read_text())["results"]["amateur"]
    rows = [("RTMPose-m (CNN), untrained", "rtmpose-m zero-shot", "#9aa3b2"),
            ("ViTPose-B (Transformer), untrained", "vitpose-b zero-shot", "#9aa3b2"),
            ("ViTPose-B + generated A", "synthetic A", "#2563eb"),
            ("ViTPose-B + generated B", "synthetic B", "#2563eb"),
            ("ViTPose-B + generated A+B", "synthetic A+B", "#2563eb"),
            ("ViTPose-B + real drawings", "real drawings", "#ea7a1a"),
            ("ViTPose-B + real + generated", "real + synthetic", "#ea7a1a")]
    fig, ax = plt.subplots(figsize=(12, 4.3))
    for i, (label, key, colour) in enumerate(rows):
        v, (lo, hi) = real[key]["pck@0.1"], real[key]["ci95@0.1"]
        ax.barh(i, v, color=colour, height=0.66, xerr=[[v - lo], [hi - v]], error_kw={"ecolor": "#222222", "lw": 1.2, "capsize": 3})
        ax.text(hi + 0.015, i, f"{100 * v:.1f}%", va="center", fontsize=13, weight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=12)
    ax.set_xlabel("Joints within 10% of the figure's diagonal (PCK@0.1), 1,176 real test drawings", fontsize=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "results_simple.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    visual_abstract()
    pipeline()
    results_simple()
    print("wrote", OUT / "visual_abstract.png", OUT / "pipeline.png", "and", OUT / "results_simple.png")
