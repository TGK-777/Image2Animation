"""Build the interim deck from the result files, so the numbers on the slides are the measured ones.

  python Code/make_slides.py     ->  Slides/Interim/Interim.pptx
"""
import json
import pathlib

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parents[1]
INK, ACCENT, MUTED = RGBColor(0x15, 0x1B, 0x2C), RGBColor(0x25, 0x63, 0xEB), RGBColor(0x55, 0x60, 0x72)

metrics = json.loads((ROOT / "Results/pose_eval/metrics.json").read_text())
eda = json.loads((ROOT / "Results/eda/eda.json").read_text())
filters = {s: json.loads((ROOT / f"Results/eda/filter_{s}.json").read_text()) for s in ("sd15", "dreamshaper")}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def slide(title, kicker=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    if kicker:
        text(s, kicker.upper(), 0.6, 0.25, 12, 0.35, 13, ACCENT, bold=True)
    text(s, title, 0.6, 0.55, 12.1, 0.75, 30, INK, bold=True)
    return s


def text(s, body, x, y, w, h, size=16, colour=INK, bold=False):
    frame = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    for i, line in enumerate(body if isinstance(body, list) else [body]):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.size, p.font.bold = Pt(size), bold
        p.font.color.rgb = colour
        p.space_after = Pt(size * 0.45)


def table(s, rows, x, y, w, widths=None, size=12):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.34 * len(rows)))
    t = shape.table
    for j, share in enumerate(widths or []):
        t.columns[j].width = Emu(int(Inches(w) * share / sum(widths)))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(value)
            for p in cell.text_frame.paragraphs:
                p.font.size, p.font.bold = Pt(size), i == 0


def picture(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    s.shapes.add_picture(str(path), Inches(x + (w - iw * k) / 2), Inches(y), Inches(iw * k), Inches(ih * k))


real = metrics["results"]["amateur"]
zero = real["vitpose-b zero-shot"]
synth_only = {k: v for k, v in real.items() if k.startswith("synthetic")}
best_synth = max(synth_only, key=lambda k: synth_only[k]["pck@0.1"])
pct = lambda v: f"{100 * v:.1f}%"

s = slide("Character image to animated character", "Interim progress")
text(s, "One background-free image of a humanoid character in, a walk animation out.", 0.6, 1.5, 12, 0.5, 20, MUTED)
text(s, "Gilad Kogan, Ofir Buchshtab, George Azrov", 0.6, 2.1, 12, 0.5, 18)
picture(s, ROOT / "Results/walk/all_four.gif", 0.6, 2.8, 12.1, 4.4)

s = slide("The project in one page", "Project review")
table(s, [["Use case", "Game and media creators who need a moving character without hand rigging"],
          ["Input", "One image of a humanoid character without a background"],
          ["Output", "Walk cycle (GIF), transparent sprite sheet, skeleton and mesh"],
          ["ML task", "Find 17 body joints on drawn characters (the step that decides whether the rig is right)"],
          ["Contribution", "Joint labels for free from generative images (diffusion + OpenPose ControlNet); "
                           "we measure how far they take a pose model on real drawings"],
          ["Evaluation", "PCK@0.05 / 0.1 / 0.2 on human-labelled drawings; visual checks of the animation"]],
      0.6, 1.6, 12.1, [1, 4.5], 16)

s = slide("What changed since the proposal, and why", "Project review")
table(s, [["Proposal", "Now", "Reason"],
          ["HRNet-W48 + GCN skeleton", "ViTPose-B, fine-tuned", "Humanoids have a fixed joint list; "
                                                              "a Transformer is also a course requirement"],
          ["10,000 synthetic poses", "Two diffusion models, 2,000 images each",
           "Lets us compare generation strategies; can be scaled up"],
          ["Game sprites with animations", "Amateur Drawings for real labels", "Sprites carry no joint labels"],
          ["U-2-Net background removal", "Alpha channel", "The input is already background-free"],
          ["Walking (view not stated)", "Front-view walk", "A front drawing does not contain the side of the body"]],
      0.6, 1.6, 12.1, [3, 3, 5], 15)

s = slide("From one image to a walk", "Visual abstract")
picture(s, ROOT / "Visuals/visual_abstract.png", 0.4, 1.7, 12.5, 5.2)

s = slide("Pipeline", "Architecture")
picture(s, ROOT / "Visuals/pipeline.png", 0.4, 1.6, 12.5, 5.0)
text(s, "Mesh: Delaunay triangles over the silhouette. Weights: biharmonic, one per bone. "
        "Hats, hands and feet move rigidly.", 0.6, 6.7, 12, 0.5, 14, MUTED)

s = slide("Previous work (1 of 2)", "Related research")
table(s, [["Paper", "Task and method", "Data / metrics", "Reported result", "Limit for us"],
          ["Smith et al., A Method for Animating Children's Drawings of the Human Figure, TOG 2023",
           "Drawing to animation: fine-tuned detector and pose model, as-rigid-as-possible warping",
           "Amateur Drawings (178,166); mAP", "Pose mAP 0.09 to 0.90 with fine-tuning (T1)",
           "Needs real labelled drawings"],
          ["Chen and Zwicker, Transfer Learning for Pose Estimation of Illustrated Characters, WACV 2022",
           "2D keypoints by transfer learning", "AnimeDrawings extended (3200/313/487); OKS, PDJ",
           "OKS@50 0.898; OpenPose 0.492 (T1)", "Anime only; no animation"],
          ["Ju et al., Human-Art, CVPR 2023", "Benchmark; joint training with COCO",
           "50,000 images, 21 keypoints; AP", "ViTPose-H: AP 55.1 cartoon vs 82.3 COCO (T3)",
           "Scenes, not cut-out characters; access by request"]],
      0.5, 1.6, 12.3, [3.2, 2.6, 2.2, 2.2, 1.8], 12)

s = slide("Previous work (2 of 2)", "Related research")
table(s, [["Paper", "Task and method", "Data / metrics", "Reported result", "Limit for us"],
          ["Xu et al., ViTPose, NeurIPS 2022", "Top-down pose with a plain vision Transformer",
           "COCO, AIC, MPII; AP", "ViTPose-B 75.8 AP, COCO val (T9)", "Trained on photos"],
          ["Zhang et al., ControlNet, ICCV 2023", "Spatial control of diffusion with a trainable copy",
           "OpenPose and other conditions; FID, user study", "FID 15.27, segmentation condition (T3)",
           "No pose-accuracy metric in the paper's main text"],
          ["Hsieh et al., Sprite Sheet Diffusion, arXiv 2024", "Character + pose sequence to frames",
           "152 action sequences; SSIM, LPIPS", "SSIM 0.655, LPIPS 0.139, unseen characters (T2)",
           "Needs poses as input; loses detail"]],
      0.5, 1.6, 12.3, [3.2, 2.6, 2.2, 2.2, 1.8], 13)

s = slide("Data", "Dataset")
rows = [["Set", "Source", "Images (train / val / test)", "Labels"]]
for name, label, source, how in (
        ("amateur", "Amateur Drawings (slice)", "Meta, CC BY-NC 4.0", "17 joints, annotated by people"),
        ("sd15", "Synthetic A", "Stable Diffusion 1.5 + ControlNet", "17 joints, from the input skeleton"),
        ("dreamshaper", "Synthetic B", "DreamShaper 8 + ControlNet", "17 joints, from the input skeleton")):
    sp = eda[name]["splits"]
    rows.append([label, source, f"{sp.get('train', 0)} / {sp.get('val', 0)} / {sp.get('test', 0)}", how])
table(s, rows, 0.6, 1.5, 12.1, [3, 3.4, 2.6, 3.2], 14)
text(s, [f"Duplicate images: {eda['duplicates']['identical_image_groups']} groups; "
         f"across splits: {eda['duplicates']['groups_spanning_two_splits']}. Missing files: "
         + str(sum(eda[n]["missing_files"] for n in ("amateur", "sd15", "dreamshaper"))) + ".",
         "Synthetic A and B use the same skeletons, prompts and split, so only the image model differs.",
         "Mixamo was dropped: Adobe's terms forbid using it for machine learning."], 0.6, 3.2, 12, 1.4, 15)
picture(s, ROOT / "Results/eda/distributions.png", 0.6, 4.6, 12.1, 2.8)

for name, title in (("sd15", "Synthetic A: Stable Diffusion 1.5"), ("dreamshaper", "Synthetic B: DreamShaper 8"),
                    ("amateur", "Real drawings")):
    s = slide(title, "Examples")
    picture(s, ROOT / f"Results/eda/examples_{name}.jpg", 0.4, 2.0, 12.5, 3.2)
    if name in filters:
        f = filters[name]
        worst = sorted(f["rejection_rate_by"]["style"].items(), key=lambda kv: -kv[1])[:3]
        text(s, [f"Withheld by the model's safety checker: {f['blocked_by_safety_checker']} of {f['generated']}.",
                 f"Mean agreement of an independent detector with the input skeleton: {pct(f['mean_agreement'])}; "
                 f"below the 40% filter: {pct(f['share_below_threshold'])} (dropped from train and val only).",
                 "Hardest styles: " + ", ".join(f"{k} ({pct(v)} dropped)" for k, v in worst) + "."],
             0.6, 5.5, 12, 1.5, 15)

s = slide("Baselines and training setup", "Method")
table(s, [["Model", "Type", "Training"],
          ["RTMPose-m", "CNN, zero-shot", "none (COCO + AIC weights)"],
          ["ViTPose-B", "Transformer, zero-shot", "none (COCO weights)"],
          ["ViTPose-B + synthetic A / B / A+B", "Transformer, fine-tuned", "generated images only"],
          ["ViTPose-B + real drawings", "Transformer, fine-tuned", "real drawings (the reference ceiling)"],
          ["ViTPose-B + real + synthetic", "Transformer, fine-tuned", "real drawings and generated images"]],
      0.6, 1.6, 12.1, [4, 3, 4], 16)
text(s, ["AdamW, one-cycle, head learning rate 2e-4, backbone 2e-5, batch 32, 256x192 crops, mixed precision.",
         "Augmentation: scale, rotation, shift, flip, brightness, grey. Every run: about 1,890 training steps.",
         "Checkpoint choice uses validation data of the run's own kind: synthetic-only runs never see a real label."],
     0.6, 4.2, 12, 2, 15)

s = slide("Results on real drawings", f"{metrics['sizes']['amateur']} test images")
names = list(real)
table(s, [["Model", "PCK@0.05", "PCK@0.1", "PCK@0.2"]] +
      [[n, pct(real[n]["pck@0.05"]), pct(real[n]["pck@0.1"]), pct(real[n]["pck@0.2"])] for n in names],
      0.6, 1.5, 7.2, [4, 1.3, 1.3, 1.3], 14)
text(s, [f"Off-the-shelf Transformer: {pct(zero['pck@0.1'])} (PCK@0.1).",
         f"Best synthetic-only ({best_synth}): {pct(synth_only[best_synth]['pck@0.1'])}.",
         f"With real labels: {pct(real['real drawings']['pck@0.1'])}."], 8.2, 1.6, 4.6, 3, 18)
picture(s, ROOT / "Results/pose_eval/pck_chart.png", 0.6, 4.2, 12.1, 3.1)

s = slide("Which joints fail", "PCK@0.1 on real drawings")
groups = list(zero["by_joint"])
table(s, [["Model"] + [g.replace("_", " / ") for g in groups]] +
      [[n] + [pct(real[n]["by_joint"][g]) for g in groups] for n in names], 0.6, 1.6, 12.1, [4, 2, 2, 2, 2], 15)
other = [t for t in metrics["results"] if t != "amateur"]
if other:
    rows = [["Model"] + [t.replace("_", " ") for t in other]]
    rows += [[n] + [pct(metrics["results"][t][n]["pck@0.1"]) for t in other] for n in names]
    text(s, "On held-out generated images (PCK@0.1, labels from the skeleton):", 0.6, 4.2, 12, 0.4, 15, MUTED)
    table(s, rows, 0.6, 4.7, 8, [4] + [2] * len(other), 13)

s = slide("Where it fails", "Error cases (green = label, red = prediction)")
picture(s, ROOT / "Results/pose_eval/errors_amateur.png", 0.4, 1.4, 12.5, 6.0)

s = slide("Errors by cause", "Error analysis")
bad = lambda r: r["share_images_mostly_wrong"]
table(s, [["Cause", "How often", "Impact on the animation", "Fix"],
          ["Whole pose missed (under half the joints)",
           f"zero-shot {pct(bad(zero))}, best synthetic {pct(bad(real[best_synth]))}",
           "Rig unusable", "More styles and body shapes in generation"],
          ["Left and right swapped", f"zero-shot {pct(zero['images_better_if_left_right_swapped'])}, "
           f"best synthetic {pct(real[best_synth]['images_better_if_left_right_swapped'])}",
           "Limbs move with the wrong phase", "Symmetry check before rigging"],
          ["Elbows and wrists", f"{pct(1 - real[best_synth]['by_joint']['elbows_wrists'])} missed (best synthetic)",
           "Arm bends in the wrong place", "More varied arm poses in the skeleton sampler"],
          ["Held props and capes", "3 of our 4 test characters have one", "No layer of its own: moves with the "
           "nearest limb", "Separate prop layer"],
          ["Different joint convention", "drawing-trained model places hips and ankles differently on game art",
           "Shorter or longer legs", "Match training labels to the target domain"]],
      0.6, 1.6, 12.1, [3, 3.4, 2.7, 3], 13)

s = slide("Plan to the final", "Completion plan (owners proposed)")
table(s, [["Scope", "Owner", "Due", "Output", "Risk", "Fallback"],
          ["Check 100 synthetic labels by hand", "George", "18 Dec", "Label error rate", "Slow", "Check 50"],
          ["Hand-label 60 game-art test images", "Gilad", "21 Dec", "Test set in our domain", "Disagreement",
           "Two annotators on 20"],
          ["10,000 images, more styles and poses", "Ofir", "24 Dec", "Larger synthetic set", "GPU time",
           "Stay at 4,000"],
          ["Ablations: filter, amount, styles", "Ofir", "29 Dec", "Ablation table", "No clear effect",
           "Report as a negative result"],
          ["Prop layer, side-view experiment", "Gilad", "4 Jan", "Better animation", "Poor quality",
           "Front view only"],
          ["Final slides, README, repo", "All", "8 Jan", "Submission", "Late results", "Freeze on 4 Jan"]],
      0.5, 1.6, 12.3, [3.4, 1, 0.9, 2.3, 1.7, 2.3], 13)

s = slide("References", "Sources")
text(s, ["Smith, H. J. et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG 42(3). "
         "doi.org/10.1145/3592788",
         "Chen, S., Zwicker, M. (2022). Transfer Learning for Pose Estimation of Illustrated Characters. WACV, 793-802.",
         "Ju, X. et al. (2023). Human-Art: A Versatile Human-Centric Dataset. CVPR, 618-629.",
         "Xu, Y. et al. (2022). ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. NeurIPS.",
         "Zhang, L., Rao, A., Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. "
         "ICCV, 3836-3847.",
         "Hsieh et al. (2024). Sprite Sheet Diffusion. arXiv:2412.03685.",
         "Jiang, T. et al. (2023). RTMPose. arXiv:2303.07399."], 0.6, 1.6, 12.1, 5.5, 15)

out = ROOT / "Slides/Interim"
out.mkdir(parents=True, exist_ok=True)
prs.save(out / "Interim.pptx")
print("saved", out / "Interim.pptx", len(prs.slides), "slides")
