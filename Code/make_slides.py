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


def note(s, words):
    s.notes_slide.notes_text_frame.text = words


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


def table(s, rows, x, y, w, widths=None, size=12, row=0.34):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row * len(rows)))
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
note(s, "We turn one picture of a character into a walk animation. These four were each made from a single image.")

s = slide("The project in one page", "Project review")
table(s, [["Use case", "Game and media creators who need a moving character without hand rigging"],
          ["Input", "One image of a humanoid character without a background"],
          ["Output", "Walk cycle (GIF), transparent sprite sheet, skeleton and mesh"],
          ["ML task", "Find 17 body joints on drawn characters (the step that decides whether the rig is right)"],
          ["Contribution", "Joint labels for free from generative images (diffusion + OpenPose ControlNet); "
                           "we measure how far they take a pose model on real drawings"],
          ["Evaluation", "PCK@0.05 / 0.1 / 0.2 on human-labelled drawings; visual checks of the animation"]],
      0.6, 1.6, 12.1, [1, 4.5], 16)
note(s, "The step that decides whether the animation looks right is finding the joints. A wrong elbow bends the "
        "arm in the wrong place. So that is the model we train and measure.")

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
note(s, "Every change has a reason: course requirements, missing labels in sprite data, or something a single "
        "front drawing cannot give us.")

s = slide("From one image to a walk", "Visual abstract")
picture(s, ROOT / "Visuals/visual_abstract.png", 0.4, 1.7, 12.5, 5.2)
note(s, "Left: the only input. Middle: the joints the model found, the bones and the triangle mesh. Right: frames "
        "of the walk. The mesh bends with the bones, so the original art is kept.")

s = slide("Pipeline", "Architecture")
picture(s, ROOT / "Visuals/pipeline.png", 0.4, 1.6, 12.5, 5.0)
text(s, "Mesh: Delaunay triangles over the silhouette. Weights: biharmonic, one per bone. "
        "Hats, hands and feet move rigidly.", 0.6, 6.7, 12, 0.5, 14, MUTED)
note(s, "Top row is how we make training data without anyone labelling it: we draw a random skeleton, the "
        "diffusion model draws a character on it, so the joint positions are already known.")

s = slide("Previous work (1 of 2)", "Related research")
table(s, [["Paper", "Task and method", "Data / metrics", "Reported result", "Limit, and relation to us"],
          ["Smith et al., A Method for Animating Children's Drawings of the Human Figure, TOG 2023",
           "Drawing to animation: fine-tuned detector and pose model, as-rigid-as-possible warping",
           "Amateur Drawings (178,166); mAP", "Pose mAP 0.09 to 0.90 with fine-tuning (T1)",
           "Needs real labels. We test generated ones, on their data"],
          ["Chen and Zwicker, Transfer Learning for Pose Estimation of Illustrated Characters, WACV 2022",
           "2D keypoints by transfer learning", "AnimeDrawings extended (3200/313/487); OKS, PDJ",
           "OKS@50 0.898; OpenPose 0.492 (T1)", "Anime only, no animation. Closest transfer method"],
          ["Ju et al., Human-Art, CVPR 2023", "Benchmark; joint training with COCO",
           "50,000 images, 21 keypoints; AP", "ViTPose-H: AP 55.1 cartoon vs 82.3 COCO (T3)",
           "Access by request. Shows the domain gap we attack"]],
      0.5, 1.6, 12.3, [3.2, 2.6, 2.2, 2.2, 1.8], 12)
note(s, "Smith et al. is the closest work: they showed that fine-tuning on real drawings helps enormously. Our "
        "question is how much of that gain we can get without real labels.")

s = slide("Previous work (2 of 2)", "Related research")
table(s, [["Paper", "Task and method", "Data / metrics", "Reported result", "Limit, and relation to us"],
          ["Xu et al., ViTPose, NeurIPS 2022", "Top-down pose with a plain vision Transformer",
           "COCO, AIC, MPII; AP", "ViTPose-B 75.8 AP, COCO val (T9)", "Trained on photos. Our model and baseline"],
          ["Zhang et al., ControlNet, ICCV 2023", "Spatial control of diffusion with a trainable copy",
           "OpenPose and other conditions; FID, user study", "FID 15.27, segmentation condition (T3)",
           "No pose metric in the main text. We measure agreement"],
          ["Hsieh et al., Sprite Sheet Diffusion, arXiv 2024", "Character + pose sequence to frames",
           "152 action sequences; SSIM, LPIPS", "SSIM 0.655, LPIPS 0.139, unseen characters (T2)",
           "Needs poses, loses detail. Why we rig the original art"]],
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
note(s, "Real drawings have human labels and are the exam. The two synthetic sets differ only in the image "
        "model, so any difference between them comes from that model.")

for name, title in (("sd15", "Synthetic A: Stable Diffusion 1.5"), ("dreamshaper", "Synthetic B: DreamShaper 8"),
                    ("amateur", "Real drawings")):
    s = slide(title, "Examples")
    picture(s, ROOT / f"Results/eda/examples_{name}.jpg", 0.4, 1.5, 12.5, 4.0)
    if name in filters:
        f = filters[name]
        worst = sorted(f["rejection_rate_by"]["style"].items(), key=lambda kv: -kv[1])[:3]
        text(s, [f"Withheld by the model's safety checker: {f['blocked_by_safety_checker']} of {f['generated']}.",
                 f"Mean agreement of an independent detector with the input skeleton: {pct(f['mean_agreement'])}; "
                 f"below the 40% filter: {pct(f['share_below_threshold'])} (dropped from train and val only).",
                 "Hardest styles: " + ", ".join(f"{k} ({pct(v)} dropped)" for k, v in worst) + "."],
             0.6, 5.75, 12, 1.5, 15)
        note(s, "Random samples, not hand-picked. The backgrounds are not always plain, and some characters do "
                "not match the prompt exactly; the joints still follow the skeleton in most images.")
    else:
        note(s, "Random samples of the real test and training drawings. Many are very far from a human body.")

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
note(s, "Two baselines without any training, one CNN and one Transformer. Then the same Transformer trained on "
        "different data, with the same number of steps, so only the data changes.")

s = slide("Results on real drawings", f"{metrics['sizes']['amateur']} test images")
names = list(real)
span = lambda r: f"{100 * r['ci95@0.1'][0]:.1f} to {100 * r['ci95@0.1'][1]:.1f}"
table(s, [["Model", "PCK@0.05", "PCK@0.1", "95% range (0.1)", "PCK@0.2"]] +
      [[n, pct(real[n]["pck@0.05"]), pct(real[n]["pck@0.1"]), span(real[n]), pct(real[n]["pck@0.2"])] for n in names],
      0.6, 1.5, 12.1, [4, 1.3, 1.3, 1.8, 1.3], 13)
picture(s, ROOT / "Results/pose_eval/pck_chart.png", 0.6, 4.4, 12.1, 2.95)
note(s, "PCK@0.1 means: the share of joints that landed within 10% of the figure's diagonal from where a person "
        "put them. Compare each trained model with the untrained Transformer.")

diff = metrics["differences"]
thresholds = ("pck@0.05", "pck@0.1", "pck@0.2")
ranged = lambda d: f"{100 * d[0]:+.1f}  ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
ceiling = real["real drawings"]
recovered = [(real[best_synth][t] - zero[t]) / (ceiling[t] - zero[t]) for t in thresholds]
rows = [["Comparison on real drawings (percentage points, 95% range)", "PCK@0.05", "PCK@0.1", "PCK@0.2"]]
for label, pair in ((f"Generated data only ({best_synth}) vs untrained", f"{best_synth} minus vitpose-b zero-shot"),
                    ("DreamShaper (B) vs Stable Diffusion 1.5 (A)", "synthetic B minus synthetic A"),
                    ("A+B vs B alone", "synthetic A+B minus synthetic B"),
                    ("Real + generated vs real only", "real + synthetic minus real drawings")):
    rows.append([label] + [ranged(diff["amateur"][pair][t]) for t in thresholds])
rows.insert(2, ["Share of the real-label gain recovered"] + [f"{100 * v:.0f}%" for v in recovered])
s = slide("What generated data is worth", "The research question")
table(s, rows, 0.6, 1.5, 12.1, [4.4, 2.5, 2.5, 2.5], 13)
extra = [100 * diff[t]["real + synthetic minus real drawings"]["pck@0.1"][0]
         for t in diff if t.startswith("synthetic")]
text(s, ["Generated labels alone put joints roughly right, not precisely.",
         f"Adding them to real data changes nothing on drawings, and adds {min(extra):.0f} to {max(extra):.0f} points "
         "(PCK@0.1) on generated game-style art.",
         "One training run per model: the ranges cover the choice of test images, not training randomness."],
     0.6, 4.4, 12, 2.5, 17)
note(s, "This is our main finding. Without a single human label we get part of the way. With real labels we get "
        "most of the way, and mixing in generated data helps on art styles that the drawings do not cover. "
        "Careful: the generated test images take their labels from the same skeletons the training used.")

s = slide("Which joints fail", "PCK@0.1 on real drawings")
groups = list(zero["by_joint"])
table(s, [["Model"] + [g.replace("_", " / ") for g in groups]] +
      [[n] + [pct(real[n]["by_joint"][g]) for g in groups] for n in names], 0.6, 1.5, 12.1, [4, 2, 2, 2, 2],
      12, row=0.3)
other = [t for t in metrics["results"] if t != "amateur"]
if other:
    rows = [["Model"] + [t.replace("_", " ") for t in other]]
    rows += [[n] + [pct(metrics["results"][t][n]["pck@0.1"]) for t in other] for n in names]
    text(s, "On held-out generated images (PCK@0.1, labels from the skeleton):", 0.6, 4.05, 12, 0.4, 15, MUTED)
    table(s, rows, 0.6, 4.5, 8, [4] + [2] * len(other), 12, row=0.3)

synthetic_tests = [t for t in other if t.startswith("synthetic")]
if synthetic_tests:
    first = synthetic_tests[0]
    styles = list(metrics["results"][first]["vitpose-b zero-shot"]["by_group"])
    s = slide("Results per art style", f"PCK@0.1 on held-out generated images ({first.replace('_', ' ')})")
    table(s, [["Style"] + names] +
          [[st] + [pct(metrics["results"][first][n]["by_group"][st]) for n in names] for st in styles],
          0.5, 1.6, 12.3, [3] + [1.6] * len(names), 12)
    note(s, "Which art styles are hard. These images are generated, so the labels are only as good as how "
            "closely the picture follows its skeleton.")

s = slide("Typical cases", "Six random real drawings (green = label, red = prediction)")
picture(s, ROOT / "Results/pose_eval/typical_amateur_slide.jpg", 0.4, 1.4, 12.5, 5.9)
note(s, "These were picked at random, so they show what to expect, good and bad.")

s = slide("Where it fails", "Worst cases of the untrained Transformer (green = label, red = prediction)")
picture(s, ROOT / "Results/pose_eval/errors_amateur_slide.jpg", 0.4, 1.4, 12.5, 5.9)
note(s, "The same hardest drawings for every model. Look for what is still wrong after training.")

s = slide("Errors by cause", "Error analysis")
bad = lambda r: r["share_images_mostly_wrong"]
table(s, [["Cause", "How often", "Impact on the animation", "Fix"],
          ["Whole pose missed (under half the joints)",
           f"zero-shot {pct(bad(zero))}, best synthetic {pct(bad(real[best_synth]))}",
           "Rig unusable", "Generate odd body shapes: blobs, very long or short limbs"],
          ["Left and right swapped", f"zero-shot {pct(zero['images_better_if_left_right_swapped'])}, "
           f"best synthetic {pct(real[best_synth]['images_better_if_left_right_swapped'])}",
           "Limbs move with the wrong phase", "Symmetry check before rigging"],
          ["Elbows and wrists", f"{pct(1 - real[best_synth]['by_joint']['elbows_wrists'])} missed (best synthetic)",
           "Arm bends in the wrong place", "More varied arm poses in the skeleton sampler"],
          ["Human proportions forced on odd bodies", "Visible in the worst cases of every "
           "synthetic-only model", "Skeleton squeezed into the middle of the figure", "Same fix: wider skeleton sampler"],
          ["Held props and capes", "3 of our 4 test characters have one", "No layer of its own: moves with the "
           "nearest limb", "Separate prop layer"],
          ["Different joint convention", "On our chibi test character the drawing-trained model puts the hips "
           "lower than RTMW", "Shorter or longer legs", "Label a small test set in our own art style"]],
      0.6, 1.6, 12.1, [3, 3.4, 2.7, 3], 13)
note(s, "Each failure has a planned fix. The last one matters: we have no human labels on game art yet.")

s = slide("Plan to the final", "Completion plan (owners proposed)")
table(s, [["Scope", "Owner", "Due", "Output", "Risk", "Fallback"],
          ["Check 100 synthetic labels by hand", "George", "18 Dec", "Label error rate", "Slow", "Check 50"],
          ["Hand-label 60 game-art test images", "Gilad", "21 Dec", "Test set in our domain", "Disagreement",
           "Two annotators on 20"],
          ["10,000 images, wider body shapes", "Ofir", "24 Dec", "Larger synthetic set", "GPU time",
           "Stay at 4,000"],
          ["Ablations: filter, amount, styles", "Ofir", "29 Dec", "Ablation table", "No clear effect",
           "Report as a negative result"],
          ["Prop layer, side-view experiment", "Gilad", "4 Jan", "Better animation", "Poor quality",
           "Front view only"],
          ["Final slides, README, repo", "All", "8 Jan", "Submission", "Late results", "Freeze on 4 Jan"]],
      0.5, 1.6, 12.3, [3.4, 1, 0.9, 2.3, 1.7, 2.3], 13)
note(s, "Owners and dates are a proposal; the team should agree on them before presenting.")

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

props = prs.core_properties
props.title, props.author, props.last_modified_by = "Image2Animation: interim", "Image2Animation team", "Image2Animation team"
out = ROOT / "Slides/Interim"
out.mkdir(parents=True, exist_ok=True)
prs.save(out / "Interim.pptx")
print("saved", out / "Interim.pptx", len(prs.slides), "slides")
