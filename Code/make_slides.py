"""Build the interim deck from the result files, so the numbers on the slides are the measured ones.

  python Code/make_slides.py     ->  Slides/Interim/Interim.pptx  and  Interim.pdf (the PDF needs Edge or Chrome)

The main talk follows the course's midterm guide in its own order (review, previous work, data and EDA, baseline,
results and errors, plan). Everything else sits after the "Backup" marker, for questions.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from deck import ACCENT, INK, MUTED, Deck, P  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "Results/pose_eval/metrics.json").read_text())
eda = json.loads((ROOT / "Results/eda/eda.json").read_text())
filters = {s: json.loads((ROOT / f"Results/eda/filter_{s}.json").read_text()) for s in ("sd15", "dreamshaper")}

real = metrics["results"]["amateur"]
zero = real["vitpose-b zero-shot"]
ceiling = real["real drawings"]
diff = metrics["differences"]["amateur"]
T = ("pck@0.05", "pck@0.1", "pck@0.2")
pct = lambda v: f"{100 * v:.1f}%"
pts = lambda v: f"{round(100 * v, 1) + 0.0:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0")
span = lambda r: f"{100 * r[0]:.1f} to {100 * r[1]:.1f}"
gain = lambda name, t: (real[name][t] - zero[t]) / (ceiling[t] - zero[t])
n_test = metrics["sizes"]["amateur"]
gen_vs_zero = diff["synthetic B minus vitpose-b zero-shot"]
b_vs_a = diff["synthetic B minus synthetic A"]
real_plus = diff["real + synthetic minus real drawings"]
extra = [100 * metrics["differences"][t]["real + synthetic minus real drawings"]["pck@0.1"][0]
         for t in metrics["differences"] if t.startswith("synthetic")]

d = Deck()
img = lambda p: ROOT / p

# ------------------------------------------------------------------ main talk
s = d.slide("Character Image to Animated Character", "Deep Generative Models  |  interim presentation", big=True,
            notes="One picture of a character goes in, a walking animation comes out. These four were each made from "
                  "a single image: cartoon, pixel art, anime, chibi.")
d.text(s, "One picture of a character in, a walking animation out.", 0.6, 1.65, 12, 0.5, 20, MUTED)
d.text(s, "Gilad Kogan, Ofir Buchshtab, George Azrov", 0.6, 2.15, 12, 0.45, 18)
d.picture(s, img("Results/walk/all_four.gif"), 0.6, 2.75, 12.1, 4.2)

s = d.slide("Animating a drawn character usually means rigging it by hand. We do it from one picture",
            "1  Project review",
            notes="The rig is the expensive manual step. The step that decides if it looks right is finding the "
                  "joints: a wrong elbow bends the arm in the wrong place. That is the part we train and measure.")
d.table(s, [["Use case", "Game and media creators who need a moving character without cutting it up and rigging it"],
            ["Input / output", "One character image  ->  walk GIF, transparent sprite sheet, skeleton, mesh"],
            ["Learning task", "Find 17 body joints on drawn characters: the step that decides if the animation is right"],
            ["Research question", "How far can joint labels made by a generative model take a pose model on real "
                                  "drawings it has never seen?"],
            ["How we measure", f"PCK (share of joints close to the human label) on {n_test:,} human-labelled drawings, "
                               "against untrained baselines"]],
        0.6, 1.8, 12.1, [2.2, 9.9], 18, 0.8, header=False, first_bold=True)

s = d.slide("Four things changed since the proposal, each with a reason", "1  Project review",
            notes="Every change has a reason: a course requirement, labels that sprite data does not have, or "
                  "something a single front drawing cannot give us.")
d.table(s, [["Proposal", "Now", "Why"],
            ["HRNet-W48 + GCN skeleton", "ViTPose-B, fine-tuned", "Humanoids have a fixed joint list; a Transformer "
                                                                 "is also a course requirement"],
            ["10,000 synthetic poses", "Two diffusion models, 2,000 images each",
             "Lets us compare generation strategies; can be scaled up"],
            ["Game sprites with animations", "Amateur Drawings for real labels", "Sprites carry no joint labels"],
            ["Walking, view not stated", "Front-view walk", "A front drawing does not contain the side of the body"]],
        0.6, 1.8, 12.1, [3, 3.4, 5.7], 17, 0.85)

s = d.slide("One image becomes a skeleton, a mesh and a walk. The skeleton is the learned part",
            "1  Project review",
            notes="Left: the only input. Middle: joints, bones and the triangle mesh. Right: four of the 24 frames. "
                  "The mesh bends with the bones, so the original art is kept.")
d.picture(s, img("Visuals/visual_abstract.png"), 0.45, 1.55, 12.4, 4.2)
d.text(s, [P("Background (U-2-Net)  ->  17 joints (ViTPose-B)  ->  mesh  ->  bone weights  ->  24-frame walk",
             size=16, color=INK, bold=True),
           P("A front drawing holds no side view, so the walk bends the front view instead of turning it.",
             size=14, color=MUTED)], 0.6, 5.9, 12.1, 0.95)

s = d.slide("Joint labels come free: draw the skeleton first, let a diffusion model draw the character on it",
            "1  Project review",
            notes="This is the contribution. A random skeleton goes into a diffusion model with an OpenPose ControlNet "
                  "and a style prompt, so the joint positions of the picture are known without anyone labelling. "
                  "An independent detector then drops pictures that did not follow the skeleton. Everything else is "
                  "reused, as in the three boxes.")
d.picture(s, img("Visuals/pipeline.png"), 0.8, 1.55, 11.7, 3.7)
for x, head, body in ((0.6, "Reused", "U-2-Net (background), ViTPose-B and RTMPose (pose), Stable Diffusion 1.5 and "
                                     "DreamShaper 8 with OpenPose ControlNet (images), Amateur Drawings (real labels)"),
                      (4.7, "Adapted", "ViTPose-B fine-tuned on drawings and on generated characters, with our "
                                       "own training and evaluation code"),
                      (8.8, "New (ours)", "The labelled generated sets with a pose-agreement filter, the comparison "
                                          "of generated and real labels, the rig, mesh and walk, a skeleton check video")):
    d.text(s, [P(head, size=15, color=ACCENT, bold=True), P(body, size=13)], x, 5.4, 3.95, 1.55, fill="F1F5FB",
           pad=(0.15, 0.1))

s = d.slide("Previous work: real drawing labels close the gap. We ask how much generated labels recover",
            "2  Previous work",
            notes="Smith et al. is the closest work: fine-tuning on real drawings helps enormously. Our question is "
                  "how much of that gain we get without real labels. Three more papers, the models we reuse, are in "
                  "the backup.")
d.table(s, [["Paper", "Task and method", "Data / metric", "Reported result", "Limit, and relation to us"],
            ["Smith et al., Animating Children's Drawings of the Human Figure, TOG 2023",
             "Drawing to animation: fine-tuned detector and pose model, as-rigid-as-possible warping",
             "Amateur Drawings (178,166); mAP", "Pose mAP 0.09 to 0.90 with fine-tuning",
             "Needs real labels. We test generated ones, on their data"],
            ["Chen and Zwicker, Transfer Learning for Pose Estimation of Illustrated Characters, WACV 2022",
             "2D keypoints by transfer learning", "AnimeDrawings extended (3,200 / 313 / 487); OKS, PDJ",
             "OKS@50 0.898; OpenPose 0.492", "Anime only, no animation. Closest transfer method"],
            ["Ju et al., Human-Art, CVPR 2023", "Benchmark; joint training with COCO",
             "50,000 images, 21 keypoints; AP", "ViTPose-H: AP 55.1 on cartoon vs 82.3 on COCO",
             "Access by request. Shows the domain gap we attack"]],
        0.5, 1.7, 12.3, [3.2, 2.6, 2.2, 2.0, 2.3], 15, 0.5)
d.text(s, [P("Baselines: untrained ViTPose-B and RTMPose-m. Standard metric: PCK. Gap we address: no real labels "
             "for game-style art, so we generate them and measure what they are worth.", lead="What we take from it.  ",
             size=16)], 0.6, 6.0, 12.1, 0.95)

s = d.slide("Real drawings are the exam. The two generated sets differ only in the image model",
            "3  Dataset and EDA",
            notes="Real drawings have human labels and are the test. The two generated sets use the same skeletons, "
                  "prompts and split, so any difference between them comes from the image model. Test images are "
                  "never filtered.")
rows = [["Set", "Train / val / test", "Labels"]]
for name, label, how in (("amateur", "Real drawings (Amateur Drawings, Meta)", "17 joints, by people"),
                         ("sd15", "Generated A (Stable Diffusion 1.5)", "from the input skeleton"),
                         ("dreamshaper", "Generated B (DreamShaper 8)", "from the input skeleton")):
    sp = eda[name]["splits"]
    rows.append([label, f"{sp['train']:,} / {sp['val']:,} / {sp['test']:,}", how])
d.table(s, rows, 0.6, 1.65, 7.3, [3.9, 2.0, 2.0], 13, 0.4)
fa, fb = filters["sd15"], filters["dreamshaper"]
worst = max(fa["rejection_rate_by"]["style"].items(), key=lambda kv: kv[1])
d.text(s, [P("What the data told us, and what we changed", size=16, color=ACCENT, bold=True),
           P(f"The safety checker withheld {fa['blocked_by_safety_checker']} (A) and {fb['blocked_by_safety_checker']} "
             "(B) of 2,000 images. We generated more than we need and use only what survived.", bullet=True),
           P(f"Pose agreement with the skeleton: {pct(fa['mean_agreement'])} (A), {pct(fb['mean_agreement'])} (B). "
             f"Hardest style: {worst[0]} ({100 * worst[1]:.0f}% dropped). So: a 40% agreement filter on train "
             "and validation only, never on test.", bullet=True),
           P(f"Real drawings range from {eda['amateur']['width_px'][0]} to 512 px, so every figure is cropped and "
             "resized to 256 x 192.", bullet=True),
           P(f"No duplicate images, no missing files, all 17 joints present. Mixamo was dropped: its terms forbid "
             "machine learning.", bullet=True)], 0.6, 3.65, 7.3, 3.3, 14)
d.picture(s, img("Results/eda/examples_amateur.jpg"), 8.2, 1.55, 4.7, 2.35)
d.text(s, "Random real drawings", 8.2, 3.9, 4.7, 0.3, 12, MUTED, align="center")
d.picture(s, img("Results/eda/examples_dreamshaper.jpg"), 8.2, 4.4, 4.7, 2.35)
d.text(s, "Random generated B images", 8.2, 6.75, 4.7, 0.3, 12, MUTED, align="center")

s = d.slide("Two untrained baselines, then the same Transformer trained on five different data mixes",
            "4  Baseline solution",
            notes="Two baselines without any training, one CNN and one Transformer. Then the same Transformer trained "
                  "on different data, with the same number of steps, so only the data changes. The checkpoint is "
                  "chosen on validation data of the run's own kind, so generated-only runs never see a real label.")
d.table(s, [["Model", "Type", "Training data"],
            ["RTMPose-m", "CNN, untrained", "none (COCO + AIC weights)"],
            ["ViTPose-B", "Transformer, untrained", "none (COCO weights)"],
            ["ViTPose-B + generated A, B or A+B", "Transformer, fine-tuned", "generated images only"],
            ["ViTPose-B + real drawings", "Transformer, fine-tuned", "real drawings (the reference ceiling)"],
            ["ViTPose-B + real + generated", "Transformer, fine-tuned", "both"]],
        0.6, 1.7, 12.1, [4.4, 3.2, 4.5], 16, 0.45)
d.text(s, [P("AdamW, one-cycle schedule, head learning rate 2e-4, backbone 2e-5, batch 32, 256 x 192 crops, mixed "
             "precision, 1,890 training steps (so data set size does not change the amount of training).",
             lead="Training.  ", bullet=True),
           P(f"{n_test:,} real drawings that no model was trained or tuned on. PCK at 5%, 10% and 20% of the figure's "
             "diagonal; 95% ranges from resampling the test images.", lead="Evaluation.  ", bullet=True),
           P("One training run per model, so ranges cover the choice of test images, not training randomness.",
             lead="Limit.  ", bullet=True)], 0.6, 4.75, 12.1, 2.2, 15)

s = d.slide(f"Real labels reach {pct(ceiling['pck@0.1'])}. Generated labels alone lift the untrained Transformer from "
            f"{pct(zero['pck@0.1'])} to {pct(real['synthetic B']['pck@0.1'])}", "5  Initial results",
            notes="PCK@0.1 is the share of joints that landed within 10% of the figure's diagonal from where a person "
                  "put them. Grey: no training. Blue: trained on generated images only, no human label. Orange: "
                  "trained with real drawings. The thin bars are 95% ranges.")
d.picture(s, img("Visuals/results_simple.png"), 0.6, 1.65, 12.1, 4.35)
d.text(s, [P("Grey: untrained.  Blue: trained on generated images only, no human label.  Orange: trained with real "
             "drawings.  Thin bars: 95% range over resampled test images.", size=14, color=MUTED),
           P("Training on both generated sets (A+B) did not beat B alone. Adding generated data to real changed "
             "nothing on these drawings.", size=15)], 0.6, 6.05, 12.1, 0.95)

s = d.slide("Generated labels buy about a fifth of the real-label gain at PCK@0.1, half at PCK@0.2",
            "5  Initial results",
            notes="This is the main finding. Without a single human label we get part of the way. With real labels we "
                  "get most of the way. Careful on the right: the generated test images take their labels from the "
                  "same skeletons the training used, so their near-perfect scores say less.")
d.card(s, f"{pts(gen_vs_zero['pck@0.1'][0])} points", ["PCK@0.1, generated B vs untrained",
       f"95% range {pts(gen_vs_zero['pck@0.1'][1])} to {pts(gen_vs_zero['pck@0.1'][2])}"], 0.6, 1.7, 3.85, 1.65)
d.card(s, f"{100 * gain('synthetic B', 'pck@0.1'):.0f}% / {100 * gain('synthetic B', 'pck@0.2'):.0f}%",
       ["of the real-label gain recovered", "at PCK@0.1 / PCK@0.2"], 4.74, 1.7, 3.85, 1.65)
d.card(s, f"{pts(b_vs_a['pck@0.1'][0])} points", ["DreamShaper (B) vs Stable Diffusion 1.5 (A)",
       f"PCK@0.1, 95% range {pts(b_vs_a['pck@0.1'][1])} to {pts(b_vs_a['pck@0.1'][2])}"], 8.88, 1.7, 3.85, 1.65)
d.text(s, [P("The evidence supports", size=17, color=ACCENT, bold=True),
           P("Generated labels put joints roughly right, not precisely: at PCK@0.05 the gain is only "
             f"{pts(gen_vs_zero['pck@0.05'][0])} points.", bullet=True),
           P("The image model matters a little: B beats A at PCK@0.1, no difference at PCK@0.2.", bullet=True),
           P(f"On generated game-style art, adding generated data to real adds {min(extra):.0f} to {max(extra):.0f} "
             "points (PCK@0.1).", bullet=True)], 0.6, 3.65, 6.0, 3.3, 17)
d.text(s, [P("It does not support", size=17, color="B42318", bold=True),
           P("A claim about training randomness: one run per model.", bullet=True),
           P("High scores on generated test images: their labels come from the same skeletons.", bullet=True),
           P("Anything about game art measured by people: we have no human labels there yet. A hand-labelled "
             "test set is the first item of the plan.", bullet=True)], 6.9, 3.65, 5.85, 3.3, 17)

s = d.slide("Six random test drawings: the untrained model drifts, generated labels get close, real labels match",
            "5  Initial results",
            notes="Picked at random, not by us. Green is the human label, red is the prediction. Top row: untrained "
                  "ViTPose-B. Middle: trained on generated B only. Bottom: trained on real drawings.")
d.picture(s, img("Results/pose_eval/typical_amateur_slide.jpg"), 1.0, 1.65, 11.3, 5.3)

s = d.slide("Hardest drawings: the untrained model misses the whole figure, generated labels force human proportions",
            "5  Initial results  |  error analysis",
            notes="These are the six drawings the untrained Transformer does worst on, the same for every model. "
                  "Generated-label training rescues many, but squeezes a human skeleton into figures that are not "
                  "human-shaped. Real labels still win.")
d.picture(s, img("Results/pose_eval/errors_amateur_slide.jpg"), 1.0, 1.65, 11.3, 5.3)

bad = lambda r: r["share_images_mostly_wrong"]
swap = lambda r: r["images_better_if_left_right_swapped"]
s = d.slide("Errors fall into six causes, each with a planned fix", "5  Initial results  |  error analysis",
            notes="Each failure has a planned fix. The last row matters: we have no human labels on game art yet. "
                  "Wrong joints fail silently, so every run also writes a check video with the skeleton drawn on "
                  "(Results/walk, files ending in _process.gif).")
d.table(s, [["Cause", "How often (real drawings)", "Effect on the animation", "Planned fix"],
            ["Whole pose missed (under half the joints)",
             f"untrained {pct(bad(zero))}; best generated {pct(bad(real['synthetic B']))}", "Rig unusable",
             "Generate odd body shapes: blobs, very long or short limbs"],
            ["Left and right swapped", f"untrained {pct(swap(zero))}; best generated {pct(swap(real['synthetic B']))}",
             "Limbs move in the wrong phase", "Symmetry check before rigging"],
            ["Elbows and wrists", f"{pct(1 - real['synthetic B']['by_joint']['elbows_wrists'])} missed (generated B)",
             "Arm bends in the wrong place", "More varied arm poses in the skeleton sampler"],
            ["Human proportions forced on odd bodies", "Seen in the worst cases of every generated-only model",
             "Skeleton squeezed into the middle of the figure", "Same fix: wider skeleton sampler"],
            ["Held props and capes", "3 of our 4 test characters have one", "Moves with the nearest limb",
             "Separate prop layer"],
            ["Different joint convention", "Chibi test character: hips lower than RTMW puts them",
             "Shorter or longer legs", "Label a small test set in our own art style"]],
        0.6, 1.65, 12.1, [3, 3.4, 2.7, 3.0], 14, 0.55)
d.text(s, "Wrong joints fail without any error message, so every run also writes a check video with the skeleton "
          "drawn on it (backup slide).", 0.6, 6.3, 12.1, 0.6, 15, MUTED)

s = d.slide("Plan to the final: label our own test set first, then scale up and run the ablations",
            "6  Completion plan",
            notes="Owners and dates are a proposal; the team should agree on them before presenting. Evaluation is "
                  "not left to the last week: the hand-labelled test set comes first. Freeze on 4 January.")
d.table(s, [["Scope", "Owner", "Due", "Output", "Risk", "Fallback"],
            ["Check 100 generated labels by hand", "George", "18 Dec", "Label error rate", "Slow", "Check 50"],
            ["Hand-label 60 game-art test images", "Gilad", "21 Dec", "Test set in our domain", "Disagreement",
             "Two annotators on 20"],
            ["10,000 images, wider body shapes", "Ofir", "24 Dec", "Larger generated set", "GPU time",
             "Stay at 4,000"],
            ["Ablations: filter, amount, styles; 3 seeds on key runs", "Ofir", "29 Dec", "Ablation table, run-to-run range", "No clear effect",
             "Report as a negative result"],
            ["Prop layer, side-view experiment", "Gilad", "4 Jan", "Better animation", "Poor quality",
             "Front view only"],
            ["Final slides, README, repository", "All", "8 Jan", "Submission", "Late results", "Freeze on 4 Jan"]],
        0.5, 1.7, 12.3, [3.5, 1.0, 0.9, 2.4, 1.7, 2.3], 15, 0.6)

# ------------------------------------------------------------------ backup
s = d.slide("Previous work, continued: the models we reuse", "Backup  |  previous work",
            notes="ViTPose is our model and baseline, ControlNet makes our training data, Sprite Sheet Diffusion is "
                  "the alternative that does not rig the original art.")
d.table(s, [["Paper", "Task and method", "Data / metric", "Reported result", "Limit, and relation to us"],
            ["Xu et al., ViTPose, NeurIPS 2022", "Top-down pose with a plain vision Transformer",
             "COCO, AIC, MPII; AP", "ViTPose-B 75.8 AP, COCO val", "Trained on photos. Our model and baseline"],
            ["Zhang et al., ControlNet, ICCV 2023", "Spatial control of diffusion with a trainable copy",
             "OpenPose and other conditions; FID, user study", "FID 15.27, segmentation condition",
             "No pose metric in the main text. We measure agreement"],
            ["Hsieh et al., Sprite Sheet Diffusion, arXiv 2024", "Character + pose sequence to frames",
             "152 action sequences; SSIM, LPIPS", "SSIM 0.655, LPIPS 0.139, unseen characters",
             "Needs poses, loses detail. Why we rig the original art"]],
        0.5, 1.7, 12.3, [3.2, 2.6, 2.2, 2.2, 2.1], 14, 0.45)

s = d.slide("Data details: sizes, duplicates and what the filter removed", "Backup  |  dataset and EDA",
            notes="Distributions of the generated sets and the filter statistics behind the slide on data.")
d.picture(s, img("Results/eda/distributions.png"), 0.6, 1.6, 12.1, 3.2)
d.text(s, [P(f"Duplicate images: {eda['duplicates']['identical_image_groups']} groups; across splits: "
             f"{eda['duplicates']['groups_spanning_two_splits']}. Missing files: "
             f"{sum(eda[n]['missing_files'] for n in ('amateur', 'sd15', 'dreamshaper'))}.", bullet=True),
           P(f"Generated A: {pct(fa['mean_agreement'])} mean pose agreement, {pct(fa['share_below_threshold'])} below "
             f"the 40% filter. Generated B: {pct(fb['mean_agreement'])}, {pct(fb['share_below_threshold'])}.",
             bullet=True),
           P("Agreement = share of joints an independent detector (RTMPose) finds within 20% of the diagonal.",
             bullet=True),
           P("Generated A and B use the same skeletons, prompts, seeds and 80/10/10 split.", bullet=True)],
       0.6, 5.0, 12.1, 2.0, 15)

s = d.slide("Random generated images and real drawings", "Backup  |  dataset and EDA",
            notes="Random samples, not hand-picked. Backgrounds are not always plain, and some characters do not "
                  "match the prompt exactly; the joints follow the skeleton in most images.")
d.picture(s, img("Results/eda/examples_sd15.jpg"), 0.6, 1.5, 5.8, 2.9)
d.picture(s, img("Results/eda/examples_dreamshaper.jpg"), 6.9, 1.5, 5.8, 2.9)
d.text(s, "Generated A: Stable Diffusion 1.5 + ControlNet", 0.6, 4.4, 5.8, 0.35, 13, MUTED, align="center")
d.text(s, "Generated B: DreamShaper 8 + ControlNet", 6.9, 4.4, 5.8, 0.35, 13, MUTED, align="center")
d.picture(s, img("Results/eda/examples_amateur.jpg"), 0.6, 4.9, 3.9, 1.95)
d.text(s, "Random real drawings. Their human labels are drawn on them in the results slides.", 4.8, 5.45, 7.9, 0.9,
       14, MUTED)

groups = list(zero["by_joint"])
names = list(real)
s = d.slide("Which joints fail, and how the models do on generated test images", "Backup  |  results",
            notes="Elbows, wrists, knees and ankles are the hard joints on drawings. Scores on generated test images "
                  "take their labels from the skeleton and are close to the ceiling.")
other = [t for t in metrics["results"] if t != "amateur"]
d.text(s, "Real drawings, PCK@0.1 by joint group", 0.5, 1.55, 7.7, 0.4, 15, ACCENT, True)
d.table(s, [["Model"] + [g.replace("_", " / ") for g in groups]] +
        [[n] + [pct(real[n]["by_joint"][g]) for g in groups] for n in names], 0.5, 2.0, 7.7, [3, 1.4, 1.6, 1.6, 1.5],
        12, 0.4)
d.text(s, "Generated test images, PCK@0.1", 8.5, 1.55, 4.4, 0.4, 15, ACCENT, True)
d.table(s, [["Model"] + [t.replace("synthetic_", "gen. ") for t in other]] +
        [[n] + [pct(metrics["results"][t][n]["pck@0.1"]) for t in other] for n in names],
        8.5, 2.0, 4.3, [2.6, 1, 1], 12, 0.4)

first = [t for t in other if t.startswith("synthetic")][0]
styles = list(metrics["results"][first]["vitpose-b zero-shot"]["by_group"])
s = d.slide("Which art styles are hard", f"Backup  |  PCK@0.1 on held-out generated images ({first.replace('_', ' ')})",
            notes="The labels of these images are only as good as how closely the picture follows its skeleton.")
d.table(s, [["Style"] + names] + [[st] + [pct(metrics["results"][first][n]["by_group"][st]) for n in names]
                                  for st in styles], 0.5, 1.6, 12.3, [3] + [1.6] * len(names), 13, 0.45)

rows = [["Comparison on real drawings (percentage points, 95% range)", "PCK@0.05", "PCK@0.1", "PCK@0.2"]]
for label, pair in (("Generated B only vs untrained", "synthetic B minus vitpose-b zero-shot"),
                    ("Generated A only vs untrained", "synthetic A minus vitpose-b zero-shot"),
                    ("DreamShaper (B) vs Stable Diffusion 1.5 (A)", "synthetic B minus synthetic A"),
                    ("A+B vs B alone", "synthetic A+B minus synthetic B"),
                    ("Real + generated vs real only", "real + synthetic minus real drawings")):
    rows.append([label] + [f"{pts(diff[pair][t][0])}  ({pts(diff[pair][t][1])} to {pts(diff[pair][t][2])})" for t in T])
rows.insert(3, ["Share of the real-label gain recovered by B"] + [f"{100 * gain('synthetic B', t):.0f}%" for t in T])
s = d.slide("Every comparison with its 95% range", "Backup  |  results",
            notes="A range that includes zero means we cannot tell the two apart on these test images.")
d.table(s, rows, 0.6, 1.7, 12.1, [4.6, 2.5, 2.5, 2.5], 14, 0.55)

s = d.slide("Checking the skeleton by eye: every run writes a process video", "Backup  |  demo",
            notes="Wrong joints fail silently, so each run writes a video of every step. Blue is the character's left, "
                  "orange the right, a red ring marks a joint the model is unsure of. A joint can be corrected in the "
                  "rig file and the picture run again. All four as one MP4: Results/walk/skeleton_check.mp4.")
d.picture(s, img("Results/walk/char01_cartoon_adventurer_process.gif"), 0.6, 1.6, 5.3, 5.3)
d.text(s, [P("Input, cut-out, joints one group at a time, mesh, then the walk with the skeleton on it.", size=17),
           P("Blue = the character's left, orange = right. A red ring marks a joint with confidence under 0.5.",
             size=17, bullet=True),
           P("If a joint is wrong, correct its [x, y] in the rig file and run the picture again.", size=17,
             bullet=True),
           P("Files: Results/walk/*_process.gif and skeleton_check.mp4 (all four, 79 s).", size=17, bullet=True)],
       6.4, 1.9, 6.4, 4.5, 17)

s = d.slide("References", "Backup", notes="")
d.text(s, ["Smith, H. J. et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG 42(3). "
           "doi.org/10.1145/3592788",
           "Chen, S., Zwicker, M. (2022). Transfer Learning for Pose Estimation of Illustrated Characters. WACV, 793-802.",
           "Ju, X. et al. (2023). Human-Art: A Versatile Human-Centric Dataset. CVPR, 618-629.",
           "Xu, Y. et al. (2022). ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. NeurIPS.",
           "Zhang, L., Rao, A., Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. "
           "ICCV, 3836-3847.",
           "Hsieh et al. (2024). Sprite Sheet Diffusion. arXiv:2412.03685.",
           "Jiang, T. et al. (2023). RTMPose. arXiv:2303.07399.",
           "Course midterm guide and assessment criteria: apartsin.com/teaching/guides"], 0.6, 1.6, 12.1, 5.3, 15)

if __name__ == "__main__":
    out = ROOT / "Slides/Interim"
    out.mkdir(parents=True, exist_ok=True)
    d.save_pptx(out / "Interim.pptx")
    print("saved", out / "Interim.pptx", len(d.slides), "slides")
    if "--no-pdf" not in sys.argv:
        warnings = d.save_pdf(out / "Interim.pdf", workdir=out.parent.parent / ".work/slides_html")
        print("saved", out / "Interim.pdf")
        print("\n".join(warnings) or "no text overflows")
