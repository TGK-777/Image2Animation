# Image2Animation

One background-free image of a humanoid character in, a walk animation out.

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov.

![Input image, rig and walk frames](Visuals/visual_abstract.png)
*Figure 1. One image, the rig built from it, and four frames of the walk.*

![Four characters walking](Results/walk/all_four.gif)
*Figure 2. The four test characters (cartoon, pixel art, anime, chibi), each animated from one picture.*

## Why

Animating a character for a game or a video usually means cutting it into parts and rigging it by hand.
This project does that step automatically, for humanoid characters and a walk.

| | |
|---|---|
| Input | One image of a humanoid character (PNG or JPG). A background is cut out automatically with U-2-Net; a PNG that is already transparent is used as it is |
| Output | `<name>_walk.gif`, `<name>_sheet.png` (24 transparent frames), `<name>_rig.json`, `<name>_rig.png`, `<name>_process.gif` (every step, for checking by eye) |
| Learning task | Find 17 body joints (COCO order) on drawn characters |
| Research question | How far can joint labels made by a generative model take a pose model on drawings it has not seen? |

## Pipeline

![Pipeline](Visuals/pipeline.png)
*Figure 3. Top: training data is generated and a Transformer pose model is fine-tuned on it. Bottom: using it.*

1. **Background.** U-2-Net (through `rembg`) cuts the character out of a plain image.
2. **Joints.** RTMW whole-body by default; `--vitpose <checkpoint>` uses a fine-tuned ViTPose instead. The
   animations in this repository use our model trained on real and generated data.
3. **Mesh.** Delaunay triangles over the silhouette.
4. **Weights.** Biharmonic weights, one set per bone; head, hands and feet move rigidly.
5. **Motion.** A front-view walk cycle of 24 frames. A side view is not possible from one front drawing by
   bending it, because the drawing does not contain the side of the body.

### Checking the skeleton by hand

The joints are the one step that can go wrong without any error message, so every run also writes
`<name>_process.gif`: the input, the cut-out, the joints one group at a time, the mesh, and the walk with the
skeleton on it. Blue is the character's left, orange the right, and a red ring marks a joint the model is
unsure of (confidence below 0.5).

![Every step for one character, with the skeleton](Results/walk/char01_cartoon_adventurer_process.gif)
*Figure 4. The steps for one input. The same video for the other test characters:
[pixel art](Results/walk/char02_pixel_knight_process.gif), [anime](Results/walk/char03_anime_swordsman_process.gif),
[chibi](Results/walk/char04_chibi_wizard_process.gif); all four as [one MP4](Results/walk/skeleton_check.mp4).*

If a joint is in the wrong place, correct its `[x, y]` in `<name>_rig.json` (pixels of the input picture) and run
that picture again with the file:

```powershell
.work\venv\Scripts\python.exe Code\pipeline\animate.py hero.png .work\out\fixed --keypoints .work\out\walk\hero_rig.json
```

The order of the 19 points is the 17 COCO joints followed by the left and right toe tips.

## Data

| Set | What | Labels | Licence |
|---|---|---|---|
| [Amateur Drawings](https://github.com/facebookresearch/AnimatedDrawings) (a slice) | Children's and amateur drawings of people | 17 joints, annotated by people | Meta's repository says MIT, the label file says CC BY-NC 4.0; we treat it as non-commercial and credit Meta |
| Synthetic A | Stable Diffusion 1.5 + OpenPose ControlNet | From the input skeleton | CreativeML OpenRAIL-M |
| Synthetic B | DreamShaper 8 + OpenPose ControlNet | From the input skeleton | CreativeML OpenRAIL-M |
| `Data/smoke_inputs` | 4 test characters | none | made by the team |

Synthetic A and B use the same skeletons, prompts, seeds and 80/10/10 split, so only the image model differs.
Images whose pose does not match the skeleton (checked with RTMPose) are dropped from train and validation,
never from test. Images the model's safety checker withheld are not used.

Mixamo is not used: Adobe's terms forbid using it for machine learning.

Sizes after filtering ([data report](Results/eda/eda.json); no missing files, no duplicate images):

| Set | Train | Validation | Test | Withheld by the safety checker | Pose agreement with the skeleton |
|---|---|---|---|---|---|
| Amateur Drawings | 6,059 | 566 | 1,176 | n/a | n/a |
| Synthetic A | 1,376 | 187 | 157 | 240 of 2,000 | 91% |
| Synthetic B | 1,317 | 174 | 147 | 356 of 2,000 | 97% |

Pose agreement is the share of joints an independent detector (RTMPose) finds within 20% of the diagonal.
The hardest style for Synthetic A was pixel art (17% of those images were dropped).

![Distributions](Results/eda/distributions.png)
*Figure 5. Images per set, and body builds and styles in Synthetic A.*

![Synthetic B examples](Results/eda/examples_dreamshaper.jpg)
*Figure 6. Random Synthetic B images.*

## Models

| Model | Type | Trained on |
|---|---|---|
| RTMPose-m | CNN | nothing new (zero-shot baseline) |
| ViTPose-B | Transformer | nothing new (zero-shot baseline) |
| ViTPose-B fine-tuned | Transformer | synthetic A, synthetic B, A+B, real drawings, real + synthetic |

Metric: PCK, the share of joints within 5%, 10% or 20% of the figure's diagonal from the label.

## Results

1,176 real drawings that no model was trained or tuned on. PCK is the share of joints within 5%, 10% or 20% of
the figure's diagonal. All tables, per-joint and per-set: [Results/pose_eval/table.md](Results/pose_eval/table.md).

| Model | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| RTMPose-m (CNN), untrained | 0.208 | 0.365 | 0.565 |
| ViTPose-B (Transformer), untrained | 0.302 | 0.470 | 0.644 |
| ViTPose-B + synthetic A | 0.300 | 0.553 | 0.808 |
| ViTPose-B + synthetic B | 0.334 | 0.570 | 0.807 |
| ViTPose-B + synthetic A+B | 0.320 | 0.563 | 0.809 |
| ViTPose-B + real drawings | 0.883 | 0.942 | 0.973 |
| ViTPose-B + real + synthetic | 0.880 | 0.942 | 0.973 |

**What generated data is worth**

- Generated labels alone (synthetic B) add 10.0 points over the untrained Transformer at PCK@0.1 (95% range
  8.6 to 11.5) and 16.3 at PCK@0.2. That is 21% and 50% of what real labels add: joints land roughly right,
  not precisely (at PCK@0.05 the gain is only 3.2 points).
- DreamShaper beat Stable Diffusion 1.5 by 1.7 points at PCK@0.1 (0.8 to 2.6), with no difference at PCK@0.2.
  Training on both did not help.
- Adding generated data to the real drawings changed nothing on drawings, and added 10 to 16 points on
  generated game-style art.
- One training run per model: the ranges cover the choice of test images, not training randomness.
- Generated test images take their labels from the skeleton used to draw them, so their near-perfect scores
  say less than the scores on real drawings. There are no human labels on game art yet.

![Scores per model and test set](Results/pose_eval/pck_chart.png)
*Figure 7. Scores on the real drawings and on the two held-out generated sets.*

![Random real drawings](Results/pose_eval/typical_amateur_slide.jpg)
*Figure 8. Six random test drawings (green = label, red = prediction).*

![Worst cases](Results/pose_eval/errors_amateur_slide.jpg)
*Figure 9. The six drawings the untrained Transformer does worst on. Models trained on generated data force
human proportions on figures that do not have them.*

Written report, with previous work, error analysis and plan: [Report.md](Report.md).
Interim slides: [Slides/Interim/Interim.pptx](Slides/Interim/Interim.pptx).

## Reproduce

Run from the repository root. Data, weights and checkpoints go to `.work/` (not in git).

```powershell
python -m venv .work\venv
.work\venv\Scripts\python.exe -m pip install -r requirements.txt
.work\venv\Scripts\python.exe -m pip install --no-deps rtmlib==0.0.16
```

Animate the test characters (needs no training):

```powershell
.work\venv\Scripts\python.exe Code\pipeline\animate.py Data\smoke_inputs .work\out\walk
```

Real drawings (the labels are 288 MB; the first 2 GB of the 48 GB image archive are enough):

```powershell
curl.exe --create-dirs -o .work\data\amateur_download\labels.json https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings_annotations.json
curl.exe -r 0-2147483647 -o .work\data\amateur_download\part.tar https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings.tar
.work\venv\Scripts\python.exe -I Code\data\amateur.py .work\data\amateur_download\labels.json .work\data\amateur_download\part.tar .work\data\amateur
```

Synthetic characters (about 1 hour per model on an RTX 4080):

```powershell
.work\venv\Scripts\python.exe Code\synth\generate.py --strategy sd15 --n 2000 --batch 6 --steps 20 --out .work\data\synthetic\sd15
.work\venv\Scripts\python.exe Code\synth\generate.py --strategy dreamshaper --n 2000 --batch 6 --steps 20 --out .work\data\synthetic\dreamshaper
```

Split, data report, training, evaluation and slides:

```powershell
.\Code\run_experiments.ps1
```

Trained weights are not in git (about 360 MB each); the script above rebuilds them under `.work/runs`. With
them, the committed animations are:

```powershell
.work\venv\Scripts\python.exe Code\pipeline\animate.py Data\smoke_inputs Results\walk --vitpose .work\runs\vit_real_synth\best
```

Tests:

```powershell
.work\venv\Scripts\python.exe -m pytest -q Code\eval Code\pipeline
```

## Folders

| Folder | Content |
|---|---|
| `Code/pipeline` | Rig, motion, rendering, `animate.py` |
| `Code/synth` | Skeleton sampler, image generation, split and filter |
| `Code/data`, `Code/train`, `Code/eval` | Dataset preparation, fine-tuning, metrics |
| `Results` | Animations, data report, evaluation tables and figures |
| `Slides` | Proposal and interim decks |
| `Visuals` | Figures used here and in the slides |

## Limits

- Humanoids and walking only; front view only.
- Held props, capes and long hair have no layer of their own and move with the nearest limb.
- The drawings in `Results/` that come from Amateur Drawings are Meta's data, shown for evaluation only.

## References

- Smith, H. J. et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG 42(3). https://doi.org/10.1145/3592788
- Xu, Y. et al. (2022). ViTPose. NeurIPS. https://arxiv.org/abs/2204.12484
- Jiang, T. et al. (2023). RTMPose. https://arxiv.org/abs/2303.07399
- Zhang, L., Rao, A., Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. ICCV. https://arxiv.org/abs/2302.05543
