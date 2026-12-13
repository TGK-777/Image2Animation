# Image2Animation: project report

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov.
State of the project at the interim (December 2026). Setup, commands and figures are in [README.md](README.md).

## Summary

One image of a humanoid character goes in, a front-view walk animation comes out. The step that decides whether
the result looks right is finding the body joints, so that is the model we train and measure.

The question: **how far can joint labels made by a generative model take a pose model on drawings it has not seen?**

On 1,176 real drawings, labels from generated images alone raise the share of correctly placed joints
(PCK@0.1) from 47.0% to 57.0%. Real labels raise it to 94.2%. Generated labels recover about a fifth of that gain
at PCK@0.1 and half of it at PCK@0.2: joints land roughly right, not precisely.

## Need

Animating a character for a game or a video usually means cutting it into parts and rigging it by hand. A tool
that rigs a single picture helps game and media creators who need a moving character without that work.

## Previous work

| Work | What it does | Reported result | Limit, and relation to us |
|---|---|---|---|
| Smith et al., Animating Children's Drawings, TOG 2023 | Fine-tuned detector and pose model, then warping | Pose mAP 0.09 to 0.90 with fine-tuning | Needs real labels. We test generated ones on their data |
| Chen and Zwicker, pose estimation of illustrated characters, WACV 2022 | 2D joints by transfer learning | OKS@50 0.898 (OpenPose 0.492) | Anime only, no animation |
| Ju et al., Human-Art, CVPR 2023 | Benchmark across natural and artificial images | ViTPose-H: AP 55.1 cartoon, 82.3 COCO | Access by request. Shows the domain gap |
| Xu et al., ViTPose, NeurIPS 2022 | Pose with a plain vision Transformer | ViTPose-B: 75.8 AP on COCO val | Trained on photographs. Our model and baseline |
| Zhang et al., ControlNet, ICCV 2023 | Spatial control of diffusion | FID 15.27 (segmentation condition) | We use its OpenPose condition and measure how well it is followed |
| Hsieh et al., Sprite Sheet Diffusion, arXiv 2024 | Character and poses to frames | SSIM 0.655, LPIPS 0.139 | Needs poses, loses detail. We rig the original art instead |

## What changed since the proposal

| Proposal | Now | Reason |
|---|---|---|
| HRNet-W48 + GCN skeleton | ViTPose-B, fine-tuned | Humanoids have a fixed joint list; a Transformer is also a course requirement |
| 10,000 synthetic poses | Two diffusion models, 2,000 images each | Compares generation strategies; can be scaled up |
| Game sprites with animations | Amateur Drawings for real labels | Sprites carry no joint labels |
| Walking, view not stated | Front-view walk | A front drawing does not contain the side of the body |

Added after team review: every run writes a video of the steps with the skeleton on the character, so a person can
check the joints and correct them.

## Data

| Set | Train / validation / test | Labels |
|---|---|---|
| Amateur Drawings (slice) | 6,059 / 566 / 1,176 | 17 joints, annotated by people |
| Synthetic A (Stable Diffusion 1.5 + OpenPose ControlNet) | 1,376 / 187 / 157 | From the input skeleton |
| Synthetic B (DreamShaper 8 + OpenPose ControlNet) | 1,317 / 174 / 147 | From the input skeleton |

- A and B use the same skeletons, prompts, seeds and split, so only the image model differs.
- The model's safety checker withheld 240 (A) and 356 (B) of 2,000 images.
- An independent detector (RTMPose) agrees with the input skeleton on 91.0% of joints in A and 96.8% in B.
  Images below 40% agreement are dropped from train and validation, never from test. Pixel art was the hardest
  style in A: 17% of those images were dropped.
- No missing files and no duplicate images.
- Licences: the Amateur Drawings label file says CC BY-NC 4.0, so we treat the data as non-commercial and credit
  Meta. Mixamo is not used, because Adobe's terms forbid using it for machine learning.

## Method

**Pipeline:** background removal (U-2-Net, skipped for transparent input), 17 joints (pose model), Delaunay mesh
over the silhouette, biharmonic weights per bone, a 24-frame front-view walk, rendering on the original art.

**Models compared:** two without any training (RTMPose-m, a CNN; ViTPose-B, a Transformer), and ViTPose-B
fine-tuned on five data mixes. Every run: AdamW with a one-cycle schedule, learning rate 2e-4 for the head and
2e-5 for the backbone, batch 32, 256x192 crops, about 1,890 steps, augmentation of scale, rotation, shift, flip,
brightness and grey. The checkpoint is chosen on validation data of the run's own kind, so runs on synthetic
data alone never see a real label.

**Metric:** PCK, the share of joints within 5%, 10% or 20% of the figure's diagonal from the label.

## Results

### Real drawings, 1,176 test images

| Model | PCK@0.05 | PCK@0.1 | PCK@0.2 | Images with under half the joints right |
|---|---|---|---|---|
| RTMPose-m, untrained | 20.8% | 36.5% | 56.5% | 71.2% |
| ViTPose-B, untrained | 30.2% | 47.0% | 64.4% | 58.8% |
| + synthetic A | 30.0% | 55.3% | 80.8% | 41.8% |
| + synthetic B | 33.4% | 57.0% | 80.7% | 39.7% |
| + synthetic A+B | 32.0% | 56.3% | 80.9% | 40.5% |
| + real drawings | 88.3% | 94.2% | 97.3% | 1.8% |
| + real + synthetic | 88.0% | 94.2% | 97.3% | 2.0% |

Differences at PCK@0.1, in points, with the 95% range over resampled test images:

- Synthetic B against the untrained Transformer: +10.0 (+8.6 to +11.5).
- Synthetic B against synthetic A: +1.7 (+0.8 to +2.6).
- A+B against B alone: -0.7 (-1.5 to +0.1). More generators did not help.
- Real and synthetic against real alone: -0.0 (-0.3 to +0.2). No gain on drawings.

### Held-out generated images (PCK@0.1, labels from the skeleton)

| Model | Synthetic A test (157) | Synthetic B test (147) |
|---|---|---|
| ViTPose-B, untrained | 79.2% | 93.2% |
| + real drawings | 79.8% | 88.2% |
| + real + synthetic | 96.3% | 98.0% |

Adding generated data to the real drawings adds 10 to 16 points here. These scores say less than the ones on
real drawings: the labels come from the skeleton that was used to draw each image.

All tables, per joint and per set: [Results/pose_eval/table.md](Results/pose_eval/table.md).

## Error analysis

| Cause | How often (real drawings) | Effect on the animation | Planned fix |
|---|---|---|---|
| Whole pose missed | 58.8% of images untrained, 39.7% with synthetic B | The rig is unusable | Generate odd bodies: blobs, very long or short limbs |
| Elbows and wrists | 50.7% of them missed with synthetic B | The arm bends in the wrong place | More arm poses in the skeleton sampler |
| Knees and ankles | 52.1% of them missed with synthetic B | The leg bends in the wrong place | Same sampler |
| Left and right swapped | 3.8% of images untrained, 1.0% with synthetic B | Limbs move with the wrong phase | Symmetry check before rigging |
| Human proportions forced on odd bodies | Seen in the worst cases of the synthetic-only models | The skeleton is squeezed into the middle | Wider skeleton sampler |
| Held props and capes | 3 of our 4 test characters have one | They move with the nearest limb | A separate layer |

A wrong joint does not raise an error: the animation is just wrong. This is why each run writes the skeleton video
and accepts hand-corrected joints (`--keypoints`).

## Limits

- Humanoids and walking only, front view only.
- There are no human labels on game art yet, so quality on our target style is judged by eye.
- One training run per model: the ranges cover the choice of test images, not training randomness.
- The animation itself has not been rated by people.

## Plan to the final (proposed owners and dates)

| Task | Owner | Due | Risk | Fallback |
|---|---|---|---|---|
| Check 100 synthetic labels by hand | George | 18 Dec | Slow | Check 50 |
| Hand-label 60 game-art test images | Gilad | 21 Dec | Disagreement | Two annotators on 20 |
| 10,000 images with wider body shapes | Ofir | 24 Dec | GPU time | Stay at 4,000 |
| Ablations: filter, amount, styles | Ofir | 29 Dec | No clear effect | Report as a negative result |
| Prop layer, side-view experiment | Gilad | 4 Jan | Poor quality | Front view only |
| Final slides, README, repository | All | 8 Jan | Late results | Freeze on 4 Jan |

## Reproducing

[README.md](README.md#reproduce) has the commands for the environment, the data, training, evaluation and the
animations. Every number above is in `Results/`.

## References

- Smith, H. J. et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG 42(3). https://doi.org/10.1145/3592788
- Chen, S., Zwicker, M. (2022). Transfer Learning for Pose Estimation of Illustrated Characters. WACV, 793-802.
- Ju, X. et al. (2023). Human-Art: A Versatile Human-Centric Dataset. CVPR, 618-629.
- Xu, Y. et al. (2022). ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. NeurIPS. https://arxiv.org/abs/2204.12484
- Zhang, L., Rao, A., Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. ICCV. https://arxiv.org/abs/2302.05543
- Hsieh et al. (2024). Sprite Sheet Diffusion. https://arxiv.org/abs/2412.03685
- Jiang, T. et al. (2023). RTMPose. https://arxiv.org/abs/2303.07399
