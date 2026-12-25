# Image2Animation

**One picture of a character in, animations that suit that character out.**

![Characters of different styles, each moving in its own way](Visuals/final/hero_white.gif)

*Figure 1. Every character here was one still picture. Each one has its own skeleton and its own recorded motion.*

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov.

- [Final slides (PPTX)](Slides/Final/Image2Animation.pptx), [PDF](Slides/Final/Image2Animation.pdf)
- [What we ran, in one page of plain words, with the exact prompts](Explained.md)
- [All results](Results/comparison.md), [full report](Report.md), [data and licences](Data/SOURCES.md)

## Run it

Windows, Python 3.14, an NVIDIA card (made on an RTX 4080). Time and memory: [see below](#time-and-memory).

```powershell
.\setup.bat                       # once: packages, published models (9.5 GB), our trained weights (0.3 GB)
.\animate.bat hero.png            # one picture in, a folder of animations out
```

You can also drop a picture on `animate.bat`, or run `demo.bat` and drop it into a web page. Nothing is sent anywhere.

The folder `out\hero` then holds a GIF and an MP4 of every motion, `sheet.png` with `sheet.json` for a game engine,
`play.html` (walk around with the arrow keys, works without internet), `steps.png` (what happened on the way) and
`info.json`. Without further words the program looks at the character and chooses fitting motions. To choose yourself:

```powershell
.\animate.bat hero.png --motions walk run jump wave
```

## Why

A drawn character stands still until someone cuts it into parts and places bones, or draws every frame by hand. That is
slow work for a small game studio, a teacher or a child. The need is real: Meta's demo that animates children's drawings
was used by millions of people (Smith et al. 2023).

**Problem.** Our first version gave every character the same small step. A front drawing does not show the side of the
body, so there was nothing to walk with, and the motion was one formula for everybody.

**Goal.** Characters must differ from each other, and one character must be able to do different things. Scope: one
two-legged figure per picture, seen from the front, in any drawing style.

## How it works

![The six steps, on one real run](Visuals/final/pipeline.png)

*Figure 2. The six steps, with the pictures of one run.*

| Step | What does it | Ours or reused |
|---|---|---|
| 1. Cut the character out | U-2-Net, and our own method for drawings on paper | reused + ours |
| 2. Find 19 joints | ViTPose-B, fine-tuned on real drawings and generated characters | trained by us |
| 3. Predict the skeleton from the side | a linear rule, fitted on 3,442 pairs of 3D characters | ours |
| 4. Draw the character from the side, in a pose made for animation | FLUX.2 [klein] 4B with our LoRA | trained by us |
| 5. Say which pixel belongs to which of 12 body parts | U-Net with a ResNet-34 encoder, then rules for cloth and held things | trained by us |
| 6. Build a layered puppet and move it with a recorded human motion | own bone lengths, planted feet, 52 motions | ours; recordings from CMU and 100STYLE |

- **Nothing is redrawn between frames.** The side view is drawn once and then moved, so colours and details cannot flicker.
- **Waving and dancing** are seen from the front. If the arms are free, the character's own picture moves, untouched. If not,
  the model first draws a front view with free arms.
- **Which motion?** SigLIP 2 compares the picture with 21 kinds of character. A knight marches, a ninja sneaks.

## Results

Real drawings and 3D characters (synthetic) are always reported apart. All numbers are measured on the finished frames by
the same joint finder for every system. In brackets: 95% range over resampled characters.

### 40 real drawings, never used in training

Taken at random from the test part of the dataset, among the drawings that are complete, upright and at least 300 pixels tall.

<!-- table:motion-real -->

|  | Given picture, not moving | Old system | Recorded motion on the front picture | New, drawing model not trained |
|---|---|---|---|---|
| The program ran to the end | – | 40 of 40 | 39 of 40 | 40 of 40 |
| Walking: degrees away from the recorded person ↓ | 37.4 (32.8–42.0) | 34.9 (29.7–40.3) | 20.7 (17.1–24.8) | 18.4 (15.6–21.3) |
| Running: degrees away from the recorded person ↓ | 46.4 (43.2–49.7) | cannot do it | 31.9 (28.7–35.2) | 28.0 (24.9–31.3) |
| Jumping: degrees away from the recorded person ↓ | 53.8 (50.5–57.2) | cannot do it | 38.9 (35.5–42.4) | 33.2 (29.9–36.4) |
| Waving: degrees away from the recorded person ↓ | 38.3 (35.0–41.6) | cannot do it | 22.0 (18.4–25.8) | 20.5 (17.4–23.8) |
| Same character, walking against running: degrees apart | 0 | 0, it has one motion | 21.4 | 23.0 |
| Same character, walking against jumping: degrees apart | 0 | 0, it has one motion | 26.0 | 32.3 |

- The old walk against the picture that does not move, both measured the old system's way: 34.9 and 35.8 degrees, no clear difference (+0.9 degrees, 95% range -3.3 to +5.4; better on 17 of 40).

<!-- end -->

![The first eight drawings of the test list](Visuals/final/real.gif)

*Figure 3. Numbers 1 to 8 of the test list, not chosen by us. Drawings: Amateur Drawings, Meta.*

### 38 three-dimensional characters, never used in training (the true frames are known)

<!-- table:motion-synthetic -->

|  | Given picture, not moving | Old system | Recorded motion on the front picture | New, drawing model not trained | New, with the true side view and joints | True frames |
|---|---|---|---|---|---|---|
| The program ran to the end | – | 37 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | – |
| Walking: degrees away from the recorded person ↓ | 22.4 (21.3–23.5) | 21.4 (19.9–22.9) | 11.2 (9.1–13.5) | 12.9 (10.9–15.2) | 10.2 (8.1–12.7) | 9.7 (7.8–12.0) |
| Running: degrees away from the recorded person ↓ | 36.8 (36.1–37.5) | cannot do it | 19.1 (16.4–21.9) | 21.5 (18.6–24.6) | 18.9 (15.2–23.0) | 17.2 (13.7–21.1) |
| Jumping: degrees away from the recorded person ↓ | 43.4 (42.7–44.2) | cannot do it | 26.7 (24.0–29.5) | 24.0 (21.2–27.2) | 21.1 (16.7–25.9) | 20.1 (15.7–24.9) |
| Waving: degrees away from the recorded person ↓ | 27.8 (27.1–28.4) | cannot do it | 10.0 (8.8–11.4) | 10.7 (9.3–12.1) | 10.9 (9.6–12.4) | 5.2 (4.2–6.4) |
| Walking: overlap with the true frames ↑ | 0.41 | 0.42 | 0.45 | 0.57 | 0.81 | 1.00 |
| Running: overlap with the true frames ↑ | 0.34 | cannot do it | 0.40 | 0.52 | 0.74 | 1.00 |
| Jumping: overlap with the true frames ↑ | 0.27 | cannot do it | 0.29 | 0.43 | 0.53 | 1.00 |
| Waving: overlap with the true frames ↑ | 0.53 | cannot do it | 0.65 | 0.64 | 0.68 | 1.00 |
| Walking: difference in look from the true frames (LPIPS) ↓ | 0.504 | 0.487 | 0.470 | 0.365 | 0.132 | 0 |
| Same character, walking against running: degrees apart | 0 | 0, it has one motion | 20.4 | 22.1 | 24.7 | 25.6 |
| Same character, walking against jumping: degrees apart | 0 | 0, it has one motion | 27.7 | 31.1 | 36.4 | 37.0 |

- The old walk against the picture that does not move, both measured the old system's way: 21.4 and 21.2 degrees, no clear difference (-0.1 degrees, 95% range -0.2 to +0.1; better on 15 of 37). Seen from the front, where the old system draws, it overlaps the true frames by 0.55, the picture that does not move by 0.54.

<!-- end -->

<!-- table:how -->

How to read the table. The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift, and the better view counts. Overlap and LPIPS are with frames seen from the side (waving: from the front) for every system. "True frames" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

<!-- end -->

### The side view alone

<!-- table:turn-synthetic -->

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.420 (0.379–0.459) | 0.462 (0.441–0.484) | 39.7% |
| FLUX.2 [klein], not trained | 0.537 (0.492–0.581) | 0.369 (0.344–0.394) | 72.6% |
| True side view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 87.1% |


<!-- end -->

![Front picture, untrained model, ours, truth](Visuals/final/turn.png)

*Figure 4. Five random test characters. Rows: given front picture, FLUX.2 [klein] without training, with our training, truth.*

On real drawings nobody knows the true side view, so two other questions are asked: is the pose the one that was asked
for, and can a model that knows nothing about our work (SigLIP 2) still find the original among all 40?

<!-- table:turn-real -->

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 57.7% | 70.0% | 80.0% |

<!-- end -->

### Is it still one fixed motion? No

![One character walking, running, jumping](Visuals/final/one_character.png)

*Figure 5. One character, three motions.*

![Six characters and their skeletons](Visuals/final/own_skeletons.png)

*Figure 6. Each character has its own bone lengths.*

Both facts are also automatic tests (`Code/pipeline/test_chain.py`): the same character with two motions must give two
results, and two bodies must give two skeletons.

### Does the motion suit the character?

![Twelve characters, each with the way of walking that the program chose for it](Visuals/final/cast.gif)

*Figure 7. The program chose how each one walks. We made these twelve pictures from a sentence (`Code/demo/cast.py`), for
showing only. No measurement uses them.*

SigLIP 2 compares the picture with 21 kinds of character. Each kind has its own recorded way of walking and its own action.
How often the choice is right stands in the next table.

### The other parts

<!-- table:pieces -->

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Body parts, 364 pictures of 3D characters (front / side) | mean IoU of 12 parts | 0.86 / 0.81 | our rule without training: 0.62 / 0.50 | `parts/parts1.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | always the same answer: 20.7% | `motion/choice.json` |

<!-- end -->

### Time and memory

<!-- table:speed -->

Not measured yet.

<!-- end -->

### Where it fails

![Failures](Visuals/final/failures.png)

*Figure 8. Failures, as they came out. Causes and counts: [Report.md](Report.md#6-where-it-fails).*

## Data

Nothing here is stored in the repository; the scripts in `Code/data` download it. Sources, licences and the sentence CMU
asks for: [Data/SOURCES.md](Data/SOURCES.md).

| Set | Used for | Size | Licence |
|---|---|---|---|
| Amateur Drawings (Meta), a part of it | joints; test on real drawings | 6,059 training, 566 validation, 1,176 test drawings; 40 of the test drawings for the animation test | labels CC BY-NC 4.0, so non-commercial |
| 3D avatars (ToxSam), drawn by us in 11 styles | front and side pairs, body parts, synthetic test | 7,604 pairs of 350 characters; 38 other characters for the test | CC0 |
| Motion capture (CMU, 100STYLE) | the motions | 52 repeating motions | free with credit; CC BY 4.0 |
| Generated characters (Stable Diffusion 1.5, DreamShaper 8) | joints only, first version | 2 x 2,000 pictures | OpenRAIL-M |
| Show characters (FLUX.2 [klein], from a sentence; `Data/cast`) | figures and the live demo, in no measurement | 12 pictures | ours |

![Training pairs](Visuals/training_pairs.jpg)

*Figure 9. Training pairs. Given: the front picture and the skeleton. To learn: the side picture.*

- **How a pair is made.** There is no public set of the same drawn character from the front and from the side. A 3D
  avatar is posed twice and drawn by our own renderer in one of 11 styles (flat, ink, pencil, crayon, marker, scribble,
  pixel art and more), with random colours, line widths and plain backgrounds. Joints and body parts are exact.
- **Split by character.** A character belongs to the test when a checksum of its name says so (10%). None of the 38 test
  characters is in a training pair. But 8 of them come from a series whose bodies also occur in the training, with other
  clothes ([sisters.json](Results/turn/sisters.json)), so the results are also given without them.
- **Tuned on other drawings.** The 40 test drawings were taken by a rule written down before any result
  (`Code/eval/real_set.py`). For looking and tuning we used 24 other drawings and some validation drawings. Three
  exceptions: one test drawing made the program stop and one stick figure lost its back line, and we repaired both; and we
  had seen test results of the untrained model before the last rules (joints on the drawn limbs, capes and hems, background
  colour) were written.

## Models and training

| | Side view (LoRA) | Body parts | Joints |
|---|---|---|---|
| Starts from | FLUX.2 [klein] base 4B, frozen | ResNet-34, ImageNet | ViTPose-B |
| Trained numbers | 38.8 million (rank 32) | 24.5 million | 85.9 million |
| Training data | 7,604 pairs | 15,208 pictures | 6,059 drawings + 2,693 generated |
| Steps, batch | 3,000 x 2 pairs | 3 epochs x 5 pictures | 1,890 x 32 |
| Optimiser, learning rate | AdamW, 0.0001, cosine | AdamW, 0.0006, one cycle | AdamW, 0.0002 head, 0.00002 body |
| Loss | flow matching, the figure counts 4 times the background | cross-entropy + Dice | heat maps |
| Which checkpoint | the last one, fixed before training | the last one | best on validation drawings |

One RTX 4080 (16 GB). Seeds are fixed in the scripts. Training of the LoRA also runs in 4 GB of a card (`--file`).
The held-out curve is in [Results/comparison.md](Results/comparison.md#learning-or-memorising).

### The exact prompts

The drawing model always gets the same sentence. The picture and the skeleton carry all the information; the text never
describes the character:

> Redraw the character of image 1 from the side, facing right, in the pose of the skeleton in image 2. The same character:
> same clothes, same colours, same proportions, same drawing style. Plain empty background.

For a front view with free arms: "... from the front, facing the viewer, ..." instead of "from the side, facing right".
Every prompt we ever sent, with seeds: [Results/prompts.json](Results/prompts.json).

## Measure and train it yourself

`python` below is `.work\venv\Scripts\python.exe`, always started from the folder of the repository.

| What | Command |
|---|---|
| Models needed for training (16 GB more) | `python Code/data/grab.py train` |
| 3D characters and motion recordings | `python Code/data/fetch.py avatars motion` |
| Motions from the recordings | `python Code/motion/library.py` |
| Training pairs and test pairs | `python Code/synth3d/pairs.py --split train --n 7600` and `--split test --n 182` |
| The two tests | `python Code/synth3d/test_set.py` (and again with `--sisters`), `python Code/eval/real_set.py` |
| Skeleton rule on unseen characters | `python Code/pipeline/side_skeleton.py check` |
| Train the side view | `python Code/train/turn.py cache --split train`, then `python Code/train/turn.py train --name turn1 --steps 3000` |
| Learning or memorising? | `python Code/train/turn.py check --name turn1 --n 120` |
| Train the body parts | `python Code/train/part_net.py train --name parts1 --epochs 3`, then `test --name parts1` |
| Measure the side view | `python Code/eval/turn_eval.py draw --set real --who ours`, then `score --set real` (also `synthetic`, `untrained`) |
| Measure the animations | `python Code/eval/motion_eval.py make --set real`, then `score --set real` (also `synthetic`) |
| Time and memory | `python Code/eval/speed.py` |
| All tables, also those in this file | `python Code/eval/report.py` |
| Blind vote, old against new | `python Code/eval/vote.py make` writes one page to send to people |
| Before and after videos | `python Code/demo/before_after.py picture.png --motions walk jump` |
| Slides | `python Code/make_final_slides.py` |
| Tests | `python -m pytest -q Code/eval Code/pipeline` |

The joint finder and its data (first version of the project): [Report.md](Report.md#7-the-joint-finder).
No key, account or paid service is needed; optional variables are in [.env.example](.env.example).

## Folders

| Folder | Content |
|---|---|
| `Code/animate_character.py` | the program |
| `Code/pipeline` | cut-out, side skeleton, drawing model, body parts, puppet, fitting the motion |
| `Code/motion` | reading recordings, the 52 motions |
| `Code/synth3d` | 3D characters, drawing styles, pairs, synthetic test |
| `Code/train`, `Code/eval`, `Code/data`, `Code/demo` | training, measuring, downloads, live demo and figures |
| `Code/synth`, `Code/pipeline/animate.py` | the first version: generated pictures for joints, and the old walk |
| `Results` | every measured number, as files |
| `Slides` | proposal, interim and final |

## Limits

- One figure per picture, two legs, seen from the front.
- Hair and long cloth move with the body; they do not swing by themselves.
- A character whose limbs are hidden, or a dark photo of a faint drawing, can come out torn. The program warns when it is
  not sure where the figure is.
- The drawings in `Results/` and `Visuals/` that come from Amateur Drawings are Meta's data, shown for evaluation only.

## References

- Smith et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG. [arXiv 2303.12741](https://arxiv.org/abs/2303.12741)
- Smith, He, Ye (2025). Animating Childlike Drawings with 2.5D Character Rigs. [arXiv 2502.17866](https://arxiv.org/abs/2502.17866)
- Zhou et al. (2024). DrawingSpinUp: 3D Animation from Single Character Drawings. SIGGRAPH Asia. [arXiv 2409.08615](https://arxiv.org/abs/2409.08615)
- Peng et al. (2024). CharacterGen. ACM TOG. [arXiv 2402.17214](https://arxiv.org/abs/2402.17214)
- Hsieh, Zhang, Yan (2024). Sprite Sheet Diffusion. [arXiv 2412.03685](https://arxiv.org/abs/2412.03685)
- Hu et al. (2021). LoRA. [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)
- Xu et al. (2022). ViTPose. [arXiv 2204.12484](https://arxiv.org/abs/2204.12484)
- Tschannen et al. (2025). SigLIP 2. [arXiv 2502.14786](https://arxiv.org/abs/2502.14786)
- Mason, Starke, Komura (2022). 100STYLE. [zenodo.org/record/8127870](https://zenodo.org/record/8127870)

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
