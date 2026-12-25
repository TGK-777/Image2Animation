# Image2Animation

**One picture of a character in, animations that suit that character out.**

![Characters of different styles, each moving in its own way](Visuals/final/hero_white.gif)

*Figure 1. Every character here was one still picture. Each one has its own skeleton and its own recorded motion.*

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov.

- [Final slides (PPTX)](Slides/Final/Image2Animation.pptx), [PDF](Slides/Final/Image2Animation.pdf)
- [What we ran, in plain words, with the exact prompts, and the questions a professor may ask](Explained.md)
- [All results](Results/comparison.md), [full report](Report.md), [data and licences](Data/SOURCES.md)

## Run it

Windows, Python 3.14, an NVIDIA card (made on an RTX 4080, also tried with only 3 GB of it: slower, the same program). Time and memory: [see below](#time-and-memory). Without such a card
the program cannot draw, but finished results, such as `play.html`, open on every computer.

```powershell
.\setup.bat                       # once: packages, published models (9.6 GB), our trained weights (0.3 GB)
.\animate.bat hero.png            # one picture in, a folder of animations out
```

You can also drop a picture on `animate.bat`, or run `demo.bat` and drop it into a web page. Nothing is sent anywhere.

The folder `out\hero` then holds a GIF and an MP4 of every motion (standing still is only in the page and the sheet),
`sheet.png` with `sheet.json` for a game engine,
`play.html` (walk around with the arrow keys, works without internet), `steps.png` (what happened on the way) and
`info.json`. Without further words the program looks at the character and chooses fitting motions. To choose yourself:

```powershell
.\animate.bat hero.png --motions walk run jump wave
```

Did the side view come out wrong? Another random start draws another one, and sometimes that helps: `.\animate.bat hero.png --seed 6`, or the
button "Draw it again" in the web page.

Does the character have only one arm or one leg, or none? Say what is missing, left and right as you see them in the picture:
`.\animate.bat pirate.png --without left-leg` (or `right-leg`, `left-arm`, `right-arm`, `arms`, `legs`), or tick it in the web page.
With one leg it hops. [How well that works](#a-missing-arm-or-leg).

## Why

A drawn character stands still until someone cuts it into parts and places bones, or draws every frame by hand. That is
slow work for a small game studio, a teacher or a child. The need is real: Meta's demo that animates children's drawings
was used by millions of people (Smith et al. 2023).

**Problem.** Our first version gave every character the same small step. A front drawing does not show the side of the
body, so there was nothing to walk with, and the motion was one formula for everybody.

![The same four pictures: first version above, now below](Visuals/final/old_new.gif)

*Figure 2. The same four pictures, chosen by us. Above: our first version. Below: the program now, with the way of walking it chose for each.
The wizard's staff and the knight's sword are missing below: the drawing model left them out of the side view.*

**Goal.** Characters must differ from each other, and one character must be able to do different things. Scope: one
two-legged figure per picture, seen from the front, in any drawing style.

## How it works

![The six steps, on one real run](Visuals/final/pipeline.png)

*Figure 3. The six steps, with the pictures of one run.*

| Step | What does it | Ours or reused |
|---|---|---|
| 1. Cut the character out | U-2-Net, and our own method for drawings on paper | reused + ours |
| 2. Find 19 joints | 17 by ViTPose-B, fine-tuned on real drawings and generated characters; the two toe tips by a fixed rule | trained by us |
| 3. Predict the skeleton from the side | a linear rule, fitted on 3,442 pairs of 3D characters | ours |
| 4. Draw the character from the side, in a pose made for animation | FLUX.2 [klein] 4B with our LoRA | trained by us |
| 5. Say which pixel belongs to which of 12 body parts | U-Net with a ResNet-34 encoder, then rules for cloth and held things | trained by us |
| 6. Build a layered puppet and move it with a recorded human motion | own bone lengths, planted feet, 52 motions (and 2 ways of hopping on one leg) | ours; recordings from CMU and 100STYLE |

- **Nothing is redrawn between frames.** The side view is drawn once and then moved, so colours and details cannot flicker.
- **Waving and dancing** are seen from the front. If the arms are free, the character's own picture moves, untouched. If not,
  the model first draws a front view with free arms.
- **Which motion?** SigLIP 2 compares the picture with 21 kinds of character; a table written by us says how each kind moves. A knight marches, a ninja sneaks.

## Results

Real drawings and 3D characters (synthetic) are always reported apart. All numbers are measured on the finished frames by
the same joint finder for every system. In brackets: 95% range over resampled characters.

### 40 real drawings, never used in training

Taken at random among the drawings that we keep for testing (15% of the files, by a checksum of the file name) and that are complete, upright
and at least 300 pixels tall. Every version gets the same picture: the photo, cut to the box that the dataset gives for the figure, with 8% around it.

<!-- table:motion-real -->

|  | Given picture, not moving | Old system | Recorded motion on the front picture | New, drawing model not trained | New system |
|---|---|---|---|---|---|
| The program ran to the end | – | 40 of 40 | 40 of 40 | 40 of 40 | 40 of 40 |
| Walking: degrees away from the recorded person ↓ | 35.5 (31.6–39.6) | 34.9 (29.7–40.3) | 20.6 (16.9–24.6) | 19.3 (16.2–22.6) | 15.1 (12.3–18.2) |
| Running: degrees away from the recorded person ↓ | 44.9 (42.2–47.6) | cannot do it | 31.8 (28.6–35.0) | 28.8 (25.3–32.5) | 24.2 (20.7–27.8) |
| Jumping: degrees away from the recorded person ↓ | 52.6 (49.7–55.6) | cannot do it | 38.6 (35.3–42.0) | 35.5 (32.2–38.9) | 31.6 (27.9–35.3) |
| Waving: degrees away from the recorded person ↓ | 37.1 (34.2–40.0) | cannot do it | 21.7 (18.1–25.4) | 20.6 (17.2–24.1) | 20.4 (17.0–24.1) |
| Same character, walking against running: degrees apart | 0 | 0, it has one motion | 20.5 | 23.9 | 26.3 |
| Same character, walking against jumping: degrees apart | 0 | 0, it has one motion | 25.4 | 32.3 | 33.9 |

- The new walk against the picture that does not move: 20.4 degrees closer to the recorded person (95% range 16.0 to 24.8; better on 38 of 40).
- The new walk against the old system: 19.8 degrees closer to the recorded person (95% range 14.2 to 25.5; better on 33 of 40).
- The new walk against recorded motion on the front picture: 5.4 degrees closer to the recorded person (95% range 2.4 to 8.7; better on 29 of 40).
- The new walk against the untrained drawing model: 4.2 degrees closer to the recorded person (95% range 1.4 to 6.9; better on 29 of 40).
- Running, against recorded motion on the front picture: 7.6 degrees closer (95% range 4.9 to 10.5; better on 31 of 40); against the untrained drawing model: 4.6 degrees closer (95% range 2.0 to 7.3; better on 28 of 40).
- Jumping, against recorded motion on the front picture: 7.0 degrees closer (95% range 3.3 to 10.7; better on 29 of 40); against the untrained drawing model: 3.9 degrees closer (95% range 0.7 to 7.0; better on 28 of 40).
- The old walk against the picture that does not move, both measured the old system's way: 34.9 and 34.0 degrees, no clear difference (-0.9 degrees, 95% range -4.4 to +2.5; better on 19 of 40).
- Every character gets its own skeleton: the legs take 7% to 45% of the height. Compared with the joints marked in the dataset they are 5.3 points off on average; with one skeleton for everybody it would be 7.6 points.
- Looked through by eye: 29 of 40 keep their character and move (8 look right, 21 have a flaw in one part), 11 went wrong ([which and why](Report.md#6-where-it-fails)).

<!-- end -->

![The first eight drawings of the test list](Visuals/final/real.gif)

*Figure 4. Numbers 1 to 8 of the test list; the four motions take turns, so neither the drawings nor the motions were picked. By our strict look
[below](#where-it-fails) number 2 went wrong (from the side it got a second tail) and numbers 3 to 6 have a small flaw in one part. Drawings: Amateur Drawings, Meta.*

**Videos: the old system beside the new one, on the same picture; we chose these pictures.** Real drawings [00](Visuals/before_after/real00.mp4), [02](Visuals/before_after/real02.mp4),
[08](Visuals/before_after/real08.mp4), [09](Visuals/before_after/real09.mp4), and one that fails: [24](Visuals/before_after/real24_failure.mp4). Other characters:
[adventurer](Visuals/before_after/char01_cartoon_adventurer.mp4), [pixel knight](Visuals/before_after/char02_pixel_knight.mp4), [swordsman](Visuals/before_after/char03_anime_swordsman.mp4),
[little wizard](Visuals/before_after/char04_chibi_wizard.mp4), [zombie](Visuals/before_after/zombie.mp4), [robot](Visuals/before_after/robot.mp4), [princess](Visuals/before_after/princess.mp4),
[superhero](Visuals/before_after/superhero.mp4), and [all eight walking over one floor](Visuals/before_after/parade.mp4).

### 38 three-dimensional characters, never used in training (the true frames are known)

<!-- table:motion-synthetic -->

|  | Given picture, not moving | Old system | Recorded motion on the front picture | New, drawing model not trained | New system | New, with the true side view and joints | True frames |
|---|---|---|---|---|---|---|---|
| The program ran to the end | – | 37 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | – |
| Walking: degrees away from the recorded person ↓ | 22.4 (21.3–23.6) | 21.4 (19.9–22.9) | 11.1 (9.0–13.5) | 11.2 (9.2–13.5) | 9.1 (7.1–11.4) | 10.3 (8.0–13.1) | 9.7 (7.8–12.0) |
| Running: degrees away from the recorded person ↓ | 36.8 (36.1–37.5) | cannot do it | 19.2 (16.6–22.0) | 18.6 (15.8–21.6) | 17.3 (13.9–21.0) | 18.0 (14.4–21.9) | 17.2 (13.7–21.1) |
| Jumping: degrees away from the recorded person ↓ | 43.5 (42.7–44.2) | cannot do it | 26.8 (24.2–29.6) | 22.4 (18.8–26.4) | 19.3 (15.6–23.2) | 21.0 (16.7–25.6) | 20.1 (15.7–24.9) |
| Waving: degrees away from the recorded person ↓ | 27.8 (27.1–28.4) | cannot do it | 10.0 (8.8–11.4) | 9.9 (8.7–11.3) | 9.9 (8.6–11.2) | 10.9 (9.6–12.5) | 5.2 (4.2–6.4) |
| Walking: overlap with the true frames ↑ | 0.41 | 0.42 | 0.45 | 0.58 | 0.62 | 0.81 | 1.00 |
| Running: overlap with the true frames ↑ | 0.34 | cannot do it | 0.40 | 0.54 | 0.58 | 0.75 | 1.00 |
| Jumping: overlap with the true frames ↑ | 0.27 | cannot do it | 0.29 | 0.44 | 0.48 | 0.53 | 1.00 |
| Waving: overlap with the true frames ↑ | 0.53 | cannot do it | 0.65 | 0.65 | 0.65 | 0.68 | 1.00 |
| Walking: difference in look from the true frames (LPIPS) ↓ | 0.504 | 0.487 | 0.470 | 0.354 | 0.316 | 0.133 | 0 |
| Same character, walking against running: degrees apart | 0 | 0, it has one motion | 20.3 | 22.3 | 24.7 | 25.5 | 25.6 |
| Same character, walking against jumping: degrees apart | 0 | 0, it has one motion | 27.7 | 32.7 | 34.8 | 36.5 | 37.0 |

- The new walk against the picture that does not move: 13.3 degrees closer to the recorded person (95% range 11.2 to 15.3; better on 36 of 38).
  Overlap with the true frames: 0.22 more (95% range 0.18 to 0.25; better on 36 of 38).
- The new walk against the old system: 12.2 degrees closer to the recorded person (95% range 9.8 to 14.4; better on 35 of 37).
  Overlap with the true frames: 0.20 more (95% range 0.16 to 0.24; better on 35 of 37).
  That is seen from the side. Each in the view that it draws (the old system from the front): 0.08 more (95% range 0.01 to 0.14; better on 29 of 37).
- The new walk against recorded motion on the front picture: 2.0 degrees closer to the recorded person (95% range 0.3 to 4.0; better on 31 of 38).
  Overlap with the true frames: 0.17 more (95% range 0.14 to 0.20; better on 37 of 38).
- The new walk against the untrained drawing model: 2.1 degrees closer to the recorded person (95% range 0.9 to 3.4; better on 25 of 38).
  Overlap with the true frames: 0.04 more (95% range 0.03 to 0.06; better on 29 of 38).
- Running, against recorded motion on the front picture: no clear difference (+1.9 degrees, 95% range -0.3 to +3.9; better on 29 of 38); against the untrained drawing model: no clear difference (+1.3 degrees, 95% range -0.5 to +2.9; better on 26 of 38).
- Jumping, against recorded motion on the front picture: 7.5 degrees closer (95% range 5.3 to 9.8; better on 32 of 38); against the untrained drawing model: 3.1 degrees closer (95% range 1.3 to 4.8; better on 28 of 38).
- The old walk against the picture that does not move, both measured the old system's way: 21.4 and 21.4 degrees, no clear difference (0.0 degrees, 95% range -0.2 to +0.1; better on 17 of 37). Seen from the front, where the old system draws, it overlaps the true frames by 0.55, the picture that does not move by 0.54.
- Every character gets its own skeleton: the legs take 16% to 60% of the height. Compared with the true ones they are 3.1 points off on average; with one skeleton for everybody it would be 6.9 points.
- 8 of the 38 characters have the body of a training character, in other clothes ([sisters.json](Results/turn/sisters.json)). Without them the new walk is 9.9 degrees off and overlaps the true frames by 0.61.

<!-- end -->

<!-- table:how -->

How to read the table.

- **Degrees away from the recorded person:** the directions of upper arms, forearms, thighs, shins and trunk in the finished frames against the recording, averaged over 12 moments of the motion. From the side, left and right limbs may be exchanged, because the joint finder mixes them up there.
- **Who is given what.** The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift; for the degrees the better view counts.
- **Degrees apart:** the same measure between two motions of one character, at the time shift where they are most alike.
- **Overlap and LPIPS** are with frames seen from the side (waving: from the front) for every system, after both were brought to the same height and floor.
- **True frames** are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

<!-- end -->

### The side view alone

<!-- table:turn-synthetic -->

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.420 (0.379–0.459) | 0.462 (0.440–0.484) | 39.7% |
| FLUX.2 [klein], not trained | 0.533 (0.488–0.577) | 0.367 (0.342–0.391) | 72.6% |
| FLUX.2 [klein], our training | 0.646 (0.592–0.692) | 0.270 (0.244–0.298) | 81.1% |
| True side view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 87.1% |

- Our training against none, on the same characters: overlap 0.11 higher (95% range 0.09 to 0.14; better on 35 of 38).
- 8 of the 38 characters have the body of a training character, in other clothes. On the other 30: overlap 0.62 after our training, 0.51 without it.

<!-- end -->

![Front picture, untrained model, ours, truth](Visuals/final/turn.png)

*Figure 5. Five random test characters. Rows: given front picture, FLUX.2 [klein] without training, with our training, truth.*

On real drawings nobody knows the true side view, so two other questions are asked: is the pose the one that was asked
for, and can a model that knows nothing about our work (SigLIP 2) still find the original among all 40?

<!-- table:turn-real -->

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 61.5% | 75.0% | 77.5% |
| FLUX.2 [klein], our training | 75.0% | 82.5% | 92.5% |

- Our training against none, on the same drawings: joints 13.5 points higher (95% range 7.1 to 19.6; better on 27 of 40).
- Recognised first of all: 33 drawings instead of 30, not a clear difference (95% range -2 to +18 points).
- Recognised among the first three: 37 drawings instead of 31, a clear difference (95% range +5 to +28 points).

<!-- end -->

### Is it still one fixed motion? No

![One character walking, running, jumping](Visuals/final/one_character.png)

*Figure 6. One character, three motions.*

![Six characters and their skeletons](Visuals/final/own_skeletons.png)

*Figure 7. Each character has its own bone lengths.*

Both facts are also automatic tests (`Code/pipeline/test_chain.py`): the same character with two motions must give two
results, and two bodies must give two skeletons.

### Does the motion suit the character?

![Twelve characters, each with the way of walking that the program chose for it](Visuals/final/cast.gif)

*Figure 8. The program chose how each one walks. We made these twelve pictures from a sentence (`Code/demo/cast.py`), for
showing only. No measurement uses them.*

SigLIP 2 compares the picture with 21 kinds of character. Each kind has its own recorded way of walking and an action that fits it;
that table is ours ([pick_motion.py](Code/pipeline/pick_motion.py)), the model only recognises the kind.
How often it recognises the right kind stands in the next table. The generated pictures cover 13 of the 21 kinds. For the 40 real drawings
nobody knows what the artist meant, so the kinds that fit were first written down by eye, by the AI assistant ([list](Results/motion/kinds_by_eye.json)).
Something special (a dinosaur, a princess, a cat) is recognised in <!-- n:choice_real.special_right -->15<!-- end --> of <!-- n:choice_real.special_all -->17<!-- end --> drawings, plain people in <!-- n:choice_real.people_right -->14<!-- end --> of <!-- n:choice_real.people_all -->23<!-- end -->: the others were mostly
taken for a dancer or an animal. Penguins, athletes and dancers were in no test.
Whether a walk *suits* a character is not measured: you see it, or you do not.

### The other parts

<!-- table:pieces -->

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Body parts, 364 pictures of 3D characters (front / side) | mean IoU of 12 parts | 0.86 / 0.81 | our rule without training: 0.62 / 0.50 | `parts/parts1.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | always the same answer: 20.7% | `motion/choice.json` |
| Kind of character recognised, 40 real drawings | right (kinds that fit, written down by eye) | 72.5% | always the same answer: 52.5% | `motion/choice_real.json` |

<!-- end -->

### Is it luck?

The drawing model starts from random noise. Every result here was made with one fixed start (seed 5). The same 40 drawings with two others:

<!-- table:seeds -->

| 40 real drawings, walking | Seed 5, used for every other result | Seed 6 | Seed 7 |
|---|---|---|---|
| Degrees away from the recorded person ↓ | 15.1 | 13.6 | 14.9 |
| Went wrong, judged by eye ↓ | 11 of 40 | 12 of 40 | 11 of 40 |

- A single drawing can come out better or worse: 5.5 degrees between its best and its worst walk, on average.
- The same 9 drawings went wrong all three times: there the reason lies in the picture or its cut-out, not in bad luck. Only 2 of the 11 first failures came out well enough with another seed (`Results/motion/seeds_by_eye.json`).
- The same seed gives nearly the same pictures: of 10 runs repeated hours later 5 came out exactly the same, the others with at most 3.1% of the pixels changed.

<!-- end -->

### Time and memory

<!-- table:speed -->

From the picture to 5 to 6 motions, 4 to 5 of them as GIF and MP4, all of them in a sprite sheet and a playable page: **18.5 seconds** (median of 8 real drawings, RTX 4080, up to 6.5 GB of the card, 16 GB of main memory), after 39 seconds for loading the models once. Seconds per step: side view 6, write all files 6, all motions 3, front view 2, cut out, joints 1.

With only 3.0 GB of the card (another training was running on the same card): 32 seconds (median of 8 drawings; a first trial with one drawing took 76), with 11 GB of main memory.

<!-- end -->

### Where it fails

![Failures](Visuals/final/failures.png)

*Figure 9. Four failures, as they came out.*

<!-- n:failures -->29 of the 40 real drawings keep their character and move: 8 look right, 21 have a flaw in one part. 11 went wrong. In 5 of the 11 the cut-out had lost a part of the character. The program itself warned about 5 of the 11. Judged by the AI assistant that helped to build the system, not by people and not blind.<!-- end --> The rule, the reasons and the other flaws: [Report.md](Report.md#6-where-it-fails).

### A missing arm or leg

![Characters without an arm or a leg](Visuals/final/limbs.png)

*Figure 10. All 12 3D characters of this test: the picture, a moment of the walk when the program was not told what is missing, and the same moment
when it was. The one with the mushroom hat got a second arm all the same.*

A separate small test: 8 real drawings without arms or without legs, none of them among the 40, and 12 of the 3D test characters with one
or two limbs taken off. Every one was animated twice, once without a word and once with `--without`. A first round showed that an only arm or
leg came apart when it was on the far side; we changed that rule, and the four characters that had shown it gave their places to four new ones.

<!-- table:limbs -->

| Judged by eye | Right number of arms and legs, not told | Right number of arms and legs, told | Keeps its character and moves, told |
|---|---|---|---|
| 8 real drawings without arms or without legs | 0 of 8 | 5 of 8 | 4 of 8 |
| 12 3D characters with one or two limbs taken off | 0 of 12 | 11 of 12 | 10 of 12 |

- Not told, the drawing model invented the missing arm or leg 20 times in 20. Told, the number was still wrong 4 times: a second arm, a raised arm that stayed beside two new ones, a leg with a shoe, two feathers of a tail that became arms.
- The drawn side view of the 3D characters overlaps the true one by 0.59 when the program was told what is missing, and by 0.52 when it was not.
- Why the program does not decide it by itself: the joint finder also gives joints for limbs that are not there. It is less sure of them, but the two overlap: 0.08 to 0.57 for missing limbs, 0.22 to 0.92 for the others (1 is certain).
- Judged by the AI assistant, not by people and not blind. Every verdict, with its reason: `Results/motion/limbs.json`.

<!-- end -->

## Data

Nothing here is stored in the repository; the scripts in `Code/data` download it. Sources, licences and the sentence CMU
asks for: [Data/SOURCES.md](Data/SOURCES.md).

| Set | Used for | Size | Licence |
|---|---|---|---|
| Amateur Drawings (Meta), a part of it | joints; test on real drawings | 6,059 training, 566 validation, 1,176 test drawings; 40 of the test drawings for the animation test | labels CC BY-NC 4.0, so non-commercial |
| 3D avatars (ToxSam), drawn by us in 11 styles | front and side pairs, body parts, synthetic test | 7,604 pairs of 350 characters; 38 other characters for the test | CC0 |
| Motion capture (CMU, 100STYLE) | the motions | 52 repeating motions, and 2 of hopping on one leg | free with credit; CC BY 4.0 |
| Generated characters (Stable Diffusion 1.5, DreamShaper 8) | joints only, first version | 2 x 2,000 pictures | OpenRAIL-M |
| Show characters (FLUX.2 [klein], from a sentence; `Data/cast`) | figures and the live demo, in no measurement | 12 pictures | ours |

![Training pairs](Visuals/training_pairs.jpg)

*Figure 11. Training pairs. Given: the front picture and the skeleton. To learn: the side picture.*

- **How a pair is made.** We found no public set of the same drawn character from the front and from the side. A 3D
  avatar is posed twice and drawn by our own renderer in one of 11 styles (flat, ink, pencil, crayon, marker, scribble,
  pixel art and more), with random colours, line widths and plain backgrounds. Joints and body parts are exact.
- **Split.** A 3D character belongs to the test, with all its pictures, when a checksum of its name says so (10%). Drawings and generated
  pictures are split by file, also by a checksum. The motions are not split: test characters do the same recorded motions. None of the 38 test
  characters is in a training pair. But 8 of them come from a series whose bodies also occur in the training, with other
  clothes ([sisters.json](Results/turn/sisters.json)), so the results are also given without them.
- **Tuned on other drawings.** The 40 test drawings were taken by a rule written down before any result
  (`Code/eval/real_set.py`). For looking and tuning we used 24 other drawings, and 60 more while the cut-out was written. Three
  exceptions: one test drawing made the program stop and one stick figure lost its back line, and we repaired both; and we
  had seen test results before the last rules (joints on the drawn limbs, capes and hems, background colour, light spots in
  armour) were written.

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
Both sentences, and the template, negative prompt and saved examples of the first version: [Results/prompts.json](Results/prompts.json).
The sentences that made the show characters of Figure 8: [Data/cast/prompts.json](Data/cast/prompts.json).

## Measure and train it yourself

`python` below is `.work\venv\Scripts\python.exe`, always started from the folder of the repository.

| What | Command |
|---|---|
| Models needed for training (16 GB more) | `python Code/data/grab.py train` |
| 3D characters and motion recordings | `python Code/data/fetch.py avatars motion` |
| Motions from the recordings | `python Code/motion/library.py` |
| Training pairs and test pairs | `python Code/synth3d/pairs.py --split train --n 4500`, again with `--n 4600 --start 4500 --hand 0.55`, and `--split test --n 240 --hand 0.4`. Some tries are thrown away (7,604 and 182 were left). The avatars were still being downloaded when ours ran, so a repeat gives other pairs of the same kind |
| The two tests | `python Code/synth3d/test_set.py` (and again with `--sisters`); `python Code/eval/real_set.py` (needs the drawings, see the [report](Report.md#7-the-joint-finder)) |
| Skeleton rule on unseen characters | `python Code/pipeline/side_skeleton.py check` |
| Train the side view | `python Code/train/turn.py cache --split train` and `cache --split test`, then `python Code/train/turn.py train --name turn1 --steps 3000` |
| Learning or memorising? | `python Code/train/turn.py check --name turn1 --n 60` |
| Train the body parts | `python Code/train/part_net.py train --name parts1 --epochs 3`, then `test --name parts1` |
| Measure the side view | `python Code/eval/turn_eval.py draw --set real --who ours`, then `score --set real` (also `synthetic`, `untrained`) |
| Measure the animations | `python Code/eval/motion_eval.py make --set real`, again with `--who untrained`, then `score --set real` (also `synthetic`) |
| Other seeds | `python Code/eval/seeds.py draw --seeds 6 7`, then `score --seeds 5 6 7` and `look` |
| A missing arm or leg | `python Code/eval/limbs.py make`, then `run`, `look` and `score` |
| Kind of character | `python Code/eval/pick_eval.py --split real` (also `test`, which needs the generated pictures) |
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
| `Code/motion` | reading recordings, the motions |
| `Code/synth3d` | 3D characters, drawing styles, pairs, synthetic test |
| `Code/train`, `Code/eval`, `Code/data`, `Code/demo` | training, measuring, downloads, live demo and figures |
| `Code/synth`, `Code/pipeline/animate.py` | the first version: generated pictures for joints, and the old walk |
| `Code/smoke` | the tests of the first week: which published tools run on our card |
| `Results` | every measured number, as files |
| `Slides` | proposal, interim and final |

## Limits

- One figure per picture, on two legs (or one), seen from the front.
- A missing arm or leg has to be told; the program does not notice it by itself ([test](#a-missing-arm-or-leg)).
- Hair and long cloth move with the body; they do not swing by themselves.
- A character whose limbs are hidden, or a dark photo of a faint drawing, can come out torn. The program warns when it is
  not sure where the figure is, but it does not notice every failure.
- What the front does not show is made up from the side: a hat may become hair. A staff or a sword held in front can get lost.
- Every number comes from one fixed random start of the drawing model. Two others gave much the same on average, but a single drawing can come out better or worse ([Is it luck?](#is-it-luck)).
- The drawings in `Results/` and `Visuals/` that come from Amateur Drawings are Meta's data, shown for evaluation only.

## How it was made

Code, texts and measurements of this version were written and run with an AI assistant (Claude Code), as the commits say. It also judged by eye
which results look right; no person has done that yet, and the page for a blind vote is ready (`Code/eval/vote.py`).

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
