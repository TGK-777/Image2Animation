# Image2Animation: final report

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov. January 2027.

How to run it: [README.md](README.md). In plain words, for the team: [Explained.md](Explained.md). The result tables below are
written by `Code/eval/report.py` from the files in `Results/`.

## 1. The project

**Need.** A drawn character stands still until someone cuts it into parts and places bones, or draws every frame. Game
makers, teachers and children who have a drawing do not have that time or skill.

**Problem.** From one picture, seen from the front, make the character move the way a person moves, and in a way that suits
this character. The hard part is what the picture does not show: the side of the body, and what is behind an arm.

| | |
|---|---|
| Input | one picture (PNG or JPG) of a two-legged character, any style, with or without a background |
| Output | GIF and MP4 per motion, a sprite sheet for a game engine, a page where the character can be steered |
| Must hold | one character can do different motions; two characters get two skeletons |
| Out of scope | animals on four legs, several figures at once, backs of characters |

## 2. What is new since the interim

| Interim | Final | Evidence |
|---|---|---|
| one walk, the same formula for everybody | 52 motions recorded from people, fitted to each body | section 5, "two motions" |
| the front picture bends, legs slide up and down | the character is drawn once from the side, by a model we trained | section 5, "the side view alone" |
| one sheet of triangles, an arm is glued to the body | separate layers for the body, each arm, each leg and a cape, hidden parts filled in; a network we trained finds them | `Results/parts` |
| the motion does not depend on the character | the program recognises the kind of character and chooses | `Results/motion/choice.json` |
| nobody measured the animation itself | finished frames are measured against the recording and against true frames | `Code/eval/motion_eval.py` |

Reused as they are: FLUX.2 [klein] 4B, U-2-Net, SigLIP 2, the motion recordings, the 3D avatars. Adapted by training:
the drawing model (LoRA), ViTPose-B, ResNet-34 inside our U-Net. Ours: the pairs and their renderer, the rule for the side
skeleton, the puppet, fitting the motion, the tests.

## 3. Previous work

| Work | How the character moves | Side view | Limit, named by its authors or visible in the method |
|---|---|---|---|
| Smith et al. 2023, Animated Drawings | recorded motion bends the front drawing | none | front picture only |
| Smith, He, Ye 2025, 2.5D rigs | pieces of the front drawing, mirrored by view | mirrored pieces | marks by hand; body parts may not overlap |
| Zhou et al. 2024, DrawingSpinUp | a 3D model is rebuilt for each drawing | from 3D | needs a front pose without crossed limbs |
| Peng et al. 2024, CharacterGen | four views are drawn, then a 3D model | drawn, for 3D | anime characters; the result is 3D, not the drawing |
| Hsieh et al. 2024, Sprite Sheet Diffusion | every frame is drawn again from a list of poses | from the poses | details change from frame to frame |
| **Ours** | one side view is drawn once, in a pose made for animation, then moved as a puppet | drawn, for motion | section 6 |

Our baselines come from here: "recorded motion on the front picture" is the idea of Smith et al. 2023, rebuilt with our
own puppet so that only the missing side view differs.

## 4. Method

1. **Cut out.** U-2-Net for ordinary pictures. For a drawing on paper, our own method: ink darker than the paper, closed
   lines filled, faint pencil strengthened first. Other things on the page are dropped with the help of the skeleton.
2. **Joints.** 17 points from ViTPose-B, fine-tuned by us ([section 7](#7-the-joint-finder)), and the two toe tips by a fixed rule: 19 in all.
3. **Skeleton from the side.** Heights and lengths carry over. How far the head, the nose and the feet reach forward cannot
   be seen from the front; a linear rule fitted on <!-- n:side_rule.pairs -->3,442<!-- end --> pairs of 3D characters fills that in. On characters it
   was not fitted on, the typical error of its 11 measures is between <!-- n:side_rule.low -->0.1%<!-- end --> and <!-- n:side_rule.high -->2.1%<!-- end --> of the body height
   (`Results/turn/side_rule.json`).
4. **The side view.** FLUX.2 [klein] 4B gets the front picture, a picture of the wanted skeleton and one fixed sentence, and
   draws the character in an open pose: arms and legs apart, so that every part can be cut out.
5. **Body parts.** A U-Net on ResNet-34 sees the picture and the skeleton and gives each pixel one of 12 parts. Rules then
   repair what a network gets wrong on drawings: no islands, robes stay in one piece, a staff belongs to the hand, a cape
   hangs behind the legs on its own. The drawing model does not hit the asked pose exactly, so the joints are then moved
   to where the drawn limbs really meet.
6. **Puppet.** Body, arms, legs and a cape become layers with their own meshes. What was hidden is filled in, and a missing outline
   is completed. Limbs bend with interpolated angles, so they keep their thickness.
7. **Motion.** The angles come from the recording, the lengths from the character. Standing feet are held in place. Left and
   right limbs get the same length, so an uneven drawing does not limp. A character with one leg gets other recordings: a person who hops on
   one leg, slowly or fast. The user says what is missing (`--without left-leg`); then the skeleton that the drawing model sees has no such
   limb, and no pixel can be given to it. From the side an only arm or leg is always the near one ([test](#a-missing-arm-or-leg)).
8. **Which motion.** SigLIP 2, as published, compares the picture with 86 short descriptions ("a knight in armor", "a
   ninja", "a clown") of 21 kinds of character. The closest description names the kind. Which way of walking and which
   action belong to a kind is a table that we wrote ([pick_motion.py](Code/pipeline/pick_motion.py)): the model recognises,
   the taste is ours.

**Why a drawn side view and not a drawn film?** Drawing every frame lets details change between frames, and costs a
generation per frame. One drawing is made once and then only moved: the drawing model works as long for 8 motions as for one.

**Why FLUX.2 [klein]?** It takes several input pictures, so character and skeleton can both be shown to it; its licence is
Apache 2.0; and 4 billion numbers fit on our 16 GB card.

### Training data: front and side pairs

We found no public set that shows the same drawn character from both sides. We pose free 3D avatars (CC0) twice and draw them with our
own renderer in 11 styles. 7,604 pairs of 350 characters; 6,078 pairs ask for a side view, 1,526 for a front view with free
arms. 4,197 use the open pose, 3,407 a moment of a recorded motion. The answer picture and the skeleton are exact, because
both come from the same 3D character.

**Split.** 3D characters by character, by a checksum of the file name: 10% of them are kept for tests, with all their pictures. Drawings
and generated pictures (for the joints) are split by file, 15% for the test, also by a checksum. The motions are not split: test characters
do the same recorded motions that the training shows.
**Leakage check.** No 3D character is in both lists. But some characters of one series share their body and differ in clothes:
8 of the 38 test characters have such sisters in the training (`Results/turn/sisters.json`, same length of every bone). The
results below are therefore also given without these 8.

### Training

| | Side view | Body parts |
|---|---|---|
| What is trained | LoRA of rank 32 on all attention and feed-forward layers, 38.8 million numbers | the whole network, 24.5 million numbers |
| Loss | flow matching (the model predicts the direction from noise to picture), the figure counts 4 times the background | cross-entropy + 0.5 x Dice |
| Optimiser | AdamW, learning rate 0.0001 with a cosine, 2 pairs per step | AdamW, 0.0006 one-cycle, 5 pictures per step |
| Length | 3,000 steps, fixed before training; <!-- n:training.hours -->3.1<!-- end --> hours on one RTX 4080 | 3 epochs |
| Number format | LoRA in 32 bits. The frozen weights in 16 bits for <!-- n:training.16 -->2,025<!-- end --> steps and in 8 bits for <!-- n:training.8 -->975<!-- end -->, when other work needed the card | 32 bits, calculated in 16 |
| Used checkpoint | the running average at the last step; **nothing was chosen on test characters** | the last epoch |
| Against overfitting | the test characters measured at every 500 steps with the same noise, only to see the curve; nothing was chosen by it | disturbed skeletons, colours, sizes |

We train the published base model and draw with its 4-step version; the LoRA fits both.

## 5. Results

Real drawings and 3D characters are never mixed. The same joint finder looks at the finished frames of every system.

- **Given picture, not moving**: no system at all. It shows what a measure gives when nothing happens.
- **Old system**: the interim version, unchanged.
- **Recorded motion on the front picture**: our puppet without a side view (the idea of Smith et al. 2023).
- **Not trained**: the full new chain with FLUX.2 [klein] as published.
- **New system**: the full chain with our training.
- **True side view and joints**: the new chain with the real side picture of the 3D character and its real joints. In overlap this is
  the best that the animation part can do.

<!-- table:how -->

How to read the table.

- **Degrees away from the recorded person:** the directions of upper arms, forearms, thighs, shins and trunk in the finished frames against the recording, averaged over 12 moments of the motion. From the side, left and right limbs may be exchanged, because the joint finder mixes them up there.
- **Who is given what.** The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift; for the degrees the better view counts.
- **Degrees apart:** the same measure between two motions of one character, at the time shift where they are most alike.
- **Overlap and LPIPS** are with frames seen from the side (waving: from the front) for every system, after both were brought to the same height and floor.
- **True frames** are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

<!-- end -->

**What goes in.** Every version gets the same picture. A real drawing is the photo, cut to the box that the dataset gives for the figure,
with 8% around it, so the program does not have to find the figure on a full page. The 3D characters come with a transparent background, in
4 of the 11 styles (toon, ink, soft, poster): the cut-out is tested on the real drawings only.

### 40 real drawings

Taken at random (`Code/eval/real_set.py`) among the drawings of our own test part that are complete, upright and at least 300 pixels tall.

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

### 38 three-dimensional characters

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

<!-- table:turn-real -->

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 61.5% | 75.0% | 77.5% |
| FLUX.2 [klein], our training | 75.0% | 82.5% | 92.5% |

- Our training against none, on the same drawings: joints 13.5 points higher (95% range 7.1 to 19.6; better on 27 of 40).
- Recognised first of all: 33 drawings instead of 30, not a clear difference (95% range -2 to +18 points).
- Recognised among the first three: 37 drawings instead of 31, a clear difference (95% range +5 to +28 points).

<!-- end -->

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

### What the numbers say

- **The measuring tool has its own error.** On the true frames of a 3D character it is still <!-- n:synthetic.true.walk.angle -->9.7<!-- end --> degrees
  off for walking. The new system, with <!-- n:synthetic.new.walk.angle -->9.1<!-- end -->, is at that level: in degrees nothing more can be seen there.
  With the true side view the walk even measures a little worse (<!-- n:synthetic.perfect.walk.angle -->10.3<!-- end -->), probably because the
  network that measures has also placed the joints of the new system's puppet.
- **What is left is the shape, and both halves lose it.** The new walk overlaps the true frames by <!-- n:synthetic.new.walk.iou -->0.62<!-- end -->, with the
  true side view it is <!-- n:synthetic.perfect.walk.iou -->0.81<!-- end -->. So about half of what is missing comes from the drawn side view and half from the
  animation part. In a jump nearly all of it comes from the animation part
  (<!-- n:synthetic.new.jump.iou -->0.48<!-- end --> and <!-- n:synthetic.perfect.jump.iou -->0.53<!-- end -->), probably also because our head stays upright while the
  person looks down before the jump. We kept that: it looks better on a drawing.
- **The old system was given its better side in degrees only.** Seen from the side its walk overlaps the true frames by
  <!-- n:synthetic.old.walk.iou -->0.42<!-- end -->, seen from the front, where it draws, by <!-- n:synthetic.old.walk.iou_front -->0.55<!-- end -->. The new walk is better
  than both, but against the second the gain is small.
- **What the side view gives.** Against moving the front picture it is little in degrees on 3D characters
  (<!-- n:synthetic.flat.walk.angle -->11.1<!-- end --> to <!-- n:synthetic.new.walk.angle -->9.1<!-- end -->) and more on real drawings (<!-- n:real.flat.walk.angle -->20.6<!-- end --> to <!-- n:real.new.walk.angle -->15.1<!-- end -->). What it gives most is the
  shape: the overlap goes from <!-- n:synthetic.flat.walk.iou -->0.45<!-- end --> to <!-- n:synthetic.new.walk.iou -->0.62<!-- end -->.
- **What our training gives.** The walk on real drawings goes from <!-- n:real.untrained.walk.angle -->19.3<!-- end --> to <!-- n:real.new.walk.angle -->15.1<!-- end --> degrees, on 3D characters from
  <!-- n:synthetic.untrained.walk.angle -->11.2<!-- end --> to <!-- n:synthetic.new.walk.angle -->9.1<!-- end -->. Running and jumping gain on real drawings too; on 3D characters the gain
  in running is not clear. For waving the training gives nothing (<!-- n:real.untrained.wave.angle -->20.6<!-- end --> and <!-- n:real.new.wave.angle -->20.4<!-- end --> on drawings), and that is expected: there
  the character's own picture moves, and it is redrawn only when the arms are not free.
- **Is it still the same character?** Among the first three guesses the original is found more often after our training, and that is clear;
  as the first guess the difference is not clear.
- **Does the motion suit the character?** Only the first half is measured: whether the kind of character is recognised. The generated
  pictures cover 13 of the 21 kinds. For the 40 real drawings the kinds that fit were written down by eye before the program was asked, by the AI
  assistant ([kinds_by_eye.json](Results/motion/kinds_by_eye.json)): <!-- n:choice_real.right -->29<!-- end --> of <!-- n:choice_real.all -->40<!-- end --> right, where always the same answer gives <!-- n:choice_real.same -->21<!-- end -->. Something special (a dinosaur,
  a princess, a cat) is recognised in <!-- n:choice_real.special_right -->15<!-- end --> of <!-- n:choice_real.special_all -->17<!-- end --> drawings, plain people in <!-- n:choice_real.people_right -->14<!-- end --> of <!-- n:choice_real.people_all -->23<!-- end -->; the others were mostly taken for a dancer or an
  animal. Penguins, athletes and dancers were in no test. That a certain walk suits a certain kind is our taste; it is shown, not measured.
- On real drawings the numbers of every system are worse than on 3D characters. Part of that is the measuring tool, which
  is less sure on drawings; there are no true frames to tell how much.

## 6. Where it fails

<!-- table:failures -->

29 of the 40 real drawings keep their character and move: 8 look right, 21 have a flaw in one part. 11 went wrong. In 5 of the 11 the cut-out had lost a part of the character. The program itself warned about 5 of the 11. Judged by the AI assistant that helped to build the system, not by people and not blind.

All four motions of every drawing were looked at, on white and on a coloured ground, where holes and torn pieces are seen. The rule:

- **Right:** the character is right in all four motions; at most something so small or so short that one has to look for it, such as a white piece at the hip in the deepest crouch.
- **Flaw in one part:** the character is right and moves, but something small is wrong through a whole motion: a tear, an opened outline, a detail that changed, a scrap of the page that moves along.
- **Went wrong:** the character itself comes out wrong: a large part of it (hair, head, limb, tail, body) is lost or invented, a hand or leg does not move with it, or the lines of the page are all over it.

The line between the first two is a matter of strictness: a sharp eye finds something small in nearly every result. In 6 of the 21 with a flaw a scrap of the page moves along (its shadow, a strip of paper, a loose line); who calls these wrong too gets 17 of 40. This is a second, stricter look, made after an independent check of our texts. The first one had counted 18 right, 13 with a flaw and 9 wrong. The verdict on every drawing, with its reason, is in `Results/motion/failures.json`. A blind vote by people is prepared (`Code/eval/vote.py`) but not done yet.

5 of the 11 went wrong in the cut-out. Of the others, three do not show a standing figure with arms and legs (a cup with loose hands, hair far bigger than its figure, a shape without limbs), on one page of an exercise book the ruled lines were taken for the drawing, in one faint pencil drawing the legs could not be told from the body, and one dinosaur got a second tail. The warning (mean certainty of the joints below 0.5) also came for 2 of the other 29. Of the 38 3D characters one went wrong by the same rule: a ghost with a pumpkin head whose hands float beside it, without arms: arms were invented. The most visible flaw of the others is that stiff bodies, such as a coffee cup, bend in the crouch before a jump.

On average the measured degrees go with the eye: the new walk is 12.5 degrees away from the recorded person on the drawings that look right, 13.8 on those with a flaw in one part and 19.7 on those that went wrong. For a single drawing the degrees say little: one that went wrong (real24) is 4.9 degrees off, place 2 of 40. They see how a figure moves, not whether it is still the same character.

| What is seen | Why |
|---|---|
| Another person came out | The pencil outline is open. The cut-out lost the inside, the model invented the rest. |
| The ruled lines came along | An exercise book: lines that touch the figure were taken for a part of it. |
| One hand floats in the air | The cup has hands but no arms. The model added arms with new hands and kept an old one. |
| A second tail came out | The tail is drawn beside the body. From the side the model drew one behind and one in front. |
| The floor follows the foot | The line under the character touches its foot and was taken for a part of the leg. |
| The hair moves, nobody walks | The hair is far bigger than the figure. The program expects a standing figure with arms and legs. |
| A leg stays behind | A faint pencil line, white on white: the legs cannot be told from the body. |
| A long dress splits between the legs | Cloth follows the leg it lies on. It does not swing by itself. |
| A tail or a staff is lost | The drawing model left it out of the side view. |
| A coffee cup bends like rubber | In a crouch the back of every character bends. The program does not know what is stiff. |

<!-- end -->

The program warns when it is not sure where the figure is (mean certainty of the joints below 0.5). The limit was set on
the 24 drawings used for tuning, not on the test.

### A missing arm or leg

What if a character has one arm, or no legs? A separate small test. Real: the dataset does not mark missing limbs, so the 1,136 test
drawings that are not among our 40 were sorted by the length of their marked arms and legs, and the 137 with the shortest or most uneven ones
were looked at. 8 of them clearly have no arms (3) or no legs (5); none clearly has just one. 3D: 12 of the 38 test characters, with one or
two limbs taken off in a fixed order. All were chosen before their results were seen. Every character was animated twice: once without a
word, once with `--without`.

A first round showed a mistake of ours. An only arm or leg on the far side of the body came apart or tore open, on all four 3D characters that had one.
Now the program draws an only arm or leg always on the near side. The four characters gave their places to the next four of the list.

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

### Rounds of improvement

Each row is something we saw in the output, its cause, and what we changed. Every row was measured again or has an automatic test
(`Code/pipeline/test_chain.py`).

| What we saw | Cause | Change |
|---|---|---|
| Everybody made the same step | one formula for all | recorded motion, fitted to each body |
| Legs could only slide up and down | a front picture has no side | front and side pairs, a trained drawing model |
| The untrained model followed the skeleton only loosely and changed proportions | it never saw such skeleton pictures | our training |
| An arm that touched the body stayed glued to it | one sheet of triangles | layers, hidden parts filled in |
| Feet slid while the character waved | motion copied as angles only | standing feet are held in place |
| Robes tore, a staff bent like rubber | parts were judged pixel by pixel | rules for cloth and for things in the hand |
| The trained model drew almost like the untrained one | the training had been added into weights rounded to 8 bits; <!-- n:rounding.lost -->55%<!-- end --> of it was rounded away (`Results/turn/rounding.json`) | the training stays beside the weights |
| Light figures came out pale, white hair vanished | the model turns a green or dark grey background white | light grey behind figures with white in them, it is kept; white on white is cut out like a given picture |
| An only arm or leg came apart | from the side it was treated as the far one, half behind the body, but the drawing model draws it in front | an only arm or leg is always the near one |
| Pieces of an outline stayed on the body when the arm moved | the line between two parts was shared out to both | the whole line goes with the part in front |
| Corners of a tunic swung with the leg | the leg took a strip of everything that touches it along | where a hem is drawn, the strip is only as wide as the leg, and the line stays on the tunic |
| Limbs bent beside their real joints | the drawing model follows the asked pose only roughly | the joints are moved onto the drawn limbs; the parts network practises with turned skeletons |
| A cape was carried around by the arm | it was counted as arm, leg or body | a cape is a layer of its own, behind the legs; from the side it hangs from the shoulder, with all cloth of its colour around the arm |
| Light spots in grey armour were see-through | the plain background behind the figure is grey as well | a closed-in spot is open only if its colour is even, or a dark line goes around it |
| White paper stayed closed in between arm and body | the cut-out looked at the outer outline only | closed-in spots of exactly the background colour are removed |
| The outline was open where an arm lifted off | the line belonged to both parts | the missing line is completed |
| A crack opened at the hip and a line crossed the belly | leg and body were cut along one sharp edge | the leg goes on under the body, and the edge keeps the picture's own pixels |
| A leg that swings sideways tore off a figure in one colour | body and leg were two layers | seen from the front, legs and body share one skin where they have the same colour |
| A scarf went up together with the arm | the joint at the shoulder took every pixel around it | it takes only pixels that look like the sleeve |
| A repair rule took pixels away from a hand the network had found | the rule trusted colour edges more than the network | the rule acts only where the network itself is unsure |
| Pale pencil drawings lost their arms | the line was as light as the paper | faint pencil is strengthened first |
| The edge of a shadow on the photo became part of the drawing | it is darker than the paper, like ink | a dark area that begins at a corner of the photo and has the tint of the paper is evened out first |
| A picture with a Hebrew file name could not be opened | the image library knows only English names on Windows | files are read by our own code and handed to it |
| A stick figure lost its back | lines that thin were dropped as leftovers of an outline | where the back itself is only a line, nothing is dropped |
| One drawing made the program stop | hand and elbow found on the same spot | every bone has a least length, a stretch has a limit |
| On a busy computer the program stopped without a word | Windows counts a weight file as used memory in full (7.8 GB) when the usual reader opens it | our reader takes one tensor at a time, the numbers are the same bit for bit; the start file says when the program stopped early |

## 7. The joint finder

This was the research question of the interim: how far can joint labels made by a generative model take a pose model on
drawings it has not seen? The animation uses the model trained on real and generated pictures.

1,176 real drawings that no model was trained or tuned on. PCK is the share of joints within 5%, 10% or 20% of the figure's
diagonal from the label. The figure's box is given, as in the dataset. The labels were found by a model and accepted or corrected by the
visitors of Meta's public demo.

| Model | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| RTMPose-m (CNN), untrained | 20.8% | 36.5% | 56.5% |
| ViTPose-B (Transformer), untrained | 30.2% | 47.0% | 64.4% |
| + generated A (Stable Diffusion 1.5) | 30.0% | 55.3% | 80.8% |
| + generated B (DreamShaper 8) | 33.4% | 57.0% | 80.7% |
| + generated A+B | 32.0% | 56.3% | 80.9% |
| + real drawings | 88.3% | 94.2% | 97.3% |
| + real + generated | 88.0% | 94.2% | 97.3% |

- Generated labels alone (DreamShaper) add 10.0 points at PCK@0.1 (95% range 8.6 to 11.5) and 16.3 at PCK@0.2, but only 3.2 at PCK@0.05:
  joints land roughly right, not precisely.
- DreamShaper beat Stable Diffusion 1.5 by 1.7 points at PCK@0.1 (0.8 to 2.6). Training on both did not help.
- Adding generated pictures to real drawings changed nothing on drawings, and added 10 to 16 points on generated game art.

**How the generated pictures were made.** Stable Diffusion 1.5 and DreamShaper 8 with an OpenPose skeleton (ControlNet), 2,000
pictures each, 20 steps, guidance 7.0, the same skeletons, prompts and seeds for both. The prompt was
`full body {style} of one {role}, fully clothed, {colour} outfit, {view}, plain white background, centered`, with 8 styles,
16 roles and 10 colours chosen at random. The model's safety checker withheld 240 and 356 pictures. Pictures whose pose did
not match the skeleton were dropped from training, never from the test. Every prompt is saved with its seed beside the pictures
(`labels.jsonl`); the template, the negative prompt and examples: [Results/prompts.json](Results/prompts.json).

**To repeat it:**

```powershell
curl.exe --create-dirs -o .work\data\amateur_download\labels.json https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings_annotations.json
curl.exe -r 0-2147483647 -o .work\data\amateur_download\part.tar https://dl.fbaipublicfiles.com/amateur_drawings/amateur_drawings.tar
.work\venv\Scripts\python.exe -I Code\data\amateur.py .work\data\amateur_download\labels.json .work\data\amateur_download\part.tar .work\data\amateur
.work\venv\Scripts\python.exe Code\synth\generate.py --strategy sd15 --n 2000 --batch 6 --steps 20 --out .work\data\synthetic\sd15
.work\venv\Scripts\python.exe Code\synth\generate.py --strategy dreamshaper --n 2000 --batch 6 --steps 20 --out .work\data\synthetic\dreamshaper
.\Code\run_experiments.ps1
```

All tables, per joint and per set: [Results/pose_eval/table.md](Results/pose_eval/table.md). The old walk itself:
`python Code/pipeline/animate.py Data/smoke_inputs Results/walk --vitpose .work/runs/vit_real_synth/best`.

## 8. Conclusion

**The goal is met, with limits.** One picture goes in, one command runs, and a character that walks, runs, jumps and waves
comes out. The new system ran to the end on <!-- n:real.new.made -->40 of 40<!-- end --> real drawings. Its walk is <!-- n:real.new.walk.angle -->15.1<!-- end --> degrees away from the
recorded person, the old one <!-- n:real.old.walk.angle -->34.9<!-- end -->, a picture that does not move <!-- n:real.still.old_way -->34.0<!-- end -->. One character can do different things:
walking and running are <!-- n:real.other.run -->26.3<!-- end --> degrees apart. In the old system it was 0.

**The limits.** Looked through by eye, with a strict rule ([section 6](#6-where-it-fails)): <!-- n:failures -->29 of the 40 real drawings keep their character and move: 8 look right, 21 have a flaw in one part. 11 went wrong. In 5 of the 11 the cut-out had lost a part of the character. The program itself warned about 5 of the 11. Judged by the AI assistant that helped to build the system, not by people and not blind.<!-- end --> The cut-out is the first
thing to improve: what it loses, the later steps make up.

**What brought the gain.**

1. Recorded motion on the character's own bones. The front picture alone, moved that way, already comes to
   <!-- n:real.flat.walk.angle -->20.6<!-- end --> degrees on real drawings.
2. A drawn side view. It gives the shape: on 3D characters the overlap with the true frames goes from
   <!-- n:synthetic.flat.walk.iou -->0.45<!-- end --> to <!-- n:synthetic.new.walk.iou -->0.62<!-- end -->.
3. Our training of the drawing model. The side view overlaps the true one by <!-- n:turn.ours.side.iou -->0.65<!-- end --> instead of <!-- n:turn.untrained.side.iou -->0.53<!-- end -->, and
   <!-- n:turn.ours.side.pck -->81%<!-- end --> of the joints are in the right place instead of <!-- n:turn.untrained.side.pck -->73%<!-- end -->. The finished walk on real
   drawings goes from <!-- n:real.untrained.walk.angle -->19.3<!-- end --> to <!-- n:real.new.walk.angle -->15.1<!-- end --> degrees.

**What the generated data taught us.** Pictures made from a prompt were a weak teacher for joints ([section 7](#7-the-joint-finder)): nobody
knows exactly where the elbow is in them. Pictures rendered from 3D characters were a good teacher for turning a character:
there the answer is exact, and 11 drawing styles were enough to carry over to drawings the model had never seen.

**Next, with a size and a measure.**

1. A blind vote, old against new. The page is ready (`Code/eval/vote.py`); it needs about 20 people.
2. 100 front and side pairs drawn by people, to measure the overlap on real art and not only on 3D characters.
3. Hair and cloth as parts that swing by themselves, measured by the same vote.

## Limits of the evaluation

- Which results look right was judged by the AI assistant that helped to build the system, not by people. The blind vote is prepared.
- Every number comes from one fixed random start of the drawing model. Two others gave much the same on average, but a single drawing can come out better or worse ([Is it luck?](#is-it-luck)).
- One training run per model: the ranges cover the choice of test characters, not the randomness of training.
- The true side view of a real drawing does not exist, so for drawings we measure the pose and whether the character is
  recognised, not the overlap.
- Joints on finished frames come from our own joint finder. It was trained on drawings and generated pictures, never on
  frames of any system compared here. But the same network also places the joints of the puppet, so a mistake it makes on a
  character can repeat itself in the measurement.
- For looking and tuning we used 24 other drawings, and 60 more while the cut-out was written; those 84 are not in the test. The 40 test
  drawings were not used for tuning, with three exceptions. One of them (`real35`) made the program stop, and we
  repaired that, so "ran to the end" is not a blind number. A second one (`real07`, a stick figure) lost the line of its
  back in the side view, and we repaired that too; of the other 77 test characters this touched one (`real28`).
  And we had seen test results before the last rules (joints on the drawn limbs, capes and hems, background colour, light
  spots in armour) were written; those were chosen on the tuning pictures only.

## How it was made

Code, texts and measurements of this version were written and run with an AI assistant (Claude Code), as the commits say.

## References

- Smith, H. J. et al. (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG 42(3). https://arxiv.org/abs/2303.12741
- Smith, H. J., He, Y., Ye, Y. (2025). Animating Childlike Drawings with 2.5D Character Rigs. https://arxiv.org/abs/2502.17866
- Zhou, J. et al. (2024). DrawingSpinUp: 3D Animation from Single Character Drawings. SIGGRAPH Asia. https://arxiv.org/abs/2409.08615
- Peng, H.-Y. et al. (2024). CharacterGen: Efficient 3D Character Generation from Single Images. ACM TOG 43(4). https://arxiv.org/abs/2402.17214
- Hsieh, C.-A. et al. (2024). Sprite Sheet Diffusion: Generate Game Character for Animation. https://arxiv.org/abs/2412.03685
- Hu, E. J. et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. https://arxiv.org/abs/2106.09685
- Xu, Y. et al. (2022). ViTPose. NeurIPS. https://arxiv.org/abs/2204.12484
- Jiang, T. et al. (2023). RTMPose. https://arxiv.org/abs/2303.07399
- Zhang, L., Rao, A., Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models. ICCV. https://arxiv.org/abs/2302.05543
- Tschannen, M. et al. (2025). SigLIP 2. https://arxiv.org/abs/2502.14786
- Mason, I., Starke, S., Komura, T. (2022). Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases (100STYLE).
- CMU Graphics Lab Motion Capture Database, mocap.cs.cmu.edu. Created with funding from NSF EIA-0196217.
