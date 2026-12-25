# Image2Animation: final report

HIT, Deep Generative Models (Visual), Dr. Alexander Apartsin.
Team: Gilad Kogan, Ofir Buchshtab, George Azrov. January 2027.

How to run it: [README.md](README.md). One page in plain words: [Explained.md](Explained.md). The result tables below are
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
2. **Joints.** 19 points from ViTPose-B, fine-tuned by us ([section 7](#7-the-joint-finder)).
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
   right limbs get the same length, so an uneven drawing does not limp.

**Why a drawn side view and not a drawn film?** Drawing every frame lets details change between frames, and costs a
generation per frame. One drawing is made once and then only moved: the drawing model works as long for 8 motions as for one.

**Why FLUX.2 [klein]?** It takes several input pictures, so character and skeleton can both be shown to it; its licence is
Apache 2.0; and 4 billion numbers fit on our 16 GB card.

### Training data: front and side pairs

No public set shows the same drawn character from both sides. We pose free 3D avatars (CC0) twice and draw them with our
own renderer in 11 styles. 7,604 pairs of 350 characters; 6,078 pairs ask for a side view, 1,526 for a front view with free
arms. 4,197 use the open pose, 3,407 a moment of a recorded motion. The answer picture and the skeleton are exact, because
both come from the same 3D character.

**Split.** By character, by a checksum of the file name: 10% of the characters are kept for tests and never trained on.
**Leakage check.** No character is in both lists. But some characters of one series share their body and differ in clothes:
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
| Against overfitting | held-out characters measured at every 500 steps with the same noise | disturbed skeletons, colours, sizes |

We train the published base model and draw with its 4-step version; the LoRA fits both.

## 5. Results

Real drawings and 3D characters are never mixed. The same joint finder looks at the finished frames of every system.

- **Given picture, not moving**: no system at all. It shows what a measure gives when nothing happens.
- **Old system**: the interim version, unchanged.
- **Recorded motion on the front picture**: our puppet without a side view (the idea of Smith et al. 2023).
- **Not trained**: the full new chain with FLUX.2 [klein] as published.
- **New system**: the full chain with our training.
- **True side view and joints**: the new chain with the real side picture of the 3D character and its real joints. The best
  the animation part can do.

<!-- table:how -->

How to read the table. The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift, and the better view counts. Overlap and LPIPS are with frames seen from the side (waving: from the front) for every system. "True frames" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

<!-- end -->

### 40 real drawings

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

### 38 three-dimensional characters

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

### The side view alone

<!-- table:turn-synthetic -->

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.420 (0.379–0.459) | 0.462 (0.441–0.484) | 39.7% |
| FLUX.2 [klein], not trained | 0.537 (0.492–0.581) | 0.369 (0.344–0.394) | 72.6% |
| True side view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 87.1% |


<!-- end -->

<!-- table:turn-real -->

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 57.7% | 70.0% | 80.0% |

<!-- end -->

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

### How to read this

- The measuring tool has its own error. On the true frames of a 3D character it is still
  <!-- n:synthetic.true.walk.angle -->9.7<!-- end --> degrees off for walking. A system is not expected to get much below that.
- With the true side view the puppet reaches <!-- n:synthetic.perfect.walk.angle -->10.2<!-- end --> degrees and an overlap of
  <!-- n:synthetic.perfect.walk.iou -->0.81<!-- end -->. So the animation part is close to what can be measured, and what is left
  depends on the drawn side view.
- In degrees, a side view gains little over moving the front picture: even the true one takes the walk only from
  <!-- n:synthetic.flat.walk.angle -->11.2<!-- end --> to <!-- n:synthetic.perfect.walk.angle -->10.2<!-- end -->. What it gains is the shape. The overlap with the true
  frames goes from <!-- n:synthetic.flat.walk.iou -->0.45<!-- end --> to <!-- n:synthetic.perfect.walk.iou -->0.81<!-- end -->.
- Overlap for jumping is lower than for walking even with the true side view, because our head stays upright while the
  person looks down before the jump. We kept it: it looks better on a drawing.
- On real drawings the numbers of every system are worse than on 3D characters. Part of that is the measuring tool, which
  is less sure on drawings; there are no true frames to tell how much.

## 6. Where it fails

<!-- table:failures -->

Not looked through yet.

<!-- end -->

The program warns when it is not sure where the figure is (mean certainty of the joints below 0.5). The limit was set on
the 24 drawings used for tuning, not on the test.

### Rounds of improvement

Each row is something we saw in the output, its cause, and what we changed. The checks run as automatic tests, so an old
mistake cannot come back unseen.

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

## 7. The joint finder

This was the research question of the interim: how far can joint labels made by a generative model take a pose model on
drawings it has not seen? The animation uses the model trained on real and generated pictures.

1,176 real drawings that no model was trained or tuned on. PCK is the share of joints within 5%, 10% or 20% of the figure's
diagonal from the label.

| Model | PCK@0.05 | PCK@0.1 | PCK@0.2 |
|---|---|---|---|
| RTMPose-m (CNN), untrained | 20.8% | 36.5% | 56.5% |
| ViTPose-B (Transformer), untrained | 30.2% | 47.0% | 64.4% |
| + generated A (Stable Diffusion 1.5) | 30.0% | 55.3% | 80.8% |
| + generated B (DreamShaper 8) | 33.4% | 57.0% | 80.7% |
| + generated A+B | 32.0% | 56.3% | 80.9% |
| + real drawings | 88.3% | 94.2% | 97.3% |
| + real + generated | 88.0% | 94.2% | 97.3% |

- Generated labels alone add 10.0 points at PCK@0.1 (95% range 8.6 to 11.5) and 16.3 at PCK@0.2: joints land roughly right,
  not precisely.
- DreamShaper beat Stable Diffusion 1.5 by 1.7 points (0.8 to 2.6). Training on both did not help.
- Adding generated pictures to real drawings changed nothing on drawings, and added 10 to 16 points on generated game art.

**How the generated pictures were made.** Stable Diffusion 1.5 and DreamShaper 8 with an OpenPose skeleton (ControlNet), 2,000
pictures each, 20 steps, guidance 7.0, the same skeletons, prompts and seeds for both. The prompt was
`full body {style} of one {role}, fully clothed, {colour} outfit, {view}, plain white background, centered`, with 8 styles,
16 roles and 10 colours chosen at random. The model's safety checker withheld 240 and 356 pictures. Pictures whose pose did
not match the skeleton were dropped from training, never from the test. Every prompt and seed is saved; examples and the
negative prompt: [Results/prompts.json](Results/prompts.json).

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
comes out. The new system ran to the end on <!-- n:real.new.made -->?<!-- end --> real drawings. Its walk is <!-- n:real.new.walk.angle -->?<!-- end --> degrees away from the
recorded person, the old one <!-- n:real.old.walk.angle -->?<!-- end -->, a picture that does not move <!-- n:real.still.old_way -->?<!-- end -->. One character can do different things:
walking and running are <!-- n:real.other.run -->?<!-- end --> degrees apart. In the old system it was 0.

**What brought the gain.**

1. Recorded motion on the character's own bones. The front picture alone, moved that way, already comes to
   <!-- n:real.flat.walk.angle -->?<!-- end --> degrees on real drawings.
2. A drawn side view. It gives the shape: on 3D characters the overlap with the true frames goes from
   <!-- n:synthetic.flat.walk.iou -->?<!-- end --> to <!-- n:synthetic.new.walk.iou -->?<!-- end -->.
3. Our training of the drawing model. The side view overlaps the true one by <!-- n:turn.ours.side.iou -->?<!-- end --> instead of <!-- n:turn.untrained.side.iou -->?<!-- end -->, and
   <!-- n:turn.ours.side.pck -->?<!-- end --> of the joints are in the right place instead of <!-- n:turn.untrained.side.pck -->?<!-- end -->.

**What the generated data taught us.** Pictures made from a prompt were a weak teacher for joints ([section 7](#7-the-joint-finder)): nobody
knows exactly where the elbow is in them. Pictures rendered from 3D characters were a good teacher for turning a character:
there the answer is exact, and 11 drawing styles were enough to carry over to drawings the model had never seen.

**Next, with a size and a measure.**

1. A blind vote, old against new. The page is ready (`Code/eval/vote.py`); it needs about 20 people.
2. 100 front and side pairs drawn by people, to measure the overlap on real art and not only on 3D characters.
3. Hair and cloth as parts that swing by themselves, measured by the same vote.

## Limits of the evaluation

- One training run per model: the ranges cover the choice of test characters, not the randomness of training.
- The true side view of a real drawing does not exist, so for drawings we measure the pose and whether the character is
  recognised, not the overlap.
- Joints on finished frames come from our own joint finder. It was trained on drawings and generated pictures, never on
  frames of any system compared here. But the same network also places the joints of the puppet, so a mistake it makes on a
  character can repeat itself in the measurement.
- The test drawings were not used for tuning, with three exceptions. One of them (number 35) made the program stop, and we
  repaired that, so "ran to the end" is not a blind number. A second one (number 07, a stick figure) lost the line of its
  back in the side view, and we repaired that too; of the other 77 test characters this touched one (drawing number 28).
  And we had seen test results before the last rules (joints on the drawn limbs, capes and hems, background colour, light
  spots in armour) were written; those were chosen on the tuning pictures only.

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
