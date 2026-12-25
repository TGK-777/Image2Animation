# What we ran, in plain words

For the team: first what we ran and what came out, then [the questions a professor may ask](#if-the-professor-asks). Every number comes
from a saved file in `Results/`.

## What it does

One picture of a character goes in. A moving character comes out: walking, running, jumping, waving, and motions that
suit it. Each character gets its own skeleton and a motion that was recorded from a real person.

## What was wrong before

Everybody got the same small step. It was one formula with the same angles for every character
(`front_walk` in `Code/pipeline/motion.py`), and no prompt or model took part in the motion. The joints were not the
problem: 94.2% of them were found in the right place on 1,176 real drawings. The problem was that a front picture does not
show the side of the body, so the legs could only slide up and down.

## What happens now, step by step

1. **Cut out.** The character is separated from the background.
2. **Joints.** A model marks 17 points: shoulders, elbows, knees and so on. We trained it on real drawings and on
   generated characters. A fixed rule adds the two toe tips.
3. **Side skeleton.** From these points a small rule works out how the skeleton looks from the side.
4. **Side picture.** A drawing model gets the front picture and that skeleton, and draws the same character from the side.
   This is the step we trained now.
5. **Body parts.** A small network marks which pixel is an arm, a leg, the head or the body. We trained it too.
6. **Motion.** The parts become a paper puppet. A motion recorded from a person moves it, fitted to the character's own
   arm and leg lengths.

For waving and dancing the character is seen from the front. If its arms are free, its own picture moves without being
redrawn. If not, the model first draws it from the front with free arms.

## The exact prompt

The drawing model (FLUX.2 [klein] 4B, with our training) always gets the same sentence, plus the two pictures:

> Redraw the character of image 1 from the side, facing right, in the pose of the skeleton in image 2. The same character:
> same clothes, same colours, same proportions, same drawing style. Plain empty background.

For a front view it says "from the front, facing the viewer" instead. The sentence never describes the character; the
picture does that.

**The prompt of the first version** was only used to make training pictures for the joint finder, never for the animation.
It was saved with every picture, 2,000 per model (Stable Diffusion 1.5 and DreamShaper 8):

> full body {style} of one {role}, fully clothed, {colour} outfit, {view}, plain white background, centered

Example, saved with seed 700021: "full body children's crayon drawing of one witch, fully clothed, brown outfit, side view,
walking, plain white background, centered". The negative prompt, the settings and more examples: `Results/prompts.json`.

## On which data

| What | From where | Real or synthetic |
|---|---|---|
| Front and side pairs, to learn the turn | 7,604 pairs of 350 free 3D characters, drawn by our own program in 11 styles | synthetic |
| Joints | 6,059 drawings by children and adults (Meta) and 2,693 generated pictures | both |
| Motions | 52 recordings of people (CMU, 100STYLE), and 2 of hopping on one leg | real |
| **Test 1** | 40 other drawings, taken at random among the complete, upright ones, never trained on | real |
| **Test 2** | 38 other 3D characters, never trained on, where the true answer is known | synthetic |

## What came out

| Walking | A picture that does not move | Old | New |
|---|---|---|---|
| Real drawings: degrees away from the recorded person (lower is better) | <!-- n:real.still.old_way -->34.0<!-- end --> | <!-- n:real.old.walk.angle -->34.9<!-- end --> | <!-- n:real.new.walk.angle -->15.1<!-- end --> |
| 3D characters: degrees away from the recorded person (lower is better) | <!-- n:synthetic.still.old_way -->21.4<!-- end --> | <!-- n:synthetic.old.walk.angle -->21.4<!-- end --> | <!-- n:synthetic.new.walk.angle -->9.1<!-- end --> |
| 3D characters: overlap with the true frames (1 is perfect) | <!-- n:synthetic.still.walk.iou -->0.41<!-- end --> | <!-- n:synthetic.old.walk.iou -->0.42<!-- end --> | <!-- n:synthetic.new.walk.iou -->0.62<!-- end --> |

The new system is given the recorded motion. The old one has only its formula, so its walk was compared from the side and
from the front. For the degrees the better one counts (the same for the picture that does not move). The overlap in the table is
seen from the side; seen from the front, where the old system draws, it had <!-- n:synthetic.old.walk.iou_front -->0.55<!-- end -->. So in shape the gain is small, in motion it is large.

- **Did our training help?** On the 38 new 3D characters the drawn side view overlaps the true one by
  <!-- n:turn.ours.side.iou -->0.65<!-- end -->, without our training by <!-- n:turn.untrained.side.iou -->0.53<!-- end -->. Joints in the
  right place: <!-- n:turn.ours.side.pck -->81%<!-- end --> against <!-- n:turn.untrained.side.pck -->73%<!-- end -->. The finished walk on the 40 real drawings
  is <!-- n:real.new.walk.angle -->15.1<!-- end --> degrees off, without our training <!-- n:real.untrained.walk.angle -->19.3<!-- end -->.
- **Is it one fixed motion again?** No. For the same real drawing, walking and running differ by
  <!-- n:real.other.run -->26.3<!-- end --> degrees on average. In the old system the difference is 0.
- **Does everybody get the same skeleton?** No. On the 3D characters the legs take <!-- n:synthetic.legs -->16% to 60%<!-- end -->
  of the height. They are <!-- n:synthetic.legs.off -->3.1<!-- end --> points away from the true ones on average; with one skeleton for everybody
  it would be <!-- n:synthetic.legs.same -->6.9<!-- end --> points.

## If the professor asks

- **"What prompt did you send?"** The sentence above, always the same. The picture and the skeleton carry the information.
- **"What did you train and what is ready-made?"** Trained by us: the turn to the side (a small addition to FLUX.2), the
  body parts, the joints. Ready-made: FLUX.2 itself, the background remover, SigLIP 2 (which recognises the kind of
  character), and the recorded motions. Which motion fits which kind is a table we wrote.
- **"How do you know it did not learn the test by heart?"** No test drawing and no test character is in the training data. A 3D
  character is kept out with all its pictures. Tuning was done on other drawings (24, and 60 more for the cut-out), with three
  exceptions: one test drawing made the program stop and one stick figure lost its back line, and we repaired both; and we had
  seen test results before the last rules were written.
  Of the 38 3D characters, 8 have the body of a training character in other clothes; the results are also given without them.
- **"Is it luck?"** Every result was drawn with one fixed random start. With two others the walk on the same 40 drawings is <!-- n:seeds.6 -->13.6<!-- end --> and
  <!-- n:seeds.7 -->14.9<!-- end --> degrees off instead of <!-- n:seeds.5 -->15.1<!-- end -->, and <!-- n:seeds.wrong.6 -->12<!-- end --> and <!-- n:seeds.wrong.7 -->11<!-- end --> drawings went wrong instead of <!-- n:seeds.wrong.5 -->11<!-- end -->. The same <!-- n:seeds.wrong.always -->9<!-- end --> went wrong every time: there the
  picture or its cut-out is the reason.
- **"What if the character has one arm, or one leg?"** The program does not notice that by itself: the joint finder always gives joints for two arms
  and two legs. So one says what is missing. Then it is mostly not drawn, and with one leg the character hops, after a recording of a person who hops
  on one leg. On <!-- n:limbs.synthetic.all -->12<!-- end --> 3D characters with limbs taken off, the number of arms and legs came out right <!-- n:limbs.synthetic.told.limbs_right -->11<!-- end --> times when the program was told
  and <!-- n:limbs.synthetic.not_told.limbs_right -->0<!-- end --> times when it was not; on <!-- n:limbs.real.all -->8<!-- end --> real drawings without arms or legs <!-- n:limbs.real.told.limbs_right -->5<!-- end --> and <!-- n:limbs.real.not_told.limbs_right -->0<!-- end --> times.
- **"Are the synthetic numbers misleading again?"** They are always shown apart from the real ones.
- **"What were the 2% or 4%?"** No result file holds such a score. The nearest numbers in our files are gains of the joint
  finder: +1.7 points (DreamShaper's pictures against Stable Diffusion's, PCK@0.1) and +3.2 points (DreamShaper's pictures
  against no training, by the strictest measure, PCK@0.05). That is our best guess, not a fact.
- **"Does the motion really suit the character?"** We measured only whether the program recognises the kind of character:
  <!-- n:choice.right -->75%<!-- end --> of <!-- n:choice.pictures -->304<!-- end --> generated pictures, 13 of the 21 kinds,
  and <!-- n:choice_real.right -->29<!-- end --> of the <!-- n:choice_real.all -->40<!-- end --> real drawings (which kinds fit was written down by eye first, by the AI assistant; always the same answer: <!-- n:choice_real.same -->21<!-- end -->). That a walk
  suits a kind is our taste.
- **"Did you use an AI assistant?"** Yes. Code and texts of this version were written with Claude Code, as the commits say. It also
  judged by eye which results look right; people have not voted yet.
- **"Where does it fail?"** <!-- n:failures -->29 of the 40 real drawings keep their character and move: 8 look right, 21 have a flaw in one part. 11 went wrong. In 5 of the 11 the cut-out had lost a part of the character. The program itself warned about 5 of the 11. Judged by the AI assistant that helped to build the system, not by people and not blind.<!-- end -->
