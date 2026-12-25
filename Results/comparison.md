# Results

Written by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.
Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.

## Finished animations, real drawings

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
- Looked through by eye: 29 of 40 keep their character and move (8 look right, 21 have a flaw in one part), 11 went wrong (`Results/motion/failures.json`).

Source: `Results/motion/real.json`

## Finished animations, 3D characters that no training saw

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
- 8 of the 38 characters have the body of a training character, in other clothes ([sisters.json](turn/sisters.json)). Without them the new walk is 9.9 degrees off and overlaps the true frames by 0.61.

Source: `Results/motion/synthetic.json`

How to read the table.

- **Degrees away from the recorded person:** the directions of upper arms, forearms, thighs, shins and trunk in the finished frames against the recording, averaged over 12 moments of the motion. From the side, left and right limbs may be exchanged, because the joint finder mixes them up there.
- **Who is given what.** The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift; for the degrees the better view counts.
- **Degrees apart:** the same measure between two motions of one character, at the time shift where they are most alike.
- **Overlap and LPIPS** are with frames seen from the side (waving: from the front) for every system, after both were brought to the same height and floor.
- **True frames** are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

## The side view, 3D characters

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.420 (0.379–0.459) | 0.462 (0.440–0.484) | 39.7% |
| FLUX.2 [klein], not trained | 0.533 (0.488–0.577) | 0.367 (0.342–0.391) | 72.6% |
| FLUX.2 [klein], our training | 0.646 (0.592–0.692) | 0.270 (0.244–0.298) | 81.1% |
| True side view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 87.1% |

- Our training against none, on the same characters: overlap 0.11 higher (95% range 0.09 to 0.14; better on 35 of 38).
- 8 of the 38 characters have the body of a training character, in other clothes. On the other 30: overlap 0.62 after our training, 0.51 without it.

The front view with free arms:

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.685 (0.632–0.734) | 0.198 (0.170–0.227) | 92.3% |
| FLUX.2 [klein], not trained | 0.715 (0.679–0.752) | 0.190 (0.167–0.215) | 96.3% |
| FLUX.2 [klein], our training | 0.770 (0.737–0.801) | 0.134 (0.118–0.153) | 97.4% |
| True front view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 99.1% |

Source: `Results/turn/synthetic_test.json`

## The side view, real drawings

Nobody knows the true side view of a drawing, so two other questions were asked: is the pose the one that was asked for, and is it still the same character?

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 61.5% | 75.0% | 77.5% |
| FLUX.2 [klein], our training | 75.0% | 82.5% | 92.5% |

- Our training against none, on the same drawings: joints 13.5 points higher (95% range 7.1 to 19.6; better on 27 of 40).
- Recognised first of all: 33 drawings instead of 30, not a clear difference (95% range -2 to +18 points).
- Recognised among the first three: 37 drawings instead of 31, a clear difference (95% range +5 to +28 points).

Finding the original by guessing: 2.5%. Source: `Results/turn/real_test.json`

## Learning or memorising

The same pairs and the same noise at every saved step, 60 pairs each.

| Training steps | 0 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
|---|---|---|---|---|---|---|---|
| Error on characters never trained on | 0.25825 | 0.20871 | 0.20312 | 0.20133 | 0.19891 | 0.19713 | 0.19693 |
| Error on training characters | 0.2657 | 0.22141 | 0.216 | 0.21253 | 0.20988 | 0.20842 | 0.20758 |

The training pairs have the same views, poses and drawing styles as the others, but their characters were reshaped more often: compare each row with its own first number.
Source: `Results/turn/heldout_loss.json`

## The other parts of the chain

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Body parts, 364 pictures of 3D characters (front / side) | mean IoU of 12 parts | 0.86 / 0.81 | our rule without training: 0.62 / 0.50 | `parts/parts1.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | always the same answer: 20.7% | `motion/choice.json` |
| Kind of character recognised, 40 real drawings | right (kinds that fit, written down by eye) | 72.5% | always the same answer: 52.5% | `motion/choice_real.json` |

## Is it luck?

| 40 real drawings, walking | Seed 5, used for every other result | Seed 6 | Seed 7 |
|---|---|---|---|
| Degrees away from the recorded person ↓ | 15.1 | 13.6 | 14.9 |
| Went wrong, judged by eye ↓ | 11 of 40 | 12 of 40 | 11 of 40 |

- A single drawing can come out better or worse: 5.5 degrees between its best and its worst walk, on average.
- The same 9 drawings went wrong all three times: there the reason lies in the picture or its cut-out, not in bad luck. Only 2 of the 11 first failures came out well enough with another seed (`Results/motion/seeds_by_eye.json`).
- The same seed gives nearly the same pictures: of 10 runs repeated hours later 5 came out exactly the same, the others with at most 3.1% of the pixels changed.

Source: `Results/motion/seeds.json`, `Results/motion/seeds_by_eye.json`, `Results/motion/again.json`

## A missing arm or leg

| Judged by eye | Right number of arms and legs, not told | Right number of arms and legs, told | Keeps its character and moves, told |
|---|---|---|---|
| 8 real drawings without arms or without legs | 0 of 8 | 5 of 8 | 4 of 8 |
| 12 3D characters with one or two limbs taken off | 0 of 12 | 11 of 12 | 10 of 12 |

- Not told, the drawing model invented the missing arm or leg 20 times in 20. Told, the number was still wrong 4 times: a second arm, a raised arm that stayed beside two new ones, a leg with a shoe, two feathers of a tail that became arms.
- The drawn side view of the 3D characters overlaps the true one by 0.59 when the program was told what is missing, and by 0.52 when it was not.
- Why the program does not decide it by itself: the joint finder also gives joints for limbs that are not there. It is less sure of them, but the two overlap: 0.08 to 0.57 for missing limbs, 0.22 to 0.92 for the others (1 is certain).
- Judged by the AI assistant, not by people and not blind. Every verdict, with its reason: `Results/motion/limbs.json`.

Source: `Results/motion/limbs.json`

## Time and memory

From the picture to 5 to 6 motions, 4 to 5 of them as GIF and MP4, all of them in a sprite sheet and a playable page: **18.5 seconds** (median of 8 real drawings, RTX 4080, up to 6.5 GB of the card, 16 GB of main memory), after 39 seconds for loading the models once. Seconds per step: side view 6, write all files 6, all motions 3, front view 2, cut out, joints 1.

With only 3.0 GB of the card (another training was running on the same card): 32 seconds (median of 8 drawings; a first trial with one drawing took 76), with 11 GB of main memory.
