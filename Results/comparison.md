# Results

Written by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.
Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.

## Finished animations, real drawings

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

Source: `Results/motion/real.json`

## Finished animations, 3D characters that no training saw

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

Source: `Results/motion/synthetic.json`

How to read the table. The new system and its versions are given the recorded motion; the old system has a formula of its own. So the degrees say how much of a recorded motion arrives on the character, and the first column says what the same measure gives when nothing moves at all. The old walk was compared with the recording from the side and from the front, at the best time shift, and the better view counts. Overlap and LPIPS are with frames seen from the side (waving: from the front) for every system. "True frames" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

## The side view, 3D characters

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.420 (0.379–0.459) | 0.462 (0.441–0.484) | 39.7% |
| FLUX.2 [klein], not trained | 0.537 (0.492–0.581) | 0.369 (0.344–0.394) | 72.6% |
| True side view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 87.1% |


The front view with free arms:

| 38 3D characters | Overlap with the true silhouette (IoU) ↑ | Difference in look (LPIPS) ↓ | Joints in the right place (PCK@0.1) ↑ |
|---|---|---|---|
| Front picture as it is | 0.685 (0.632–0.734) | 0.198 (0.170–0.227) | 92.3% |
| FLUX.2 [klein], not trained | 0.714 (0.679–0.750) | 0.193 (0.170–0.217) | 96.5% |
| True front view | 1.000 (1.000–1.000) | 0.000 (0.000–0.000) | 99.1% |

Source: `Results/turn/synthetic_test.json`

## The side view, real drawings

Nobody knows the true side view of a drawing, so two other questions were asked: is the pose the one that was asked for, and is it still the same character?

| 40 real drawings | Joints where the skeleton asked for them ↑ | Recognised as the same character: first of all 40 ↑ | among the first three ↑ |
|---|---|---|---|
| FLUX.2 [klein], not trained | 57.7% | 70.0% | 80.0% |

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

## Time and memory

Not measured yet.
