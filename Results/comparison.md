# Results

Written by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.
Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.

## Finished animations, real drawings

|  | Old system | Recorded motion on the front picture |
|---|---|---|
| The program ran to the end | 40 of 40 | 39 of 40 |
| Walking: degrees away from the recorded person ↓ | 34.9 (29.7–40.3) | 21.5 (17.9–25.5) |
| Running: degrees away from the recorded person ↓ | cannot do it | 32.0 (28.6–35.5) |
| Jumping: degrees away from the recorded person ↓ | cannot do it | 39.2 (36.4–42.1) |
| Waving: degrees away from the recorded person ↓ | cannot do it | 22.6 (18.5–26.9) |
| Same character, walking against running: degrees apart | 0, it has one motion | 21.4 |
| Same character, walking against jumping: degrees apart | 0, it has one motion | 25.6 |


Source: `Results/motion/real.json`

## Finished animations, 3D characters that no training saw

|  | Old system | Recorded motion on the front picture | New, with the true side view and joints | True frames |
|---|---|---|---|---|
| The program ran to the end | 37 of 38 | 38 of 38 | 38 of 38 | – |
| Walking: degrees away from the recorded person ↓ | 21.4 (19.9–22.9) | 12.1 (9.9–14.4) | 10.0 (7.9–12.6) | 9.7 (7.8–12.0) |
| Running: degrees away from the recorded person ↓ | cannot do it | 20.8 (17.8–23.9) | 18.3 (14.9–22.0) | 17.2 (13.7–21.1) |
| Jumping: degrees away from the recorded person ↓ | cannot do it | 28.4 (25.7–31.3) | 21.2 (17.0–25.6) | 20.1 (15.7–24.9) |
| Waving: degrees away from the recorded person ↓ | cannot do it | 10.7 (9.4–12.1) | 10.8 (9.8–12.0) | 5.2 (4.2–6.4) |
| Walking: overlap with the true frames ↑ | 0.42 | 0.45 | 0.81 | 1.00 |
| Running: overlap with the true frames ↑ | cannot do it | 0.40 | 0.74 | 1.00 |
| Jumping: overlap with the true frames ↑ | cannot do it | 0.29 | 0.52 | 1.00 |
| Waving: overlap with the true frames ↑ | cannot do it | 0.64 | 0.67 | 1.00 |
| Walking: difference in look from the true frames (LPIPS) ↓ | 0.487 | 0.471 | 0.136 | 0 |
| Same character, walking against running: degrees apart | 0, it has one motion | 20.2 | 24.9 | – |
| Same character, walking against jumping: degrees apart | 0, it has one motion | 27.6 | 35.4 | – |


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

## The other parts of the chain

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Body parts, 364 pictures of 3D characters (front / side) | mean IoU of 12 parts | 0.86 / 0.81 | our rule without training: 0.62 / 0.50 | `parts/parts1.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | always the same answer: 20.7% | `motion/choice.json` |

## Time and memory

Not measured yet.
