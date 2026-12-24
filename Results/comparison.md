# Results

Written by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.
Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.

## Finished animations, real drawings

|  | Old system | Recorded motion on the front picture |
|---|---|---|
| Characters that gave an animation | 40 of 40 | 39 of 40 |
| Walking: degrees away from the recorded person ↓ | 34.9 (29.7–40.3) | 21.5 (17.9–25.5) |
| Running: degrees away from the recorded person ↓ | cannot do it | 32.0 (28.6–35.5) |
| Jumping: degrees away from the recorded person ↓ | cannot do it | 39.2 (36.4–42.1) |
| Waving: degrees away from the recorded person ↓ | cannot do it | 22.6 (18.5–26.9) |
| Walking: how much the limbs move (person = 1) | 0.50 | 1.02 |
| Same character, walking against running: degrees apart | 0, it has one motion | 21.4 |
| Same character, walking against jumping: degrees apart | 0, it has one motion | 25.6 |


Source: `Results/motion/real.json`

## Finished animations, 3D characters that no training saw

|  | Old system | Recorded motion on the front picture | New, with the true side view | True frames |
|---|---|---|---|---|
| Characters that gave an animation | 37 of 38 | 38 of 38 | 38 of 38 | – |
| Walking: degrees away from the recorded person ↓ | 21.4 (19.9–22.9) | 12.1 (9.9–14.4) | 10.0 (7.9–12.6) | 9.7 (7.8–12.0) |
| Running: degrees away from the recorded person ↓ | cannot do it | 20.8 (17.8–23.9) | 18.3 (14.9–22.0) | 17.2 (13.7–21.1) |
| Jumping: degrees away from the recorded person ↓ | cannot do it | 28.4 (25.7–31.3) | 21.2 (17.0–25.6) | 20.1 (15.7–24.9) |
| Waving: degrees away from the recorded person ↓ | cannot do it | 10.7 (9.4–12.1) | 10.8 (9.8–12.0) | 5.2 (4.2–6.4) |
| Walking: how much the limbs move (person = 1) | 0.11 | 1.07 | 0.94 | 1.00 |
| Walking: overlap with the true frames ↑ | 0.42 | 0.45 | 0.81 | 1.00 |
| Running: overlap with the true frames ↑ | cannot do it | 0.40 | 0.74 | 1.00 |
| Jumping: overlap with the true frames ↑ | cannot do it | 0.29 | 0.52 | 1.00 |
| Waving: overlap with the true frames ↑ | cannot do it | 0.64 | 0.67 | 1.00 |
| Walking: difference in look from the true frames (LPIPS) ↓ | 0.487 | 0.471 | 0.136 | 0 |
| Same character, walking against running: degrees apart | 0, it has one motion | 20.2 | 24.9 | – |
| Same character, walking against jumping: degrees apart | 0, it has one motion | 27.6 | 35.4 | – |


Source: `Results/motion/synthetic.json`

The old walk was compared with the recording from the side and from the front, and the better of the two was counted for each character. "True frames" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

## The other parts of the chain

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | guessing 4.8% | `motion/choice.json` |
