# Results

Written by `Code/eval/report.py` from the saved result files. Real drawings and 3D (synthetic) characters are never mixed.
Numbers in brackets are 95% ranges over resampled characters. ↑ higher is better, ↓ lower is better.

The old walk was compared with the recording from the side and from the front, and the better of the two was counted for each character. "True frames" are pictures of the 3D character itself in the recorded motion: what is left there is the error of the joint finder that measures, not of a system.

## The other parts of the chain

| What | Measure | Ours | Compared with | File in `Results` |
|---|---|---|---|---|
| Joints, 1,176 real drawings | PCK@0.1 | 94.2% | untrained 47.0% | `pose_eval/metrics.json` |
| Joints, 38 3D characters | PCK@0.1 | 99.1% |  | `turn/joints_synthetic.json` |
| Kind of character recognised, 304 generated pictures | right | 75.0% | guessing 4.8% | `motion/choice.json` |
