# Where the data and the models come from

Rows marked with * were checked on the source's own page on 24 December 2026, before use. The others come from the first
version of the project. None of the data is stored in this repository; the scripts in `Code/data` download it.

## Data

| What | Used for | Licence | Source |
|---|---|---|---|
| * CMU Graphics Lab Motion Capture Database, 60 recordings (list: `Code/data/cmu_clips.json`) | poses for the training pairs; 11 became motions: walk, run, jump, wave, boxing, dances, sneaking | free for research and commercial use, the recordings themselves may not be resold | mocap.cs.cmu.edu, BVH version: github.com/meshula/cmu-mocap |
| * 100STYLE (Mason, Starke, Komura 2022), 59 recordings are taken out, 43 became motions | 40 ways of walking and running, two of hopping on one leg, one of standing | CC BY 4.0 | zenodo.org/record/8127870 |
| * Open Source Avatars (ToxSam), about 540 rigged 3D characters in VRM format | training pairs front/side, body parts, synthetic test | CC0 (checked again in every file: characters without CC0 in the file are skipped) | github.com/ToxSam/open-source-avatars |
| Amateur Drawings (Smith et al. 2023, Meta), a part of it | training and test of the joint finder, test on real drawings | Meta's repository says MIT, the label file says CC BY-NC 4.0: we treat it as non-commercial and credit Meta | github.com/facebookresearch/AnimatedDrawings |
| 4 test characters in `Data/smoke_inputs` | first tests | made by the team | |
| 12 characters in `Data/cast` | showing only, in no measurement | made by us with FLUX.2 [klein] 4B from the sentences in `Data/cast/prompts.json` | `Code/demo/cast.py` |

CMU asks for this sentence: *The data used in this project was obtained from mocap.cs.cmu.edu. The database was created
with funding from NSF EIA-0196217.*

Not used: Mixamo (Adobe does not allow its characters and animations for training).

## Models

| Model | Used for | Licence |
|---|---|---|
| * FLUX.2 [klein] 4B and base 4B (Black Forest Labs) | drawing the side view, with our own training (LoRA) on top | Apache 2.0 |
| ViTPose-B (fine-tuned by us) | joints | Apache 2.0 |
| ResNet-34, ImageNet weights (torchvision) | starting point of the body-part network | BSD-3 (torchvision) |
| * SigLIP 2 base (Google) | which kind of character is it, to choose fitting motions | Apache 2.0 |
| U-2-Net (rembg) | removing backgrounds | Apache 2.0 |
| Stable Diffusion 1.5, DreamShaper 8, OpenPose ControlNet | first version only: generated training pictures for the joint finder | CreativeML OpenRAIL-M |

## Ideas we built on

- Smith et al. 2023, *A Method for Animating Children's Drawings of the Human Figure*: segmentation by ink and flood fill,
  legs seen from the side on a figure seen from the front. We wrote our own version of both.
- Hu et al. 2021, *LoRA*: training a small addition instead of the whole drawing model.
