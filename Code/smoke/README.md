# Week-1 smoke tests (gate G1)

Goal: before we commit to the plan, prove the four building blocks run on **an RTX 4080-class GPU (16 GB)**. Everything heavy (venvs, clones, weights, caches) goes to `<repo>\.work\` (git-ignored; clone the repo on a big data drive, never C:). Paths below use `E:\Image2Animation` as `<repo>`; change them to your clone.

Test inputs: `Data/smoke_inputs/` (4 front-facing test characters: cartoon, pixel, anime, chibi).

| Test | Proves | Needs GPU? | Pass |
|---|---|---|---|
| T1 Pose zero-shot (baseline B1) | RTMPose-m and DWPose-style whole-body run on game characters | No (faster with) | Overlays and JSON for every input; we note which joints are wrong |
| T2 LPC compositing | We can build characters from LPC layers, and the clothes stay aligned with the body | No | 20 composites; no visible drift against the body outline |
| T3 Sprite Sheet Diffusion (B3/F2) | Inference runs, and one training step fits in 16 GB | **Yes** | Frames produced; peak VRAM and time recorded; 1 training step at 256 px without running out of memory |
| T4 Animated Drawings (B2) | The rig baseline animates our characters | No (Docker) | A GIF for 2 characters (the shipped `zombie` walk; a real walk BVH comes later) |

Inputs: `Project Notes/smoke_inputs/` (4 test characters made on c2a: cartoon, pixel, anime, chibi) + LPC composites from T2.

## 0. Environment (once)
```powershell
powershell -ExecutionPolicy Bypass -File E:\Image2Animation\Code\smoke\setup_env.ps1
```
It sets the caches to E:, creates two venvs with `uv` (`pose` on Python 3.11 for T1/T2, `ssd` on Python 3.10 with torch 2.0.1 + cu118 for T3), and shallow-clones the three repos into `.work\third_party\`.

## T1 â€” pose zero-shot
```powershell
E:\Image2Animation\.work\venv-pose\Scripts\python.exe E:\Image2Animation\Code\smoke\pose_zero_shot.py E:\Image2Animation\Data\smoke_inputs E:\Image2Animation\.work\out\t1
```

## T2 â€” LPC compositing
The compositor is written against the cloned repo's real `sheet_definitions` (items have `layer_1..9`, each with `zPos` and a path prefix per body type; one `walk.png` per item; 64-px frames; walk rows up, left, down, right). Composite = sort layers by `zPos`, `alpha_composite`. Check: draw the bare body's outline over 20 random composites.

## T3 â€” Sprite Sheet Diffusion
From `.work\third_party\Sprite-Sheet-Diffusion\ModelTraining` in `venv-ssd`:
1. Base models into `pretrained_model\`: `stable-diffusion-v1-5/stable-diffusion-v1-5` (unet, vae, configs only), `stabilityai/sd-vae-ft-mse`, `lambdalabs/sd-image-variations-diffusers` (`image_encoder/` only). Their own checkpoints (`denoising_unet.pth`, `reference_unet.pth`, `pose_guider.pth`, `motion_module.pth`) come from the authors' Google Drive folder (link in their README) via `gdown`.
2. Inference: put one character in `data/custom/characters/<name>/motions/walk/{ground_truth,poses}/`, then
   `python inference.py --config configs/prompts/inference.yaml -W 256 -H 256 --steps 25 --cfg 3.5 --fps 8` and again at 512. Log peak VRAM (`nvidia-smi --query-gpu=memory.used --format=csv -l 1`).
3. One training step: copy `configs/train/stage2.yaml`, set 256Ã—256, `max_train_steps: 1`, gradient checkpointing and 8-bit Adam on. Stage 2 also needs `mm_sd_v15_v2.ckpt` and `control_v11p_sd15_openpose.pth`. Record peak VRAM. If it runs out of memory: try training only the pose guider and motion module; then decide on a Linux container (Docker + GPU) or a rented GPU.

## T4 â€” Animated Drawings
Docker Desktop must be running. In `.work\third_party\AnimatedDrawings\torchserve`: `docker build -t docker_torchserve .` (5â€“7 min), then `docker run -d --name docker_torchserve -p 8080:8080 -p 8081:8081 docker_torchserve`, check `curl http://localhost:8080/ping`. Then in a Python 3.8 venv with `pip install -e .`, from `examples\`: `python image_to_animation.py <image> <out_dir> config/motion/zombie.yaml`. Output: `<out_dir>/video.gif`.

## Known risks (from the READMEs)
- Sprite Sheet Diffusion pins `torch==2.0.1`, `diffusers==0.24.0`; its training uses `xformers` and `bitsandbytes`. Both have Windows wheels, but if they fail, run T3 in a Linux CUDA container (Docker Desktop + WSL2 GPU).
- Its `.sh` scripts (`download.sh`, `run.sh`) do not run on Windows; the downloads are done in Python instead.
- Animated Drawings is tested on macOS/Ubuntu only; on Windows the TorchServe models need Docker. It ships no plain walk BVH (`zombie` is the nearest).
- Licences: LPC art needs credits (`CREDITS.csv`); Mixamo is not used for training.

## Results
Write each test's outcome, peak VRAM, time and problems into `results.md` next to this file.
