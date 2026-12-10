"""Generate labelled stylised characters with Stable Diffusion + OpenPose ControlNet.

  python Code/synth/generate.py --strategy sd15 --n 1500 --out Data/synthetic/sd15
  python Code/synth/generate.py --strategy dreamshaper --n 1500 --out Data/synthetic/dreamshaper

The two strategies share poses and prompts (same seed) and differ only in the base model, so they can be
compared directly. Re-running continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from poses import H, PROPORTIONS, VIEWS, W, draw_openpose, sample_pose  # noqa: E402

BASES = {"sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5", "dreamshaper": "Lykon/dreamshaper-8"}
CONTROLNET = "lllyasviel/control_v11p_sd15_openpose"
STYLES = ["flat vector cartoon", "pixel art game sprite", "anime cel shading", "chibi illustration",
          "children's crayon drawing", "painterly fantasy game art", "comic book ink and colour", "3d toon render"]
ROLES = ["adventurer", "knight in armour", "wizard with a pointed hat", "ninja", "robot", "pirate", "farmer",
         "space explorer", "elf archer", "student", "chef", "superhero", "witch", "dwarf blacksmith", "skeleton warrior",
         "princess in a dress"]
COLOURS = ["red", "blue", "green", "purple", "orange", "black", "white", "yellow", "brown", "teal"]
VIEW_TEXT = {"front": "front view, standing", "front_walk": "front view, walking", "side_walk": "side view, walking"}
NEGATIVE = ("photo, multiple characters, character sheet, cropped, cut off, close-up, text, watermark, "
            "busy background, scenery, deformed, nudity, revealing clothes")


def spec(i: int, seed: int) -> dict:
    rng = np.random.default_rng([seed, i])
    build = str(rng.choice(list(PROPORTIONS), p=[0.45, 0.30, 0.25]))
    view = str(rng.choice(VIEWS, p=[0.6, 0.2, 0.2]))
    style, role, colour = (str(rng.choice(x)) for x in (STYLES, ROLES, COLOURS))
    prompt = (f"full body {style} of one {role}, fully clothed, {colour} outfit, {VIEW_TEXT[view]}, "
              "plain white background, centered")
    return {"build": build, "view": view, "style": style, "role": role, "colour": colour, "prompt": prompt,
            "keypoints": sample_pose(rng, build, view).round(1).tolist(), "seed": int(seed * 100003 + i)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=BASES, required=True)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=24)
    a = ap.parse_args()
    from diffusers import ControlNetModel, DPMSolverMultistepScheduler, StableDiffusionControlNetPipeline

    out = pathlib.Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = out / "labels.jsonl"
    done = {json.loads(x)["file"] for x in labels.read_text().splitlines()} if labels.exists() else set()
    todo = [i for i in range(a.n) if f"{i:05d}.jpg" not in done]
    if not todo:
        print("nothing to do")
        return
    net = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        BASES[a.strategy], controlnet=net, torch_dtype=torch.float16, variant="fp16").to("cuda")
    # The same sampler for every base model (some ship their own, which would confound the comparison).
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2, final_sigmas_type="zero",
        use_karras_sigmas=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()  # decode one image at a time: keeps a 16 GB card out of shared memory
    flagged = 0
    with labels.open("a") as log:
        for s in range(0, len(todo), a.batch):
            idx = todo[s:s + a.batch]
            specs = [spec(i, a.seed) for i in idx]
            res = pipe(prompt=[x["prompt"] for x in specs], negative_prompt=[NEGATIVE] * len(idx),
                       image=[Image.fromarray(draw_openpose(np.array(x["keypoints"]))) for x in specs],
                       width=W, height=H, num_inference_steps=a.steps, guidance_scale=7.0,
                       generator=[torch.Generator("cuda").manual_seed(x["seed"]) for x in specs])
            blocked = res.nsfw_content_detected or [False] * len(idx)
            for i, x, img, bad in zip(idx, specs, res.images, blocked):
                name = f"{i:05d}.jpg"
                if bad:
                    flagged += 1
                else:
                    img.save(out / "images" / name, quality=92)
                log.write(json.dumps({"file": name, "strategy": a.strategy, "blocked": bool(bad), **x}) + "\n")
            log.flush()
            if s % (a.batch * 25) == 0:
                print(f"{s + len(idx)}/{len(todo)}", flush=True)
    print(f"done; {flagged} images withheld by the model's safety checker")


if __name__ == "__main__":
    main()
