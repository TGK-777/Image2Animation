"""Our trained weights in one small folder, so that another computer can run the project without training anything.

  python Code/data/weights.py get                 download them (about 340 MB) and put every file where the program looks for it
  python Code/data/weights.py pack --lora turn1 --parts parts1        make the folder from our own training runs

What is inside: the joint finder (ViTPose-B, 16-bit), the drawing model's addition (LoRA, 16-bit), the body-part network
(16-bit) and the two fixed sentences as the text model sees them, so the 8 GB text model is not needed for using the
project. list.json holds the size and the SHA-256 of every file; a file that does not match is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORK, PACK = ROOT / ".work", ROOT / ".work" / "weights"
URL = "https://github.com/TGK-777/Image2Animation/releases/download/weights-1"
# file in the package -> place in .work
PLACES = {"joints.safetensors": "runs/vit_real_synth/best/model.safetensors", "joints.json": "runs/vit_real_synth/best/config.json",
          "turn.safetensors": "runs/turn1/step{step}.safetensors", "parts.pt": "runs/{parts}/best.pt"}


def sha(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def pack(a):
    import torch
    from safetensors.torch import load_file, save_file
    sys.path[:0] = [str(ROOT / "Code" / "pipeline")]
    import klein as K
    PACK.mkdir(parents=True, exist_ok=True)
    half = lambda d: {k: v.half().contiguous() if v.is_floating_point() else v for k, v in d.items()}
    best = WORK / "runs" / "vit_real_synth" / "best"
    save_file(half(load_file(best / "model.safetensors")), PACK / "joints.safetensors", {"format": "pt"})
    shutil.copy(best / "config.json", PACK / "joints.json")
    lora = sorted((WORK / "runs" / a.lora).glob("step*.safetensors"))[-1]
    from safetensors import safe_open
    with safe_open(lora, "pt") as f:
        note = f.metadata()
    save_file(half(load_file(lora)), PACK / "turn.safetensors", note)
    p = torch.load(WORK / "runs" / a.parts / "best.pt", map_location="cpu")
    torch.save({**p, "net": half(p["net"])}, PACK / "parts.pt")
    places = {k: v.format(step=lora.stem[4:], parts=a.parts) for k, v in PLACES.items()}
    for view, prompt in K.PROMPTS.items():
        K.text_embedding(prompt)
        f = WORK / "cache" / "klein_text" / (hashlib.md5(f"{K.TOKENS}|{prompt}".encode()).hexdigest() + ".pt")
        shutil.copy(f, PACK / f"sentence_{view}.pt")
        places[f"sentence_{view}.pt"] = f.relative_to(WORK).as_posix()
    files = {n: {"to": to, "bytes": (PACK / n).stat().st_size, "sha256": sha(PACK / n)} for n, to in places.items()}
    (PACK / "list.json").write_text(json.dumps(files, indent=1))
    print(f"{len(files)} files, {sum(f['bytes'] for f in files.values()) / 1e6:.0f} MB in {PACK}")


def get(a):
    import requests
    import grab
    if not (PACK / "list.json").exists():
        r = requests.get(f"{a.url}/list.json", timeout=60)
        if r.status_code == 404:
            raise SystemExit(f"Our weights are not on GitHub yet. Copy the folder {PACK} from a team member's computer and start this again.")
        r.raise_for_status()
        PACK.mkdir(parents=True, exist_ok=True)
        (PACK / "list.json").write_bytes(r.content)
    for name, f in json.loads((PACK / "list.json").read_text()).items():
        to = WORK / f["to"]
        if to.exists():
            print("have", f["to"])
            continue
        if not (PACK / name).exists():
            grab.grab(f"{a.url}/{name}", PACK / name, connections=8, sha256=f["sha256"])
        if sha(PACK / name) != f["sha256"]:
            raise SystemExit(f"{name}: the checksum does not match, delete {PACK / name} and try again")
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PACK / name, to)
        print("ready", f["to"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=["get", "pack"])
    ap.add_argument("--lora", default="turn1")
    ap.add_argument("--parts", default="parts1")
    ap.add_argument("--url", default=URL)
    a = ap.parse_args()
    {"get": get, "pack": pack}[a.job](a)
