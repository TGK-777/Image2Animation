"""Look at the character and pick motions that suit it (SigLIP 2, no training of ours).

The picture is compared with short descriptions of character types. Every type has its own way of walking and one
action that fits it, both recorded from real people. The answer says which type was recognised and how sure it is.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL = ROOT / ".work" / "models" / "siglip2-base"

# type: (descriptions, way of walking, action)
TYPES = {
    "knight or soldier": (("a knight in armor", "a soldier in uniform", "a warrior with a shield"), "march", "punch"),
    "ninja or thief": (("a ninja", "an assassin with a hood", "a thief wearing a mask", "a swordsman in black clothes"), "sneak", "punch"),
    "old person": (("an old man with a white beard", "an old woman", "a grandfather with a walking stick"), "old", "wave"),
    "zombie or monster": (("a zombie", "a scary monster", "a skeleton", "a skeleton warrior made of bones", "a ghost", "a vampire"), "zombie", "chicken_dance"),
    "robot": (("a robot", "an android made of metal", "an astronaut in a space suit"), "robot", "wave"),
    "strong fighter": (("a muscular strong man", "a boxer", "a barbarian warrior", "a big orc", "a dwarf with a beard and a hammer", "a blacksmith"), "macho", "punch"),
    "superhero": (("a superhero with a cape", "a masked superhero"), "superman", "jump"),
    "wizard or monk": (("a wizard with a hat and a staff", "a witch with a pointed hat", "a monk in a robe", "a priest"), "monk", "wave"),
    "princess or fairy": (("a princess in a dress", "a fairy with wings", "a queen in a long gown", "a ballerina", "a girl in a ball gown"), "fairy", "dance"),
    "child": (("a small child", "a little girl", "a little boy", "a baby"), "skip", "jump"),
    "bird": (("a chicken", "a bird with wings and a beak", "a duck"), "chicken", "chicken_dance"),
    "penguin": (("a penguin", "a snowman"), "penguin", "wave"),
    "dinosaur or dragon": (("a dinosaur", "a dragon", "a lizard", "a crocodile"), "dinosaur", "jump"),
    "furry animal": (("a cat", "a dog", "a fox", "a bear", "a rabbit", "a mouse", "a furry animal standing on two legs"), "cat", "jump"),
    "athlete": (("an athlete in sports clothes", "a runner", "a football player"), "run", "jumping_jacks"),
    "dancer or musician": (("a dancer", "a rock musician with a guitar", "a singer"), "strut", "dance"),
    "pirate": (("a pirate", "a pirate captain"), "drunk", "punch"),
    "sad character": (("a sad person", "a crying person", "a tired person"), "sad", "wave"),
    "funny mascot": (("a funny mascot", "food with arms and legs", "a fruit with a face", "a clown", "an object with a smiling face"), "happy", "chicken_dance"),
    "ordinary person": (("an ordinary man", "an ordinary woman", "a person in casual clothes", "a business man in a suit", "a doctor", "a teacher",
                         "a farmer with a straw hat", "a student with a school bag", "a cook with a white chef hat"), "walk", "wave"),
    "adventurer": (("an adventurer with a bag", "an explorer", "a hiker", "an elf with a bow and arrows", "an archer"), "proud", "jump"),
}
WORDINGS = ("a drawing of {}.", "{}", "a cartoon of {}.", "a video game character: {}.")
_model = None


def _load(device):
    global _model
    if _model is None:
        import torch
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained(MODEL)
        net = AutoModel.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
        phrases = [(t, d) for t, (ds, _, _) in TYPES.items() for d in ds]
        lines = [w.format(d) for w in WORDINGS for _, d in phrases]
        kept = ROOT / ".work" / "cache" / "pick_text" / (hashlib.md5("|".join(lines).encode()).hexdigest() + ".pt")
        if kept.exists():  # the sentences never change, so their vectors are worked out once
            text = torch.load(kept).to(device)
        else:
            with torch.no_grad():
                text = 0
                for i in range(0, len(lines), len(phrases)):
                    x = proc(text=lines[i:i + len(phrases)], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)
                    v = _vector(net.get_text_features(**x))
                    text = text + v / v.norm(dim=-1, keepdim=True)
            text = text / text.norm(dim=-1, keepdim=True)
            kept.parent.mkdir(parents=True, exist_ok=True)
            torch.save(text.cpu(), kept)
        _model = proc, net, [t for t, _ in phrases], text
    return _model


def _vector(x):
    return x if hasattr(x, "norm") else x.pooler_output


def scores(rgba: np.ndarray, device="cpu") -> dict:
    """Character type -> how well it fits, adding up to 1."""
    import torch
    from PIL import Image
    proc, net, owner, text = _load(device)
    a = rgba[..., 3:].astype(np.float32) / 255
    rgb = (rgba[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    ys, xs = np.nonzero(rgba[..., 3] > 20)
    rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    side = int(max(rgb.shape[:2]) * 1.08)
    pic = np.full((side, side, 3), 255, np.uint8)
    y, x = (side - rgb.shape[0]) // 2, (side - rgb.shape[1]) // 2
    pic[y:y + rgb.shape[0], x:x + rgb.shape[1]] = rgb
    with torch.no_grad():
        v = _vector(net.get_image_features(**proc(images=Image.fromarray(pic), return_tensors="pt").to(device)))
        s = (v / v.norm(dim=-1, keepdim=True) @ text.T)[0].float().cpu().numpy() * float(net.logit_scale.exp())
    best = {t: max(s[i] for i, o in enumerate(owner) if o == t) for t in TYPES}
    z = np.array(list(best.values()))
    p = np.exp((z - z.max()) * 0.6)
    return dict(zip(best, (p / p.sum()).tolist()))


def pick(rgba: np.ndarray, device="cpu") -> dict:
    p = scores(rgba, device)
    order = sorted(p, key=p.get, reverse=True)
    t = order[0]
    return {"type": t, "sure": round(p[t], 2), "next": {k: round(p[k], 2) for k in order[1:3]}, "motions": [TYPES[t][1], TYPES[t][2]]}
