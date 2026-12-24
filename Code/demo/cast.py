"""Characters for showing the system: one picture each, made from a sentence with FLUX.2 [klein] 4B (Apache 2.0).

  python Code/demo/cast.py text            the sentences as the text model sees them (processor, about 10 GB of memory, once)
  python Code/demo/cast.py draw            the pictures -> Data/cast/<name>.png, sentences and seeds -> Data/cast/prompts.json

They are only for showing and for the live demo. No measurement uses them, because the same family of models also draws
our side views: that would not be a fair test.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("pipeline", "synth3d", "motion")]
OUT = ROOT / "Data" / "cast"
FORM = ("Full body picture of one {who}, standing upright, seen from the front, facing the viewer, arms hanging a little away from the body, "
        "legs slightly apart, head and both feet completely visible. {style}. Plain white background, nothing else in the picture.")
CAST = {  # name: (who, style, seed)
    "knight": ("knight in shining armor with a red plume on the helmet", "Flat vector cartoon with clean dark outlines", 11),
    "zombie": ("green zombie in torn clothes", "American comic book, bold ink lines and flat colours", 12),
    "robot": ("friendly retro robot with round eyes and an antenna", "Children's book illustration with thick outlines", 13),
    "grandfather": ("old man with a white beard, a cardigan and round glasses", "Soft watercolour with thin pencil outlines", 14),
    "ninja": ("ninja in dark blue clothes with a red headband", "Anime cel shading", 15),
    "princess": ("fairy princess in a short pink dress with small wings", "Storybook gouache painting", 16),
    "superhero": ("superhero in a yellow and blue suit with a short red cape", "Vintage comic print with halftone dots", 17),
    "cat": ("orange cat standing on two legs like a person, wearing a green scarf", "Cute mascot design, flat colours and thick outlines", 18),
    "pirate": ("pirate captain with a black hat, a long coat and an eye patch", "Hand painted fantasy game art", 19),
    "dinosaur": ("small green dinosaur standing on two legs like a person", "Wax crayon drawing on paper", 20),
    "boxer": ("muscular boxer with red gloves and blue shorts", "Pixel art game sprite with large square pixels", 21),
    "clown": ("funny clown with colourful trousers and big shoes", "Marker drawing with uneven lines", 22),
}


def sentence(name: str) -> str:
    who, style, _ = CAST[name]
    return FORM.format(who=who, style=style)


def text(a):
    import klein as K
    import torch
    torch.set_num_threads(a.threads)
    from transformers import Qwen3ForCausalLM
    load, kept = Qwen3ForCausalLM.from_pretrained, {}

    def once(*x, **k):  # the 8 GB text model is read one time for all sentences
        if "m" not in kept:
            kept["m"] = load(*x, **k)
        return kept["m"]
    Qwen3ForCausalLM.from_pretrained = once
    for n in CAST:
        t = time.time()
        K.text_embedding(sentence(n))
        print(n, f"{time.time() - t:.1f} s", flush=True)


def draw(a):
    import cv2
    import klein as K
    import torch
    import turn_view as TV
    t = TV.Turner(None)
    net, dev = t.net, "cuda"
    img_ids, txt_ids = K.places(dev)
    n = (K.SIZE[0] // 16) * (K.SIZE[1] // 16)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.names or CAST:
        seed = a.seed or CAST[name][2]
        words = K.text_embedding(sentence(name)).to(dev, torch.bfloat16)
        x = K.pack(K.first_noise(seed).to(dev).float())
        with torch.no_grad():
            levels = K.noise_levels(4, n)
            for p, q in zip(levels, levels[1:]):
                v = net(hidden_states=x.to(torch.bfloat16), timestep=torch.full((1,), p, device=dev, dtype=torch.bfloat16), guidance=None, encoder_hidden_states=words,
                        txt_ids=txt_ids, img_ids=img_ids[:n], return_dict=False)[0].float()
                x = x + (q - p) * v
        if t.tight:
            t.empty()
        pic = t.vae.decode(x.transpose(1, 2).reshape(1, 128, K.SIZE[1] // 16, K.SIZE[0] // 16))[0]
        if t.tight:
            t.empty()
        cv2.imwrite(str(OUT / f"{name}{f'_{a.seed}' if a.seed else ''}.png"), pic[..., ::-1])
        print(name, seed, flush=True)
    (OUT / "prompts.json").write_text(json.dumps({"model": "FLUX.2 [klein] 4B, 4 steps, 576 x 704", "use": "for showing only, not in any measurement",
                                                  "pictures": {f"{n}.png": {"seed": CAST[n][2], "prompt": sentence(n)} for n in CAST}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["text", "draw"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--seed", type=int, help="another seed than the one in the list; the file gets the seed in its name")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    {"text": text, "draw": draw}[a.job](a)
