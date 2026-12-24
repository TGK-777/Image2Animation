"""A small runtime for FLUX.2 [klein] 4B: text, pictures to latents and back, our LoRA, sampling.

The model gets three things: a sentence, the picture of the character, and the picture of a skeleton. It draws the
character in the pose of the skeleton. Weights: Code/data/grab.py flux (Apache 2.0).
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[2]
FAST = ROOT / ".work" / "models" / "flux2-klein-4b"          # distilled: 4 steps
BASE = ROOT / ".work" / "models" / "flux2-klein-base-4b"     # for training
SIZE = (576, 704)                                            # width, height of every picture
TOKENS = 128                                                 # length of the text
PROMPTS = {
    "side": "Redraw the character of image 1 from the side, facing right, in the pose of the skeleton in image 2. "
            "The same character: same clothes, same colours, same proportions, same drawing style. Plain empty background.",
    "front": "Redraw the character of image 1 from the front, facing the viewer, in the pose of the skeleton in image 2. "
             "The same character: same clothes, same colours, same proportions, same drawing style. Plain empty background.",
}


# ---------------------------------------------------------------- text

def text_embedding(prompt: str, device="cpu") -> torch.Tensor:
    """(1, TOKENS, 7680). Computed once per sentence and kept, because the text model is large."""
    import hashlib
    f = ROOT / ".work" / "cache" / "klein_text" / (hashlib.md5(f"{TOKENS}|{prompt}".encode()).hexdigest() + ".pt")
    if f.exists():
        return torch.load(f)
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(FAST / "tokenizer")
    enc = Qwen3ForCausalLM.from_pretrained(FAST / "text_encoder", dtype=torch.bfloat16).to(device).eval()
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=TOKENS).to(device)
    with torch.no_grad():
        h = enc.model(input_ids=x["input_ids"], attention_mask=x["attention_mask"], output_hidden_states=True, use_cache=False).hidden_states
    out = torch.cat([h[k] for k in (9, 18, 27)], -1).to(torch.bfloat16).cpu()
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, f)
    return out


# ---------------------------------------------------------------- pictures <-> latents

class Vae:
    def __init__(self, device="cuda", dtype=torch.bfloat16):
        from diffusers import AutoencoderKLFlux2
        self.net = AutoencoderKLFlux2.from_pretrained(FAST / "vae", torch_dtype=dtype).to(device).eval().requires_grad_(False)
        self.mean = self.net.bn.running_mean.view(1, -1, 1, 1).float().to(device)
        self.std = torch.sqrt(self.net.bn.running_var.view(1, -1, 1, 1).float().to(device) + self.net.config.batch_norm_eps)
        self.device, self.dtype = device, dtype

    @torch.no_grad()
    def encode(self, rgb: np.ndarray) -> torch.Tensor:
        """(B, H, W, 3) uint8 -> (B, 128, H/16, W/16)."""
        x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(0, 3, 1, 2).to(self.dtype) / 127.5 - 1
        z = self.net.encode(x).latent_dist.mode().float()
        return (F.pixel_unshuffle(z, 2) - self.mean) / self.std

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> np.ndarray:
        z = F.pixel_shuffle(z.float() * self.std + self.mean, 2).to(self.dtype)
        x = self.net.decode(z, return_dict=False)[0].float()
        return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def grid(h: int, w: int, t: float, step: float = 1.0) -> torch.Tensor:
    """Place of every token: (picture number, row, column, 0). step 2 lays a half-size picture over a full-size one."""
    r, c = torch.meshgrid(torch.arange(h) * step + (step - 1) / 2, torch.arange(w) * step + (step - 1) / 2, indexing="ij")
    return torch.stack([torch.full((h * w,), float(t)), r.flatten(), c.flatten(), torch.zeros(h * w)], 1)


def places(device="cuda"):
    w, h = SIZE[0] // 16, SIZE[1] // 16
    img = torch.cat([grid(h, w, 0), grid(h, w, 10), grid(h // 2, w // 2, 20, 2.0)])
    txt = torch.zeros(TOKENS, 4)
    txt[:, 3] = torch.arange(TOKENS)
    return img.to(device), txt.to(device)


def pack(z: torch.Tensor) -> torch.Tensor:
    return z.flatten(2).transpose(1, 2)


# ---------------------------------------------------------------- network

class Small(nn.Module):
    """A linear layer whose weights rest in 8 bits (float8, one scale per row) and work in 16.

    stream: they rest in main memory and visit the card only while they are used. Slower (about 0.3 s for the whole
    network forth and back), but training then needs under 5 GB of the card."""

    def __init__(self, lin: nn.Linear, stream: bool = False):
        super().__init__()
        w = lin.weight.data.float()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        s = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 448.0  # 448 is the largest float8_e4m3fn number
        w8 = (w / s).to(torch.float8_e4m3fn)
        self.register_buffer("s", s.to(torch.bfloat16), persistent=False)
        if stream:  # a plain attribute, so .to(device) leaves it where it is
            self.w8 = w8.cpu().pin_memory()
        else:
            self.register_buffer("w8", w8, persistent=False)
        self.bias = lin.bias

    @property
    def weight(self):
        return self.w8.to(self.s.device, non_blocking=True).to(torch.bfloat16) * self.s

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Lora(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float | None = None):
        super().__init__()
        self.base, self.scale = base, (alpha or rank) / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        d = F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype))
        return self.base(x) + d * self.scale


TARGETS = (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0", ".ff.linear_in", ".ff.linear_out",
           ".attn.to_qkv_mlp_proj", ".attn.to_out")


def _swap(net, make, which):
    for name, m in list(net.named_modules()):
        if isinstance(m, (nn.Linear, Small)) and which(name):
            parent = net.get_submodule(name.rsplit(".", 1)[0]) if "." in name else net
            setattr(parent, name.rsplit(".", 1)[-1], make(m))


def load_net(folder=FAST, device="cuda", small: bool = False, stream: bool = False):
    from diffusers import Flux2Transformer2DModel
    net = Flux2Transformer2DModel.from_pretrained(folder / "transformer", torch_dtype=torch.bfloat16)
    net.requires_grad_(False)
    if small or stream:
        for block in [*net.transformer_blocks, *net.single_transformer_blocks]:
            block.to(device)
            _swap(block, lambda m: Small(m, stream), lambda n: True)
            torch.cuda.empty_cache() if device == "cuda" else None
    return net.to(device).eval()


def add_lora(net, rank: int) -> list:
    _swap(net, lambda m: Lora(m, rank).to(next(net.parameters()).device),
          lambda n: "transformer_blocks" in n and any(n.endswith(t) for t in TARGETS))
    return [p for n, p in net.named_parameters() if n.endswith((".down", ".up"))]


def lora_state(net) -> dict:
    return {n: p.detach().float().cpu() for n, p in net.named_parameters() if n.endswith((".down", ".up"))}


def fold_lora(net, state: dict, strength: float = 1.0):
    """Add a trained LoRA into the weights: no extra work while drawing."""
    names = sorted({n.rsplit(".", 1)[0] for n in state})
    for n in names:
        m = net.get_submodule(n)
        d = (state[n + ".up"].to(m.weight.device) @ state[n + ".down"].to(m.weight.device)) * strength
        if isinstance(m, Small):
            lin = nn.Linear(m.in_features, m.out_features, bias=False, device=d.device)
            lin.weight.data = m.weight.float() + d
            new = Small(lin, stream="w8" not in dict(m.named_buffers()))
            new.bias = m.bias
            parent = net.get_submodule(n.rsplit(".", 1)[0])
            setattr(parent, n.rsplit(".", 1)[-1], new)
        else:
            m.weight.data = (m.weight.float() + d).to(m.weight.dtype)
    return net


def save_lora(net_or_state, path, info: dict):
    from safetensors.torch import save_file
    state = net_or_state if isinstance(net_or_state, dict) else lora_state(net_or_state)
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.float16).contiguous() for k, v in state.items()}, str(path), metadata={"info": json.dumps(info)})


def load_lora(path) -> dict:
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(str(path)).items()}


# ---------------------------------------------------------------- drawing

def shift_mu(tokens: int, steps: int) -> float:
    """How much of the time goes to the noisy part; the rule the model was made with."""
    m200, m10 = 0.00016927 * tokens + 0.45666666, 8.73809524e-05 * tokens + 1.89833333
    a = (m200 - m10) / 190.0
    return a * steps + m200 - 200.0 * a


def noise_levels(steps: int, tokens: int) -> list[float]:
    s, e = np.linspace(1.0, 1 / steps, steps), math.exp(shift_mu(tokens, steps))
    return [*(e / (e + (1 / s - 1))).tolist(), 0.0]


def first_noise(seed: int, n: int = 1, same: bool = True) -> torch.Tensor:
    """same: every picture of a batch starts from the same noise, which keeps a sequence of frames alike."""
    g = torch.Generator().manual_seed(seed)
    w, h = SIZE[0] // 16, SIZE[1] // 16
    z = torch.randn(1 if same else n, 128, h, w, generator=g)
    return z.expand(n, -1, -1, -1).clone()


@torch.no_grad()
def sample(net, text: torch.Tensor, src: torch.Tensor, pose: torch.Tensor, noise: torch.Tensor, steps: int = 4,
           guidance: float = 1.0, empty: torch.Tensor | None = None) -> torch.Tensor:
    """src: latents of the character's picture, pose: of the half-size skeleton picture. Returns latents."""
    dev, B = next(net.parameters()).device, len(src)
    img_ids, txt_ids = places(dev)
    x = pack(noise.to(dev).float())
    ref = torch.cat([pack(src), pack(pose)], 1).to(dev, torch.bfloat16)
    text = text.to(dev, torch.bfloat16).expand(B, -1, -1)
    levels = noise_levels(steps, x.shape[1])

    def run(t, txt):
        inp = torch.cat([x.to(torch.bfloat16), ref], 1)
        return net(hidden_states=inp, timestep=torch.full((B,), t, device=dev, dtype=torch.bfloat16), guidance=None,
                   encoder_hidden_states=txt, txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0][:, : x.shape[1]].float()

    for a, b in zip(levels, levels[1:]):
        v = run(a, text)
        if guidance != 1.0:
            e = run(a, empty.to(dev, torch.bfloat16).expand(B, -1, -1))
            v = e + guidance * (v - e)
        x = x + (b - a) * v
    return x.transpose(1, 2).reshape(B, 128, SIZE[1] // 16, SIZE[0] // 16)
