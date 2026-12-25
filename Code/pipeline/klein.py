"""A small runtime for FLUX.2 [klein] 4B: text, pictures to latents and back, our LoRA, sampling.

The model gets three things: a sentence, the picture of the character, and the picture of a skeleton. It draws the
character in the pose of the skeleton. Weights: Code/data/grab.py use (Apache 2.0).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import pathlib
import warnings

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

def in_8_bits(w: torch.Tensor):
    """(float8 weights, one scale per row)."""
    w = w.float()
    s = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 448.0  # 448 is the largest float8_e4m3fn number
    return (w / s).to(torch.float8_e4m3fn), s.to(torch.bfloat16)


class Small(nn.Module):
    """A linear layer whose weights rest in 8 bits (float8, one scale per row) and work in 16.

    stream: they rest in main memory and visit the card only while they are used. Slower (about 0.3 s for the whole
    network forth and back), but training then needs under 5 GB of the card."""

    def __init__(self, lin: nn.Linear, stream: bool = False):
        super().__init__()
        self.in_features, self.out_features = lin.in_features, lin.out_features
        w8, s = in_8_bits(lin.weight.data)
        self.register_buffer("s", s, persistent=False)
        if stream:  # a plain attribute, so .to(device) leaves it where it is
            self.w8 = w8.cpu().pin_memory()
        else:
            self.register_buffer("w8", w8, persistent=False)
        self.bias = lin.bias

    @property
    def weight(self):
        return self.w8.to(self.s.device, non_blocking=True).to(torch.bfloat16).mul_(self.s)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class _Frozen(torch.autograd.Function):
    """x times a frozen weight. Nothing large is kept for the backward pass: the weight is unpacked a second time."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        ctx.save_for_backward(x.new_zeros(1))
        return F.linear(x, layer.weight, layer.bias)

    @staticmethod
    def backward(ctx, g):
        ctx.saved_tensors  # in a checkpointed block this computes the block again, which brings its weights to the card
        return g @ ctx.layer.weight, None


class FromFile(nn.Module):
    """Like Small with stream, but the weights stay in a file that Windows reads through its own cache: a training beside
    other programs then reserves no main memory for them."""

    def __init__(self, w8: np.ndarray, s: torch.Tensor, bias=None):
        super().__init__()
        self.out_features, self.in_features = w8.shape
        self.w8 = w8
        self.register_buffer("s", s, persistent=False)
        self.bias = bias
        self.here = None  # the weights on the card, when Ahead has brought them already

    @property
    def weight(self):
        if self.here is not None:
            return self.here.to(torch.bfloat16).mul_(self.s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the file is read-only and nobody writes to it
            t = torch.from_numpy(self.w8)
        return t.to(self.s.device).view(torch.float8_e4m3fn).to(torch.bfloat16).mul_(self.s)

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return _Frozen.apply(x, self)
        return F.linear(x, self.weight, self.bias)


class Ahead:
    """Brings the weights of the next block to the card while the card still works on this one.

    Set way = 1 before the forward pass and way = -1 before the backward pass, which goes through the blocks in reverse.
    ring: after the last block comes the first one again, as when a picture is drawn in several steps.
    The weights always go to the same two places on the card, so its memory is not cut into small pieces."""

    def __init__(self, net, device="cuda", ring: bool = False):
        self.ring, self.last = ring, None
        self.blocks = [*net.transformer_blocks, *net.single_transformer_blocks]
        self.files = [[m for m in b.modules() if isinstance(m, FromFile)] for b in self.blocks]
        self.cuda, self.way = device == "cuda", 1
        self.coming, self.held = {}, {}  # block -> job that brings it; block -> its place on the card
        self.worker = cf.ThreadPoolExecutor(1)
        self.device, self.size = device, max(sum(m.w8.size for m in f) for f in self.files)
        self.desk = torch.empty(self.size, dtype=torch.uint8, pin_memory=self.cuda)  # pages from here reach the card fastest
        self.free = [(None, None)] * 2  # (place on the card, the last work of the card that reads it)
        self.lane = torch.cuda.Stream() if self.cuda else None
        for i, b in enumerate(self.blocks):
            b.register_forward_pre_hook(lambda m, x, i=i: self._enter(i))
            b.register_forward_hook(lambda m, x, y, i=i: self._leave(i) if self.way == 1 else None)

    def _load(self, i, place, last_use):
        desk, at, out = self.desk.numpy(), 0, []
        for m in self.files[i]:
            n = m.w8.size
            np.copyto(desk[at: at + n], m.w8.reshape(-1))
            out.append((at, n, m.w8.shape))
            at += n
        if self.cuda:
            with torch.cuda.stream(self.lane):
                if last_use is not None:  # the card may still be reading what lies there
                    self.lane.wait_event(last_use)
                place[:at].copy_(self.desk[:at], non_blocking=True)
                done = self.lane.record_event()
            done.synchronize()  # only this helper thread waits; the desk is free again afterwards
        else:
            place[:at].copy_(self.desk[:at])
        return [place[a: a + n].view(shape).view(torch.float8_e4m3fn) for a, n, shape in out], place

    def _want(self, i, now=False):
        if self.ring:
            i %= len(self.blocks)
        if not 0 <= i < len(self.blocks) or i in self.coming or i in self.held:
            return
        if not self.free and now:  # both places are taken: give up what was brought too early
            for j in list(self.coming):
                self.free.append((self.coming.pop(j).result()[1], None))
            for j in list(self.held):
                self._leave(j)
        if self.free:
            place, last_use = self.free.pop(0)
            if place is None:
                place = torch.empty(self.size, dtype=torch.uint8, device=self.device)
            self.coming[i] = self.worker.submit(self._load, i, place, last_use)

    def _enter(self, i):
        if self.last not in (None, i):  # in the backward pass a block is left without a word: its end is not computed again
            self._leave(self.last)
        self.last = i
        self._want(i, now=True)
        self._want(i + self.way)
        if i in self.coming:
            parts, self.held[i] = self.coming.pop(i).result()
            for m, w in zip(self.files[i], parts):
                m.here = w

    def _leave(self, i):
        if i in self.held:
            for m in self.files[i]:
                m.here = None
            self.free.append((self.held.pop(i), torch.cuda.current_stream().record_event() if self.cuda else None))

    def forget(self):
        """Let go of everything, also after a pass that broke off in the middle."""
        for job in self.coming.values():
            self.free.append((job.result()[1], None))
        self.coming.clear()
        for i in list(self.held):
            self._leave(i)

    def rest(self):
        """Give the two places back while something else needs the room."""
        self.forget()
        self.free = [(None, None)] * 2


class Lora(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float | None = None):
        super().__init__()
        self.base, self.scale = base, (alpha or rank) / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)  # added in place: with large layers every extra copy counts
        return y.add_(F.linear(F.linear(x, self.down.to(x.dtype)), self.up.to(x.dtype)), alpha=self.scale)


TARGETS = (".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0", ".ff.linear_in", ".ff.linear_out",
           ".attn.to_qkv_mlp_proj", ".attn.to_out")


def _swap(net, make, which):
    for name, m in list(net.named_modules()):
        if isinstance(m, (nn.Linear, Small, FromFile)) and which(name):
            parent = net.get_submodule(name.rsplit(".", 1)[0]) if "." in name else net
            setattr(parent, name.rsplit(".", 1)[-1], make(m))


KINDS = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class Weights:
    """The numbers of a model's .safetensors files, read one tensor at a time. The usual reader maps a file in a way that
    Windows counts as used memory in full: 7.8 GB for this model, even when only one tensor is wanted."""

    def __init__(self, folder):
        self.at = {}
        for f in sorted(pathlib.Path(folder).glob("*.safetensors")):
            with open(f, "rb") as src:
                size = int.from_bytes(src.read(8), "little")
                head = json.loads(src.read(size))
            raw = np.memmap(f, np.uint8, "r", offset=0)[8 + size:]
            self.at |= {name: (raw, e) for name, e in head.items() if name != "__metadata__"}

    def __iter__(self):
        return iter(self.at)

    def shape(self, name) -> list:
        return self.at[name][1]["shape"]

    def read(self, name) -> torch.Tensor:
        raw, e = self.at[name]
        start, end = e["data_offsets"]
        return torch.from_numpy(np.array(raw[start:end])).view(KINDS[e["dtype"]]).reshape(e["shape"])


def _empty_net(folder):
    """The network without numbers: it takes no memory yet."""
    from diffusers import Flux2Transformer2DModel
    with torch.device("meta"):
        return Flux2Transformer2DModel.from_config(Flux2Transformer2DModel.load_config(pathlib.Path(folder) / "transformer"))


def _fill(module, weights: Weights, device, prefix: str = ""):
    """Give the parameters that are still empty their numbers."""
    for name, p in list(module.named_parameters()):
        if p.is_meta:
            path, _, last = name.rpartition(".")
            setattr(module.get_submodule(path), last, nn.Parameter(weights.read(prefix + name).to(device, torch.bfloat16), requires_grad=False))


def _whole(net):
    left = [n for n, p in [*net.named_parameters(), *net.named_buffers()] if p.is_meta]
    assert not left, left[:5]
    return net.eval()


def load_net(folder=FAST, device="cuda", small: bool = False, stream: bool = False):
    net, weights = _empty_net(folder), Weights(pathlib.Path(folder) / "transformer")
    if small or stream:
        for group in ("transformer_blocks", "single_transformer_blocks"):
            for i, block in enumerate(getattr(net, group)):
                _fill(block, weights, device, f"{group}.{i}.")
                _swap(block, lambda m: Small(m, stream), lambda n: True)
                torch.cuda.empty_cache() if device == "cuda" else None
    _fill(net, weights, device)
    return _whole(net)


def weight_file(folder) -> tuple:
    """The frozen weights of all blocks in 8 bits, in one file: written once. Returns (file, {layer: [start, shape]})."""
    f = ROOT / ".work" / "cache" / f"{pathlib.Path(folder).name}.f8"
    table = f.with_suffix(".json")
    if table.exists():
        return f, json.loads(table.read_text())
    f.parent.mkdir(parents=True, exist_ok=True)
    weights, places_, at = Weights(pathlib.Path(folder) / "transformer"), {}, 0
    with open(f, "wb") as out:
        for name in weights:
            if "transformer_blocks" not in name or not name.endswith(".weight") or len(weights.shape(name)) != 2:
                continue
            w8, s = in_8_bits(weights.read(name))
            raw = w8.view(torch.uint8).numpy()
            places_[name[: -len(".weight")]] = [at, list(raw.shape), s.float().flatten().tolist()]
            out.write(raw.tobytes())
            at += raw.size
    table.write_text(json.dumps(places_))
    return f, places_


def load_net_from_file(folder=BASE, device="cuda"):
    """The network with its large weights left in a file. Needs about 1 GB of the card and no main memory of its own."""
    f, table = weight_file(folder)
    raw = np.memmap(f, np.uint8, "r")
    net = _empty_net(folder)
    for name, (at, shape, s) in table.items():
        path, _, last = name.rpartition(".")
        w8 = raw[at: at + shape[0] * shape[1]].reshape(shape)
        setattr(net.get_submodule(path), last, FromFile(w8, torch.tensor(s, dtype=torch.bfloat16, device=device)[:, None]))
    _fill(net, Weights(pathlib.Path(folder) / "transformer"), device)
    return _whole(net)


def add_lora(net, rank: int) -> list:
    _swap(net, lambda m: Lora(m, rank).to(next(net.parameters()).device),
          lambda n: "transformer_blocks" in n and any(n.endswith(t) for t in TARGETS))
    return [p for n, p in net.named_parameters() if n.endswith((".down", ".up"))]


def wear_lora(net, state: dict, strength: float = 1.0):
    """Put a trained LoRA beside the weights. It is never added into them: the trained change is about 200 times smaller than the
    weights, and weights in 8 bits would round 70% of it away."""
    rank = next(v for n, v in state.items() if n.endswith(".down")).shape[0]
    add_lora(net, rank)
    with torch.no_grad():
        for n, p in net.named_parameters():
            if n.endswith((".down", ".up")):
                p.copy_(state[n] * (strength if n.endswith(".up") else 1.0))
                p.requires_grad_(False)
    return net


def lora_state(net) -> dict:
    return {n: p.detach().float().cpu() for n, p in net.named_parameters() if n.endswith((".down", ".up"))}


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
