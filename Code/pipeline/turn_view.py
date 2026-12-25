"""Draw a character from another side: the picture and a skeleton go in, a clean cut-out picture comes out."""
from __future__ import annotations

import gc
import os
import pathlib
import sys

import cv2
import numpy as np
from scipy import ndimage

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "synth3d"), str(HERE.parent / "motion")]
import looks  # noqa: E402
import skeleton_map  # noqa: E402
from paper import rim_share  # noqa: E402

SIZE = (576, 704)
GROUND = 670


def place(rgba: np.ndarray, sk: dict, height: float) -> tuple[np.ndarray, dict, float]:
    """Put the character on the model's canvas: feet on the floor line, `height` pixels tall, in the middle."""
    on = rgba[..., 3] > 127
    ys, xs = np.nonzero(on)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    s = min(height / (bottom - top), (SIZE[0] - 16) / (right - left))
    A = np.array([[s, 0, SIZE[0] / 2 - s * (left + right) / 2], [0, s, GROUND - s * bottom]], np.float64)
    a = rgba[..., 3:].astype(np.float32) / 255
    pre = np.dstack([rgba[..., :3] * a, a * 255]).astype(np.float32)
    if s < 1:  # average before shrinking
        k = max(0.01, (1 / s - 1) * 0.5)
        pre = cv2.GaussianBlur(pre, (0, 0), k)
    out = cv2.warpAffine(pre, A.astype(np.float32), SIZE, flags=cv2.INTER_LINEAR if s < 1 else cv2.INTER_CUBIC)
    alpha = np.clip(out[..., 3:], 0, 255)
    rgb = out[..., :3] / np.maximum(alpha / 255, 1e-3)
    pic = np.dstack([rgb, alpha]).clip(0, 255).round().astype(np.uint8)
    return pic, {k: A[:, :2] @ np.asarray(v, float) + A[:, 2] for k, v in sk.items()}, s


def _share(rgba: np.ndarray, colour, near: float, thin: bool = False) -> float:
    """How much of the figure is as good as this colour. thin: also count lines and edges."""
    on = rgba[..., 3] > 229
    like = ((np.linalg.norm(rgba[..., :3].astype(np.float32) - np.float32(colour), axis=2) < near) & on).astype(np.uint8)
    return float((like if thin else cv2.erode(like, np.ones((5, 5), np.uint8))).sum() / max(1, on.sum()))


def key_for(rgba: np.ndarray) -> tuple:
    """The plain colour behind the figure while it is redrawn: white; light grey for a figure with white in it, which could not
    be told from the paper afterwards; another colour for a figure that has much of both. The soft edges of a pencil line are
    light grey, too, but they are thin and do not count, and light skin is not grey."""
    if _share(rgba, (255,) * 3, 60, thin=True) > 0.03 and _share(rgba, (200,) * 3, 45) < 0.05:
        return (200, 200, 200)
    return looks.key_colour([{"rgb": rgba[..., :3].astype(np.float32), "alpha": rgba[..., 3] / 255.0}])


def on_key(rgba: np.ndarray, key: tuple) -> np.ndarray:
    a = rgba[..., 3:].astype(np.float32) / 255
    return (rgba[..., :3] * a + np.array(key, np.float32) * (1 - a)).round().clip(0, 255).astype(np.uint8)


def cut_out(rgb: np.ndarray, key: tuple, given: np.ndarray | None = None, soft: float = 34.0, start: float = 16.0) -> np.ndarray:
    """Remove the plain background of a drawn picture. Edge pixels get their own colour back. given: the picture (RGBA) it was
    drawn from. When that has some of the background's colour in it, the method for given pictures is asked as well; so it is
    when the background came out white, though the figure has white in it."""
    border = np.concatenate([rgb[:10].reshape(-1, 3), rgb[:, :10].reshape(-1, 3), rgb[:, -10:].reshape(-1, 3)]).astype(np.float32)
    back = np.median(border, 0)
    even = (np.linalg.norm(border - back, axis=1) < 24).mean()
    asked = np.linalg.norm(back - np.array(key)) <= 90
    if not asked and even < 0.7:  # not the wanted colour: accept it only if it is one even colour
        back, asked = np.array(key, np.float32), True
    x = rgb.astype(np.float32)
    d = np.linalg.norm(x - back, axis=2)
    a = np.clip((d - start) / soft, 0, 1)
    # Drop specks and keep the body in one piece.
    n, lab, stat, _ = cv2.connectedComponentsWithStats((a > 0.5).astype(np.uint8), connectivity=8)
    if n > 1:
        big = stat[1:, cv2.CC_STAT_AREA].max()
        ok = np.isin(lab, [i for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] > 0.004 * big])
        a = np.where(cv2.dilate(ok.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0, a, 0)
        # A spot inside the body that is nearly of the background's colour is a hole only if it is large and exactly of that
        # colour. Grey armour has light and shade, in the spot and around it. On a white background, which the model was not
        # asked for, white inside closed lines is the figure, as in a drawing on paper.
        hole = ((a <= 0.5) & ~_outside(a <= 0.5)).astype(np.uint8)
        m, hl, hs, _ = cv2.connectedComponentsWithStats(hole, connectivity=4)
        tint = ndimage.median(d, hl, np.arange(m))
        for i in range(1, m):
            spot = hl == i
            if asked and hs[i, cv2.CC_STAT_AREA] >= 0.0012 * big and tint[i] <= 10:
                grow = [cv2.dilate(spot.astype(np.uint8), np.ones((k, k), np.uint8)) > 0 for k in (5, 9)]
                core = cv2.erode(spot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                shade = x.mean(2)[core if core.sum() > 20 else spot].std()
                if shade < 3 or np.median(d[grow[1] & ~grow[0]]) > 150:
                    continue
            a = np.where(spot, 1.0, a)
    if not asked and back.min() > 235 or asked and given is not None and _share(given, key, 45) > 0.002:
        import background
        a = np.where((d > 10) | (not asked), np.maximum(a, background.cut_out(rgb)[..., 3] / 255), a)
    a = np.minimum(a, rim_share(d, a > 0.02))
    # Only the rim can be half background. White paint on a background that came out nearly white is not see-through.
    a = np.where(cv2.erode((a > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3) > 0, 1.0, a)
    c = (x - back * (1 - a[..., None])) / np.maximum(a[..., None], 0.05)
    return np.dstack([np.where(a[..., None] > 0, c, x), a * 255]).clip(0, 255).round().astype(np.uint8)


def _outside(free: np.ndarray) -> np.ndarray:
    f = np.pad(free.astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(f, None, (0, 0), 2)
    return f[1:-1, 1:-1] == 2


class Turner:
    """The drawing model with our training."""

    def __init__(self, lora=None, small: bool = True, base: bool = False, strength: float = 1.0, room: float | None = None):
        """room: GB of the card that may be used (also: the variable CARD_GB). Under 7 the weights stay in a file and visit
        the card block by block."""
        import torch
        import klein as K
        room = float(os.environ.get("CARD_GB", 0)) or room or torch.cuda.mem_get_info()[0] / 1e9
        if "CARD_GB" in os.environ:  # a promise to other programs on the card: fail rather than take more
            torch.cuda.set_per_process_memory_fraction(room * 1e9 / torch.cuda.get_device_properties(0).total_memory)
        self.tight = room < 7
        self.K, self.empty = K, torch.cuda.empty_cache
        self.text = {k: K.text_embedding(p) for k, p in K.PROMPTS.items()}
        self.vae = K.Vae()
        folder = K.BASE if base else K.FAST
        self.net = K.load_net_from_file(folder) if self.tight else K.load_net(folder, small=small)
        if lora is not None:
            K.wear_lora(self.net, K.load_lora(lora), strength)
        if self.tight:
            self.ahead = K.Ahead(self.net, ring=True)

    def draw(self, picture: np.ndarray, poses: list, view: str, seed: int = 5, steps: int = 4, batch: int = 4) -> list:
        """picture: RGB on a plain colour, SIZE. poses: skeletons (joint -> x, y). Returns RGB pictures."""
        import torch
        try:
            return self._draw(picture, poses, view, seed, steps, batch)
        except torch.cuda.OutOfMemoryError:
            if not self.tight:
                raise
        # After many pictures the little memory is cut into small pieces: let everything go and draw once more.
        gc.collect()
        self.ahead.rest()
        self.empty()
        return self._draw(picture, poses, view, seed, steps, batch)

    def _draw(self, picture, poses, view, seed, steps, batch):
        K, batch = self.K, 1 if self.tight else batch
        src = self.vae.encode(picture[None])
        maps = np.stack([cv2.resize(skeleton_map.draw(p, SIZE), (SIZE[0] // 2, SIZE[1] // 2), interpolation=cv2.INTER_AREA) for p in poses])
        out = []
        for i in range(0, len(poses), batch):
            pose = self.vae.encode(maps[i:i + batch])
            n = len(pose)
            z = K.sample(self.net, self.text[view], src.expand(n, -1, -1, -1), pose, K.first_noise(seed, n), steps=steps)
            if self.tight:
                self.ahead.rest()
                self.empty()
            out += list(self.vae.decode(z))
            if self.tight:
                self.empty()
        return out
