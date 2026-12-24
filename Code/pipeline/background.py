"""Step 1 of the pipeline: cut the character out of its background (U-2-Net through rembg).

An image that already has a transparent background is left alone.
"""
from __future__ import annotations

import pathlib

import numpy as np
from PIL import Image

_session = None


def has_transparency(path) -> bool:
    im = Image.open(path)
    if im.mode not in ("RGBA", "LA", "P"):
        return False
    a = np.asarray(im.convert("RGBA"))[..., 3]
    return bool((a < 250).mean() > 0.02)


def network_alpha(rgb: np.ndarray) -> np.ndarray:
    """How sure U-2-Net is that a pixel belongs to the main object, 0..255."""
    global _session
    from rembg import new_session, remove

    if _session is None:
        _session = new_session("u2net")
    return np.asarray(remove(Image.fromarray(rgb), session=_session, only_mask=True))


def _rim(rgb: np.ndarray) -> np.ndarray:
    return np.concatenate([rgb[:6].reshape(-1, 3), rgb[-6:].reshape(-1, 3), rgb[:, :6].reshape(-1, 3), rgb[:, -6:].reshape(-1, 3)])


def on_paper(rgb: np.ndarray) -> bool:
    """A photo or scan of something drawn by hand on paper (not a clean picture on a white background)."""
    import paper
    return paper.is_paper(rgb) and bool(np.median(_rim(rgb), 0).min() < 249)


def plain_colour(rgb: np.ndarray):
    """The colour of the background when it is one even colour, or None."""
    rim = _rim(rgb).astype(float)
    colour = np.median(rim, 0)
    return colour if (abs(rim - colour).max(1) <= 12).mean() > 0.9 else None


def cut_out(rgb: np.ndarray, size: int = 1200) -> np.ndarray:
    """RGBA picture of the character: photos of drawings on paper in our own way, everything else with U-2-Net."""
    import cv2
    import paper
    s = min(1.0, size / max(rgb.shape[:2]))
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    alpha = network_alpha(rgb)
    sure = (alpha > 180).mean()
    if paper.is_paper(rgb) or sure < 0.03 or (alpha > 40).mean() > 3 * sure:  # the network found nothing solid
        found = paper.cut_out(rgb, alpha)
        if found is not None:
            return found
    return np.dstack([rgb, alpha])


def remove_background(path, out_dir) -> pathlib.Path:
    """Write <out_dir>/<name>.png with a transparent background and return its path (the first version of step 1)."""
    global _session
    from rembg import new_session, remove

    if _session is None:
        _session = new_session("u2net")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / (pathlib.Path(path).stem + ".png")
    remove(Image.open(path).convert("RGB"), session=_session).save(dst)
    return dst
