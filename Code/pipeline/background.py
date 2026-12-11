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


def remove_background(path, out_dir) -> pathlib.Path:
    """Write <out_dir>/<name>.png with a transparent background and return its path."""
    global _session
    from rembg import new_session, remove

    if _session is None:
        _session = new_session("u2net")
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / (pathlib.Path(path).stem + ".png")
    remove(Image.open(path).convert("RGB"), session=_session).save(dst)
    return dst
