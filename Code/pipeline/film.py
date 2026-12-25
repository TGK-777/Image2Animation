"""Write frames to files: GIF, MP4, sprite sheet, and a small scene with a floor."""
from __future__ import annotations

import base64
import html
import io
import json
import pathlib
import subprocess

import cv2
import imageio_ffmpeg  # brings its own ffmpeg, so nothing has to be installed by hand
import numpy as np
from PIL import Image


def over(frame: np.ndarray, back) -> np.ndarray:
    """An RGBA frame on a colour or on a picture of the same size."""
    a = frame[..., 3:].astype(np.float32) / 255
    return (frame[..., :3] * a + np.asarray(back, np.float32) * (1 - a)).round().clip(0, 255).astype(np.uint8)


def gif(frames: list, path, fps: float = 30.0, back=None):
    """back None: transparent GIF. GIF time steps are 1/100 s, so 30 fps becomes 3 and 4 hundredths in turn."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    step = 1
    while fps / step > 25:  # viewers slow down faster GIFs
        step += 1
    frames = frames[::step]
    fps = fps / step
    ends = np.round(np.arange(1, len(frames) + 1) * 100 / fps).astype(int)
    times = np.diff(np.r_[0, ends]) * 10
    if back is not None:
        pics = [Image.fromarray(over(f, back)) for f in frames]
        many = Image.fromarray(np.vstack([np.asarray(p) for p in pics[:: max(1, len(pics) // 6)]])).quantize(255, method=Image.MEDIANCUT, dither=0)
        pics = [p.quantize(palette=many, dither=0) for p in pics]
        pics[0].save(path, save_all=True, append_images=pics[1:], duration=times.tolist(), loop=0, disposal=1)
        return
    solid = [np.where(f[..., 3:] > 127, f[..., :3], 0).astype(np.uint8) for f in frames]
    many = Image.fromarray(np.vstack(solid[:: max(1, len(solid) // 6)])).quantize(254, method=Image.MEDIANCUT, dither=0)
    pics = []
    for f, s in zip(frames, solid):
        q = np.array(Image.fromarray(s).quantize(palette=many, dither=0))
        q[f[..., 3] <= 127] = 255
        im = Image.fromarray(q, "P")
        im.putpalette((many.getpalette() + [0] * 768)[:765] + [255, 255, 255])
        pics.append(im)
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=times.tolist(), loop=0, disposal=2, transparency=255)


def mp4(pictures, path, fps: float = 30.0, crf: int = 17):
    """RGB pictures (all of one even size) -> H.264 video."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pictures = iter(pictures)
    first = next(pictures)
    h, w = first.shape[:2]
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    p.stdin.write(first.tobytes())
    for x in pictures:
        p.stdin.write(np.ascontiguousarray(x).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f"ffmpeg could not write {path}")


def sheet(motions: dict, path, fps: float = 30.0, height: int = 256, per_motion: int = 16):
    """One row per motion, for game engines, with a JSON next to it that says where every frame is."""
    rows, info, y = [], {"motions": {}}, 0
    for name, m in motions.items():
        frames = m["frames"]
        n = min(per_motion, len(frames))
        pick = [frames[int(i * len(frames) / n)] for i in range(n)]
        s = height / m["body_height"]
        size = (max(1, round(pick[0].shape[1] * s)), max(1, round(pick[0].shape[0] * s)))
        pick = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in pick]
        rows.append(np.hstack(pick))
        info["motions"][name] = {"x": 0, "y": y, "frame_width": size[0], "frame_height": size[1], "frames": n, "fps": round(n / len(frames) * fps, 2),
                                 "ground": round(m["ground"] * s, 1), "origin_x": round(m["origin_x"] * s, 1),
                                 "speed_px_per_s": round(m["speed"] * s * fps, 1), "loop": bool(m.get("loop", True))}
        y += size[1]
    w = max(r.shape[1] for r in rows)
    big = np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(big, "RGBA").save(path)
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))


def game(shows: list, path, title: str, picture: np.ndarray, walk: str, paper: bool, words: dict, height: int = 256, fps: float = 16.0):
    """A page to steer the character with the keyboard. One file, works without a server or internet."""
    rows, motions, y = [], {}, 0
    for m in shows:
        frames, s = m["frames"], height / m["body_height"]
        n = min(len(frames), max(8, round(len(frames) / 30 * fps)))
        at = [int(i * len(frames) / n) for i in range(n)]
        w, h = max(1, round(frames[0].shape[1] * s)), max(1, round(frames[0].shape[0] * s))
        cols = max(1, min(n, 8000 // w))
        pick = [cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA) for i in at] + [np.zeros((h, w, 4), np.uint8)] * (-n % cols)
        rows += [np.hstack(pick[i:i + cols]) for i in range(0, len(pick), cols)]
        motions[m["motion"]] = {"y": y, "columns": cols, "frame_width": w, "frame_height": h, "frames": n, "fps": round(n / len(frames) * 30, 3),
                                "ground": round(m["ground"] * s, 1), "origin_x": round(m["origin_x"] * s, 1), "loop": True,
                                "speed_px_per_s": round(m["speed"] * s * 30, 1), "air": [round(float(m["air"][i]) * s, 1) for i in at],
                                "label": words.get(m["motion"], m["motion"])}
        y += h * (len(pick) // cols)
    big = np.vstack([np.pad(r, ((0, 0), (0, max(x.shape[1] for x in rows) - r.shape[1]), (0, 0))) for r in rows])
    data = {"title": html.escape(title), "height": height, "width": round(max(m["body_width"] * height / m["body_height"] for m in shows), 1),
            "walk": walk, "motions": motions}

    def link(im, kind):
        f = io.BytesIO()
        im.save(f, kind, **({"quality": 90} if kind == "WEBP" else {}))
        return f"data:image/{kind.lower()};base64," + base64.b64encode(f.getvalue()).decode()

    small = Image.fromarray(picture)
    small.thumbnail((400, 300))
    t = (pathlib.Path(__file__).resolve().parents[1] / "demo" / "play.html").read_text(encoding="utf-8")
    for k, v in {"__NAME__": html.escape(title), "__DATA__": json.dumps(data), "__SHEET__": link(Image.fromarray(big, "RGBA"), "WEBP"),
                 "__INPUT__": link(small, "PNG"), "__PAPER__": "true" if paper else "false"}.items():
        t = t.replace(k, v)
    pathlib.Path(path).write_text(t, encoding="utf-8")


def scene(frames: list, info: dict, size=(720, 720), repeat: int = 3, sky=(236, 242, 250), floor=(206, 214, 226)):
    """The character on a floor that slides back exactly as fast as its feet push. Yields RGB pictures."""
    W, H = size
    y0 = int(H * 0.86)
    g = np.linspace(0, 1, y0)[:, None, None]
    back = np.empty((H, W, 3), np.float32)
    back[:y0] = np.array(sky, np.float32) * (1 - 0.0 * g) + 8 * g
    back[y0:] = np.array(floor, np.float32)
    h, w = frames[0].shape[:2]
    left, top = int(round(W / 2 - info["origin_x"])), int(round(y0 - info["ground"]))
    x = 0.0
    air = info.get("air")
    for r in range(repeat):
        for i, f in enumerate(frames):
            pic = back.copy()
            # Marks on the floor every 90 pixels make the movement visible.
            for k in range(-2, W // 90 + 3):
                cx = int(round((k * 90 - x) % (90 * (W // 90 + 3)) - 90))
                cv2.line(pic, (cx, y0 + 12), (cx - 26, H), tuple(float(v) - 14 for v in floor), 5, cv2.LINE_AA)
            cv2.line(pic, (0, y0), (W, y0), tuple(float(v) - 34 for v in floor), 3)
            lift = 0.0 if air is None else float(air[i])
            wide = info["body_width"] * 0.42 * (1 - min(0.5, lift / max(info["body_height"], 1)))
            sh = np.zeros((H, W), np.float32)
            cv2.ellipse(sh, (W // 2, y0 + 7), (max(4, int(wide)), max(3, int(wide * 0.16))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            pic *= 1 - 0.22 * cv2.GaussianBlur(sh, (0, 0), 4)[..., None]
            ax0, ay0, ax1, ay1 = max(0, left), max(0, top), min(W, left + w), min(H, top + h)
            part = f[ay0 - top:ay1 - top, ax0 - left:ax1 - left]
            pic[ay0:ay1, ax0:ax1] = over(part, pic[ay0:ay1, ax0:ax1])
            x += info["speed"]
            yield pic.clip(0, 255).astype(np.uint8)
