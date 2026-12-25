"""Download big files in pieces over many connections, continue after a break, and check the result.

  python Code/data/grab.py use         what animating needs: FLUX.2 [klein] 4B and SigLIP 2 (9.5 GB)
  python Code/data/grab.py train       what training needs on top: the base model and the text model (16 GB)
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import pathlib
import sys
import threading
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[2] / ".work"
PIECE = 8 << 20


def grab(url: str, dst: pathlib.Path, connections: int = int(os.environ.get("CONNECTIONS", 24)), sha256: str | None = None, md5: str | None = None) -> str:
    if dst.exists():
        return "have"
    dst.parent.mkdir(parents=True, exist_ok=True)
    head = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
    head.raise_for_status()
    size = int(head.headers["content-range"].split("/")[1])
    head.close()
    part, state = dst.with_name(dst.name + ".pieces"), dst.with_name(dst.name + ".json")
    n = (size + PIECE - 1) // PIECE
    done = set(json.loads(state.read_text())) if state.exists() and part.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    lock, t0, got = threading.Lock(), time.time(), [0]
    out = open(part, "r+b")

    def piece(i):
        a, b = i * PIECE, min((i + 1) * PIECE, size) - 1
        for attempt in range(40):
            try:
                buf = bytearray()
                with requests.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(20, 30), stream=True) as r:
                    if r.status_code != 206:
                        raise OSError(f"status {r.status_code}")
                    for c in r.iter_content(1 << 18):
                        buf += c
                if len(buf) != b - a + 1:
                    raise OSError("short piece")
                with lock:
                    out.seek(a)
                    out.write(buf)
                    done.add(i)
                    got[0] += len(buf)
                    if len(done) % 8 == 0 or len(done) == n:
                        out.flush()
                        state.write_text(json.dumps(sorted(done)))
                    if len(done) % 32 == 0:
                        v = got[0] / (time.time() - t0) / 1e6
                        print(f"{dst.name} {len(done)}/{n} pieces, {v:.1f} MB/s, {(n - len(done)) * PIECE / 1e6 / max(v, .01) / 60:.0f} min left", flush=True)
                return
            except (requests.RequestException, OSError) as e:
                time.sleep(min(2 + attempt * 2, 30))
                err = e
        raise RuntimeError(f"piece {i} of {dst.name}: {err}")

    with cf.ThreadPoolExecutor(connections) as ex:
        for f in cf.as_completed([ex.submit(piece, i) for i in range(n) if i not in done]):
            f.result()
    out.close()
    if sha256 or md5:
        h = hashlib.sha256() if sha256 else hashlib.md5()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        if h.hexdigest() != (sha256 or md5):
            state.unlink()
            raise RuntimeError(f"{dst.name}: the checksum does not match")
    part.rename(dst)
    state.unlink(missing_ok=True)
    print("done", dst, flush=True)
    return "ok"


def hub(repo: str, folder: pathlib.Path, wanted) -> None:
    """Files of one Hugging Face repository, checked against the checksums it publishes."""
    r = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true", timeout=60)
    r.raise_for_status()
    files = [f for f in r.json() if f["type"] == "file" and any(f["path"].startswith(w) for w in wanted)]
    for f in sorted(files, key=lambda f: [f["path"].startswith(w) for w in wanted].index(True)):
        url, dst = f"https://huggingface.co/{repo}/resolve/main/{f['path']}", folder / f["path"]
        if "lfs" in f:
            grab(url, dst, sha256=f["lfs"]["oid"])
        elif not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            q = requests.get(url, timeout=60)
            q.raise_for_status()
            dst.write_bytes(q.content)


FAST, BASE = ROOT / "models" / "flux2-klein-4b", ROOT / "models" / "flux2-klein-base-4b"


def use():
    """The 4-step drawing model, the model that says what a picture shows, and the one that finds the background."""
    from rembg.sessions.u2net import U2netSession
    hub("black-forest-labs/FLUX.2-klein-4B", FAST, ("model_index.json", "README", "LICENSE", "scheduler/", "vae/", "transformer/"))
    hub("google/siglip2-base-patch16-224", ROOT / "models" / "siglip2-base", ("",))
    print("done", U2netSession.download_models(), flush=True)  # rembg keeps it in the user's folder


def train():
    """The undistilled drawing model for training, and the text model that reads a new sentence."""
    hub("black-forest-labs/FLUX.2-klein-4B", FAST, ("tokenizer/", "text_encoder/"))
    hub("black-forest-labs/FLUX.2-klein-base-4B", BASE, ("model_index.json", "README", "LICENSE", "scheduler/", "transformer/"))


if __name__ == "__main__":
    {"use": use, "train": train}.get(" ".join(sys.argv[1:]), lambda: print(__doc__))()
