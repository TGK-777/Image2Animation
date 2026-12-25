"""Download the open data the project uses. No account, no key; every source allows this use.

  python Code/data/fetch.py motion     chosen recordings of 100STYLE (CC BY 4.0) and CMU (free for research and commercial use)
  python Code/data/fetch.py avatars    300+ rigged 3D characters from Open Source Avatars (CC0)

Files go to .work/data (not in git). Sources and licences: Data/SOURCES.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import pathlib
import re
import time
import zipfile
import zlib

import requests

ROOT = pathlib.Path(__file__).resolve().parents[2] / ".work" / "data"
STYLE_URL = "https://zenodo.org/records/8127870/files/100STYLE.zip?download=1"
# Forward walks of these styles, plus standing (ID) and running (FR) for a few. The whole archive is 1.5 GB.
WALKS = ("Neutral Old Zombie Robot Dinosaur Penguin Cat Superman Monk Heavyset Chicken March Proud Strutting Depressed Elated "
         "Drunk Tiptoe Skip HighKnees BigSteps FairySteps Angry Stiff WalkingStickRight Crouched BeatChest Flapping Aeroplane "
         "Akimbo LeanBack Roadrunner Star WildArms HandsInPockets GracefulArms BouncyLeft DuckFoot BentForward SwingShoulders "
         "WiggleHips Rushed LimpLeft InTheDark WideLegs TwoFootJump WhirlArms Teapot Waving KarateChop").split()
STYLE_FILES = [f"{s}_FW" for s in WALKS] + ["Neutral_ID", "Neutral_FR", "Old_ID", "Zombie_ID", "Superman_FR", "Cat_FR", "Robot_ID", "LeftHop_FW", "LeftHop_FR"]
CMU = "https://raw.githubusercontent.com/meshula/cmu-mocap/master/data/{folder}/{clip}.bvh"
AVATARS = "https://raw.githubusercontent.com/ToxSam/open-source-avatars/main/data/avatars/{name}.json"
COLLECTIONS = {"100avatars-r1": None, "100avatars-r2": None, "100avatars-r3": None, "xmas-chibis": None,
               "halloween-rising": None, "NeonGlitch86": None, "toxsam": None, "grifters-squaddies": 80}


def mirrors(url: str) -> list:
    """The avatars live on Arweave and IPFS, where the same file can be read through several public gateways."""
    if "arweave.net/" in url:
        tail = url.split("arweave.net/", 1)[1]
        return [f"https://{h}/{tail}" for h in ("ar-io.dev", "vilenarios.com", "frostor.xyz", "arweave.net")]
    if ".ipfs." in url or "/ipfs/" in url:
        cid = re.search(r"(baf[a-z0-9]{50,}|Qm[A-Za-z0-9]{44})", url).group(1)
        tail = url.rsplit(cid, 1)[1]
        tail = tail if tail.startswith("/") else ""
        return [f"https://{h}/ipfs/{cid}{tail}" for h in ("ipfs.filebase.io", "gateway.pinata.cloud", "ipfs.io", "dweb.link")]
    return [url]


def get(url: str, dst: pathlib.Path, tries: int = 4) -> str:
    if dst.exists() and dst.stat().st_size > 0:
        return "have"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    urls = mirrors(url)
    first = zlib.crc32(url.encode()) % len(urls)
    for k in range(max(tries, 2 * len(urls))):
        try:
            with requests.get(urls[(first + k) % len(urls)], stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                size, start = int(r.headers.get("content-length") or 0), time.time()
                with part.open("wb") as f:
                    for block in r.iter_content(1 << 18):
                        f.write(block)
                        slow = time.time() - start > 25 and f.tell() < 12_000 * (time.time() - start)
                        if slow and k < 2 * len(urls) - 2:
                            raise TimeoutError("too slow, trying another gateway")
            if size and "content-encoding" not in r.headers and part.stat().st_size != size:
                raise OSError("the file is cut short")
            part.replace(dst)
            return "ok"
        except Exception as e:  # noqa: BLE001  (network: retry, then report)
            error = f"{type(e).__name__}: {e}"
            time.sleep(1 + k)
    part.unlink(missing_ok=True)
    return "FAILED " + error[:160]


class _Remote(io.RawIOBase):
    """A file on a web server that zipfile can read without downloading all of it."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
            self.size = int(r.headers["content-range"].split("/")[1])

    seekable = readable = lambda self: True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n > 0:
            buf[:n] = piece(self.url, self.pos, n)
            self.pos += n
        return max(n, 0)


def piece(url: str, start: int, n: int, tries: int = 10) -> bytes:
    for k in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{start + n - 1}"}, timeout=(20, 90))
            if r.status_code == 206 and len(r.content) == n:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 + 2 * k)
    raise OSError(f"could not read {n} bytes at {start} of {url}")


def styles(workers: int = 8):
    """Take single recordings out of the 100STYLE archive on Zenodo."""
    home = ROOT / "motion" / "100style"
    home.mkdir(parents=True, exist_ok=True)
    todo = [n for n in STYLE_FILES if not (home / f"{n}.bvh").exists()]
    if not todo:
        return print("100STYLE: have all", len(STYLE_FILES))
    with zipfile.ZipFile(io.BufferedReader(_Remote(STYLE_URL), 1 << 20)) as z:
        where = {pathlib.PurePosixPath(i.filename).stem: i for i in z.infolist()
                 if i.filename.endswith(".bvh") and not i.filename.startswith("__MACOSX")}

    def one(name):
        i = where[name]
        raw = piece(STYLE_URL, i.header_offset, 30 + len(i.filename) + 200 + i.compress_size)
        at = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
        body = raw[at:at + i.compress_size]
        body = zlib.decompress(body, -15) if i.compress_type == zipfile.ZIP_DEFLATED else body
        if zlib.crc32(body) != i.CRC:
            raise OSError(f"{name}: checksum does not match")
        (home / f"{name}.bvh").write_bytes(body)
        return name

    with cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(one, n): n for n in todo if n in where}
        for n, f in enumerate(cf.as_completed(futures), 1):
            print("100STYLE", futures[f], "ok" if not f.exception() else f"FAILED {f.exception()}", f"{n}/{len(futures)}", flush=True)
    missing = [n for n in todo if n not in where]
    if missing:
        print("100STYLE: not in the archive:", missing)


def motion():
    home = ROOT / "motion"
    styles()
    clips = json.loads((pathlib.Path(__file__).with_name("cmu_clips.json")).read_text())
    for clip in clips:
        folder = clip.split("_")[0].zfill(3)
        print("CMU", clip, get(CMU.format(folder=folder, clip=clip), home / "cmu" / f"{clip}.bvh"), flush=True)


def avatars(workers: int = 24):
    home = ROOT / "avatars"
    jobs = []
    for name, limit in COLLECTIONS.items():
        rows = requests.get(AVATARS.format(name=name), timeout=60).json()
        if limit:
            rows = rows[:: max(1, len(rows) // limit)][:limit]
        for i, r in enumerate(rows):
            number = (r.get("metadata") or {}).get("number") or f"{i:03d}"
            safe = "".join(c if c.isalnum() else "-" for c in r["name"])[:40]
            jobs.append({"file": f"{name}/{number}_{safe}.vrm", "url": r["model_file_url"], "name": r["name"],
                         "collection": name, "id": r["id"]})
    (home).mkdir(parents=True, exist_ok=True)
    (home / "index.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    counts = {}
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(get, j["url"], home / j["file"]): j for j in jobs}
        for n, f in enumerate(cf.as_completed(futures), 1):
            res = f.result()
            counts[res.split()[0]] = counts.get(res.split()[0], 0) + 1
            if res.startswith("FAILED"):
                print(futures[f]["file"], res, flush=True)
            if n % 40 == 0:
                print(n, "of", len(jobs), counts, flush=True)
    print("avatars:", counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("motion", "avatars"), nargs="+")
    for w in ap.parse_args().what:
        {"motion": motion, "avatars": avatars}[w]()
