"""Download the open data the project uses. No account, no key; every source allows this use.

  python Code/data/fetch.py motion     100STYLE (CC BY 4.0) and chosen CMU clips (free for research and commercial use)
  python Code/data/fetch.py avatars    300+ rigged 3D characters from Open Source Avatars (CC0)

Files go to .work/data (not in git). Sources and licences: Data/SOURCES.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import time
import zipfile

import requests

ROOT = pathlib.Path(__file__).resolve().parents[2] / ".work" / "data"
STYLE_URL = "https://zenodo.org/api/records/8127870/files/100STYLE.zip/content"
STYLE_MD5 = "3cf627852fd8192024c04a8d0ef49583"
CMU = "https://raw.githubusercontent.com/meshula/cmu-mocap/master/data/{folder}/{clip}.bvh"
AVATARS = "https://raw.githubusercontent.com/ToxSam/open-source-avatars/main/data/avatars/{name}.json"
COLLECTIONS = {"100avatars-r1": None, "100avatars-r2": None, "100avatars-r3": None, "xmas-chibis": None,
               "halloween-rising": None, "NeonGlitch86": None, "toxsam": None, "grifters-squaddies": 80}


def get(url: str, dst: pathlib.Path, tries: int = 4, md5: str | None = None) -> str:
    if dst.exists() and dst.stat().st_size > 0:
        return "have"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    for k in range(tries):
        try:
            digest = hashlib.md5()
            with requests.get(url, stream=True, timeout=(20, 90)) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        digest.update(block)
            if md5 and digest.hexdigest() != md5:
                raise ValueError(f"checksum is {digest.hexdigest()}, expected {md5}")
            part.replace(dst)
            return "ok"
        except Exception as e:  # noqa: BLE001  (network: retry, then report)
            error = f"{type(e).__name__}: {e}"
            time.sleep(3 * (k + 1))
    part.unlink(missing_ok=True)
    return "FAILED " + error[:160]


def motion():
    home = ROOT / "motion"
    print("100STYLE:", get(STYLE_URL, home / "100STYLE.zip", md5=STYLE_MD5), flush=True)
    target = home / "100style"
    if (home / "100STYLE.zip").exists() and not target.exists():
        with zipfile.ZipFile(home / "100STYLE.zip") as z:
            for m in z.infolist():
                if (target / m.filename).resolve().is_relative_to(target.resolve()):
                    z.extract(m, target)
    clips = json.loads((pathlib.Path(__file__).with_name("cmu_clips.json")).read_text())
    for clip in clips:
        folder = clip.split("_")[0].zfill(3)
        print("CMU", clip, get(CMU.format(folder=folder, clip=clip), home / "cmu" / f"{clip}.bvh"), flush=True)


def avatars(workers: int = 12):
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
