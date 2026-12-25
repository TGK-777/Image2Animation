"""The live demo: drop a picture of a character into a web page and watch it come alive.

  python Code/demo/server.py            then open http://localhost:8765

Everything runs on this computer. Pictures are not sent anywhere; the page only answers this computer.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import pathlib
import queue
import re
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
OUT = ROOT / ".work" / "out" / "demo"
KINDS = {b"\x89PNG": ".png", b"\xff\xd8\xff": ".jpg", b"RIFF": ".webp"}
LIMIT = 25 * 1024 * 1024
LIMBS = ("left-arm", "right-arm", "left-leg", "right-leg")

jobs: dict = {}
todo: queue.Queue = queue.Queue()
ready = threading.Event()


def worker(a):
    """One picture at a time: there is one graphics card. The models are loaded at the start, so the first picture is quick too."""
    import animate_character as A
    studio = A.Studio(a.lora, a.parts)
    try:
        studio.warm()
        print("the models are loaded", flush=True)
    except A.Trouble as e:
        print(e, flush=True)
    except Exception:  # the reason is shown again on the page with the first picture
        traceback.print_exc()
    ready.set()
    while True:
        key = todo.get()
        job = jobs[key]
        try:
            t = time.time()
            c, shows, walk = studio.run(job["file"], say=job["steps"].append, seed=job["seed"], without=job["without"])
            c["title"] = re.sub(r"_\d{6}$", "", c["name"]).replace("_", " ")
            job["steps"].append("Writing the videos and the game")
            info = A.save(c, shows, OUT, time.time() - t, walk)
            job.update(done=True, name=c["name"], info=info)
        except A.Trouble as e:  # shown on the page, the demo goes on
            print(e, flush=True)
            job.update(done=True, error=str(e))
        except Exception as e:
            traceback.print_exc()
            job.update(done=True, error=f"{type(e).__name__}: {e}")


def start(name: str, kind: str, data: bytes, seed=None, without=()) -> dict:
    """Put one picture into the queue. without: arms and legs that the character does not have."""
    name = f"{name}_{time.strftime('%H%M%S')}"
    f = OUT / "given" / f"{name}{kind}"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    wait = [] if ready.is_set() else ["Loading the models (only once, at the start)"]
    jobs[name] = {"file": f, "seed": seed, "without": list(without), "steps": wait or (["Waiting for its turn"] if not todo.empty() else []), "done": False}
    todo.put(name)
    return {"id": name}


def again(name: str) -> dict:
    """The same picture with the next random start: the drawing model makes another side view."""
    given, what = next((p for p in (OUT / "given").glob("*") if p.stem == name), None), re.sub(r"_\d{6}$", "", name)
    tried = [json.loads(p.read_text()).get("seed", 5) for p in OUT.glob("*/info.json") if re.sub(r"_\d{6}$", "", p.parent.name) == what]
    if not given or not tried:
        return {"error": "this picture is not here any more"}
    before = OUT / name / "info.json"
    without = json.loads(before.read_text()).get("without", ()) if before.exists() else ()
    return start(what, given.suffix, given.read_bytes(), max(tried) + 1, without)


def gallery() -> list:
    found = sorted(OUT.glob("*/info.json"), key=lambda p: -p.stat().st_mtime)
    given = {p.stem: p.name for p in (OUT / "given").glob("*")}
    return [{"name": p.parent.name, "info": json.loads(p.read_text()), "given": given.get(p.parent.name)} for p in found[:40]]


class Page(BaseHTTPRequestHandler):
    def answer(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        path = urllib.parse.unquote(path)
        if path == "/":
            return self.answer((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/gallery":
            return self.answer(gallery())
        if path == "/state":
            j = jobs.get(urllib.parse.parse_qs(query).get("id", [""])[0])
            return self.answer({k: v for k, v in j.items() if k != "file"} if j else {"error": "unknown picture"}, code=200 if j else 404)
        if path.startswith("/out/"):
            f = (OUT / path[5:]).resolve()
            if f.is_file() and OUT.resolve() in f.parents:
                return self.answer(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
        self.answer({"error": "not found"}, code=404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        q = urllib.parse.parse_qs(self.path.partition("?")[2])
        if self.path.partition("?")[0] == "/again":
            return self.answer(again(q.get("name", [""])[0]))
        if self.path.partition("?")[0] != "/new" or not 0 < size <= LIMIT:
            return self.answer({"error": "send one picture of at most 25 MB"}, code=400)
        data = self.rfile.read(size)
        kind = next((k for m, k in KINDS.items() if data.startswith(m)), None)
        if kind is None:
            return self.answer({"error": "please use a PNG, JPG or WEBP picture"}, code=400)
        name = re.sub(r"[^A-Za-z0-9]+", "_", pathlib.Path(q.get("name", ["character"])[0]).stem).strip("_")[:40] or "character"
        self.answer(start(name, kind, data, without=[w for w in LIMBS if w in q.get("without", ())]))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, args=(a,), daemon=True).start()
    print(f"open http://localhost:{a.port}", flush=True)
    if not a.no_browser:
        webbrowser.open(f"http://localhost:{a.port}")
    ThreadingHTTPServer(("127.0.0.1", a.port), Page).serve_forever()
