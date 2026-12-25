"""Record characters once, then make every moving figure of the README and the slides from the recordings.

  python Code/demo/show.py record --set team            the 4 characters of the team
  python Code/demo/show.py record --set cast            12 characters made from a sentence, for showing only (cast.py)
  python Code/demo/show.py record --set real --n 16     the first 16 drawings of the real test list, not chosen by us
  python Code/demo/show.py record --set synthetic --n 8 the first 8 of the 3D test characters
  python Code/demo/show.py figures [names]              hero cast steps old_new in_out real cheat turn turn_real parts failures limbs play

Recordings: .work/out/show/<set>/<name>.pkl. Figures: Visuals/final. Nothing in a figure is drawn or corrected by hand.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("", "pipeline", "motion", "synth3d", "eval", "demo")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import film  # noqa: E402
from figures import fit, write  # noqa: E402

STORE, OUT = ROOT / ".work" / "out" / "show", ROOT / "Visuals" / "final"
INK, MUTED, WHITE, SOFT, LINE = (20, 22, 43), (74, 80, 104), (255, 255, 255), (243, 244, 248), (221, 224, 232)
SETS = {"team": ROOT / "Data" / "smoke_inputs", "cast": ROOT / "Data" / "cast", "real": ROOT / ".work" / "data" / "real_test", "synthetic": ROOT / ".work" / "data" / "test3d", "dev": ROOT / ".work" / "data" / "dev_real"}
FIXED = ("walk", "run", "jump", "wave", "dance")


# ---------------------------------------------------------------- recording
def png(im):
    return cv2.imencode(".png", im[..., ::-1] if im.shape[-1] == 3 else im[..., [2, 1, 0, 3]])[1].tobytes()


def unpng(b):
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    return im[..., ::-1] if im.shape[-1] == 3 else im[..., [2, 1, 0, 3]]


def pictures(which):
    d = SETS[which]
    if which == "real":
        return {r["name"]: d / f"{r['name']}.png" for r in json.loads((d / "list.json").read_text())}
    if which == "synthetic":
        return {n: d / n / "front.png" for n in json.loads((d / "list.json").read_text())}
    return {p.stem: p for p in sorted(d.iterdir()) if p.suffix.lower() in (".png", ".jpg")}


def record(a):
    import animate_character as A
    import pick_motion
    import turn_eval
    studio, out = A.Studio(a.lora, a.parts, device=a.device), STORE / a.set
    out.mkdir(parents=True, exist_ok=True)
    k, of = map(int, a.part.split("/"))
    for name, path in list(pictures(a.set).items())[: a.n][k - 1::of]:
        t = time.time()
        c = studio.read(path)
        if a.reuse:
            turn_eval.drawn_before(c, name, a.set, "ours")
        c["picked"] = pick_motion.pick(c["front"])
        motions = list(dict.fromkeys([*(a.motions or [*FIXED, *c["picked"]["motions"]])]))
        shows = {m: studio.perform(c, m) for m in motions}
        keep = {"name": name, "picture": png(c["picture"]), "front": png(c["front"]), "sk": c["front_sk"], "side_sk": c["side_sk"], "open_sk": c["open_sk"],
                "picked": c["picked"], "front_free": bool(c.get("front_free")), "seconds": time.time() - t,
                "views": {v: {"rgba": png(c[f"{v}_rgba"]), "parts": c[f"{v}_parts"]} for v in ("side", "front") if f"{v}_rgba" in c},
                "shows": {m: {**{k: v for k, v in s.items() if k not in ("frames", "moves")}, "frames": [png(f) for f in s["frames"]]} for m, s in shows.items()}}
        with open(out / f"{name}.pkl", "wb") as f:
            pickle.dump(keep, f)
        print(name, c["picked"]["type"], motions, f"{keep['seconds']:.1f} s", flush=True)


class Character:
    """One recording."""

    def __init__(self, which, name):
        with open(STORE / which / f"{name}.pkl", "rb") as f:
            self.d = pickle.load(f)
        self.name = name
        self.picture = unpng(self.d["picture"])
        self._frames = {}

    def frames(self, m):
        if m not in self._frames:
            self._frames[m] = [unpng(b) for b in self.d["shows"][m]["frames"]]
        return self._frames[m]

    def has(self, m):
        return m in self.d["shows"]

    def info(self, m):
        return self.d["shows"][m]

    def own(self):
        """The way of walking and the action that suit it."""
        return self.d["picked"]["motions"]


def recorded(which):
    """In the order of the test list."""
    return [Character(which, n) for n in pictures(which) if (STORE / which / f"{n}.pkl").exists()]


# ---------------------------------------------------------------- composing
def cell(c: Character, m: str, t: float, w: int, h: int, body: int, back) -> np.ndarray:
    """Motion m at time t (0..1 of the whole loop) on a tile; the floor is at the same height in every tile."""
    fr, i = c.frames(m), c.info(m)
    f = fr[int(t * len(fr)) % len(fr)]
    s = min(body / i["body_height"], w / (1.05 * f.shape[1]) if f.shape[1] * body / i["body_height"] > 1.6 * w else 9)
    M = np.float32([[s, 0, w / 2 - s * i["origin_x"]], [0, s, h - 14 - s * i["ground"]]])
    a = f[..., 3:].astype(np.float32) / 255
    q = cv2.warpAffine(np.dstack([f[..., :3] * a, a]), M, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return (q[..., :3] + np.asarray(back, np.float32) * (1 - q[..., 3:])).round().clip(0, 255).astype(np.uint8)


def turns(n_frames: int, total: int) -> int:
    """How many whole repeats of a motion fill a loop of `total` frames."""
    return max(1, round(total / n_frames))


def gif(make, total: int, path: pathlib.Path, step: int = 2, back=WHITE):
    """make(t): picture at time t of 0..total frames (30 a second). The background keeps its exact colour."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pics = [Image.fromarray(make(t)) for t in range(0, total, step)]
    pal = Image.fromarray(np.vstack([np.asarray(p)[::3, ::3] for p in pics[:: max(1, len(pics) // 8)]])).quantize(255, method=Image.Quantize.MEDIANCUT)
    colours = np.array(pal.getpalette()[:768], np.int32).reshape(-1, 3)
    off = np.abs(colours - np.array(back)).sum(1)
    colours[off <= max(18, off.min())] = back  # colours that are almost the background become the background
    pal.putpalette(colours.astype(np.uint8).ravel().tolist())
    pics = [p.quantize(palette=pal, dither=Image.Dither.NONE) for p in pics]
    ends = np.round(np.arange(1, len(pics) + 1) * step * 100 / 30).astype(int)
    pics[0].save(path, save_all=True, append_images=pics[1:], duration=(np.diff(np.r_[0, ends]) * 10).tolist(), loop=0, optimize=False)
    pics[0].convert("RGB").save(path.with_suffix(".png"))
    print(path.name, f"{path.stat().st_size / 1e6:.1f} MB", pics[0].size)


def row_gif(items: list, path, w: int, h: int, body: int, back, total: int = 90, across: int | None = None, labels=None, color=INK, lead=None, size: int = 21):
    """items: (character, motion). labels: a line under each, `size` pixels high. lead: still pictures shown above each."""
    across = across or len(items)
    down = int(np.ceil(len(items) / across))
    top = lead[0].shape[0] if lead else 0
    foot = 34 if labels else 0
    H = top + h + foot

    def make(t):
        im = np.empty((down * H, across * w, 3), np.uint8)
        im[:] = back
        for k, (c, m) in enumerate(items):
            x, y = (k % across) * w, (k // across) * H
            n = len(c.frames(m))
            if lead:
                im[y:y + top, x:x + w] = lead[k]
            im[y + top:y + top + h, x:x + w] = cell(c, m, (t * turns(n, total) / total) % 1.0, w, h, body, back)
        if labels:
            im = write(im, [(labels[k], (k % across + 0.5) * w, (k // across) * H + top + h + 2, size, False, color) for k in range(len(items))])
        return im
    gif(make, total, pathlib.Path(path), back=back)


def words(m):
    import library
    return library.load()[1][m]["words"]


def chosen() -> dict:
    """Which characters are shown in the figures that show a choice: Code/demo/choice.json."""
    f = ROOT / "Code" / "demo" / "choice.json"
    return json.loads(f.read_text()) if f.exists() else {}


# ---------------------------------------------------------------- the figures
def hero():
    """Title slide: characters of all kinds, each moving in its own way."""
    team = {c.name: c for c in recorded("team")}
    pick = chosen()
    known = {**team, **{c.name: c for which in ("real", "synthetic", "cast") for c in recorded(which)}}
    items = [(known[n], m) for n, m in pick.get("hero", []) if n in known and known[n].has(m)] or [(c, c.own()[0]) for c in team.values()]
    row_gif(items, OUT / "hero.gif", 250, 330, 262, INK)
    row_gif(items, OUT / "hero_white.gif", 250, 330, 262, WHITE)


def cast(across=6):
    """Characters of many kinds, each with the way of walking that the program chose for it."""
    chars = recorded("cast")
    items = [(c, c.own()[0]) for c in chars]
    row_gif(items, OUT / "cast.gif", 215, 262, 205, WHITE, across=across, labels=[words(m) for _, m in items], color=MUTED, size=18)


def steps(which="team", name=None):
    """What happens to one picture on the way."""
    import animate_character as A
    import skeleton_map
    c = next(x for x in recorded(which) if name in (None, x.name))
    size = unpng(c.d["front"]).shape[1::-1]
    front, side = unpng(c.d["front"]), c.d["views"]["side"]
    on = film.over(front, WHITE)
    sk = {**c.d["sk"], "nose": c.d["sk"].get("nose", c.d["sk"]["head_c"])}
    m = skeleton_map.draw(sk, size, 8)
    joints = np.where(m.any(2, keepdims=True), m, (on * 0.4 + 153).astype(np.uint8))
    want = skeleton_map.draw(c.d["side_sk"], size, 8)
    drawn, colours = film.over(unpng(side["rgba"]), WHITE), A.COLOURS[side["parts"]]
    walk = c.own()[0] if c.has(c.own()[0]) else "walk"
    fr = c.frames(walk)
    move = cell(c, walk, 0.2, size[0], size[1], 560, WHITE)
    im = [c.picture, joints, want, drawn, colours, move]
    del fr
    OUT.mkdir(parents=True, exist_ok=True)
    for i, x in enumerate(im):
        cv2.imwrite(str(OUT / f"step{i + 1}.png"), fit(x, 360, 440)[..., ::-1])
    total = 90
    n = len(c.frames(walk))
    gif(lambda t: fit(cell(c, walk, (t * turns(n, total) / total) % 1.0, size[0], size[1], 560, WHITE), 360, 440), total, OUT / "step6.gif")


def old_new():
    """The same pictures: our first version above, the new system below, both at their own speed."""
    chars, w, h, left, total = recorded("team"), 290, 330, 190, 90
    old = []
    for c in chars:
        sheet = cv2.imread(str(ROOT / "Results" / "walk" / f"{c.name}_sheet.png"), cv2.IMREAD_UNCHANGED)[..., [2, 1, 0, 3]]
        sh, sw = sheet.shape[0] // 3, sheet.shape[1] // 8
        old.append([sheet[(i // 8) * sh:(i // 8 + 1) * sh, (i % 8) * sw:(i % 8 + 1) * sw] for i in range(24)])
    walks = [c.own()[0] for c in chars]
    lines = [("First version", left / 2, 150, 25, True, INK), ("Now", left / 2, h + 175, 25, True, INK),
             *((words(m), left + (k + 0.5) * w, 2 * h + 2, 20, False, MUTED) for k, m in enumerate(walks))]

    def make(t):
        im = np.full((2 * h + 36, left + w * len(chars), 3), 255, np.uint8)
        for k, (c, m, fr) in enumerate(zip(chars, walks, old, strict=True)):
            x = left + k * w
            im[:h - 20, x:x + w] = fit(film.over(fr[int(t * 2 / total * 24) % 24], WHITE), w, h - 20)
            im[h:2 * h, x:x + w] = cell(c, m, (t * turns(len(c.frames(m)), total) / total) % 1.0, w, h, 272, WHITE)
        return write(im, lines)
    gif(make, total, OUT / "old_new.gif")


def real(n=8):
    """The first drawings of the test list, the picture above, a motion below: the four measured motions in turn, so nothing here is picked."""
    chars = recorded("real")[:n]
    lead = [np.pad(fit(c.picture, 172, 214), ((4, 8), (9, 9), (0, 0)), constant_values=255) for c in chars]
    items = [(c, ("walk", "run", "jump", "wave")[k % 4]) for k, c in enumerate(chars)]
    row_gif(items, OUT / "real.gif", 190, 268, 222, WHITE, lead=lead, labels=[words(m) for _, m in items], color=MUTED)


def cheat():
    """One character with three motions; four characters with one motion and their own skeletons."""
    import skeleton_map
    c = recorded("team")[0]
    w, h = 150, 210
    im = [np.hstack([cell(c, m, k / 6, w, h, 165, WHITE) for k in range(6)]) for m in ("walk", "run", "jump")]
    cv2.imwrite(str(OUT / "one_character.png"), np.vstack(im)[..., ::-1])
    chars = (recorded("team") + recorded("synthetic"))[:6]
    cells = []
    for c in chars:
        size = unpng(c.d["front"]).shape[1::-1]
        want = skeleton_map.draw(c.d["side_sk"], size, 13)
        on = film.over(unpng(c.d["views"]["side"]["rgba"]), WHITE)
        cells.append(fit(np.where(want.any(2, keepdims=True), want, (on * 0.6 + 102).astype(np.uint8)), 200, 245))
    cv2.imwrite(str(OUT / "own_skeletons.png"), np.hstack(cells)[..., ::-1])


def turn(n=5, seed=1):
    """Front, drawn without and with our training, true side. The characters are taken at random."""
    import turn_eval as TE
    names = json.loads((TE.TEST / "list.json").read_text())
    names = [names[i] for i in sorted(np.random.default_rng(seed).choice(len(names), n, False))]
    get = lambda who, x: film.over(TE.read(TE.folder("synthetic", who) / f"{x}_side.png"), WHITE)
    true = lambda x, f: film.over(TE.read(TE.TEST / x / f), WHITE)
    columns = [[true(x, "front.png"), get("untrained", x), get("ours", x), true(x, "side.png")] for x in names]
    for i, pics in enumerate(columns):  # one box for the four pictures of a character, so that all four keep the same scale
        ys, xs = np.nonzero(np.any([(p < 250).any(2) for p in pics], 0))
        columns[i] = np.vstack([np.pad(fit(p[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 188, 276), ((10, 10), (6, 6), (0, 0)), constant_values=255) for p in pics])
    cv2.imwrite(str(OUT / "turn.png"), np.hstack(columns)[..., ::-1])


def turn_real(n=8):
    """The first drawings of the test list: given, drawn without and with our training."""
    import turn_eval as TE
    names = list(TE.pictures("real"))[:n]
    get = lambda who, x, v: film.over(TE.read(TE.folder("real", who) / f"{x}_{v}.png"), WHITE)
    rows = [[get("ours", x, "given") for x in names], [get("untrained", x, "side") for x in names], [get("ours", x, "side") for x in names]]
    cv2.imwrite(str(OUT / "turn_real.png"), np.vstack([np.hstack([fit(p, 170, 208) for p in r]) for r in rows])[..., ::-1])


def in_out():
    """One real drawing and four motions made from it. The drawing is named in choice.json, else the first of the test list."""
    known = {c.name: c for c in recorded("real")}
    c = known.get(chosen().get("in_out")) or next(iter(known.values()))
    w, h, left, total = 300, 330, 330, 90
    given = np.pad(fit(c.picture, left - 40, 2 * h - 120), ((60, 60), (20, 20), (0, 0)), constant_values=255)
    given = write(given, [("one picture in", left / 2, 2 * h - 44, 21, False, MUTED)])
    ms = ("walk", "run", "jump", "wave")

    def make(t):
        im = [cell(c, m, (t * turns(len(c.frames(m)), total) / total) % 1.0, w, h - 34, 232, WHITE) for m in ms]
        im = [write(np.pad(x, ((0, 34), (0, 0), (0, 0)), constant_values=255), [(words(m), w / 2, h - 32, 21, False, MUTED)]) for x, m in zip(im, ms)]
        return np.hstack([given, np.vstack([np.hstack(im[:2]), np.hstack(im[2:])])])
    gif(make, total, OUT / "in_out.gif")


def failures(n=4):
    """The failures that were found by eye: the picture and two moments of the motion that went wrong."""
    f = json.loads((ROOT / "Results" / "motion" / "failures.json").read_text(encoding="utf-8"))
    cells = []
    for it in f["items"][:n]:
        c, m = Character(it["set"], it["name"]), it["motion"]
        cells.append(np.hstack([fit(c.picture, 180, 400), *(cell(c, m, t, 172, 400, 300, WHITE) for t in it.get("moments", (0.1, 0.4)))]))
    gap = np.full((400, 24, 3), 255, np.uint8)
    cv2.imwrite(str(OUT / "failures.png"), np.hstack([x for c in cells for x in (c, gap)][:-1])[..., ::-1])


def limbs(across=4):
    """All 3D characters of the test with limbs taken off (limbs.py): the picture, a moment of the walk when the program was not told, and when it was."""
    import limbs as L
    import motion_eval as ME
    import turn_eval as TE

    def whole(rgba):
        ys, xs = np.nonzero(rgba[..., 3] > 12)
        return fit(film.over(rgba[max(ys.min() - 4, 0):ys.max() + 4, max(xs.min() - 4, 0):xs.max() + 4], WHITE), w, h)

    w, h, cells = 150, 230, []
    for r in (r for r in L.characters() if r["kind"] == "synthetic"):
        three = np.hstack([whole(TE.read(L.DATA / r["file"])), *(whole(ME.split(L.OUT / way / r["name"] / "walk.png")[4]) for way in ("not_told", "told"))])
        top = np.full((62, 3 * w, 3), 255, np.uint8)
        top = write(top, [("without " + r["without"].replace("-", " "), 1.5 * w, 2, 24, True, INK), *((t, (k + 0.5) * w, 36, 18, False, MUTED) for k, t in enumerate(("picture", "not told", "told")))])
        cells.append(cv2.copyMakeBorder(np.vstack([top, three]), 6, 14, 14, 14, cv2.BORDER_CONSTANT, value=WHITE))
    rows = [np.hstack(cells[k:k + across]) for k in range(0, len(cells), across)]
    cv2.imwrite(str(OUT / "limbs.png"), np.vstack(rows)[..., ::-1])


def parts(n=4, seed=2):
    """Body parts on 3D test characters taken at random: picture, true parts, parts found by our network."""
    import animate_character as A
    import turn_eval as TE
    names = json.loads((TE.TEST / "list.json").read_text())
    names = [names[i] for i in sorted(np.random.default_rng(seed).choice(len(names), n, False))]
    studio, w, h, out = A.Studio(None, None, device="cpu"), 190, 330, []
    for x in names:
        rgba = TE.read(TE.TEST / x / "side.png")
        sk = {k: np.array(v, float) for k, v in json.loads((TE.TEST / x / "truth.json").read_text())["joints"]["side"].items()}
        true = cv2.imread(str(TE.TEST / x / "side_parts.png"), 0)
        ys, xs = np.nonzero(rgba[..., 3] > 12)
        box = slice(max(ys.min() - 6, 0), ys.max() + 6), slice(max(xs.min() - 6, 0), xs.max() + 6)
        out.append(np.hstack([fit(p[box], w, h) for p in (film.over(rgba, WHITE), A.COLOURS[true], A.COLOURS[studio.label(rgba, sk, "side")])]))
    head = write(np.full((40, 6 * w + 30, 3), 255, np.uint8), [(t, (k + 0.5) * w + (30 if k > 2 else 0), 6, 22, False, MUTED) for k, t in enumerate(("picture", "true parts", "our network") * 2)])
    gap = np.full((h, 30, 3), 255, np.uint8)
    rows = [np.hstack([out[i], gap, out[i + 1]]) for i in range(0, n, 2)]
    cv2.imwrite(str(OUT / "parts.png"), np.vstack([head, rows[0], np.full((14, rows[0].shape[1], 3), 255, np.uint8), rows[1]])[..., ::-1])


def play(name="char01_cartoon_adventurer", folder=ROOT / "out"):
    """A picture of the playable page, taken by the browser that every Windows has."""
    import subprocess
    page = folder / name / "play.html"
    edge = next(p for p in (pathlib.Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"), pathlib.Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")) if p.exists())
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={ROOT / '.work' / 'cache' / 'edge'}", "--window-size=1290,850", "--virtual-time-budget=4000",
                    f"--screenshot={OUT / 'play.png'}", page.resolve().as_uri() + "#picture"], check=True, capture_output=True, timeout=90)


ALL = {"hero": hero, "cast": cast, "steps": steps, "old_new": old_new, "in_out": in_out, "real": real, "cheat": cheat, "turn": turn, "turn_real": turn_real, "parts": parts,
       "failures": failures, "limbs": limbs, "play": play}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=["record", "figures"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--set", choices=list(SETS), default="team")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--part", default="1/1", help="2/3: the second of three programs that share the work")
    ap.add_argument("--motions", nargs="+")
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse", action="store_true", help="take the views that turn_eval.py draw has saved; needs no graphics card with --device cpu")
    a = ap.parse_args()
    if a.job == "record":
        record(a)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for name in a.names or ALL:
            ALL[name]()
