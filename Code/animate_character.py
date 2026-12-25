"""One picture of a character in, animations that suit it out.

  python Code/animate_character.py picture.png                          the program picks fitting motions
  python Code/animate_character.py picture.png --motions walk run jump wave
  python Code/animate_character.py folder_with_pictures --out Results/new
  python Code/animate_character.py picture.png --without left-arm      this character has no left arm (left as seen in the picture)

Writes out/<name>/: <motion>.gif and <motion>.mp4 for every motion, play.html (walk around with the arrow keys),
sheet.png + sheet.json (all motions, for a game engine), steps.png (what happened on the way) and info.json.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import functools
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "cache" / "hf"))
sys.path[:0] = [str(ROOT / "Code" / d) for d in ("pipeline", "motion", "synth3d")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import film  # noqa: E402
import library  # noqa: E402
import parts as PA  # noqa: E402
import puppet as P  # noqa: E402
import retarget as RT  # noqa: E402
import rig as R  # noqa: E402
import side_skeleton as SS  # noqa: E402
import skeleton_map  # noqa: E402
import turn_view as TV  # noqa: E402

RUNS = ROOT / ".work" / "runs"
JOINT_MODEL = RUNS / "vit_real_synth" / "best"
FRONT_MOTIONS = {"wave", "dance", "macarena", "chicken_dance", "jumping_jacks"}  # clearer from the front
# What the user can say is missing, left and right as seen in the picture: a character that faces us has its right arm on the left.
LIMBS = {"left-arm": ("arm_r",), "right-arm": ("arm_l",), "left-leg": ("leg_r",), "right-leg": ("leg_l",), "arms": ("arm_l", "arm_r"), "legs": ("leg_l", "leg_r")}
NEEDS_ARMS = {"wave", "punch", "chicken_dance"}
RUNNING = {"run", "jog", "hero_run"}
SCREEN = 512  # height of the standing figure's frame
UNSURE = 0.5  # mean certainty of the joint finder; none of the 24 drawings used for tuning was below it
SEED = 5  # the random start of the drawing model; every measured result was drawn with it
CARD_NEEDED = 2.5  # GB of the graphics card; tried: with 2 GB the drawing does not fit


class Trouble(RuntimeError):
    """Something the user can change. The message says it in plain words."""


def in_plain_words(job):
    """A missing or full graphics card is reported in one sentence, not in a page of technical lines."""
    @functools.wraps(job)
    def run(studio, *a, **k):
        import torch
        if getattr(studio, "device", "cpu") == "cuda" and not torch.cuda.is_available():
            raise Trouble(f"No NVIDIA card was found. The model that draws needs one, with {CARD_NEEDED} GB of free memory. Finished results, such as play.html, open on every computer.")
        try:
            return job(studio, *a, **k)
        except torch.cuda.OutOfMemoryError:
            raise Trouble(f"The graphics card is too full. The program needs {CARD_NEEDED} GB of its memory: close other programs that use the card and try again.") from None
    return run


class Studio:
    """All models, loaded when first needed."""

    def __init__(self, lora=None, part_weights=None, device="cuda", small=True):
        self.lora, self.part_weights, self.device, self.small = lora, part_weights, device, small
        self._joints = self._turner = self._parts = None
        self.motions, self.info = library.load()

    @property
    def joints(self):
        if self._joints is None:
            from animate import VitPoseJoints
            self._joints = VitPoseJoints(JOINT_MODEL, self.device)
        return self._joints

    @property
    def turner(self):
        if self._turner is None:
            self._turner = TV.Turner(self.lora or newest("turn*", "step*.safetensors"), small=self.small)
        return self._turner

    @property
    def parts(self):
        if self._parts is None:
            import part_model
            self._parts = part_model.load(self.part_weights or newest("parts*", "best.pt"), self.device)
        return self._parts

    @in_plain_words
    def warm(self):
        """Load every model now instead of with the first picture."""
        import background
        import pick_motion
        blank = np.full((256, 192, 3), 255, np.uint8)
        blank[60:220, 70:120] = 90
        background.cut_out(blank[..., ::-1].copy())
        pick_motion.scores(np.dstack([blank, np.full(blank.shape[:2], 255, np.uint8)]))
        self.joints, self.parts, self.turner

    def read(self, path, keypoints=None, without=()) -> dict:
        """Cut the character out and find its joints. without: limbs it does not have (arm_l, arm_r, leg_l, leg_r)."""
        import background
        import paper
        path = pathlib.Path(path)
        raw, on_paper = np.fromfile(path, np.uint8), False
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR) if len(raw) else None
        if bgr is None:
            raise Trouble(f"{path.name} is not a picture that this program can read. It takes PNG, JPG and WEBP.")
        if background.has_transparency(path):
            bgra = R.load_rgba(path)
            picture = film.over(bgra[..., [2, 1, 0, 3]], (255, 255, 255))
        else:
            picture = np.ascontiguousarray(bgr[..., ::-1])
            on_paper = background.on_paper(picture)
            bgra = background.cut_out(np.ascontiguousarray(bgr[..., ::-1]))[..., [2, 1, 0, 3]]
        mask = R.make_mask(bgra)
        if not mask.any():
            raise Trouble(f"No figure was found in {path.name}.")
        if keypoints is None:
            kp, score = self.joints(R.on_white(bgra, mask), R.mask_bbox(mask))
            alone = PA.only_character(mask, PA.skeleton_from_keypoints(kp, mask))
            if alone.sum() < 0.99 * mask.sum():  # something else was on the page: look again without it
                mask = alone
                kp, score = self.joints(R.on_white(bgra, mask), R.mask_bbox(mask))
        else:
            kp, score = np.asarray(keypoints, float), np.ones(19)
        rgba = bgra[..., [2, 1, 0, 3]].copy()
        rgba[..., 3] = rgba[..., 3] * (cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0)
        sk, back = PA.skeleton_from_keypoints(kp, mask), background.plain_colour(picture)
        if on_paper:
            rgba = paper.trim(paper.open_gaps(rgba, sk, (255, 255, 255), 24), (255, 255, 255), 24)
        elif back is not None and not background.has_transparency(path):
            rgba = paper.trim(paper.open_gaps(rgba, sk, back), back)
        return self.stage({"name": path.stem, "rgba": rgba, "sk": sk, "keypoints": kp, "scores": score, "picture": picture, "on_paper": on_paper, "without": tuple(without)})

    def stage(self, c: dict, height: float = 560) -> dict:
        """Put the picture on the model's canvas and work out the skeleton of the side view."""
        pic, sk, scale = TV.place(c["rgba"], c["sk"], height)
        sk = stand_in(sk, c.setdefault("without", ()))
        c |= {"front": pic, "front_sk": sk, "scale": scale, "key": TV.key_for(pic)}
        rest, foot = SS.predict(sk, TV.GROUND)
        c["side_sk"] = centre(SS.in_pose(rest, library.open_pose("side"), "side", TV.GROUND, foot))
        face = dict(sk)
        face.setdefault("nose", sk["head_c"])
        c["open_sk"] = centre(SS.in_pose(face, library.open_pose("front"), "front", TV.GROUND, foot))
        return c

    def puppet(self, c: dict, view: str) -> P.Puppet:
        """view: side or front (drawn by our model in an open pose), given (the picture itself), mixed (picture, old idea).

        front: when both arms of the picture can be lifted off the body as they are, the picture itself is moved. Nothing is
        redrawn then."""
        if view in c.setdefault("puppets", {}):
            return c["puppets"][view]
        less = missing(c, view)
        if view == "front" and "front_free" not in c:
            c["given_parts"] = self.label(c["front"], c["front_sk"], "front", without=less)
            c["front_free"] = PA.arms_free(c["given_parts"], c["front_sk"], less)
        if view == "front" and c["front_free"]:
            c["puppets"][view] = P.build(c["front"], c["given_parts"], c["front_sk"], "front", without=less)
            return c["puppets"][view]
        if view in ("side", "front"):
            sk = c["side_sk"] if view == "side" else c["open_sk"]
            drawn = c.get(f"{view}_drawn")
            if drawn is None:
                drawn = self.turner.draw(TV.on_key(c["front"], c["key"]), [skeleton_map.without(sk, less)], view, c.get("seed", SEED))[0]
            rgba = TV.cut_out(drawn, c["key"], c["front"])
            c[f"{view}_drawn"] = drawn
        else:
            rgba, sk = c["front"], c["front_sk"]
        c[f"{view}_rgba"] = rgba
        if view in ("side", "front"):  # the drawing model does not hit the asked pose exactly: put the joints where the limbs are
            sk = PA.settle(self.label(rgba, sk, view, robe=False, without=less), sk, view)
        labels = self.label(rgba, sk, view, without=less)
        if view in ("side", "front"):
            sk = PA.settle(labels, sk, view)
        c[f"{view}_parts"], c[f"{view}_at"] = labels, sk
        c["puppets"][view] = P.build(rgba, labels, sk, "front" if view == "given" else view, without=less)
        return c["puppets"][view]

    def label(self, rgba, sk, view, robe=True, without=()) -> np.ndarray:
        import part_model
        mask = rgba[..., 3] > 12
        full = skeleton_map.without({**sk, "nose": sk.get("nose", sk["head_c"])}, without)
        gone = sum((P.LIMB[n][0] for n in without), ())
        on_white = film.over(rgba, (255, 255, 255))
        found, odds = part_model.predict(self.parts, on_white, skeleton_map.draw(full, rgba.shape[1::-1]), mask, odds=True, gone=gone)
        found = PA.refine(found, on_white, sk, view, robe and not any(n.startswith("leg") for n in without), odds)
        return np.where(np.isin(found, gone), P.TORSO, found).astype(found.dtype) if gone else found

    def recording(self, motion: str, without=()) -> str:
        """The recording that moves this character: with one leg it hops instead of walking or running."""
        forward = self.info[motion]["speed"] > 0.22
        return motion if sum(n.startswith("leg") for n in without) != 1 or not forward else "hop_fast" if motion in RUNNING else "hop"

    def perform(self, c: dict, motion: str, view: str | None = None, height: int = SCREEN) -> dict:
        """Fit a recorded motion to this character's own proportions and draw all frames."""
        view = view or ("front" if motion in FRONT_MOTIONS else "side")
        p = self.puppet(c, view)
        L = RT.even_out(RT.lengths(p.sk))
        less, name = missing(c, view), self.recording(motion, c["without"])
        recorded, feet = self.motions[name], "".join(s for s in "lr" if f"leg_{s}" not in less) or "lr"
        flip = motion == "wave" and PA.holds(p.parts, p.sk, "r") and not PA.holds(p.parts, p.sk, "l")  # wave with the free hand
        if motion == "wave" and less and ("arm_l" in less) != ("arm_r" in less):
            flip = "arm_r" in less  # with the only one
        elif name in library.ONE_LEG:
            flip = feet == "r"  # the actor hops on the left leg
        if flip:
            recorded = RT.mirrored(recorded)
        moves = RT.retarget(recorded, p.sk, p.view, p.ground, p.foot_height, L, feet)
        frames, info = P.animate(p, moves, height=height)
        return {"motion": motion, "recording": name, "view": view, "frames": frames, "moves": moves, "loop": True, "mirrored": flip, **info}

    @in_plain_words
    def run(self, path, motions=("auto",), view=None, say=lambda *_: None, saved=None, seed=None, without=()) -> tuple:
        """From a picture file to finished motions: (character, motions, the motion used for walking).

        seed: the random start of the drawing model; another number draws another side view.
        without: arms and legs that this character does not have, names of LIMBS.
        saved(character, path): puts views that were drawn before into the character, so that nothing is drawn again."""
        say("Cutting out the character and finding its joints")
        c = self.read(path, without=sorted({n for w in without for n in LIMBS[w]}))
        c["seed"] = SEED if seed is None else seed
        if saved:
            saved(c, path)
        if np.mean(c["scores"]) < UNSURE:
            c["warning"] = "The program is not sure where the figure is in this picture, the result may be wrong. See steps.png"
            say(c["warning"])
        walk = "walk"
        if list(motions) == ["auto"]:
            import pick_motion
            say("Choosing motions that suit it")
            c["picked"] = pick_motion.pick(c["front"])
            walk, act = c["picked"]["motions"]
            motions = [m for m in ("idle", walk, "run", "jump", "wave", act) if m not in NEEDS_ARMS or not {"arm_l", "arm_r"} <= set(c["without"])]
        motions = list(dict.fromkeys(motions))
        for v in dict.fromkeys(view or ("front" if m in FRONT_MOTIONS else "side") for m in motions):
            if v not in c.get("puppets", {}):
                say("Drawing it from the side" if v == "side" else "Getting its front view ready")
                self.puppet(c, v)
        say("Moving it: " + ", ".join(self.info[self.recording(m, c["without"])]["words"] for m in motions))
        with cf.ThreadPoolExecutor(6) as side_by_side:  # the puppets are ready and only read from now on
            return c, list(side_by_side.map(lambda m: self.perform(c, m, view), motions)), walk


def missing(c: dict, view: str) -> tuple:
    """The limbs that this character does not have in this view."""
    return skeleton_map.near_side(c["without"]) if view == "side" else c["without"]


def stand_in(sk: dict, without) -> dict:
    """The joint finder puts joints also where no arm or leg is. They mean nothing, but lengths are read from the skeleton: they get
    the place of the other side's joints, mirrored; when there is no leg at all, straight below the hip."""
    sk = {k: np.asarray(v, float) for k, v in sk.items()}
    for n in without:
        s, kind, other = n[-1], n[:3], "r" if n[-1] == "l" else "l"
        start = {"arm": "sho", "leg": "hip"}[kind]
        if f"{kind}_{other}" not in without:
            for j in skeleton_map.AFTER[kind]:
                sk[f"{s}_{j}"] = sk[f"{s}_{start}"] + (sk[f"{other}_{j}"] - sk[f"{other}_{start}"]) * [-1, 1]
        elif kind == "leg":
            for j, share in zip(skeleton_map.AFTER["leg"], (0.5, 0.9, 1.0)):
                sk[f"{s}_{j}"] = sk[f"{s}_hip"] + [0, share * (TV.GROUND - sk[f"{s}_hip"][1])]
    return sk


def centre(sk: dict) -> dict:
    """Move a skeleton to the middle of the canvas."""
    xs = [v[0] for v in sk.values()]
    shift = np.array([TV.SIZE[0] / 2 - (min(xs) + max(xs)) / 2, 0])
    return {k: np.asarray(v, float) + shift for k, v in sk.items()}


def newest(run: str, file: str) -> pathlib.Path:
    found = sorted(RUNS.glob(f"{run}/{file}"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"no trained weights {run}/{file} in {RUNS}")
    return found[-1]


COLOURS = np.array([[255, 255, 255], [120, 120, 120], [250, 200, 60], [30, 90, 250], [90, 170, 255], [250, 110, 30], [255, 180, 110],
                    [20, 160, 60], [110, 220, 130], [190, 255, 190], [180, 30, 120], [240, 100, 190], [255, 190, 230], [150, 120, 90]], np.uint8)


def steps_picture(c: dict) -> np.ndarray:
    """Input, joints, wanted skeleton, drawn side view, body parts."""
    white = lambda rgba: film.over(rgba, (255, 255, 255))
    size = TV.SIZE
    seen = lambda sk, view: skeleton_map.without(sk, missing(c, view))
    sk = seen({**c["front_sk"], "nose": c["front_sk"].get("nose", c["front_sk"]["head_c"])}, "front")
    on = white(c["front"])
    m = skeleton_map.draw(sk, size, 7)
    cells = [on, np.where(m.any(2, keepdims=True), m, (on * 0.45 + 140).astype(np.uint8))]
    for v in ("side", "front"):
        if f"{v}_rgba" in c:
            cells += [skeleton_map.draw(seen(c["side_sk"] if v == "side" else c["open_sk"], v), size), white(c[f"{v}_rgba"]), COLOURS[c[f"{v}_parts"]]]
    return np.hstack([cv2.copyMakeBorder(x, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(225, 225, 225)) for x in cells])


def save(c: dict, shows: list, out: pathlib.Path, seconds: float, walk: str = "walk"):
    """Everything about one character goes into one folder."""
    d = out / c["name"]
    d.mkdir(parents=True, exist_ok=True)
    known = library.load()[1]
    words = {k: v["words"] for k, v in known.items()} | {s["motion"]: known[s["recording"]]["words"] for s in shows}
    jobs = [(film.sheet, {s["motion"]: s for s in shows}, d / "sheet.png"),
            (film.game, shows, d / "play.html", c.get("title", c["name"].replace("_", " ")), c["picture"], walk, c["on_paper"], words)]
    for s in shows:
        if s["motion"] != "idle":
            n = f"{s['motion']}" + ("" if s["view"] in ("side", "front") else f"_{s['view']}")
            jobs += [(film.gif, s["frames"], d / f"{n}.gif", 30.0, (255, 255, 255)),
                     (film.mp4, film.scene(s["frames"], s, repeat=max(1, round(4 * 30 / len(s["frames"])))), d / f"{n}.mp4")]
    with cf.ThreadPoolExecutor(6) as side_by_side:
        for done in [side_by_side.submit(*job) for job in jobs]:
            done.result()
    cv2.imencode(".png", steps_picture(c)[..., ::-1])[1].tofile(d / "steps.png")  # imwrite cannot write into folders with a Hebrew name
    info = {"character": c["name"], "joint_confidence": round(float(np.mean(c["scores"])), 3), "warning": c.get("warning"), "looks_like": c.get("picked"), "seed": c.get("seed", SEED),
            "without": [w for w, limbs in LIMBS.items() if len(limbs) == 1 and limbs[0] in c["without"]],
            "bone_lengths_px": {k: round(v, 1) for k, v in RT.lengths(c["side_sk"]).items() if k == "torso" or k in skeleton_map.without(c["side_sk"], missing(c, "side"))},
            "front_view": "the picture itself" if c.get("front_free") else "drawn with free arms",
            "motions": {s["motion"]: {"what": words[s["motion"]], "view": s["view"], "frames": len(s["frames"]), "recording": known[s["recording"]]["clip"]}
                        for s in shows}, "seconds": round(seconds, 1)}
    (d / "info.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picture", help="a picture, or a folder of pictures")
    ap.add_argument("--motions", nargs="+", default=["auto"], help="names from Code/motion/library.py; auto: idle, run, jump, wave, a way of walking and an action that suit the character")
    ap.add_argument("--out", default="out")
    ap.add_argument("--view", choices=["side", "front", "given", "mixed"])
    ap.add_argument("--seed", type=int, default=SEED, help=f"the random start of the drawing model (default {SEED}); another number draws another side view, worth a try when something came out wrong")
    ap.add_argument("--without", nargs="+", default=[], choices=LIMBS, help="arms and legs that this character does not have, left and right as seen in the picture; it hops when it has only one leg")
    ap.add_argument("--lora")
    ap.add_argument("--parts")
    ap.add_argument("--show", action="store_true", help="open the playable page of the last character when done")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the name of a picture may have letters that the code page of Windows lacks
    src = pathlib.Path(a.picture)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")) if src.is_dir() else [src] if src.is_file() else []
    if not files:
        ap.error(f"there is no picture at {src}")
    names = library.load()[1]
    if wrong := [m for m in a.motions if m not in names and a.motions != ["auto"]]:
        ap.error(f"no motion is called {', '.join(wrong)}. The names: {', '.join(names)}")
    studio, out, page = Studio(a.lora, a.parts), pathlib.Path(a.out), None
    for f in files:
        t = time.time()
        try:
            c, shows, walk = studio.run(f, a.motions, a.view, seed=a.seed, without=a.without)
        except Trouble as e:  # the other pictures of the folder still get their turn
            print(e, file=sys.stderr, flush=True)
            continue
        info, page = save(c, shows, out, time.time() - t, walk), out / c["name"] / "play.html"
        looks = f"looks like: {c['picked']['type']} ({c['picked']['sure']:.0%} sure); " if "picked" in c else ""
        print(f"{f.name}: {looks}{', '.join(s['motion'] for s in shows)} -> {out / c['name']} ({info['seconds']} s)", flush=True)
        if "warning" in c:
            print("  " + c["warning"], flush=True)
    if page is None:
        sys.exit(1)
    if a.show:
        import webbrowser
        webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
