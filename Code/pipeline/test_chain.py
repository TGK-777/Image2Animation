"""Checks of the new chain on drawn figures. No model, no download, no graphics card.

  python -m pytest -q Code/pipeline/test_chain.py
"""
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "motion"), str(HERE.parent / "synth3d")]

import film  # noqa: E402
import library  # noqa: E402
import paper  # noqa: E402
import parts as PA  # noqa: E402
import puppet as P  # noqa: E402
import retarget as RT  # noqa: E402
import side_skeleton as SS  # noqa: E402
from motion import front_walk  # noqa: E402

MOTIONS, INFO = library.load()


def person(leg=200, arm=130, torso=150, head=45, x=200, ground=560):
    """A front skeleton with chosen proportions, and its picture with the right body-part map."""
    hip, neck = ground - leg - 15, ground - leg - 15 - torso
    sk = {"pelvis": (x, hip), "neck": (x, neck), "head_c": (x, neck - 10 - head), "head_top": (x, neck - 10 - 2 * head), "nose": (x, neck - 10 - head)}
    for s, d in (("l", 1), ("r", -1)):
        sk |= {f"{s}_sho": (x + 40 * d, neck + 8), f"{s}_elb": (x + (45 + 0.35 * arm) * d, neck + 8 + 0.38 * arm),
               f"{s}_wri": (x + (45 + 0.7 * arm) * d, neck + 8 + 0.76 * arm), f"{s}_hip": (x + 24 * d, hip), f"{s}_knee": (x + 27 * d, hip + leg / 2),
               f"{s}_ank": (x + 29 * d, hip + leg), f"{s}_toe": (x + 45 * d, hip + leg + 10)}
    sk = {k: np.array(v, float) for k, v in sk.items()}
    im, lab = np.zeros((ground + 30, 2 * x, 4), np.uint8), np.zeros((ground + 30, 2 * x), np.uint8)
    pt = lambda k: tuple(int(round(v)) for v in sk[k])
    for n, (a, b) in PA.BONES.items():
        cv2.line(im, pt(a), pt(b), (40 + 15 * n, 220 - 12 * n, 90, 255), 24)
        cv2.line(lab, pt(a), pt(b), int(n), 24)
    cv2.rectangle(im, (x - 42, neck), (x + 42, hip + 12), (200, 80, 60, 255), -1)
    cv2.rectangle(lab, (x - 42, neck), (x + 42, hip + 12), P.TORSO, -1)
    cv2.circle(im, pt("head_c"), head, (240, 200, 160, 255), -1)
    cv2.circle(lab, pt("head_c"), head, P.HEAD, -1)
    return sk, im, lab


def side(**k):
    return SS.predict(person(**k)[0], k.get("ground", 560))


def limb_angles(m):
    v = [m[f"{s}_{b}"] - m[f"{s}_{a}"] for s in "lr" for a, b in (("sho", "elb"), ("elb", "wri"), ("hip", "knee"), ("knee", "ank"))]
    return np.degrees([np.arctan2(x[:, 1], x[:, 0]) for x in v])


def gap(a, b):
    return np.abs((a - b + 180) % 360 - 180).mean()


def test_recorded_motions_are_loops_in_leg_lengths():
    assert len(MOTIONS) >= 50
    for name, m in MOTIONS.items():
        leg = np.linalg.norm(m[:, RT.J["l_knee"]] - m[:, RT.J["l_hip"]], axis=1) + np.linalg.norm(m[:, RT.J["l_ank"]] - m[:, RT.J["l_knee"]], axis=1)
        assert abs(np.median(leg) - 1) < 0.12, name
        # The step from the last frame to the first is not a jump. The pelvis stands still in these recordings.
        q = m - m[:, [RT.J["pelvis"]]]
        steps = np.linalg.norm(np.diff(q, axis=0), axis=2).mean(1)
        assert np.linalg.norm(q[0] - q[-1], axis=1).mean() < max(3 * np.percentile(steps, 90), 0.06), name


def test_same_character_two_motions_two_results():
    """The document's test against cheating, part 1: one character, two motions, two different results."""
    sk, foot = side()
    a, b = (RT.retarget(MOTIONS[m], sk, "side", 560, foot) for m in ("walk", "jump"))
    n = min(len(a["pelvis"]), len(b["pelvis"]))
    assert gap(limb_angles(a)[:, :n], limb_angles(b)[:, :n]) > 12
    assert a["air"].max() < 1 < b["air"].max(), "only the jump leaves the floor"


def test_two_characters_two_skeletons():
    """Part 2: other proportions, another skeleton, and the motion keeps each one's own lengths."""
    tall, small = side(leg=260, torso=130, head=35), side(leg=110, torso=150, head=95)
    share = [np.linalg.norm(s["l_knee"] - s["l_hip"]) / np.linalg.norm(s["neck"] - s["pelvis"]) for s, _ in (tall, small)]
    assert share[0] > 1.5 * share[1]
    for sk, foot in (tall, small):
        own = RT.lengths(sk)
        m = RT.retarget(MOTIONS["run"], sk, "side", 560, foot)
        for s in "lr":
            for a, b in (("sho", "elb"), ("elb", "wri"), ("hip", "knee"), ("knee", "ank")):
                got = np.linalg.norm(m[f"{s}_{b}"] - m[f"{s}_{a}"], axis=1)
                assert got.max() < own[f"{s}_{b}"] * 1.001 and got.min() > 0.54 * own[f"{s}_{b}"]


def test_feet_stay_on_the_floor():
    sk, foot = side()
    m = RT.retarget(MOTIONS["walk"], sk, "side", 560, foot)
    low = np.max([np.maximum(m[f"{s}_ank"][:, 1] + foot, m[f"{s}_toe"][:, 1] + 0.25 * foot) for s in "lr"], 0)
    assert np.allclose(low, 560, atol=0.5) and m["speed"] > 1


def test_feet_stand_still_when_seen_from_the_front():
    sk, _, _ = person()
    m = RT.retarget(MOTIONS["wave"], sk, "front", 560, 15)
    for s in "lr":
        rec = MOTIONS["wave"][:, RT.J[f"{s}_ank"]]
        still = np.linalg.norm(np.diff(rec, axis=0), axis=1) < 0.004
        assert still.sum() > 5
        assert np.abs(np.diff(m[f"{s}_ank"], axis=0))[still].max() < 0.01 * 200, "a foot that stands does not slide"
        assert m[f"{s}_ank"][:, 1].max() <= 560 - 15 + 0.5, "and does not sink into the floor"


def test_mirrored_motion():
    m = MOTIONS["wave"]
    x = RT.mirrored(m)
    assert np.allclose(RT.mirrored(x), m)
    assert np.allclose(x[:, RT.J["l_wri"], 1], m[:, RT.J["r_wri"], 1])


def test_a_staff_in_the_hand_stays_straight():
    sk, im, lab = person()
    x, y = (int(v) for v in sk["r_wri"])
    cv2.line(im, (x - 8, y - 190), (x - 8, y + 120), (120, 70, 20, 255), 10)
    cv2.line(lab, (x - 8, y - 190), (x - 8, y + 120), P.FARM_R, 10)
    assert PA.holds(lab, sk, "r") and not PA.holds(lab, sk, "l")
    lab = PA.loose(lab, sk)
    assert (lab[y - 180: y - 120, x - 12: x - 4] == P.FARM_R).all(), "it starts at the hand, so it stays with the arm"
    layer = P.build(im, lab, sk, "front").layers["arm_r"]
    pose = {k: v.copy() for k, v in sk.items()}
    pose["r_wri"] = sk["r_elb"] + [-50, -70]
    ends = [np.argmin(np.linalg.norm(layer.verts - q, axis=1)) for q in ((x - 8, y - 185), (x - 8, y + 115))]
    now = P.bend(layer, sk, pose)
    before, after = (np.linalg.norm(v[ends[0]] - v[ends[1]]) for v in (layer.verts, now))
    size = np.linalg.norm(pose["r_wri"] - sk["r_elb"]) / np.linalg.norm(sk["r_wri"] - sk["r_elb"])
    assert min(1, size) * 0.97 < after / before < max(1, size) * 1.03


def test_cloth_and_legs():
    """A robe between two legs that stand apart becomes one hanging piece. Bare legs stay legs."""
    sk, im, lab = person()
    assert (PA.cloth(lab, im[..., :3], sk, "front") == lab).all()
    robe = np.array([[165, 340], [235, 340], [262, 480], [138, 480]])
    im2, lab2 = im.copy(), lab.copy()
    cv2.fillConvexPoly(im2, robe, (110, 60, 160, 255))
    fill = np.zeros_like(lab)
    cv2.fillConvexPoly(fill, robe, 1)
    lab2[(fill > 0) & (lab2 == 0)] = P.THIGH_L
    out = PA.cloth(lab2, im2[..., :3], sk, "front")
    assert not np.isin(out[360:470], (P.THIGH_L, P.THIGH_R)).any() and np.isin(out[500:540], (P.SHIN_L, P.SHIN_R)).any()


def test_a_cape_hangs_behind_the_legs():
    """Same hem as a robe, but beside the legs another colour than on them: the legs stay legs, the cape gets its own layer."""
    sk, im, lab = person()
    shape = np.array([[150, 330], [250, 330], [285, 500], [115, 500]])
    fill = np.zeros_like(lab)
    cv2.fillConvexPoly(fill, shape, 1)
    behind = (fill > 0) & (lab == 0)
    im2, lab2 = im.copy(), lab.copy()
    im2[behind] = (30, 50, 170, 255)
    lab2[behind] = P.TORSO
    lab2[behind & (np.arange(lab.shape[1])[None] > 200)] = P.THIGH_L  # the network's mistake
    assert (PA.cloth(lab2, im2[..., :3], sk, "front") == lab2).all(), "not a robe"
    out = PA.cape(lab2, im2[..., :3], sk)
    zone = np.zeros_like(behind)
    zone[375:495] = True
    assert (out[behind & zone] == P.CAPE).mean() > 0.95
    assert (out[(lab > 0) & zone] == lab[(lab > 0) & zone]).mean() > 0.92, "all but the pixels at the very edge"
    p = P.build(im2, out, sk, "front")
    assert "cape" in p.layers
    drawn = P.draw(p, sk, im.shape[1::-1])
    both = cv2.erode(((im2[..., 3] > 127) & (drawn[..., 3] > 127)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(im2[both][:, :3].astype(int) - drawn[both][:, :3]).mean() < 7


def test_the_old_walk_was_one_fixed_motion():
    """What the first version did: the same formula for everybody. Two different bodies, the same movement."""
    def kp(sk):
        names = ["nose"] * 5 + ["l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri", "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank", "l_toe", "r_toe"]
        return np.array([sk[n] for n in names])
    a, b = kp(person(leg=260, head=35)[0]), kp(person(leg=110, head=95)[0])
    move = [front_walk(k, 1000, 24)[0] - k for k in (a, b)]
    assert np.allclose(move[0], move[1])


def test_side_skeleton_faces_right_and_stands():
    sk, foot = side()
    assert sk["nose"][0] > sk["head_c"][0] and sk["l_toe"][0] > sk["l_ank"][0]
    pose = SS.in_pose(sk, library.open_pose("side"), "side", 560, foot)
    assert max(pose["l_ank"][1], pose["r_ank"][1]) + foot <= 561


def test_puppet_at_rest_is_the_picture():
    sk, im, lab = person()
    p = P.build(im, lab, sk, "front")
    out = P.draw(p, sk, im.shape[1::-1])
    a, b = im[..., 3] > 127, out[..., 3] > 127
    assert (a & b).sum() / (a | b).sum() > 0.97
    both = cv2.erode((a & b).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(im[both][:, :3].astype(int) - out[both][:, :3]).mean() < 6


def test_two_joints_on_one_spot_do_no_harm():
    """A drawing whose hand was found exactly on the elbow once made the frames grow without end."""
    sk, im, lab = person()
    kp = np.array([sk["nose"]] * 5 + [sk[f"{s}_{j}"] for j in ("sho", "elb", "wri", "hip", "knee", "ank", "toe") for s in "lr"])
    kp[9], kp[15] = kp[7], kp[13]  # left hand on the elbow, left foot on the knee
    found = PA.skeleton_from_keypoints(kp, lab > 0)
    assert min(RT.lengths(found).values()) > 5
    p = P.build(im, lab, found, "front")
    motions, _ = library.load()
    for sk_ in (found, found | {"l_wri": found["l_elb"].copy()}):  # and also when such a skeleton comes from elsewhere
        p.sk = sk_
        frames, _ = P.animate(p, RT.retarget(motions["wave"], sk_, "front", p.ground, p.foot_height, RT.even_out(RT.lengths(sk_))), height=128)
        assert max(frames[0].shape[:2]) < 1000 and all((f[..., 3] > 127).any() for f in frames)


def test_a_moved_arm_comes_off_the_body():
    sk, im, lab = person()
    p = P.build(im, lab, sk, "front")
    pose = {k: v.copy() for k, v in sk.items()}
    pose["l_elb"], pose["l_wri"] = sk["l_sho"] + [45, -20], sk["l_sho"] + [60, -90]
    out = P.draw(p, pose, (im.shape[1] + 100, im.shape[0]))
    x, y = (int(v) for v in pose["l_wri"])
    assert out[y, x, 3] > 200, "the hand is where the pose says"
    x, y = (int(v) for v in sk["l_wri"])
    assert out[y, x, 3] < 50, "and not where it was"


def test_legs_swing_out_without_a_gap():
    """Seen from the front: trousers or an animal keep one unbroken skin between body and legs, a robot keeps its loose legs."""
    sk, im, lab = person(leg=180)
    x, hip = sk["pelvis"].astype(int)
    crotch = hip + 60
    for d, thigh in ((1, P.THIGH_L), (-1, P.THIGH_R)):  # wide thighs that meet in the middle; the body ends in a point between them
        shape = np.array([[x + 48 * d, hip + 12], [x + 50 * d, hip + 90], [x + 6 * d, hip + 90], [x, crotch], [x, hip + 40]], np.int32)
        cv2.fillPoly(lab, [shape], thigh)
    cv2.fillPoly(lab, [np.array([[x - 48, hip], [x + 48, hip], [x + 48, hip + 12], [x, crotch - 2], [x - 48, hip + 12]], np.int32)], P.TORSO)
    one = np.zeros_like(im)
    one[lab > 0] = (240, 160, 40, 255)
    wide = {k: v.copy() for k, v in sk.items()}
    for s, d in (("l", 1), ("r", -1)):
        c, n = np.cos(np.radians(32)), np.sin(np.radians(32)) * d
        for j in ("knee", "ank", "toe"):
            wide[f"{s}_{j}"] = sk[f"{s}_hip"] + np.array([[c, n], [-n, c]]) @ (sk[f"{s}_{j}"] - sk[f"{s}_hip"])
    size, off = (lab.shape[1] + 200, lab.shape[0]), (100, 0)
    p = P.build(one, lab, sk, "front")
    assert "hips" in p.layers
    rest = P.draw(p, sk, size, off)[:, 100:-100]
    assert np.abs(film.over(rest, (255, 255, 255)).astype(int) - film.over(one, (255, 255, 255))).mean() < 1.0
    a = P.draw(p, wide, size, off)[:, 100:-100, 3] > 127
    assert a[hip: crotch - 12, x - 38: x + 38].all(), "a gap between body and legs"
    two = one.copy()
    two[np.isin(lab, (P.THIGH_L, P.THIGH_R)), :3] = (40, 60, 220)
    assert "hips" not in P.build(two, lab, sk, "front").layers


def page(sk, extra=None):
    """A pen drawing on badly lit, ruled paper."""
    H, W = 640, 460
    g = np.full((H, W, 3), 236, np.float32)
    for y in range(20, H, 34):
        cv2.line(g, (0, y), (W, y), (205, 212, 232), 1)
    pt = lambda s, k: tuple(int(round(v)) for v in s[k])
    solid = np.zeros((H, W), np.uint8)
    for s in [sk] + ([extra] if extra else []):
        for a, b in [*PA.BONES.values(), ("pelvis", "neck"), ("neck", "head_c"), ("l_sho", "r_sho"), ("l_hip", "r_hip")]:
            cv2.line(g, pt(s, a), pt(s, b), (30, 40, 90), 6, cv2.LINE_AA)
            if s is sk:
                cv2.line(solid, pt(s, a), pt(s, b), 1, 6)
        r = int(s["head_c"][1] - s["head_top"][1])
        cv2.circle(g, pt(s, "head_c"), r, (250, 240, 225), -1)
        cv2.circle(g, pt(s, "head_c"), r, (30, 40, 90), 6, cv2.LINE_AA)
        if s is sk:
            cv2.circle(solid, pt(s, "head_c"), r + 3, 1, -1)
    light = np.linspace(1.0, 0.72, W)[None, :, None] * np.linspace(1.0, 0.9, H)[:, None, None]
    return (g * light + np.random.default_rng(0).normal(0, 2, g.shape)).clip(0, 255).astype(np.uint8), solid > 0


def test_cut_out_of_a_drawing_on_paper():
    sk, _, _ = person(ground=600)
    pic, true = page(sk)
    out = paper.cut_out(pic)
    got = cv2.resize(out[..., 3], (pic.shape[1], pic.shape[0]), interpolation=cv2.INTER_AREA) > 100
    near = cv2.dilate(true.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert (got & true).sum() > 0.9 * true.sum(), "the drawing is there"
    assert (got & ~near).sum() < 0.05 * true.sum(), "the lines of the paper are not"


def on_white(sk, im):
    """The figure on white paper with a black outline, and everything inside its outer edge called figure."""
    pic, on = np.full((*im.shape[:2], 3), 255, np.uint8), im[..., 3] > 0
    line = (cv2.dilate(on.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~on
    pic[on], pic[line] = im[on][:, :3], 15
    out = (~(on | line)).astype(np.uint8)
    cv2.floodFill(out, None, (0, 0), 2)
    return pic, out != 2, on | line


def outlined(strength, noise, holes=False):
    """A figure in outline on grey paper: (photo, the true figure)."""
    H, W = 720, 520
    line, body = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for im, thick in ((body, -1), (line, 4)):
        cv2.ellipse(im, (260, 170), (75, 90), 0, 0, 360, 1, thick)
        cv2.polylines(im, [np.array([[200, 240], [320, 240], [350, 480], [170, 480]])], True, 1, 4) if thick > 0 else cv2.fillPoly(im, [np.array([[200, 240], [320, 240], [350, 480], [170, 480]])], 1)
        for x in (205, 285):
            cv2.rectangle(im, (x, 480), (x + 32, 660), 1, thick)
    if holes:  # the pencil hardly touched the paper here and there
        for y in range(120, 660, 45):
            line[y:y + 7] = 0
    grain = np.random.default_rng(0).normal(0, noise, (H, W, 1))
    sheet = np.array([196, 188, 178.]) * (1 - strength * cv2.GaussianBlur(line.astype(np.float32), (0, 0), 1)[..., None])
    return (sheet + grain).clip(0, 255), body > 0


def overlap(out, true):
    got = out[..., 3] > 100
    return (got & true).sum() / (got | true).sum()


def test_a_hard_shadow_on_the_paper_is_not_ink():
    pic, true = outlined(0.8, 2)
    y, x = np.mgrid[:pic.shape[0], :pic.shape[1]]
    dark = np.clip((440 + 0.25 * x - y) / 6, -1, 1)[..., None] * 0.5 + 0.5  # the shadow of a hand: its edge crosses the body
    out = paper.cut_out((pic * (dark + (1 - dark) * np.array([0.62, 0.58, 0.53]))).astype(np.uint8))
    assert overlap(out, paper.cut_out(pic.astype(np.uint8))[..., 3] > 100) > 0.98 and overlap(out, true) > 0.9
    inside = out[cv2.erode(true.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0][:, :3]
    assert (inside.min(1) > 225).mean() > 0.95, "and the paper inside the figure is white, in the shadow too"


def test_a_very_faint_pencil_line_with_holes_still_closes():
    pic, true = outlined(0.075, 1.6, holes=True)
    assert overlap(paper.cut_out(pic.astype(np.uint8)), true) > 0.85


def test_background_inside_a_ring_of_arm_and_body_is_removed():
    sk, im, _ = person(arm=150)
    sk["l_elb"], sk["l_wri"] = np.array([300.0, 290]), np.array([238.0, 336])  # hand on the hip
    pt = lambda k: tuple(int(v) for v in sk[k])
    im[:, 246:] = 0
    for a, b in (("l_sho", "l_elb"), ("l_elb", "l_wri")):
        cv2.line(im, pt(a), pt(b), (90, 200, 90, 255), 24)
    cv2.circle(im, (200, 260), 12, (255, 255, 255, 255), -1)  # a white button
    pic, filled, true = on_white(sk, im)
    ring = filled & ~true
    assert ring.sum() > 500, "the hand closes a ring"
    out = paper.open_gaps(np.dstack([pic, filled.astype(np.uint8) * 255]), sk, (255, 255, 255))
    assert (out[..., 3][ring] < 30).mean() > 0.9, "the white in the ring is not the figure"
    assert (out[..., 3][true] > 200).mean() > 0.97 and out[260, 200, 3] == 255, "the figure and its white button are"


def test_no_seam_of_background_around_the_outline():
    sk, im, _ = person()
    pic, _, true = on_white(sk, im)
    loose = cv2.dilate(true.astype(np.uint8), np.ones((5, 5), np.uint8))
    out = paper.trim(np.dstack([pic, loose * 255]), (255, 255, 255))
    assert (out[..., 3][(loose > 0) & ~true] > 127).mean() < 0.02 and (out[..., 3][true] > 200).mean() > 0.97


def test_a_second_figure_on_the_page_is_dropped():
    a, b = person(x=120)[0], person(x=420, leg=150)[0]
    m = np.zeros((600, 560), np.uint8)
    for s in (a, b):
        for p, q in [*PA.BONES.values(), ("pelvis", "neck"), ("l_sho", "r_sho"), ("l_hip", "r_hip"), ("neck", "head_c")]:
            cv2.line(m, tuple(s[p].astype(int)), tuple(s[q].astype(int)), 1, 12)
    alone = PA.only_character(m, a)
    assert alone[:, :260].sum() == m[:, :260].sum() and alone[:, 300:].sum() == 0


def test_game_page_is_complete(tmp_path):
    sk, im, lab = person()
    p = P.build(im, lab, sk, "front")
    shows = []
    for m in ("idle", "walk", "jump"):
        fr, info = P.animate(p, RT.retarget(MOTIONS[m], p.sk, "mixed", p.ground, p.foot_height), height=160)
        shows.append({"motion": m, "view": "mixed", "frames": fr, **info})
    film.game(shows, tmp_path / "play.html", "<Test & co>", im[..., :3].copy(), "walk", False, {k: v["words"] for k, v in INFO.items()})
    t = (tmp_path / "play.html").read_text(encoding="utf-8")
    assert "__" not in t.replace("__proto__", "") and "&lt;Test &amp; co&gt;" in t and t.count("data:image/") >= 2
