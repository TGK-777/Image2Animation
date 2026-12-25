"""Checks of the new chain on drawn figures. No model, no download, no graphics card.

  python -m pytest -q Code/pipeline/test_chain.py
"""
import pathlib
import sys

import cv2
import numpy as np
import pytest
from scipy import ndimage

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


def test_a_thin_arm_with_a_big_hand_stays_whole():
    """White on white, only thin pencil lines: an arm of 10 pixels before long hair, and at its end a hand of 44."""
    rgb, labels = np.full((520, 400, 3), 255, np.uint8), np.zeros((520, 400), np.uint8)
    labels[20:500, 90:300], labels[20:140, 90:300] = PA.TORSO, PA.HEAD
    cv2.rectangle(rgb, (90, 20), (299, 499), (0, 0, 0), 3)
    arm = np.zeros_like(labels)
    cv2.line(arm, (230, 170), (190, 260), int(PA.UARM_R), 10)
    cv2.line(arm, (190, 260), (150, 350), int(PA.FARM_R), 10)
    cv2.circle(arm, (142, 368), 22, int(PA.FARM_R), -1)
    labels = np.where(arm > 0, arm, labels)
    rgb[cv2.dilate((arm > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > (arm > 0)] = 120
    out = PA.sharpen(labels, rgb)
    on = [out[int(y), int(x)] in (PA.UARM_R, PA.FARM_R) for x, y in np.linspace((228, 175), (150, 350), 60)]
    assert np.mean(on) > 0.95 and PA._pieces(np.isin(out, (PA.UARM_R, PA.FARM_R))) == 1


def test_a_stick_figure_keeps_its_back():
    """Everything but the head is one line of 2 pixels: none of it may be taken for a sliver of an outline."""
    rest, foot = side()
    sk = SS.in_pose(rest, library.open_pose("side"), "side", 560, foot)
    labels, at = np.zeros((620, 400), np.uint8), lambda j: tuple(int(v) for v in sk[j])
    for bone in (*PA.BONES.items(), (PA.TORSO, ("neck", "pelvis")), (PA.HEAD, ("head_c", "neck"))):
        cv2.line(labels, at(bone[1][0]), at(bone[1][1]), int(bone[0]), 1)
    labels = cv2.dilate(labels, np.ones((2, 2), np.uint8))
    cv2.circle(labels, at("head_c"), 42, int(PA.HEAD), -1)
    rgba = np.dstack([np.full((*labels.shape, 3), 30, np.uint8), ((labels > 0) * 255).astype(np.uint8)])
    body = P.build(rgba, labels, sk, "side").layers["body"].tex[..., 3]
    rows = np.arange(int(sk["neck"][1]) + 5, int(sk["pelvis"][1]) - 5)
    assert (body[rows].max(1) > 0.5).mean() > 0.95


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


def seen_from_the_side():
    """The side skeleton in the open pose, an empty picture and an empty body-part map, and a pen that draws bones into both."""
    sk, foot = side()
    sk = SS.in_pose(sk, library.open_pose("side"), "side", 560, foot)
    im, lab = np.zeros((600, 500, 4), np.uint8), np.zeros((600, 500), np.uint8)
    shift = np.array([250 - sk["pelvis"][0], 0])
    sk = {k: v + shift for k, v in sk.items()}

    def pen(n, colour, wide=24):
        a, b = (tuple(int(round(v)) for v in sk[j]) for j in PA.BONES[n])
        cv2.line(im, a, b, (*colour, 255), wide)
        cv2.line(lab, a, b, int(n), wide)
    return sk, im, lab, pen


def test_nothing_of_a_robe_or_of_the_other_boot_sticks_to_a_leg():
    """Short legs under a robe with a light hem: a leg goes on under the cloth in its own colour, and it is one piece."""
    sk, im, lab, pen = seen_from_the_side()
    boot, hem = (90, 55, 25), (190, 150, 230)
    for s in "lr":
        for n in {"l": (P.SHIN_L, P.FOOT_L), "r": (P.SHIN_R, P.FOOT_R)}[s]:
            pen(n, boot, 34)
    x, low = int(sk["pelvis"][0]), int(0.35 * sk["r_knee"][1] + 0.65 * sk["r_ank"][1])
    for a, colour in ((0, (90, 50, 140)), (low - int(sk["neck"][1]) - 10, hem)):
        cv2.rectangle(im, (x - 70, int(sk["neck"][1]) + a), (x + 70, low), (*colour, 255), -1)
    cv2.rectangle(lab, (x - 70, int(sk["neck"][1])), (x + 70, low), P.TORSO, -1)
    p = P.build(im, lab, sk, "side")
    for name in ("leg_l", "leg_r"):
        tex = p.layers[name].tex
        on = tex[..., 3] > 0.5
        colour = tex[on][:, :3] / tex[on][:, 3:] * 255
        assert np.linalg.norm(colour - np.array(hem), axis=1).min() > 60, f"{name} took the hem along"
        assert cv2.connectedComponents(on.astype(np.uint8), connectivity=8)[0] == 2, f"a piece of {name} hangs in the air"


def test_what_the_arm_hid_has_the_colour_between_the_lines():
    """Black strokes beside the arm must not run into the piece of the body that comes out when the arm moves away."""
    sk, im, lab, pen = seen_from_the_side()
    for n in (P.THIGH_L, P.SHIN_L, P.FOOT_L, P.THIGH_R, P.SHIN_R, P.FOOT_R):
        pen(n, (60, 60, 200))
    x, y0, y1 = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    cv2.rectangle(im, (x - 60, y0), (x + 60, y1), (200, 200, 200, 255), -1)
    cv2.rectangle(lab, (x - 60, y0), (x + 60, y1), P.TORSO, -1)
    for k in range(-5, 6):
        cv2.line(im, (x + 11 * k, y0 + 20), (x + 11 * k, y1 - 20), (0, 0, 0, 255), 4)
    pen(P.UARM_R, (220, 60, 60), 30)
    pen(P.FARM_R, (220, 60, 60), 30)
    body = P.build(im, lab, sk, "side").layers["body"].tex
    hid = cv2.erode((np.isin(lab, (P.UARM_R, P.FARM_R)) & (body[..., 3] > 0.9)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert hid.sum() > 300 and body[hid][:, :3].mean() > 0.65


def caped(cape=(120, 15, 15), body=(240, 215, 30), skin=(240, 190, 150)):
    """Seen from the side: a cape down to the knees behind a figure whose far thigh is hatched with black lines."""
    sk, im, lab, pen = seen_from_the_side()
    x, y0, y1 = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    hang = np.array([[x - 25, y0], [x + 10, y0], [x + 30, y1 + 110], [x - 170, y1 + 110]])
    cv2.fillConvexPoly(im, hang, (*cape, 255))
    cv2.fillConvexPoly(lab, hang, P.TORSO)
    for n in (P.THIGH_L, P.SHIN_L, P.FOOT_L, P.THIGH_R, P.SHIN_R, P.FOOT_R):
        pen(n, body, 40)
    a, b = sk["l_hip"], sk["l_knee"]
    for t in (0.5, 0.65, 0.8):
        q = (a + t * (b - a)).round().astype(int)
        cv2.line(im, (q[0] - 16, q[1] - 6), (q[0] + 16, q[1] + 6), (0, 0, 0, 255), 4)
    cv2.rectangle(im, (x - 30, y0), (x + 42, y1 + 12), (*body, 255), -1)
    cv2.rectangle(lab, (x - 30, y0), (x + 42, y1 + 12), P.TORSO, -1)
    for n in (P.UARM_R, P.FARM_R):
        pen(n, skin, 26)
    return sk, im, lab


def test_a_cape_seen_from_the_side_hangs_at_the_back():
    """Neither the hatching on a leg nor the thumb that lies on the cape is cape, and nothing before the body is."""
    sk, im, lab = caped()
    hand = cv2.circle(np.zeros_like(lab), tuple(sk["r_wri"].round().astype(int).tolist()), 14, 1, -1) > 0
    lab[hand & (lab == P.FARM_R) & (np.arange(lab.shape[1])[None] > sk["r_wri"][0] + 3)] = P.TORSO  # the network's mistake
    out = PA.cape(lab, im[..., :3], sk, "side")
    red = (im[..., 0] == 120) & (im[..., 1] == 15)
    assert (out[red] == P.CAPE).mean() > 0.85
    for name, where in (("legs", np.isin(lab, (P.THIGH_L, P.SHIN_L, P.THIGH_R, P.SHIN_R))), ("hand", hand & ~red)):
        assert (out[where] == P.CAPE).mean() < 0.05, name
    p = P.build(im, out, sk, "side")
    tex = p.layers["cape"].tex
    y = int(0.5 * (sk["r_sho"][1] + sk["r_elb"][1]))
    behind = np.nonzero(tex[y, :, 3] > 0.5)[0]
    assert len(behind) and np.isin(out[y, behind], (P.UARM_R, P.FARM_R)).any(), "it goes on behind the arm, up to the shoulder"


def test_cloth_around_the_arm_goes_with_the_cape():
    """The network gave a broad strip of a light cape to the arm that lies on it. The arm takes none of it along."""
    sk, im, lab = caped(cape=(235, 45, 50))
    red, arm = (im[..., 0] == 235) & (im[..., 1] == 45), np.isin(lab, (P.UARM_R, P.FARM_R))
    broad = cv2.dilate((lab == P.FARM_R).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
    wrong = red & broad & (lab == P.TORSO)
    lab[wrong] = P.FARM_R
    out = PA.cape(lab, im[..., :3], sk, "side")
    assert wrong.sum() > 1500 and (out[wrong] == P.CAPE).mean() > 0.95
    assert np.isin(out[arm], (P.UARM_R, P.FARM_R)).mean() > 0.95


def test_a_scrap_of_the_cape_does_not_move_with_a_leg():
    """A black corner of the cape hangs lower than its hem and was given to the lower leg, though it does not touch it."""
    sk, im, lab = caped()
    red = (im[..., 0] == 120) & (im[..., 1] == 15) & (lab == P.TORSO)
    y = np.nonzero(red.any(1))[0].max()
    x = np.nonzero(red[y])[0].min()
    tip = cv2.fillConvexPoly(np.zeros_like(lab), np.array([[x, y - 3], [x + 7, y], [x + 3, y + 36]], np.int32), 1) > 0
    im[tip], lab[tip] = (10, 10, 14, 255), P.SHIN_L
    assert (PA.cape(lab, im[..., :3], sk, "side")[tip] == P.CAPE).mean() > 0.95


def test_a_line_drawing_has_no_cape():
    """Legs of black lines are darker than a white body. That alone makes the body no cape."""
    sk, im, lab = caped(cape=(255, 255, 255), body=(255, 255, 255), skin=(255, 255, 255))
    edge = cv2.morphologyEx((im[..., 3] > 0).astype(np.uint8) * lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    im[edge & (im[..., 3] > 0)] = (0, 0, 0, 255)
    assert (PA.cape(lab, im[..., :3], sk, "side") == lab).all()


def test_an_outline_moves_with_the_part_in_front():
    """The line between arm and body goes with the arm, with its whole width."""
    sk, im, lab, pen = seen_from_the_side()
    x, y0, y1 = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    cv2.rectangle(im, (x - 60, y0), (x + 60, y1), (200, 200, 200, 255), -1)
    cv2.rectangle(lab, (x - 60, y0), (x + 60, y1), P.TORSO, -1)
    a, b = (tuple(sk[j].round().astype(int).tolist()) for j in PA.BONES[P.UARM_R])
    cv2.line(im, a, b, (0, 0, 0, 255), 42)
    pen(P.UARM_R, (220, 60, 60), 30)
    line = (im[..., :3].max(2) == 0) & (im[..., 3] > 0)
    assert (line & (lab == P.TORSO)).sum() > 500
    _, out = P._line_to_the_front(im[..., :3].astype(np.float32) / 255, lab, im[..., 3] > 0, 6.0, "side")
    assert (out[line & (lab == P.TORSO)] == P.UARM_R).mean() > 0.8


def test_the_back_follows_the_waist_that_the_picture_shows():
    """A coat with a waist and wide skirts. The arm hides the back only down to the elbow; below it the gap shows where the coat ends."""
    sk, im, lab, pen = seen_from_the_side()
    x, top, hip = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    waist = int(0.35 * top + 0.65 * hip)
    coat = np.int32([[x - 45, top], [x + 45, top], [x + 34, waist], [x + 80, hip + 90], [x - 95, hip + 90], [x - 34, waist]])
    cv2.fillPoly(im, [coat], (70, 60, 50, 255))
    cv2.fillPoly(lab, [coat], P.TORSO)
    seen = lab.copy()
    for n in (P.UARM_R, P.FARM_R):
        pen(n, (90, 80, 60), 34)
    body = P.build(im, lab, sk, "side").layers["body"].tex[..., 3] > 0.5
    beyond = body & (cv2.distanceTransform((seen == 0).astype(np.uint8), cv2.DIST_L2, 5) > 12)
    assert (lab[seen == P.TORSO] != P.TORSO).sum() > 800 and beyond.sum() < 40, "the coat got a point at the back"
    assert (body & (seen == P.TORSO)).sum() > 0.97 * (seen == P.TORSO).sum()


@pytest.mark.parametrize("leg", [36, 2])
def test_the_hem_of_a_tunic_stays_on_the_tunic(leg):
    """A tunic wider than the legs, with a drawn hem: no leg takes a corner or the line of it along when it swings. Also with legs
    that are only a pencil line."""
    sk, im, lab, pen = seen_from_the_side()
    for s in "lr":
        for n in {"l": (P.THIGH_L, P.SHIN_L), "r": (P.THIGH_R, P.SHIN_R)}[s]:
            a, b = (tuple(sk[j].round().astype(int).tolist()) for j in PA.BONES[n])
            cv2.line(im, a, b, (0, 0, 0, 255), leg + 10 if leg > 9 else leg)
        for n in {"l": (P.THIGH_L, P.SHIN_L), "r": (P.THIGH_R, P.SHIN_R)}[s]:
            pen(n, (120, 90, 170) if leg > 9 else (0, 0, 0), leg)
    cloth, x, top = (150, 200, 230), int(sk["pelvis"][0]), int(sk["neck"][1])
    low = int(0.7 * sk["r_hip"][1] + 0.3 * sk["r_knee"][1])
    cv2.rectangle(im, (x - 75, top), (x + 75, low), (0, 0, 0, 255), -1)
    cv2.rectangle(im, (x - 70, top + 5), (x + 70, low - 5), (*cloth, 255), -1)
    cv2.rectangle(lab, (x - 75, top), (x + 75, low - 7), P.TORSO, -1)  # the network stopped a little inside the hem
    near = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    lab = np.where(im[..., 3] > 0, lab[near[0], near[1]], 0)
    p = P.build(im, lab, sk, "side")
    for name in ("leg_l", "leg_r"):
        tex = p.layers[name].tex
        on = tex[..., 3] > 0.5
        colour = tex[on][:, :3] / tex[on][:, 3:] * 255
        assert (np.linalg.norm(colour - np.array(cloth), axis=1) < 40).sum() < 15, f"{name} took a piece of the tunic along"
    body = p.layers["body"].tex
    hem = body[low - 3:low, x - 60:x + 60]
    assert (hem[..., 3] > 0.5).mean() > 0.9 and hem[..., :3][hem[..., 3] > 0.5].max() < 0.3, "the line of the hem is not on the body"


def test_the_background_can_be_told_from_the_figure(monkeypatch):
    """White clothes are redrawn on light grey. White hair on a white background is found by the general cut-out."""
    import background
    import turn_view as T
    sk, im, lab = person()
    assert T.key_for(im) == (255, 255, 255)
    im[lab == P.TORSO, :3] = 250
    assert T.key_for(im) == (200, 200, 200)
    page = np.full((*lab.shape, 3), 255, np.uint8)
    page[lab > 0] = im[lab > 0, :3]
    hair = (lab == P.HEAD) & (np.arange(len(lab))[:, None] < sk["head_c"][1])
    page[hair] = 255
    monkeypatch.setattr(background, "cut_out", lambda rgb: np.dstack([rgb, np.uint8(255) * (lab > 0)]))
    assert (T.cut_out(page, (0, 177, 64))[..., 3][cv2.erode(hair.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] > 200).mean() > 0.95


def test_the_whole_training_is_used_while_drawing():
    """The trained change is far smaller than the weights. Added into weights of 8 bits most of it was rounded away."""
    torch = pytest.importorskip("torch")
    import klein as K
    torch.manual_seed(0)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.to_q = torch.nn.Linear(64, 48, bias=False)
            self.attn.to_q.weight.data = torch.randn(48, 64) * 0.02
    for small in (False, True):
        net = torch.nn.Module()
        net.transformer_blocks = torch.nn.ModuleList([Block()])
        net.norm = torch.nn.LayerNorm(4)
        net.to(torch.bfloat16)
        if small:
            K._swap(net, K.Small, lambda n: True)
        up, down = torch.randn(48, 4) * 0.005, torch.randn(4, 64) * 0.01
        x = torch.randn(16, 64, dtype=torch.bfloat16)
        before = net.transformer_blocks[0].attn.to_q(x).float()
        K.wear_lora(net, {"transformer_blocks.0.attn.to_q.down": down, "transformer_blocks.0.attn.to_q.up": up}, 1.0)
        change, wanted = net.transformer_blocks[0].attn.to_q(x).float() - before, x.float() @ (up @ down).T
        assert 0.9 < (change * wanted).sum() / (wanted * wanted).sum() < 1.1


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


def test_white_paint_on_a_nearly_white_background_is_not_see_through():
    import turn_view as T
    page = np.full((300, 200, 3), 234, np.uint8)
    cv2.rectangle(page, (50, 60), (150, 260), (255, 255, 255), -1)
    cv2.rectangle(page, (50, 60), (150, 260), (30, 30, 30), 3)
    a = T.cut_out(page, (200, 200, 200))[..., 3]
    assert a[70:250, 60:140].min() == 255 and a[:50].max() == 0


def test_grey_armour_on_grey_is_no_hole_but_the_gap_between_the_legs_is():
    import turn_view as T
    page = np.full((300, 200, 3), 203, np.uint8)
    cv2.rectangle(page, (50, 40), (150, 260), (30, 30, 30), -1)
    shade = np.linspace(170, 232, 81).astype(np.uint8)
    page[60:140, 60:141] = shade[None, :, None]
    page[160:250, 70:130] = 203
    a = T.cut_out(page, (200, 200, 200))[..., 3]
    assert a[65:135, 65:135].min() == 255 and a[165:245, 75:125].max() == 0


def test_a_light_spot_in_shaded_armour_is_no_hole():
    """Blocks of light, two of them exactly in the background's colour. Between grey plates they are armour, inside a black line a gap."""
    import turn_view as T
    for around, whole in ((150, True), (30, False)):
        page = np.full((300, 200, 3), 209, np.uint8)
        cv2.rectangle(page, (50, 40), (150, 260), (around, around, around), -1)
        page[100:160, 80:120] = np.repeat([205, 209, 209, 221], 10)[None, :, None]
        a = T.cut_out(page, (209, 209, 209))[..., 3]
        assert (a[105:155, 92:108].min() == 255) if whole else (a[105:155, 92:108].max() == 0)


def test_a_second_figure_on_the_page_is_dropped():
    a, b = person(x=120)[0], person(x=420, leg=150)[0]
    m = np.zeros((600, 560), np.uint8)
    for s in (a, b):
        for p, q in [*PA.BONES.values(), ("pelvis", "neck"), ("l_sho", "r_sho"), ("l_hip", "r_hip"), ("neck", "head_c")]:
            cv2.line(m, tuple(s[p].astype(int)), tuple(s[q].astype(int)), 1, 12)
    alone = PA.only_character(m, a)
    assert alone[:, :260].sum() == m[:, :260].sum() and alone[:, 300:].sum() == 0


def test_the_joints_move_to_where_the_drawn_limbs_bend():
    """The drawing model put knee and ankle elsewhere than asked: the joints go there. If it hits them, nothing moves."""
    sk, im, lab, pen = seen_from_the_side()
    x, top, hip = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    cv2.rectangle(lab, (x - 34, top), (x + 34, hip), P.TORSO, -1)
    for n in (P.THIGH_L, P.SHIN_L, P.FOOT_L, P.THIGH_R, P.SHIN_R, P.FOOT_R):
        pen(n, (90, 90, 160), 26)
    tall = np.ptp(np.nonzero(lab)[0])
    asked = {k: v.copy() for k, v in sk.items()}
    still = PA.settle(lab, asked, "side")
    assert max(np.linalg.norm(still[k] - sk[k]) for k in ("r_knee", "r_ank")) < 0.03 * tall
    away = np.array([0.06 * tall, 0.0])
    for j in ("r_knee", "r_ank", "r_toe"):
        asked[j] = sk[j] - away
    found = PA.settle(lab, asked, "side")
    for j in ("r_knee", "r_ank"):
        assert np.linalg.norm(found[j] - sk[j]) < 0.4 * np.linalg.norm(away), f"{j} stayed beside the drawn leg"  # the pen's round end hides 13 pixels of the thigh


def test_an_arm_that_lifts_off_has_its_whole_outline():
    """Sleeve and body have one colour and no line between them. The arm alone still gets a line all around."""
    sk, _, _ = person()
    for s, d in (("l", 1), ("r", -1)):
        sk |= {f"{s}_elb": sk[f"{s}_sho"] + [6.0 * d, 55.0], f"{s}_wri": sk[f"{s}_sho"] + [8.0 * d, 115.0]}
    lab = person()[2] * 0
    pt = lambda k: tuple(int(round(v)) for v in sk[k])
    for n in (P.THIGH_L, P.SHIN_L, P.FOOT_L, P.THIGH_R, P.SHIN_R, P.FOOT_R):
        cv2.line(lab, pt(PA.BONES[n][0]), pt(PA.BONES[n][1]), int(n), 26)
    x, neck, hip = int(sk["neck"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    cv2.rectangle(lab, (x - 52, neck), (x + 52, hip + 12), P.TORSO, -1)
    cv2.circle(lab, pt("head_c"), 45, P.HEAD, -1)
    for n in (P.UARM_L, P.FARM_L, P.UARM_R, P.FARM_R):
        cv2.line(lab, pt(PA.BONES[n][0]), pt(PA.BONES[n][1]), int(n), 28)
    im = np.where(lab[..., None] > 0, np.array([90, 190, 110, 255]), 0).astype(np.uint8)
    im[(lab > 0) & (cv2.erode((lab > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0), :3] = 15
    for name in ("arm_l", "arm_r"):
        tex = P.build(im, lab, sk, "front").layers[name].tex
        on = tex[..., 3] > 0.5
        rim = on & (cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        rim[: int(sk[f"{name[-1]}_sho"][1]) + 25] = False  # at the shoulder it goes over into the body
        dark = cv2.dilate((on & (tex[..., 1] < 0.4)).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        assert dark[rim].mean() > 0.95, f"{name} is open on one side"


def test_no_crack_opens_at_the_hip():
    """Wide trousers under a jacket, cut along one straight edge. When the leg swings, no background shows at that edge."""
    sk, im, lab, pen = seen_from_the_side()
    x, top, hip = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    edge, knee = hip - 26, sk["r_knee"]
    for n in (P.SHIN_L, P.FOOT_L, P.SHIN_R, P.FOOT_R):
        pen(n, (60, 60, 170), 30)
    for n, k in ((P.THIGH_L, sk["l_knee"]), (P.THIGH_R, knee)):
        leg = np.array([[x - 50, edge], [x + 50, edge], k + [17, 0], k + [-17, 0]], np.int32)
        cv2.fillPoly(im, [leg], (60, 60, 170, 255))
        cv2.fillPoly(lab, [leg], int(n))
    cv2.rectangle(im, (x - 50, top), (x + 50, edge), (170, 90, 60, 255), -1)
    cv2.rectangle(lab, (x - 50, top), (x + 50, edge), P.TORSO, -1)
    p = P.build(im, lab, sk, "side")
    for turn in (-25, 25):
        pose, c, n = {k: v.copy() for k, v in sk.items()}, np.cos(np.radians(turn)), np.sin(np.radians(turn))
        for s in "lr":
            for j in ("knee", "ank", "toe"):
                pose[f"{s}_{j}"] = sk[f"{s}_hip"] + np.array([[c, n], [-n, c]]) @ (sk[f"{s}_{j}"] - sk[f"{s}_hip"])
        on = (P.draw(p, pose, (700, 640), (100, 0))[..., 3] > 127).astype(np.uint8)
        crack = (cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > on)[edge - 30: edge + 40, x + 60: x + 140]
        assert crack.sum() < 40


def test_a_hand_that_the_network_is_sure_of_stays_a_hand():
    """A mitten that lies on a jacket of the same colour is one area with it. The rule for leftovers must not take it away."""
    lab = np.full((120, 120), P.TORSO, np.uint8)
    lab[50:70, 50:72] = P.FARM_R
    lab[90:118, 2:60] = P.FARM_R  # the rest of the arm, elsewhere: the mitten is a small part of it
    rgb = np.full((120, 120, 3), 140, np.uint8)
    rgb[88:, :62] = (30, 60, 200)
    odds = np.zeros((13, 120, 120), np.float32)
    odds[P.TORSO], odds[P.FARM_R] = lab == P.TORSO, lab == P.FARM_R
    hand = np.s_[52:68, 52:70]
    assert (PA.snap(lab, rgb)[hand] == P.TORSO).all(), "without the network's opinion the rule takes it"
    assert (PA.snap(lab, rgb, odds)[hand] == P.FARM_R).all()


def test_a_scarf_does_not_go_up_with_the_arm():
    """A red scarf lies over the shoulder of a green sleeve. The round joint of the arm takes none of it along."""
    sk, im, lab, pen = seen_from_the_side()
    x, top, hip = int(sk["pelvis"][0]), int(sk["neck"][1]), int(sk["pelvis"][1])
    cv2.rectangle(im, (x - 60, top), (x + 60, hip), (60, 150, 70, 255), -1)
    cv2.rectangle(lab, (x - 60, top), (x + 60, hip), P.TORSO, -1)
    for n in (P.UARM_R, P.FARM_R):
        pen(n, (60, 150, 70), 36)
    sx, sy = (int(round(v)) for v in sk["r_sho"])
    im[sy - 26:sy - 6, x - 60:x + 60] = (210, 40, 40, 255)
    lab[sy - 26:sy - 6, x - 60:x + 60] = P.TORSO
    layers = P.build(im, lab, sk, "side").layers
    red = lambda t: ((t[..., 3] > 0.5) & (t[..., 0] > 0.6) & (t[..., 1] < 0.35)).sum()
    assert red(layers["arm_r"].tex) < 5 < 1000 < red(layers["body"].tex)


def test_a_picture_with_a_hebrew_name_is_read_and_written(monkeypatch, tmp_path):
    """OpenCV alone finds no file with such a name on Windows."""
    monkeypatch.syspath_prepend(HERE.parent)
    import animate_character as A
    from rig import load_rgba
    d = tmp_path / "\u05ea\u05de\u05d5\u05e0\u05d5\u05ea \u05e9\u05dc\u05d9"
    d.mkdir()
    sk, im, lab = person()
    cv2.imencode(".png", im[..., [2, 1, 0, 3]])[1].tofile(d / "\u05e6\u05d9\u05d5\u05e8.png")
    assert np.array_equal(load_rgba(d / "\u05e6\u05d9\u05d5\u05e8.png")[..., :3][im[..., 3] > 0], im[..., [2, 1, 0]][im[..., 3] > 0])
    p = P.build(im, lab, sk, "front")
    fr, info = P.animate(p, RT.retarget(MOTIONS["wave"], p.sk, "front", p.ground, p.foot_height), height=96)
    film.gif(fr[:4], d / "\u05e0\u05e4\u05e0\u05d5\u05e3.gif")
    film.mp4([film.over(f, (255, 255, 255)) for f in fr[:4]], d / "\u05e0\u05e4\u05e0\u05d5\u05e3.mp4")
    assert all((d / f"\u05e0\u05e4\u05e0\u05d5\u05e3.{e}").stat().st_size > 500 for e in ("gif", "mp4")) and A.Trouble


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


def test_large_weights_are_read_one_by_one_and_unchanged(tmp_path):
    import klein as K
    import torch
    from safetensors.torch import save_file
    torch.manual_seed(0)
    given = {"a.weight": torch.randn(3, 5, dtype=torch.bfloat16), "a.bias": torch.randn(3, dtype=torch.float16), "b": torch.randn(2, 2, 2), "one": torch.randn(())}
    save_file(given, tmp_path / "part-1.safetensors", {"format": "pt"})
    save_file({"c": torch.arange(6.0).reshape(2, 3)}, tmp_path / "part-2.safetensors")
    got = K.Weights(tmp_path)
    assert sorted(got) == ["a.bias", "a.weight", "b", "c", "one"] and got.shape("a.weight") == [3, 5]
    for name, x in given.items():
        y = got.read(name)
        assert y.dtype == x.dtype and torch.equal(x, y)
    assert torch.equal(got.read("c"), torch.arange(6.0).reshape(2, 3))


def test_trouble_is_said_in_one_sentence(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(HERE.parent)
    import animate_character as A
    import torch

    def full(_, without=()):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 44.00 MiB. GPU 0 has a total capacity of 15.99 GiB")

    studio = object.__new__(A.Studio)
    (tmp_path / "text.png").write_text("not a picture")
    cv2.imwrite(str(tmp_path / "nobody.png"), np.zeros((90, 60, 4), np.uint8))
    for name, words in (("text", "not a picture"), ("nobody", "No figure")):
        with pytest.raises(A.Trouble, match=words):
            studio.run(tmp_path / f"{name}.png")
    studio.read = full
    with pytest.raises(A.Trouble, match="too full"):
        studio.run("picture.png")
    studio.device = "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(A.Trouble, match="No NVIDIA card"):
        studio.run("picture.png")


def test_draw_it_again_starts_from_another_number(monkeypatch, tmp_path):
    """The default never changes, --seed reaches the drawing model, and the button of the web page takes a number that was not tried yet."""
    for d in (HERE.parent, HERE.parent / "demo"):
        monkeypatch.syspath_prepend(d)
    import json

    import animate_character as A
    import server

    class Asked(Exception):
        pass

    class Model:
        def draw(self, picture, skeletons, view, seed):
            raise Asked(seed)

    studio = A.Studio(device="cpu")
    studio._turner = Model()
    sk, im, _ = person()
    c = studio.stage({"name": "a", "rgba": im, "sk": sk})
    for given, used in ((c, 5), ({**c, "seed": 8}, 8)):
        with pytest.raises(Asked) as e:
            studio.puppet({**given, "puppets": {}}, "side")
        assert e.value.args == (used,)

    monkeypatch.setattr(server, "OUT", tmp_path)
    (tmp_path / "given").mkdir()
    for name, info in (("cat_101010", {}), ("cat_111111", {"seed": 6}), ("cat_2_121212", {"seed": 9})):
        (tmp_path / "given" / f"{name}.png").write_bytes(name.encode())
        (tmp_path / name).mkdir()
        (tmp_path / name / "info.json").write_text(json.dumps(info))
    job = server.jobs[server.again("cat_101010")["id"]]
    assert job["seed"] == 7 and job["file"].read_bytes() == b"cat_101010" and job["file"].name.startswith("cat_")
    assert "error" in server.again("../given/cat_101010") and "error" in server.again("dog_101010")


def test_one_bad_picture_does_not_stop_the_others(monkeypatch, tmp_path, capsys):
    monkeypatch.syspath_prepend(HERE.parent)
    import animate_character as A
    asked = []

    class Studio:
        def __init__(self, *_):
            pass

        def run(self, f, motions, view, seed, without):
            asked.append((f.name, seed))
            if f.name == "a.png":
                raise A.Trouble("No figure was found in a.png.")
            return {"name": f.stem}, [], "walk"

    monkeypatch.setattr(A, "Studio", Studio)
    monkeypatch.setattr(A, "save", lambda *_: {"seconds": 1})
    for n in "ab":
        (tmp_path / f"{n}.png").write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["animate_character.py", str(tmp_path), "--seed", "7"])
    A.main()
    assert asked == [("a.png", 7), ("b.png", 7)] and "No figure" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["animate_character.py", str(tmp_path / "a.png")])
    with pytest.raises(SystemExit) as e:
        A.main()
    assert e.value.code == 1 and asked[-1] == ("a.png", 5)


def test_a_missing_arm_or_leg_stays_missing(monkeypatch, tmp_path):
    """--without: the skeleton, the body and all frames are without this limb, a character with one leg hops on the leg it has, one
    with one arm waves with it, and the button "Draw it again" remembers what is missing. From the side the only one is the near one."""
    for d in (HERE.parent, HERE.parent / "demo"):
        monkeypatch.syspath_prepend(d)
    import json

    import animate_character as A
    import server
    import skeleton_map
    studio, (sk, im, lab) = A.Studio(device="cpu"), person()
    colour = {n: np.array([40 + 15 * n, 220 - 12 * n, 90]) for n in PA.BONES}
    seen = lambda pics, n: max(int((np.abs(f[..., :3].astype(int) - colour[n]).max(2) < 4)[f[..., 3] > 250].sum()) for f in pics)
    for told, motions in ((("leg_l",), ("walk", "run", "jump")), (("leg_r",), ("walk",)), (("arm_l",), ("wave",)), (("arm_r",), ("wave", "walk")), (("arm_l", "arm_r"), ("walk",)), (("leg_l", "leg_r"), ("walk",)), ((), ("walk",))):
        c = studio.stage({"name": "a", "rgba": im, "sk": sk, "without": told})
        legs, whole, c["puppets"] = [n for n in told if n[:3] == "leg"], {**c["side_sk"]}, {}
        for view in ("side", "front"):
            less = A.missing(c, view)
            assert less == (told if view == "front" or len(told) != 1 else (f"{told[0][:3]}_l",))
            assert set(whole) - set(skeleton_map.without(whole, less)) == {f"{n[-1]}_{j}" for n in less for j in skeleton_map.AFTER[n[:3]]}
            given = np.dstack([im[..., :3], np.where(np.isin(lab, [k for n in less for k in P.LIMB[n][0]]), 0, im[..., 3])])
            c["puppets"][view] = P.build(given, np.where(given[..., 3] > 0, lab, 0), sk, "front", without=less)
        for motion in motions:
            s, hop = studio.perform(c, motion, height=150), {"walk": "hop", "run": "hop_fast"}.get(motion, motion)
            assert s["recording"] == (hop if len(legs) == 1 else motion) and s["motion"] == motion
            for n, (numbers, *_) in P.LIMB.items():
                assert all((seen(s["frames"], k) == 0) == (n in A.missing(c, s["view"])) for k in numbers if k in colour), (told, motion, n)
            if motion == "wave" and len(told) == 1 and not legs:
                assert s["mirrored"] == (told == ("arm_r",))
            if hop != motion and legs:
                assert s["mirrored"] == (len(legs) == 1)  # the actor hops on the left leg, the near one is the right

    monkeypatch.setattr(server, "OUT", tmp_path)
    (tmp_path / "given").mkdir()
    (tmp_path / "given" / "cat_101010.png").write_bytes(b"cat")
    (tmp_path / "cat_101010").mkdir()
    (tmp_path / "cat_101010" / "info.json").write_text(json.dumps({"seed": 5, "without": ["left-arm"]}))
    assert server.jobs[server.again("cat_101010")["id"]]["without"] == ["left-arm"]
    assert set(server.LIMBS) < set(A.LIMBS)
