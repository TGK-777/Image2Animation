"""The final slides. Every number is read from Results/, every picture is a direct output of the programs.

  python Code/make_final_slides.py                  -> Slides/Final/Image2Animation.pptx and .pdf
  python Code/make_final_slides.py --look DIR       also writes a picture of every slide to DIR

The order follows the course's guide for the final presentation: definition, contributions, methodology, results,
interpretation and errors, conclusion, effort. Pictures: Code/demo/figures.py and Code/demo/show.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "Code"), str(ROOT / "Code" / "eval"), str(ROOT / "Code" / "pipeline")]

import report as N  # noqa: E402
from final_deck import BLUE, GREEN, GREY, INK, MUTED, ORANGE, YELLOW, FinalDeck, P  # noqa: E402

VIS, FINAL = ROOT / "Visuals", ROOT / "Visuals" / "final"
missing = []


def pic(d, s, name, x, y, w, h, alt, **k):
    """A picture of the project, or an empty frame with its name while it does not exist yet."""
    p = next((q for q in (FINAL / name, VIS / name, ROOT / name) if q.exists()), None)
    if p is None:
        missing.append(name)
        d.text(s, f"[{name}]", x, y, w, h, 14, MUTED, fill="F3F4F8", anchor="middle", align="center")
        return
    still = p.with_suffix(".png") if p.suffix == ".gif" and p.with_suffix(".png").exists() else None
    d.picture(s, p, x, y, w, h, alt=alt, still=still, **k)


def prompts():
    return N.load("prompts.json")["side_view"]


def pct(x, d=0):
    return N.pct(x, d)


def training_facts():
    f = ROOT / "Results" / "turn" / "training.json"
    return json.loads(f.read_text()) if f.exists() else {}


def build() -> FinalDeck:
    d = FinalDeck("Image2Animation: final presentation", "Image2Animation  |  Deep Generative Models (Visual), HIT  |  final presentation")
    real, syn = N.Motion("real"), N.Motion("synthetic")
    tr = training_facts()
    choice, by_eye = N.load("motion/choice.json") or {}, N.load("motion/choice_real.json")
    luck, luck_eye = N.load("motion/seeds.json"), N.seed_verdicts()
    drawn, special, people = by_eye["all"], by_eye["others"], by_eye["people"]
    joints = N.load("pose_eval/metrics.json")["results"]["amateur"]

    # ------------------------------------------------------------------ 1
    d.section("Opening")
    s = d.slide("One picture in, a moving character out", dark=True, notes=(
        "Every character here started as one still picture. Nothing was drawn, cut or rigged by hand. Each one gets its own skeleton and its own motion."))
    d.text(s, "Image2Animation", 0.6, 1.4, 8, 0.5, 22, YELLOW, bold=True)
    pic(d, s, "hero.gif", 0.6, 2.05, 12.13, 3.75, "Characters of different styles, each moving in its own way")
    d.text(s, [P("Gilad Kogan, Ofir Buchshtab, George Azrov", size=18, bold=True), P("Deep Generative Models (Visual), HIT. Dr. Alexander Apartsin. January 2027", size=15, color="8D94A8")], 0.6, 6.0, 9, 0.85)

    # ------------------------------------------------------------------ 2
    d.section("Project definition")
    s = d.slide("A drawn character stands still until someone rigs it", notes=(
        "The user is a small game studio, a teacher, or a child with a drawing. Today the character is cut into parts, bones are placed and weights are painted, or every frame is drawn by hand. "
        "The need is real: Meta's demo for animating children's drawings was used by millions of people, and the authors of Sprite Sheet Diffusion describe the drawing of every frame as slow manual work."))
    d.text(s, [P("Small game studios, teachers, children: anyone with a drawing.", lead="Who.  "),
               P("The character is cut into parts and rigged, or every frame is drawn by hand (Hsieh et al. 2024).", lead="Today.  "),
               P("Meta's public demo that animates children's drawings was used by millions of people (Smith et al. 2023).", lead="Demand.  ")], 0.6, 1.6, 5.3, 2.7, 17)
    d.text(s, [P("One picture of a two-legged character seen from the front, in any style.", lead="Input.  "), P("GIF, MP4, sprite sheet for a game engine, and a page where you steer it.", lead="Output.  "),
               P("Different characters must move differently, and one character must be able to do different motions.", lead="Goal.  "), P("No four-legged animals, one figure per picture.", lead="Scope.  ")], 0.6, 4.35, 5.3, 2.55, 16, fill="F3F4F8", anchor="middle")
    pic(d, s, "in_out.gif", 6.3, 1.6, 6.43, 5.2, "One real drawing and four motions made from it")

    # ------------------------------------------------------------------ 3
    s = d.slide("Our first version gave everybody the same step", notes=(
        "This is what we showed at the interim. The walk was one formula: the same angles, the same 24 frames for every character. The reason was not the joint finder, which is good. "
        "The reason is that a front drawing does not show the side of the body, so the legs could only slide up and down. No prompt took part in the animation. "
        "The degrees compare arms, legs and body in the frames with a person who was recorded while walking. The old walk is no closer to that person than a picture that does not move at all. The old walk is compared from the side and from the front, and the better view counts; the still picture here was measured the same way. On the results slide the still picture is compared from the side only, as the new system is, so it reads slightly higher there."))
    pic(d, s, "Results/walk/all_four.gif", 0.6, 1.6, 7.1, 3.6, "The old system: four characters with the same small step")
    off = [[N.num(m.mean("old", "walk", "angle_error")) for m in (real, syn)], [N.num(m.like_old()) for m in (real, syn)]]
    d.fact(s, "1", "motion, the same formula for every character", 8.1, 1.55, 4.63, 1.35)
    d.fact(s, f"{off[0][0]}° / {off[0][1]}°", f"away from a recorded walk, real drawings / 3D characters. The same pictures without any motion: {off[1][0]}° / {off[1][1]}°", 8.1, 3.05, 4.63, 1.9)
    d.fact(s, "0", "side views: the drawing does not show the side of the body", 8.1, 5.1, 4.63, 1.55)
    d.text(s, f"Finding the joints was not the problem: {pct(joints['real + synthetic']['pck@0.1'], 1)} of them are in the right place on 1,176 real drawings. The motion was.", 0.6, 5.5, 7.1, 1.0, 17)

    # ------------------------------------------------------------------ 4
    d.section("Contributions")
    s = d.slide("What we built, and the evidence for each part", notes=(
        "Five contributions. Each line has a number from a saved result file. Reused: FLUX.2 klein, ViTPose, U-2-Net, SigLIP 2 and the motion recordings. Ours: the pairs, three trainings (joints, side view, body parts), the puppet, the fitting of the motion, and the tests."))
    t_iou = [N.turn_value(m, "side", "silhouette_iou") for m in ("untrained", "ours")]
    ang = [syn.mean(w, "walk", "angle_error") for w in ("old", "new")]
    fast = N.speed()
    rows = [["Contribution", "Evidence"],
            ["A model that draws a character from the side, given its front picture", f"Overlap with the true side view {N.num(t_iou[1], 2)}, untrained model {N.num(t_iou[0], 2)} (38 new characters)"],
            ["Front and side pairs with skeletons and body parts", "7,604 pairs of 350 characters in 11 drawing styles, all from CC0 avatars; script in the repository"],
            ["Recorded human motion on any body", f"52 motions. Walking is {N.num(real.mean('new', 'walk', 'angle_error'))}° away from the recorded person on real drawings (before {N.num(real.mean('old', 'walk', 'angle_error'))}°), {N.num(ang[1])}° on 3D characters (before {N.num(ang[0])}°)"],
            ["A motion that suits the character", f"Kind recognised in {pct(choice.get('right'))} of {choice.get('pictures')} generated pictures (always the same answer: {pct(choice.get('always_the_same_answer'))}) and in {drawn['right']} of {drawn['drawings']} real drawings ({drawn['always_the_same_answer']})"],
            ["One command from the picture to a game-ready file", f"{fast['seconds_median']:.1f} seconds from the picture to {N.span(fast['films_each'])} films on one RTX 4080 (median of {fast['pictures']} drawings)" if fast else "–"]]
    d.table(s, rows, 0.6, 1.65, 12.13, [5, 7.1], 17, 0.78, first_bold=True)

    # ------------------------------------------------------------------ 5
    d.section("Methodology")
    s = d.slide("Others move the front picture or rebuild it in 3D", notes=(
        "The closest work is by Smith and colleagues. Their first system bends the front drawing. Their 2025 system mirrors pieces of it and needs marks by hand. DrawingSpinUp and CharacterGen go through a 3D model. "
        "Sprite Sheet Diffusion draws every frame again, and its authors name lost details as the open problem. We draw one side view, once, in a pose made for animation, and then only move it."))
    d.table(s, [["Work", "How the character moves", "Side view", "Limit named by its authors or visible in the method"],
                ["Smith et al. 2023, Animated Drawings", "Recorded motion bends the front drawing", "none", "Front picture only"],
                ["Smith et al. 2025, 2.5D rigs", "Pieces of the front drawing, mirrored by view", "mirrored pieces", "Marks by hand; body parts may not overlap"],
                ["Zhou et al. 2024, DrawingSpinUp", "A 3D model is rebuilt for each drawing", "from 3D", "Needs a front pose without crossed limbs"],
                ["Peng et al. 2024, CharacterGen", "Four views drawn, then a 3D model", "drawn, for 3D", "Anime characters; the result is 3D, not the drawing"],
                ["Hsieh et al. 2024, Sprite Sheet Diffusion", "Every frame is drawn again", "from the pose list", "Details change from frame to frame"],
                ["Ours", "One side view is drawn once, then moved as a puppet", "drawn, for motion", "See the failures"]], 0.6, 1.6, 12.13, [3.3, 3.9, 1.8, 3.9], 14, 0.58, first_bold=True)
    d.text(s, "What we take from them: the drawings and labels of Smith et al. for joints, and their idea of recorded motion on the front picture as a baseline.", 0.6, 6.15, 12.13, 0.7, 16, MUTED)

    # ------------------------------------------------------------------ 6
    s = d.slide("Six steps from a picture to a moving character", notes=(
        "One. The character is cut out. Two. Our fine-tuned ViTPose finds 17 joints, and a fixed rule adds the two toe tips. Three. A rule, fitted on 3,442 pairs, predicts the skeleton from the side. Four. The drawing model draws the character on that skeleton. "
        "Five. A small network says which pixel belongs to which body part. Six. The parts become a puppet with the character's own bone lengths, and a recorded motion moves it. Nothing is redrawn between frames, so nothing flickers."))
    names = [("Picture", "cut out", GREY, "reused"), ("19 joints", "ViTPose-B, fine-tuned (17), toe rule (2)", ORANGE, "trained by us"), ("Side skeleton", "rule fitted on 3,442 pairs", BLUE, "fitted by us"),
             ("Side view", "FLUX.2 [klein] 4B + our LoRA", ORANGE, "trained by us"), ("12 body parts", "U-Net, ResNet-34 encoder", ORANGE, "trained by us"), ("Puppet", "own bones, recorded motion", BLUE, "built by us")]
    for i, (a, b, c, kind) in enumerate(names):
        x = 0.6 + i * 2.055
        pic(d, s, f"step{i + 1}.png" if i < 5 else "step6.gif", x, 1.65, 1.86, 2.5, a)
        d.dot(s, i + 1, x, 4.35, c)
        d.text(s, [P(a, size=17, bold=True)], x + 0.5, 4.36, 1.4, 0.42, anchor="middle")
        d.text(s, [P(b, size=14), P(kind, size=14, color=c if c != GREY else MUTED, bold=True)], x, 4.9, 1.86, 1.0)
    d.text(s, "Seen from the front (waving, dancing), steps 3 and 4 are skipped when the arms are free: the character's own picture moves.", 0.6, 6.15, 12.13, 0.7, 16, fill="F3F4F8", anchor="middle")

    # ------------------------------------------------------------------ 7
    s = d.slide("Four sources of data, tested on new pictures only", notes=(
        "Real and synthetic results are never mixed. A 3D character is kept out with all its pictures: none of the 38 test characters appears in the 7,604 pairs. Drawings and generated pictures are split by file. The motions are not split. "
        "The 40 real test drawings were taken at random from our own test part, 15% of the files by a checksum of the name, among those that are complete, upright and at least 300 pixels tall. "
        "For tuning by eye we used 24 other drawings, and 60 more while the cut-out was written. Three exceptions, to be exact: one test drawing made the program stop and one stick figure lost its back line, and we repaired both; and we had seen test results before the last rules (joints on the limbs, capes and hems, background colour, light spots in armour) were written. "
        "Eight of the 38 3D characters have the same body as characters in the training, in other clothes. We therefore also give the numbers without them."))
    d.table(s, [["Source", "Used for", "Size", "Licence"],
                ["Amateur Drawings (Meta), real drawings", "joints; test on real drawings", "6,059 train, 566 validation, 1,176 test; 40 of them for the animation test", "labels CC BY-NC 4.0"],
                ["Generated characters (Stable Diffusion 1.5, DreamShaper 8)", "joints", "2 x 2,000 pictures, labels from the skeleton", "OpenRAIL-M"],
                ["3D avatars, drawn in 11 styles", "front and side pairs, body parts, synthetic test", "350 characters, 7,604 pairs; 38 others for the test", "CC0"],
                ["Motion capture: CMU and 100STYLE", "the motions", "52 repeating motions, checked by eye", "free with credit; CC BY 4.0"]], 0.6, 1.6, 12.13, [3.6, 2.9, 4.1, 2.0], 15, 0.62, first_bold=True)
    for i, (a, b) in enumerate((("Checked for leakage", "None of the 38 test characters is in the training; 8 share their body with one, in other clothes"), ("Tuned on other drawings", "84 others; two test drawings led to repairs and are named in the report"), ("No mixing", "real and synthetic results are always reported apart"))):
        d.text(s, [P(a, size=18, bold=True, color=ORANGE), P(b, size=15)], 0.6 + i * 4.11, 5.2, 3.91, 1.35, fill="F3F4F8", anchor="middle")

    # ------------------------------------------------------------------ 8
    s = d.slide("We made the missing side views from 3D characters", notes=(
        "We found no public set of the same drawn character from the front and from the side. So we made one. A CC0 avatar is posed twice and drawn in one of 11 styles, from flat colours to children's crayon. "
        "The front picture and the skeleton are the input, the side picture is the answer. This is the exact prompt that is sent to the model, always the same text."))
    pic(d, s, "training_pairs.jpg", 0.6, 1.5, 12.13, 4.05, "Six training pairs: front picture, skeleton, side picture")
    d.text(s, [P("“" + prompts()["side"] + "”", lead="The exact prompt, the same for every picture:  ", size=15)], 0.6, 5.75, 12.13, 1.1, fill="F3F4F8", anchor="middle")

    # ------------------------------------------------------------------ 9
    s = d.slide("We taught FLUX.2 [klein] to turn a character", notes=(
        "Why this model: it takes several input pictures, so the character and the skeleton can both be shown to it, its licence is Apache 2.0, and it runs on our 16 GB card. "
        "We train a small addition, a LoRA. The curve compares characters it trained on with characters it never saw, with the same noise at every step; compare each line with its own start. The last step is used, not the step that looks best on the test."))
    steps, batch = tr.get("steps", 3000), tr.get("accumulate", 2) * tr.get("batch", 1)
    d.text(s, [P("a flow-matching transformer that takes pictures as input, 4 billion numbers, Apache 2.0", lead="Model:  "), P("two reference pictures, the front view and the skeleton, next to the noisy side view", lead="Input:  "),
               P("LoRA of rank 32, 38.8 million numbers; everything else stays frozen", lead="Trained:  "), P(f"{steps:,} steps of {batch} pairs, AdamW, learning rate 0.0001 falling as a cosine" + (f", {tr['hours']:.1f} hours on one RTX 4080" if "hours" in tr else ""), lead="How:  "),
               P("the figure counts four times as much as the background", lead="Loss:  "), P("the 4-step version of the model draws" + (f", {fast['steps_seconds_median']['side view']:.0f} seconds with cutting it out and finding its parts" if fast else ""), lead="Use:  ")], 0.6, 1.6, 5.6, 5.1, 17)
    h = N.load("turn/heldout_loss.json")
    if h:
        d.lines(s, 6.6, 1.55, 6.13, 5.2, [("characters never trained on", list(zip(h["steps"], h["held_out"])), ORANGE), ("training characters", list(zip(h["steps"], h["training"])), BLUE)],
                f"Error of the drawing model, {h['pairs']} pairs each", "training steps", "mean squared error")
    else:
        pic(d, s, "heldout_loss", 6.6, 1.6, 6.13, 5.1, "")

    # ------------------------------------------------------------------ 10
    d.section("Results")
    s = d.slide("Training makes the side view follow the skeleton", notes=(
        "Five of the 38 test characters, taken at random. First row: what the program gets. Second: the published model with the same prompt and skeleton. Third: after our training. Last: the truth, which only exists because these are 3D characters. "
        + N.turning_words().replace("- ", "").replace("\n", " ")))
    pic(d, s, "turn.png", 2.0, 1.45, 4.6, 5.45, "Front picture, untrained, ours, true side view for five random characters")
    for i, w in enumerate(("Given", "Untrained", "Ours", "Truth")):
        d.text(s, w, 0.6, 1.45 + i * 1.3625, 1.35, 1.36, 16, ORANGE if w == "Ours" else INK, bold=True, anchor="middle")
    ms = [m for m in N.TURN if N.turn_value(m, "side", "silhouette_iou") is not None]
    if ms:
        short = {"front picture left as it is": "Front, unchanged", "untrained": "Untrained", "ours": "Ours", "true picture (upper limit of the joint finder)": "Truth"}
        d.table(s, [["38 3D characters", "Overlap ↑", "LPIPS ↓", "Joints ↑"]] + [[short[m], N.num(N.turn_value(m, "side", "silhouette_iou"), 2), N.num(N.turn_value(m, "side", "lpips"), 3), pct(N.turn_value(m, "side", "pck@0.1"))] for m in ms],
                7.0, 1.55, 5.73, [2.2, 1.2, 1.1, 1.1], 15, 0.42, first_bold=True, marks={(1 + ms.index("ours"), j) for j in (1, 2, 3)} if "ours" in ms else None)
    r = N.load("turn/real_test.json")
    if r:
        short = {"untrained": "Untrained", "ours": "Ours"}
        d.table(s, [["40 real drawings", "Pose followed ↑", "Same character ↑"]] + [[short[m], pct(v["side"]["pose_pck@0.1"], 1), pct(v["side"]["own_picture_found_first"], 1)] for m, v in r["methods"].items()],
                7.0, 4.0, 5.73, [1.9, 1.75, 2.0], 15, 0.42, first_bold=True, marks={(1 + list(r["methods"]).index("ours"), j) for j in (1, 2)} if "ours" in r["methods"] else None)
    first = [round(v["side"]["own_picture_found_first"] * 40) for v in r["methods"].values()] if r else []
    d.text(s, "Overlap: shared area of the two silhouettes. LPIPS: how different two pictures look to a network. Same character: a model that knows nothing of our work must find the original among all 40 (guessing: 2.5%)."
           + (f" That gain, {first[1]} drawings against {first[0]}, is too small to be sure of." if len(first) == 2 and first[0] < first[1] else ""), 7.0, 5.5, 5.73, 1.45, 14, MUTED)

    # ------------------------------------------------------------------ 11
    s = d.slide("The same four pictures, before and after", notes=(
        "The same four pictures went into both systems. Above is our first version. It does move, look at the feet: one small step, the same for everybody. "
        "Below is the program now. It looked at each picture and chose a way of walking for it, and the character walks with its own legs. Nobody corrected anything by hand. "
        "We chose these four pictures. And look closely: the wizard's staff and the knight's sword are gone below. The drawing model left them out of the side view."))
    pic(d, s, "old_new.gif", 1.3, 1.4, 10.73, 5.1, "Four characters: above with the first version, below now")
    d.text(s, "Pictures chosen by us. The wizard's staff and the knight's sword got lost in the side view.", 0.6, 6.55, 12.13, 0.35, 14, MUTED)

    # ------------------------------------------------------------------ 12
    s = d.slide("The motion is closer to the recorded person", notes=(
        "The same joint finder looks at the finished frames of every system. We compare the angles of arms, legs and body with the recorded person. Lower is better. The second chart asks how well the frames cover the true frames; it exists only for 3D characters. "
        "The new system is given the recorded motion, the old one has a formula of its own. So its walk is compared from the side and from the front, and in degrees the better view counts. The overlap here is seen from the side; seen from the front, where the old system draws, its walk had "
        f"{N.num(syn.mean('old', 'walk', 'iou_front'), 2)}, so in shape the gain against it is small. The first bar shows what the same measure gives for a picture that does not move, compared from the side only; on slide 3, next to the old walk, the better of the two views counts for it too. "
        "On 3D characters the gain of our training in running is not clear; on real drawings running and jumping gain clearly. Waving gains nothing, because there the character's own picture moves. "
        f"Is it luck? Every result was drawn with one fixed random start. With two other starts the walk on the same 40 drawings is {N.num(luck['mean']['6'])} and {N.num(luck['mean']['7'])} degrees off instead of {N.num(luck['mean']['5'])}."))
    who = [("still", "Not moving", "C9CDD6"), ("old", "Old system", GREY), ("flat", "Motion on the front picture", BLUE), ("untrained", "New, untrained", YELLOW), ("new", "New", ORANGE)]
    who = [w for w in who if real.has(w[0]) or syn.has(w[0])]
    if who:
        d.bars(s, 0.6, 1.5, 6.2, 3.9, ["40 real drawings", "38 3D characters"], [(n, [real.mean(w, "walk", "angle_error"), syn.mean(w, "walk", "angle_error")], c) for w, n, c in who], "Walking: degrees away from the recorded person", "0.0", better="lower is better")
        both = [w for w in who if w[0] != "still"] + ([("perfect", "Limit: true side view", GREEN)] if syn.has("perfect") else [])
        d.bars(s, 7.0, 1.5, 5.73, 3.9, ["walking", "running", "jumping"], [(n, [syn.mean(w, m, "iou") for m in ("walk", "run", "jump")], c) for w, n, c in both], "3D characters: overlap with the true frames", "0.00", better="higher is better")
    b = [real.better("new", "old"), syn.better("new", "old"), real.better("new", "untrained")]
    if all(b):
        d.text(s, [P(f"{name}: {N.said(x, 'closer', 'further away', '°')}.", bullet=True)
                   for x, name in zip(b, ("Against the old system, real drawings", "Against the old system, 3D characters", "What our training adds, real drawings"))]
               + [P(f"The true frames of the 3D characters are {N.num(syn.mean('true', 'walk', 'angle_error'))}° off by the same measure. No system can be expected to get much below that.", bullet=True)], 0.6, 5.45, 12.13, 1.5, 15)

    # ------------------------------------------------------------------ 13
    s = d.slide("Two motions, two results; two bodies, two skeletons", notes=(
        "This is the test for the old mistake. If the program secretly used one fixed motion, the difference between walking and running would be zero. And if it forced one skeleton on everybody, the leg lengths would be the same."))
    pic(d, s, "one_character.png", 0.6, 1.5, 6.1, 4.2, "One character walking, running and jumping")
    d.text(s, "One character: walking, running, jumping", 0.6, 5.72, 6.1, 0.35, 14, MUTED)
    pic(d, s, "own_skeletons.png", 7.0, 1.5, 5.73, 1.6, "Six characters and their own skeletons")
    d.text(s, "Six characters, each with its own bone lengths", 7.0, 3.12, 5.73, 0.35, 14, MUTED)
    d.table(s, [["Same character, degrees apart", "Real drawings", "3D"], ["Walking and running", N.num(real.other("new", "run")), N.num(syn.other("new", "run"))], ["Walking and jumping", N.num(real.other("new", "jump")), N.num(syn.other("new", "jump"))], ["Old system, any two motions", "0", "0"]],
            7.0, 3.65, 5.73, [3, 1.5, 1.2], 15, 0.42, first_bold=True)
    d.text(s, [P(f"3D characters: {N.legs_words(syn)}" if syn.legs() else "", size=15)], 7.0, 5.45, 5.73, 0.95)
    d.text(s, "Both checks are automatic tests in the repository.", 0.6, 6.45, 12.13, 0.45, 16, MUTED)

    # ------------------------------------------------------------------ 14
    s = d.slide("A zombie walks like a zombie, a cat like a cat", notes=(
        "The goal was motion that suits the character. SigLIP 2, a published model, compares the picture with short descriptions of 21 kinds of character. Each kind has its own way of walking and an action that fits, both recorded from people. Which motion belongs to which kind is a table we wrote. "
        "What we measured is whether the kind is recognised. The generated pictures cover 13 of the 21 kinds. For the 40 real drawings the kinds that fit were written down by eye first, by the AI assistant. "
        f"Something special, a dinosaur, a princess or a cat, is recognised in {special['right']} of {special['drawings']} drawings, plain people in {people['right']} of {people['drawings']}. "
        "That a walk suits a character you can only see. "
        "The twelve pictures here were made from a sentence with FLUX.2, only for showing. No measurement uses them."))
    pic(d, s, "cast.gif", 0.6, 1.45, 12.13, 4.7, "Twelve characters, each with the way of walking that the program chose for it")
    d.text(s, f"The program compares the picture with 21 kinds of character; each has its own recorded walk. Kind recognised in {pct(choice.get('right'))} of {choice.get('pictures')} generated pictures (always the same answer: {pct(choice.get('always_the_same_answer'))}) and in {drawn['right']} of {drawn['drawings']} real drawings ({drawn['always_the_same_answer']}). "
              "These twelve were made from a sentence, for showing only.", 0.6, 6.25, 12.13, 0.65, 15, MUTED)

    # ------------------------------------------------------------------ 15
    s = d.slide("Eight real drawings, not chosen by us", notes=(
        "These are numbers one to eight of the test list, and the four motions take turns, so you see typical results and not our favourites. Number two went wrong by our own strict rule: from the side the dinosaur got a second tail. Numbers three to six have a small flaw in one part. "
        "The drawings are from Meta's public dataset, made by children and adults. None of these eight was in the training."))
    pic(d, s, "real.gif", 0.6, 1.45, 12.13, 5.0, "The first eight drawings of the test list and their animations")
    d.text(s, "Numbers 1 to 8 of the 40 test drawings (Amateur Drawings, Meta). Number 2 failed: a second tail. Numbers 3 to 6 have a small flaw.", 0.6, 6.5, 12.13, 0.4, 14, MUTED)

    # ------------------------------------------------------------------ 16
    d.section("Errors and effort")
    f, v = N.load("motion/failures.json"), N.verdicts()
    s = d.slide("Where it fails, and why", notes=(
        "Four of the failures, as they came out. All four motions of all 40 real drawings were looked at with a strict rule. Failed means: the character itself comes out wrong, a large part is lost or invented, or a hand or leg does not move with it. "
        "A sharp eye finds something small in nearly every result; the list names it for every drawing. It was judged by the AI assistant that helped to build the system, not by people. A blind vote is prepared. "
        "The most common cause is the first step: what the cut-out loses, the drawing model makes up. "
        f"We drew all 40 again with two other random starts: {luck_eye['6']} and {luck_eye['7']} went wrong, and the same {luck_eye['always']} drawings every time. So drawing it again helps only sometimes, {luck_eye['repaired']} of the {luck_eye['5']} failures came out well enough that way."))
    pic(d, s, "failures.png", 0.6, 1.55, 12.13, 2.4, "Four failures")
    items = f.get("items", [])
    for i, it in enumerate(items[:4]):
        d.text(s, [P(it["what"], size=16, bold=True, color=ORANGE), P(it["why"], size=14)], 0.6 + i * 3.08, 4.15, 2.88, 1.45)
    d.text(s, N.verdict_words(), 0.6, 5.75, 12.13, 1.1, 15, fill="F3F4F8", anchor="middle")

    # ------------------------------------------------------------------ 17
    s = d.slide("Build, measure, look, fix: what each round changed", notes=(
        "We went around this loop many times. Each row is something we saw in the output, its cause, and the change. Every row was measured again or has an automatic test. The full list is in the report."))
    rounds = [["What we saw", "Cause", "What we changed", "Check"],
              ["Everybody made the same step", "one formula for all", "recorded motion, fitted to each body", f"angle error {N.num(real.mean('old', 'walk', 'angle_error'))}° → {N.num(real.mean('new', 'walk', 'angle_error'))}° (real)"],
              ["The untrained model followed the skeleton only loosely", "it never saw our skeleton pictures", "trained on 7,604 pairs", f"joints in place {pct(N.turn_value('untrained', 'side', 'pck@0.1'))} → {pct(N.turn_value('ours', 'side', 'pck@0.1'))}"],
              ["Feet slid while the character waved", "motion copied as angles only", "standing feet are held in place", "automatic test"],
              ["Robes tore, a staff bent like rubber", "parts judged pixel by pixel", "rules for cloth and for things in the hand", "automatic test"],
              ["The trained model drew almost like the untrained one", "its training was added into rounded weights", "it stays beside the weights", f"lost while drawing: {N.values().get('rounding.lost', '?')} → nothing"],
              ["Pale pencil drawings lost their arms", "the line was as light as the paper", "faint pencil is strengthened first", "automatic test"]]
    d.table(s, rounds, 0.6, 1.6, 12.13, [3.5, 2.8, 3.4, 2.9], 15, 0.66, first_bold=True)

    # ------------------------------------------------------------------ 18
    d.section("Conclusion")
    s = d.slide("Conclusion: the goal is met, with limits we can name", notes="The conclusion uses only numbers from the slides before. The next steps are concrete, with a size and a measure.")
    for i, (a, c, body) in enumerate((("Achieved", GREEN, [f"Walking is {N.num(real.mean('new', 'walk', 'angle_error'))}° away from the recorded person, before {N.num(real.mean('old', 'walk', 'angle_error'))}° (real drawings)",
                                                             f"The trained side view beats the untrained one: overlap {N.num(t_iou[1], 2)} against {N.num(t_iou[0], 2)}", "One command, from the picture to a game-ready file"]),
                                      ("Learned", BLUE, ["Recorded motion gives the angles, the side view gives the shape; finding the joints was never the problem", "3D characters drawn in many styles teach a model that works on real drawings", "One drawing that is moved cannot flicker: nothing is redrawn between frames"]),
                                      ("Next", ORANGE, ["Blind vote, old against new: the page is ready, we need 20 people", "100 front and side pairs drawn by people, to measure overlap on real art", "Hair and cloth as parts that swing by themselves"]))):
        d.dot(s, i + 1, 0.6 + i * 4.11, 1.65, c)
        d.text(s, a, 1.15 + i * 4.11, 1.62, 3.2, 0.48, 22, c, bold=True, anchor="middle")
        d.text(s, [P(b, size=17, bullet=True) for b in body], 0.6 + i * 4.11, 2.3, 3.8, 3.2)
    d.text(s, f"Limits: one figure per picture, two legs, seen from the front. Of 40 real drawings {v['keep']} keep their character and move, {v['flaw']} of them with a small flaw; {v['wrong']} went wrong, {v['cut']} of these already in the cut-out.", 0.6, 5.75, 12.13, 0.95, 17, fill="F3F4F8", anchor="middle")

    # ------------------------------------------------------------------ 19
    s = d.slide("Now you steer it", dark=True, notes="Open play.html of any character: arrow keys walk, with Shift it runs, space jumps. Or start the live demo and give it a new picture. If the side view comes out badly there, the button Draw it again starts from another random number.")
    d.text(s, [P("Arrow keys walk, Shift runs, space jumps", size=20), P("Every run writes a page like this. It works without internet.", size=16, color="8D94A8")], 0.6, 1.45, 11, 0.95)
    pic(d, s, "play.png", 0.6, 2.6, 7.4, 4.2, "The playable page")
    d.text(s, [P("Live, with a new picture:", size=17, color=YELLOW, bold=True), P("demo.bat", size=17), P("Repository:", size=17, color=YELLOW, bold=True), P("github.com/TGK-777/Image2Animation", size=17)], 8.4, 2.6, 4.33, 2.6)

    # ------------------------------------------------------------------ backup
    d.section("Backup")
    s = d.slide("Which prompt was sent?", notes="The question from the interim. Two different things were done with prompts, and neither of them was the animation.")
    old = N.load("prompts.json")["first_version"]
    shown = old["sets"]["sd15"]["examples"][0]
    d.text(s, [P("First version: prompts only made training pictures for the joint finder", size=18, bold=True, color=ORANGE), P("“" + old["template"].replace("VIEW_TEXT[view]", "view") + "”", size=15), P(f"Example, saved with seed {shown['seed']}: “{shown['prompt']}”", size=15),
               P("Models: Stable Diffusion 1.5 and DreamShaper 8 with an OpenPose skeleton, 20 steps, guidance 7. The animation itself used no prompt: it was a formula.", size=15)], 0.6, 1.6, 12.13, 2.3)
    d.text(s, [P("Now: one fixed text for the side view, one for the front view", size=18, bold=True, color=ORANGE), P("“" + prompts()["side"] + "”", size=15), P("“" + prompts()["front"] + "”", size=15),
               P("Model: FLUX.2 [klein] 4B with our LoRA, 4 steps, seed 5. The picture and the skeleton carry the information; the text never describes the character.", size=15)], 0.6, 4.1, 12.13, 2.6, fill="F3F4F8", anchor="middle")

    s = d.slide("Joints: real labels win, generated labels help", notes="From the interim, unchanged. The animation uses the model trained on real and generated pictures.")
    pic(d, s, "results_simple.png", 0.6, 1.5, 12.13, 4.6, "Scores of the joint finders")
    d.text(s, "PCK@0.1: share of joints within 10% of the figure's size from the label, 1,176 real drawings. All tables: Results/pose_eval/table.md", 0.6, 6.3, 12.13, 0.5, 14, MUTED)

    parts = sorted((ROOT / "Results" / "parts").glob("*.json")) if (ROOT / "Results" / "parts").exists() else []
    s = d.slide("Which pixel belongs to which body part", notes="The baseline is our own rule without any training: a thin seed along every bone grows until it meets a strong edge in the picture (watershed). The network is a U-Net with a ResNet-34 encoder that also sees the skeleton.")
    if parts:
        p = json.loads(parts[-1].read_text())
        d.table(s, [["Mean overlap of 12 body parts (IoU)", "Front", "Side"], ["Our rule, no training", N.num(p["rule_without_training_front"]["mean_iou"], 2), N.num(p["rule_without_training_side"]["mean_iou"], 2)],
                    ["Our network", N.num(p["network_front"]["mean_iou"], 2), N.num(p["network_side"]["mean_iou"], 2)]], 0.6, 1.6, 6.2, [3.6, 1.2, 1.2], 16, 0.5, first_bold=True, marks={(2, 1), (2, 2)})
        d.text(s, f"{p['pictures']} pictures of 3D characters that were never trained on.", 0.6, 3.3, 6.2, 0.4, 14, MUTED)
    pic(d, s, "parts.png", 7.0, 1.5, 5.73, 5.2, "Body parts found on test characters")

    s = d.slide("52 motions recorded from people", notes="CMU motion capture and 100STYLE. Each clip was cut to a repeating piece and checked by eye.")
    pic(d, s, "recorded_motions.png", 0.6, 1.45, 8.0, 5.45, "Twelve of the recorded motions")
    d.text(s, [P("Motion that suits the character", size=18, bold=True, color=ORANGE), P("SigLIP 2 compares the picture with 21 kinds of character. Each kind has a way of walking and an action: a knight marches and boxes, a ninja sneaks.", size=16),
               P(f"Kind recognised in {pct(choice.get('right'))} of {choice.get('pictures')} generated pictures that were not used to choose the words (always the same answer: {pct(choice.get('always_the_same_answer'))}), and in {drawn['right']} of {drawn['drawings']} real drawings ({drawn['always_the_same_answer']}).", size=16)], 8.9, 1.6, 3.83, 4.4)

    for M, name in ((real, "40 real drawings"), (syn, "38 3D characters")):
        s = d.slide(f"All numbers, {name}", notes=f"Results/motion/{M.which}.json")
        ww = [w for w in N.WHO if M.has(w)]
        head = {"still": "Not moving", "old": "Old system", "flat": "Motion on the front picture", "untrained": "New, untrained", "new": "New", "perfect": "New, true side view", "true": "True frames"}
        rows = [[""] + [head[w] for w in ww], ["Ran to the end"] + [f"{M.made(w)} of {M.n}" if w not in ("still", "true") else "–" for w in ww]]
        for m, t in (("walk", "Walking"), ("run", "Running"), ("jump", "Jumping"), ("wave", "Waving")):
            rows.append([f"{t}: degrees off ↓"] + ["–" if w == "old" and m != "walk" else N.with_range(M.each(w, m, "angle_error")) for w in ww])
        if M is syn:
            for m, t in (("walk", "Walking"), ("run", "Running"), ("jump", "Jumping"), ("wave", "Waving")):
                rows.append([f"{t}: overlap ↑"] + ["–" if w == "old" and m != "walk" else "1.00" if w == "true" else N.num(M.mean(w, m, "iou"), 2) for w in ww])
            rows.append(["Walking: LPIPS ↓"] + ["0" if w == "true" else N.num(M.mean(w, "walk", "lpips"), 3) for w in ww])
        for m, t in (("run", "Walk–run"), ("jump", "Walk–jump")):
            rows.append([f"{t}: degrees apart"] + ["0" if w in ("still", "old") else N.num(M.other(w, m)) for w in ww])
        if M.ok:
            d.table(s, rows, 0.6, 1.5, 12.13, [3.1 if M is syn else 3.6] + [2] * len(ww), 13, 0.35 if M is syn else 0.46, first_bold=True)
        if M is real:
            d.text(s, f"Is it luck? All of this was drawn with one fixed random start. With two others the walk is {N.num(luck['mean']['6'])}° and {N.num(luck['mean']['7'])}° off instead of {N.num(luck['mean']['5'])}°, "
                      f"and {luck_eye['6']} and {luck_eye['7']} drawings went wrong instead of {luck_eye['5']}, the same {luck_eye['always']} every time.", 0.6, 5.45, 12.13, 0.85, 15, fill="F3F4F8", anchor="middle")
        d.text(s, "In brackets: 95% range over resampled characters. The old walk was compared from the side and from the front; for its degrees the better view counts.", 0.6, 6.5, 12.13, 0.4, 14, MUTED)

    s = d.slide("Run it yourself", notes="The README has every command, the seeds and the times.")
    d.table(s, [["What", "Command"], ["Set it up, once", "setup.bat"], ["Animate a picture", "animate.bat picture.png"], ["Choose the motions", "animate.bat picture.png --motions walk run jump wave"], ["Live demo in the browser", "demo.bat"],
                ["Make the training pairs", "python Code/synth3d/pairs.py --split train --n 4500;  again with --n 4600 --start 4500 --hand 0.55"], ["Train the drawing model", f"python Code/train/turn.py train --name turn1 --steps {steps}"], ["Train the body-part network", "python Code/train/part_net.py train --name parts1"],
                ["Measure", "python Code/eval/turn_eval.py score --set real;  python Code/eval/motion_eval.py score --set real"], ["All tables", "python Code/eval/report.py"]], 0.6, 1.6, 12.13, [3, 8], 15, 0.46, first_bold=True)
    d.text(s, "One RTX 4080 with 16 GB. Python 3.14, PyTorch 2.11. Seeds are fixed. Our weights: 303 MB in all (joints 172, drawing model 78, body parts 49, the two sentences 4).", 0.6, 6.4, 12.13, 0.45, 14, MUTED)

    s = d.slide("A missing arm or leg: the program must be told", notes=(
        "The joint finder always gives joints for two arms and two legs, so the program cannot notice by itself that one is missing. The user says it. "
        "Then the skeleton that the drawing model gets has no such limb, no pixel can be given to it, and with one leg the character hops, after a recording of a person who hops. "
        "Told, the drawing model still drew a limb too many now and then, for example a second arm on the one with the mushroom hat. "
        "The picture shows all twelve 3D characters of this test, not chosen by us; the drawings without arms or legs are in Results/motion/limbs.json."))
    pic(d, s, "limbs.png", 0.6, 1.45, 7.9, 4.9, "All twelve 3D characters with limbs taken off: the picture, the walk when the program was not told, and when it was")
    if lost := N.load("motion/limbs.json"):
        got = lambda k, way: f"{lost[k][way]['limbs_right']} of {lost[k]['characters']}"
        d.table(s, [["Right number of arms and legs", "Not told", "Told"], ["Real drawings without arms or legs", got("real", "not_told"), got("real", "told")], ["3D characters, limbs taken off", got("synthetic", "not_told"), got("synthetic", "told")]],
                8.8, 1.5, 3.93, [2.0, 1.0, 1.0], 14, 0.5, first_bold=True, marks={(1, 2), (2, 2)})
    d.text(s, [P("How to say it", size=18, bold=True, color=ORANGE), P("animate.bat pirate.png --without left-leg", size=15), P("or a tick in the live demo.", size=15), P("With one leg the character hops, after a recording of a person who hops on one leg.", size=15)], 8.8, 4.0, 3.93, 2.35, fill="F3F4F8", anchor="middle")
    d.text(s, "None of these drawings is among the 40. Judged by the AI assistant, not by people and not blind.", 0.6, 6.5, 12.13, 0.4, 14, MUTED)

    s = d.slide("References", notes="")
    d.text(s, [P(t, size=14) for t in (
        "Smith, Zheng, Li, Jain, Hodgins (2023). A Method for Animating Children's Drawings of the Human Figure. ACM TOG. arXiv 2303.12741",
        "Smith, He, Ye (2025). Animating Childlike Drawings with 2.5D Character Rigs. arXiv 2502.17866",
        "Zhou, Xiao, Lam, Fu (2024). DrawingSpinUp: 3D Animation from Single Character Drawings. SIGGRAPH Asia. arXiv 2409.08615",
        "Peng, Zhang, Guo, Cao, Hu (2024). CharacterGen: Efficient 3D Character Generation from Single Images. ACM TOG 43(4). arXiv 2402.17214",
        "Hsieh, Zhang, Yan (2024). Sprite Sheet Diffusion: Generate Game Character for Animation. arXiv 2412.03685",
        "Black Forest Labs (2026). FLUX.2 [klein] 4B, model card, Apache 2.0. huggingface.co/black-forest-labs",
        "Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv 2106.09685",
        "Xu et al. (2022). ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation. arXiv 2204.12484",
        "Tschannen et al. (2025). SigLIP 2. arXiv 2502.14786",
        "Mason, Starke, Komura (2022). 100STYLE: Real-Time Style Modelling of Human Locomotion. zenodo.org/record/8127870",
        "CMU Graphics Lab Motion Capture Database. The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.",
        "ToxSam. Open Source Avatars, CC0. github.com/ToxSam/open-source-avatars")], 0.6, 1.55, 12.13, 5.35)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look")
    ap.add_argument("--only", type=int, nargs="+")
    ap.add_argument("--out", default=str(ROOT / "Slides" / "Final" / "Image2Animation"))
    a = ap.parse_args()
    d = build()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.save_pptx(out.with_suffix(".pptx"))
    work = ROOT / ".work" / "out" / "slides"
    if a.look:
        look = pathlib.Path(a.look)
        look.mkdir(parents=True, exist_ok=True)
        for n in a.only or range(1, len(d.slides) + 1):
            d.preview(n, look / f"s{n:02d}.png", work)
    for line in d.report(work):
        print("CHECK", line)
    if not a.only:
        d.save_pdf(out.with_suffix(".pdf"), work)
    print(len(d.slides), "slides", f"{out.with_suffix('.pptx').stat().st_size / 1e6:.1f} MB", "| missing pictures:", sorted(set(missing)))


if __name__ == "__main__":
    main()
