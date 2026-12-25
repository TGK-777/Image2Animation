"""The words and yardsticks of the result tables."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pipeline"), str(HERE.parent / "motion")]
import motion_eval as ME  # noqa: E402
import pick_eval as PE  # noqa: E402
import report as R  # noqa: E402
import vote as V  # noqa: E402


def test_a_small_difference_is_not_called_better():
    assert R.said((0.4, -0.3, 1.1, 21, 38)).startswith("no clear difference")
    assert "closer" in R.said((5.0, 3.0, 7.0, 30, 38)) and "further" not in R.said((5.0, 3.0, 7.0, 30, 38))
    assert "further" in R.said((-5.0, -7.0, -3.0, 4, 38)) and "3.0 to 7.0" in R.said((-5.0, -7.0, -3.0, 4, 38))


def test_a_picture_that_does_not_move_is_no_walk():
    motions, _ = ME.library.load()
    walk = ME.recorded(motions["walk"], "side")
    still = np.repeat(walk[:1], len(walk), 0)
    assert ME.angle_error(walk, walk, True) < 1e-6 < 10 < ME.angle_error(still, walk, True)
    assert abs(ME.angle_error(np.roll(walk, 3, 0), walk, True)) < 1e-6 < ME.angle_error(np.roll(walk, 3, 0), walk, True, False)


def test_one_loud_voter_does_not_make_the_range_narrow():
    low, high = V.people_range([(20, 0), (20, 0), (0, 20), (0, 20), (10, 10), (10, 10)])
    assert high - low > 0.5
    assert V.people_range([(9, 1), (8, 2)]) is None


def test_the_same_answer_for_everybody_has_a_score():
    seen = dict.fromkeys(PE.RIGHT, 10)
    assert 1 / len(PE.RIGHT) <= PE.same_answer(seen) < 0.5


def test_the_texts_hold_the_numbers_of_the_result_files(tmp_path):
    """Nobody typed a result by hand, and report.py ran after the last measurement."""
    for f in ("README.md", "Report.md", "Explained.md"):
        now, copy = (R.ROOT / f).read_text(encoding="utf-8"), tmp_path / f
        copy.write_text(now, encoding="utf-8")
        R.fill(copy)
        assert copy.read_text(encoding="utf-8") == now, f"{f} is out of date: python Code/eval/report.py"
    assert R.pages() == (R.R / "comparison.md").read_text(encoding="utf-8"), "Results/comparison.md is out of date"


def test_every_drawing_of_the_test_was_looked_at():
    d, names = R.load("motion/failures.json"), set(R.load("motion/real.json")["characters"])
    assert set(d["looked_at"]) == names and set(d["warned"]) | set(d["cut_out_lost_a_part"]) | set(d["foreign_scrap_moves_along"]) <= names
    assert all(v["verdict"] in ("right", "flaw in one part", "wrong") and (v["verdict"] == "right" or v["why"]) for v in d["looked_at"].values())
    other = R.load("motion/seeds_by_eye.json")["went_wrong"]
    assert all(set(v) <= names and all(v.values()) for v in other.values()) and {"5", *other} == set(R.load("motion/seeds.json")["mean"])


def test_the_same_seed_gives_the_same_walk():
    """seeds.py made the walks of seed 5 once more: the errors are those of motion_eval.py."""
    d, r = R.load("motion/seeds.json"), R.load("motion/real.json")["characters"]
    for name, e in (d or {"each": {}})["each"].items():
        assert abs(e["5"] - r[name]["new"]["walk"]["angle_error_side"]) < 0.5, name


def test_the_kinds_of_the_real_drawings_are_counted_right():
    fits, d = R.load("motion/kinds_by_eye.json")["kinds"], R.load("motion/choice_real.json")
    assert set(d["said"]) == set(fits) and all(k in PE.P.TYPES for v in fits.values() for k in v)
    assert d["all"] == PE.of_kinds(d["said"], fits) and d["people"]["drawings"] + d["others"]["drawings"] == len(fits)
