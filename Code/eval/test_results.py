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
