import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jorobot.eval.paired import paired_test


def test_delta_and_se_match_paper():
    # d_i = [0, 1, 1] -> delta = 2/3, var = (1/3)^2*2 + (2/3)^2 over m(m-1)
    base = [[1], [0], [0]]
    edit = [[1], [1], [1]]
    r = paired_test(base, edit)
    assert r.m == 3 and r.n == 1
    assert abs(r.delta - 2 / 3) < 1e-9
    # var = ( (0-2/3)^2 + (1-2/3)^2 + (1-2/3)^2 ) / 6 = (4/9+1/9+1/9)/6 = 1/9
    assert abs(r.se - 1 / 3) < 1e-9
    assert abs(r.t - 2.0) < 1e-9


def test_no_change_is_not_significant():
    r = paired_test([[1], [1], [1]], [[1], [1], [1]])
    assert r.delta == 0
    assert not r.significant


def test_perfect_improvement_is_significant():
    r = paired_test([[0], [0], [0], [0], [0]], [[1], [1], [1], [1], [1]])
    assert r.significant
    assert r.wrong_to_right == 5 and r.right_to_wrong == 0


def test_regression_rejected():
    r = paired_test([[1], [1], [1]], [[0], [0], [0]])
    assert r.delta < 0
    assert not r.significant
    assert r.right_to_wrong == 3


def test_mismatched_lengths_raise():
    import pytest

    with pytest.raises(ValueError):
        paired_test([[1], [0]], [[1]])
    with pytest.raises(ValueError):
        paired_test([[1, 1]], [[1]])
