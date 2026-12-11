"""Paired Student-t interval (plan P9), checked against scipy and by hand."""

import numpy as np
import pytest
from scipy import stats

from eval.bootstrap import paired_t_interval


def test_interval_matches_scipy_paired_test():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 0.1, 20), rng.normal(0.9, 0.1, 20)
    ci = paired_t_interval(a - b)
    reference = stats.ttest_rel(a, b).confidence_interval(0.95)
    assert ci["low"] == pytest.approx(reference.low, rel=1e-12)
    assert ci["high"] == pytest.approx(reference.high, rel=1e-12)


def test_interval_by_hand():
    ci = paired_t_interval(np.array([1.0, 2.0, 3.0]), level=0.95)
    half = 4.302652729911275 * 1.0 / np.sqrt(3)  # t_{2, 0.975} = 4.3027, sd = 1
    assert ci["mean"] == 2.0 and ci["sd"] == 1.0
    assert ci["low"] == pytest.approx(2.0 - half) and ci["high"] == pytest.approx(2.0 + half)


def test_constant_differences_give_a_zero_width_interval():
    ci = paired_t_interval(np.full(5, 0.3))
    assert ci["low"] == pytest.approx(0.3) and ci["high"] == pytest.approx(0.3)
