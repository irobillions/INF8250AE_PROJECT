"""Validation test T6: numerical counterexample of Proposition 1.

From x, actions a (tau = 2) and b (tau = 8) lead to the same x', N = 1, beta = 0.05,
gamma = 0.9, continuation value 30 under both criteria. Expected:
Q_beta(a) ~ 29.048, Q_beta(b) ~ 26.703, Q_gamma(a) = 29, Q_gamma(b) = 35.

The two-state SMDP is solved by the same solver as the courier model: x' loops on itself
in one minute with the rate that makes its value 30 (N' = 30 beta for (ii), cost 3 per
epoch for (i)).

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.3 and 6).
"""

import math

import numpy as np
import pytest
from scipy import sparse

from env.transition import discounted_cost
from solvers.value_iteration import solve_discounted

BETA, GAMMA, CONTINUATION = 0.05, 0.9, 30.0
TAU_A, TAU_B = 2, 8
PAIR_START = np.array([0, 2, 3])  # state 0 = x (actions a, b), state 1 = x' (one action)
NEXT = sparse.csr_matrix(np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]))


def test_t6_physical_time_discounting_prefers_the_longer_action(record_property):
    n_loop = CONTINUATION * BETA  # V(x') = N' / beta = 30
    mean_cost_beta = np.array(
        [
            discounted_cost(1, TAU_A, False, 0.0, BETA),
            discounted_cost(1, TAU_B, False, 0.0, BETA),
            discounted_cost(n_loop, 1, False, 0.0, BETA),
        ]
    )
    discount = np.exp(-BETA * np.array([TAU_A, TAU_B, 1]))
    values, q, _ = solve_discounted(
        NEXT.multiply(discount[:, None]).tocsr(), mean_cost_beta, PAIR_START
    )
    assert values[1] == pytest.approx(CONTINUATION, rel=1e-12)
    assert q[0] == pytest.approx(29.048, abs=5e-4)
    assert q[1] == pytest.approx(26.703, abs=5e-4)
    # Closed form of Proposition 1(b).
    gap = (math.exp(-BETA * TAU_A) - math.exp(-BETA * TAU_B)) * (CONTINUATION - 1 / BETA)
    record_property("q_a", q[0])  # archived (D37)
    record_property("q_b", q[1])
    record_property("rel_error_gap", abs(q[0] - q[1] - gap) / abs(gap))
    assert q[0] - q[1] == pytest.approx(gap, rel=1e-12)


def test_t6_per_decision_discounting_prefers_the_shorter_action():
    mean_cost = np.array([TAU_A, TAU_B, CONTINUATION * (1 - GAMMA)])  # N tau; loop cost 3
    values, q, _ = solve_discounted(GAMMA * NEXT, mean_cost, PAIR_START)
    assert values[1] == pytest.approx(CONTINUATION, rel=1e-12)
    assert q[0] == pytest.approx(29.0, rel=1e-12)
    assert q[1] == pytest.approx(35.0, rel=1e-12)
