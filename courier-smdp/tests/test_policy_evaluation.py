"""Exact multichain evaluation on a toy chain computed by hand.

States 3 and 4 form a closed class (gain (2 + 14) / (1 + 3) = 4), state 5 another one
(gain 3). From state 1 the chain reaches {3, 4}; from state 2, either class with
probability 1/2; from state 0 (action 0), {3, 4} with probability a0 = 0.5 a0 + 0.3 + 0.1,
so a0 = 0.8 and g = 0.8 * 4 + 0.2 * 3 = 3.8. Action 1 of state 0 goes to 5. With the
stochastic policy (1/2, 1/2) in state 0: a0 = 0.25 a0 + 0.2 = 4/15 and g = 49/15.

Frozen model: docs/modelisation-figee.md is authoritative (section 2.1, multichain
evaluation).
"""

import numpy as np
import pytest
from scipy import sparse

from solvers.policy_evaluation import evaluate_policy

PAIR_START = np.array([0, 2, 3, 4, 5, 6, 7])  # state 0 has two actions, the others one
KERNEL = np.zeros((7, 6))
KERNEL[0, [0, 1, 2]] = [0.5, 0.3, 0.2]  # state 0, action 0
KERNEL[1, 5] = 1.0  # state 0, action 1
KERNEL[2, 3] = 1.0  # state 1
KERNEL[3, [5, 1]] = [0.5, 0.5]  # state 2
KERNEL[4, 4] = 1.0  # state 3
KERNEL[5, 3] = 1.0  # state 4
KERNEL[6, 5] = 1.0  # state 5
MEAN_COST = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 14.0, 3.0])
MEAN_DELTA = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 1.0])
DATA = (sparse.csr_matrix(KERNEL), MEAN_COST, MEAN_DELTA, PAIR_START)
ACTION_0 = np.zeros(6, dtype=np.int64)


def test_class_gains_are_weighted_by_the_absorption_probabilities():
    evaluation = evaluate_policy(*DATA, ACTION_0, start=0)
    assert evaluation.n_closed_classes == 2
    order = np.argsort(evaluation.class_gains)
    assert evaluation.class_gains[order] == pytest.approx([3.0, 4.0], rel=1e-14)
    assert evaluation.class_probs[order] == pytest.approx([0.2, 0.8], rel=1e-12)
    assert evaluation.gain == pytest.approx(3.8, rel=1e-12)
    expected_stationary = [0, 0, 0, 0.4, 0.4, 0.2]
    assert evaluation.stationary == pytest.approx(expected_stationary, abs=1e-12)


@pytest.mark.parametrize(("start", "gain"), [(1, 4.0), (2, 3.5), (3, 4.0), (5, 3.0)])
def test_the_gain_depends_on_the_start_state(start, gain):
    assert evaluate_policy(*DATA, ACTION_0, start=start).gain == pytest.approx(gain, rel=1e-12)


def test_stochastic_policy():
    probs = np.array([0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0])
    evaluation = evaluate_policy(*DATA, probs, start=0)
    assert evaluation.gain == pytest.approx(49 / 15, rel=1e-12)
    action_1 = np.array([1, 0, 0, 0, 0, 0])
    assert evaluate_policy(*DATA, action_1, start=0).gain == pytest.approx(3.0, rel=1e-12)


def test_invalid_policies_are_rejected():
    with pytest.raises(ValueError, match="illegal action"):
        evaluate_policy(*DATA, np.array([2, 0, 0, 0, 0, 0]))
    with pytest.raises(ValueError, match="sum to 1"):
        evaluate_policy(*DATA, np.array([0.5, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0]))
