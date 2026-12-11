"""Validation test T7: the blocking policy, evaluated with the multichain method.

Never assigning fills the queue; every closed class then has N = 2 and refuses every
arrival, so g = 2 + lambda c_rej (21.636 at rho = 1.2, c_rej = 30). The induced chain has
several closed classes (one per queue content and courier positions).

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.1 and 6).
"""

import numpy as np
import pytest

from env.exact_model import average_cost_data
from scenarios import RHOS
from solvers.policy_evaluation import evaluate_policy


@pytest.mark.parametrize("sigma", [0.0, 1.0])
@pytest.mark.parametrize("rho", RHOS)
def test_t7_blocking_policy_gain(model_of, sigma, rho):
    model = model_of(sigma, rho)
    kernel, mean_cost, mean_delta = average_cost_data(model)
    defer_everywhere = np.zeros(model.n_states, dtype=np.int64)
    evaluation = evaluate_policy(kernel, mean_cost, mean_delta, model.pair_start, defer_everywhere)
    expected = 2 + model.params.arrival_prob * model.params.rejection_cost
    assert evaluation.n_closed_classes > 1  # multichain
    assert np.allclose(evaluation.class_gains, expected, rtol=1e-12)
    assert evaluation.gain == pytest.approx(expected, rel=1e-12)
    if rho == 1.2:
        assert evaluation.gain == pytest.approx(21.636, abs=5e-4)
