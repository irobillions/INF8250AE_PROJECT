"""Validation test T4: as beta -> 0, the optimal policy of (ii) becomes average-optimal.

g(pi*_beta) - g* -> 0 on beta in {1e-1, 1e-2, 1e-3, 1e-4}. No requirement of 100% action
agreement with the average-optimal policy (ties are possible).

Frozen model: docs/modelisation-figee.md is authoritative (section 6).
"""

import numpy as np
import pytest

from env.exact_model import average_cost_data, discounted_data
from eval.metrics import tie_tolerance
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import greedy_actions, solve_average, solve_discounted

BETAS = (1e-1, 1e-2, 1e-3, 1e-4)


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2), (0.5, 0.8)])
def test_t4_physical_time_discounting_tends_to_the_average_cost(model_of, sigma, rho):
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    g_star = solve_average(*data, model.pair_start).g_sup
    gaps = []
    for beta in BETAS:
        discounted_kernel, mean_cost_beta, _ = discounted_data(model, beta)
        _, q, q_error = solve_discounted(discounted_kernel, mean_cost_beta, model.pair_start)
        policy = greedy_actions(
            q, model.pair_start, model.states, tie_tolerance(q, model.pair_start, q_error)
        )  # D26, D38
        gaps.append(evaluate_policy(*data, model.pair_start, policy).gain - g_star)
    gaps = np.array(gaps) / g_star
    assert gaps.min() >= -1e-6  # g* is optimal (T5)
    assert gaps[-1] <= 1e-6  # within the T8 tolerance at beta = 1e-4 (no monotonicity required)
