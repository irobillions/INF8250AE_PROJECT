"""Validation tests T8 (certificate of g*) and T5 (g* <= g(pi) for any policy).

T8: g_inf = min over x in S_att and all a in A(x) of (C_bar + P h - h(x)) / Delta_bar, so
g_inf <= g* <= g(pi_hat); required relative gap (g(pi_hat) - g_inf) / g(pi_hat) <= 1e-6.
pi_hat is unichain (checked for every scenario).

Frozen model: docs/modelisation-figee.md is authoritative (section 6).
"""

import numpy as np
import pytest

from agents.baselines import b1_policy, local_policy
from env.exact_model import average_cost_data, discounted_data
from eval.metrics import tie_tolerance
from scenarios import RHOS, SIGMAS
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import (
    exact_average_q,
    greedy_actions,
    solve_average,
    solve_discounted,
    state_min,
)

CERTIFICATE_MAX_REL_GAP = 1e-6


def _optimal(model):
    data = average_cost_data(model)
    solution = solve_average(*data, model.pair_start)
    atol = tie_tolerance(solution.q, model.pair_start)  # D38; >> error of RVI (S10)
    policy = greedy_actions(solution.q, model.pair_start, model.states, atol)
    return data, solution, policy, evaluate_policy(*data, model.pair_start, policy)


@pytest.mark.parametrize("sigma", SIGMAS)
@pytest.mark.parametrize("rho", RHOS)
def test_t8_certificate_of_the_optimal_gain(model_of, sigma, rho):
    _, solution, _, evaluation = _optimal(model_of(sigma, rho))
    assert solution.g_inf <= evaluation.gain
    assert (evaluation.gain - solution.g_inf) / evaluation.gain <= CERTIFICATE_MAX_REL_GAP
    assert evaluation.n_closed_classes == 1  # pi_hat is unichain


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_t5_no_policy_beats_the_optimal_gain(model_of, sigma, rho):
    model = model_of(sigma, rho)
    data, solution, optimal_policy, evaluation = _optimal(model)
    rng = np.random.default_rng(0)
    n_actions = np.diff(model.pair_start)
    policies = [rng.integers(0, n_actions) for _ in range(20)]
    policies.append(np.zeros(model.n_states, dtype=np.int64))  # blocking
    policies.append(n_actions - 1)  # last canonical action: a double assignment if any
    policies.append(np.repeat(1.0 / n_actions, n_actions))  # stochastic policy
    # Policies close to the optimum: one recurrent decision state deviates from pi_hat.
    recurrent = np.flatnonzero((evaluation.stationary > 0) & (n_actions >= 2))
    for state in rng.choice(recurrent, size=min(50, len(recurrent)), replace=False):
        deviation = optimal_policy.copy()
        deviation[state] = (optimal_policy[state] + rng.integers(1, n_actions[state])) % n_actions[
            state
        ]
        policies.append(deviation)
    # Optimal policies of the discounted criteria at H = 60.
    beta = 1 / 60
    kernel, mean_cost, _ = data
    for discounted in [(0.95 * kernel, mean_cost), discounted_data(model, beta)[:2]]:
        _, q, q_error = solve_discounted(*discounted, model.pair_start)
        policies.append(
            greedy_actions(
                q, model.pair_start, model.states, tie_tolerance(q, model.pair_start, q_error)
            )
        )
    tolerance = CERTIFICATE_MAX_REL_GAP * solution.g_sup
    gains = [evaluate_policy(*data, model.pair_start, policy).gain for policy in policies]
    assert min(gains) >= solution.g_inf - tolerance
    assert min(gains) <= evaluation.gain * (1 + 1e-3)  # some policies are close to g*


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_exact_average_q_certifies_the_optimal_policy(model_of, sigma, rho):
    """Exact Q of pi_hat (D38): same gain, same action gaps as RVI, tiny residual."""
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    solution = solve_average(*data, model.pair_start)
    policy = greedy_actions(solution.q, model.pair_start, model.states, 1e-8)
    gain, q, residual = exact_average_q(*data, model.pair_start, policy)
    assert gain == pytest.approx(evaluate_policy(*data, model.pair_start, policy).gain, rel=1e-12)
    assert residual <= 1e-9 * (q.max() - q.min())
    # Q is defined up to a constant: compare action gaps Q(x, a) - min_b Q(x, b).
    pair_state = np.repeat(np.arange(model.n_states), np.diff(model.pair_start))
    gaps_exact = q - state_min(q, model.pair_start)[pair_state]
    gaps_rvi = solution.q - state_min(solution.q, model.pair_start)[pair_state]
    assert np.allclose(gaps_exact, gaps_rvi, atol=1e-6 * (q.max() - q.min()))


def test_exact_average_q_flags_a_non_greedy_policy(model_of):
    model = model_of(0.5, 0.8)
    data = average_cost_data(model)
    policy = local_policy(b1_policy(), model.states, model.pair_start)
    _, q, residual = exact_average_q(*data, model.pair_start, policy)
    assert residual > 1e-3 * (q.max() - q.min())  # B1 is not optimal: improvement available
