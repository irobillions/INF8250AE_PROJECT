"""Validation tests T9a to T9c: invariance of (ii) and (iii) to the phantom epochs.

T9a: the same policy has the same g in versions A and B. T9b: V*_(ii) is equal on the kept
(decision) states. T9c: g*_(iii) is equal. Tolerance: 10 x the solver tolerance, relative
(1e-8).

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.4 and 6).
"""

import numpy as np
import pytest
from scipy import sparse

from env.exact_model import average_cost_data, discounted_data, macro_data
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import greedy_actions, solve_average, solve_discounted

INVARIANCE_REL_TOL = 1e-8
BETA = 1 / 60
SCENARIOS = [(0.0, 0.5), (0.25, 0.8), (0.5, 1.0), (1.0, 1.2)]


def _macro_pair_start(model, macro):
    n_actions = np.diff(model.pair_start)[macro.decision_states]
    return np.concatenate(([0], np.cumsum(n_actions)))


@pytest.mark.parametrize(("sigma", "rho"), SCENARIOS)
def test_t9a_same_policy_same_gain(model_of, sigma, rho):
    # Started from the same decision state, the chains of A and B visit the same decision
    # states, so the gains agree even for a multichain policy. Most random policies are
    # multichain, but all their closed classes are blocking classes with the same gain:
    # the weighting of the classes is tested in test_policy_evaluation.py.
    model = model_of(sigma, rho)
    macro = macro_data(model)
    data_a = average_cost_data(model)
    macro_start = _macro_pair_start(model, macro)
    data_b = (sparse.csr_matrix(macro.kernel), macro.mean_cost, macro.mean_delta)
    rng = np.random.default_rng(1)
    n_actions = np.diff(model.pair_start)
    policies = [rng.integers(0, n_actions) for _ in range(5)]
    policies.append(n_actions - 1)  # last canonical action: assign whenever possible
    n_unichain = 0
    for policy_a in policies:  # forced states have their single action
        policy_b = policy_a[macro.decision_states]
        for start_b in (0, len(macro.decision_states) // 2, len(macro.decision_states) - 1):
            start_a = macro.decision_states[start_b]
            gain_a = evaluate_policy(*data_a, model.pair_start, policy_a, start=start_a)
            gain_b = evaluate_policy(*data_b, macro_start, policy_b, start=start_b)
            assert gain_b.gain == pytest.approx(gain_a.gain, rel=INVARIANCE_REL_TOL)
            n_unichain += gain_a.n_closed_classes == 1
    assert n_unichain > 0  # the unichain case is covered too


@pytest.mark.parametrize(("sigma", "rho"), SCENARIOS)
def test_t9b_discounted_values_are_equal_on_decision_states(model_of, sigma, rho):
    model = model_of(sigma, rho)
    macro = macro_data(model, BETA)
    discounted_kernel, mean_cost_beta, _ = discounted_data(model, BETA)
    values_a, _, _ = solve_discounted(discounted_kernel, mean_cost_beta, model.pair_start)
    values_b, _, _ = solve_discounted(
        sparse.csr_matrix(macro.discounted_kernel),
        macro.mean_cost_beta,
        _macro_pair_start(model, macro),
    )
    kept = values_a[macro.decision_states]
    assert np.abs(values_b - kept).max() <= INVARIANCE_REL_TOL * np.abs(kept).max()


@pytest.mark.parametrize(("sigma", "rho"), SCENARIOS)
def test_t9c_optimal_average_cost_is_equal(model_of, sigma, rho):
    model = model_of(sigma, rho)
    macro = macro_data(model)
    macro_start = _macro_pair_start(model, macro)
    solution_a = solve_average(*average_cost_data(model), model.pair_start)
    data_b = (sparse.csr_matrix(macro.kernel), macro.mean_cost, macro.mean_delta)
    solution_b = solve_average(*data_b, macro_start)
    assert solution_b.g_sup == pytest.approx(solution_a.g_sup, rel=INVARIANCE_REL_TOL)
    # The optimal policy of B, extended by the single action of the forced states, has
    # the optimal gain in A.
    atol = 1e-8 * max(1.0, np.abs(solution_b.q).max())
    policy_b = greedy_actions(solution_b.q, macro_start, model.states[macro.decision_states], atol)
    policy_a = np.zeros(model.n_states, dtype=np.int64)
    policy_a[macro.decision_states] = policy_b
    gain = evaluate_policy(*average_cost_data(model), model.pair_start, policy_a).gain
    assert gain == pytest.approx(solution_a.g_sup, rel=INVARIANCE_REL_TOL)
