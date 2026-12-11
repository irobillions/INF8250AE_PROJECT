"""Operational and mechanism indicators (D42), checked by identities and by simulation."""

import numpy as np
import pytest

from agents.baselines import b1_policy, b2_policy, local_policy
from env.exact_model import average_cost_data
from env.params import load_params
from env.simulator import make_streams, run_policy
from env.state import N_ASSIGNED, N_STATES
from eval.indicators import busy_couriers, pair_indicators, pair_weights, policy_indicators
from eval.metrics import conditional_disagreement
from scenarios import CONFIG
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import greedy_actions, solve_average

B1 = b1_policy()


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_little_law_gives_the_gain(model_of, sigma, rho):
    """g = E[N] + lambda b c_rej exactly (section 1.6), for B1 and for pi_hat."""
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    pairs = pair_indicators(model)
    optimal = greedy_actions(
        solve_average(*data, model.pair_start).q, model.pair_start, model.states, 1e-8
    )
    for policy in (local_policy(B1, model.states, model.pair_start), optimal):
        evaluation = evaluate_policy(*data, model.pair_start, policy)
        ind = policy_indicators(model, pairs, policy, evaluation)
        lam = model.params.arrival_prob
        assert ind["mean_N"] + lam * ind["reject_rate"] * model.params.rejection_cost == (
            pytest.approx(evaluation.gain, rel=1e-10)
        )
        assert 0 <= ind["utilisation"] <= 1 and 0 <= ind["reject_rate"] <= 1
        assert 0 <= ind["r_inter"] <= 1
        assert ind["cv_xi"] == pytest.approx(sigma, abs=1e-12)


def test_multichain_policy_is_refused(model_of):
    """The blocking policy is multichain (T7): per-minute ratios undefined, ValueError."""
    model = model_of(0.5, 1.2)
    blocking = np.zeros(model.n_states, dtype=np.int64)
    evaluation = evaluate_policy(*average_cost_data(model), model.pair_start, blocking)
    assert evaluation.n_closed_classes > 1
    with pytest.raises(ValueError, match="unichain"):
        policy_indicators(model, pair_indicators(model), blocking, evaluation)


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_little_law_on_the_couriers(model_of, sigma, rho):
    """Exact identities: assignments per minute = lambda (1 - b); U K = assignments x E[tau]."""
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    pairs = pair_indicators(model)
    for policy in (
        local_policy(B1, model.states, model.pair_start),
        local_policy(b2_policy(), model.states, model.pair_start),
    ):
        evaluation = evaluate_policy(*data, model.pair_start, policy)
        ind = policy_indicators(model, pairs, policy, evaluation)
        weights = pair_weights(model, policy, evaluation.stationary)
        minutes = weights @ pairs.delta_mean
        assigned_per_min = weights @ pairs.n_assigned / minutes
        lam = model.params.arrival_prob
        assert assigned_per_min == pytest.approx(lam * (1 - ind["reject_rate"]), rel=1e-10)
        tau_mean = weights @ pairs.tau_sum / (weights @ pairs.n_assigned)
        assert ind["utilisation"] * 2 == pytest.approx(assigned_per_min * tau_mean, rel=1e-10)


def test_indicators_match_a_simulation_of_b1(model_of):
    sigma, rho = 1.0, 1.2
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    policy = local_policy(B1, model.states, model.pair_start)
    evaluation = evaluate_policy(*data, model.pair_start, policy)
    ind = policy_indicators(model, pair_indicators(model), policy, evaluation)
    params = load_params(CONFIG, sigma=sigma, rho=rho)
    n = 1_000_000
    states, deltas, n_orders, refused = run_policy(B1, n, *make_streams(params, 7, n + 1))
    states = states[:n]  # run_policy also returns the final state
    keep = slice(n // 10, None)
    states, deltas, n_orders, refused = states[keep], deltas[keep], n_orders[keep], refused[keep]
    busy = (
        np.array([busy_couriers(s) for s in range(N_STATES)]) + N_ASSIGNED[np.arange(N_STATES), B1]
    )
    minutes = deltas.sum()
    assert (n_orders * deltas).sum() / minutes == pytest.approx(ind["mean_N"], rel=0.01)
    assert refused.sum() / minutes / params.arrival_prob == pytest.approx(
        ind["reject_rate"], rel=0.03
    )
    assert (busy[states] * deltas).sum() / minutes / 2 == pytest.approx(
        ind["utilisation"], rel=0.01
    )
    assert deltas.mean() == pytest.approx(ind["mean_delta"], rel=0.01)
    assert deltas.std() / deltas.mean() == pytest.approx(ind["cv_delta"], rel=0.02)
    forced = np.diff(model.pair_start)[model.local_index[states]] == 1
    assert forced.mean() == pytest.approx(ind["phantom_freq"], abs=0.01)


def test_conditional_disagreement():
    pair_start = np.array([0, 3, 4, 6])
    stationary = np.array([0.2, 0.5, 0.3])
    assert conditional_disagreement(0.1, stationary, pair_start) == pytest.approx(0.2)
