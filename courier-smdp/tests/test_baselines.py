"""Baselines B1 to B3 (section 2.2, plan P4) and the exact calibration of gamma."""

import numpy as np
import pytest

from agents.baselines import b1_policy, b2_policy, b3_policy, local_policy
from env.exact_model import average_cost_data
from env.params import load_params
from env.simulator import make_streams, run_policy
from env.state import (
    MAX_ACTIONS,
    N_ACTIONS,
    N_ASSIGNED,
    N_STATES,
    QUEUE_INDEX,
    busy_courier,
    encode_state,
    idle_courier,
)
from eval.metrics import calibrate_gamma
from scenarios import CONFIG
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import solve_average

B1, B2, B3 = b1_policy(), b2_policy(), b3_policy()


def _queue(*orders):
    return QUEUE_INDEX[tuple(orders.count(d) for d in range(3))]


def _maximal(state):
    legal = np.arange(N_ACTIONS[state])
    return N_ASSIGNED[state, legal].max()


def test_baselines_assign_the_maximal_number_of_orders():
    for state in range(N_STATES):
        assert N_ASSIGNED[state, B1[state]] == _maximal(state)
        assert N_ASSIGNED[state, B3[state]] == _maximal(state)
        legal = np.arange(N_ACTIONS[state])
        assert B2[state, legal].sum() == pytest.approx(1.0)
        assert np.all(B2[state, N_ACTIONS[state] :] == 0)
        assert np.all(N_ASSIGNED[state, legal[B2[state, legal] > 0]] == _maximal(state))


def test_b1_and_b3_on_a_double_assignment():
    # Idle couriers at classes 0 and 2, orders to classes 1 and 2.
    state = encode_state(idle_courier(0), idle_courier(2), _queue(1, 2))
    # Canonical doubles (o1, o2) for (rank 1 at class 0, rank 2 at class 2): (1, 2), (2, 1).
    assert N_ACTIONS[state] == 7
    assert B1[state] == 5  # closest courier takes the closest order: tau0 = 2 and 5
    assert B3[state] == 6  # closest courier takes the farthest order: tau0 = 3 and 4


def test_b1_with_one_idle_courier_takes_the_closest_order():
    state = encode_state(idle_courier(2), busy_courier(1, 3), _queue(0, 2))
    assert B1[state] == B3[state] == 1  # (0, -): order of class 0 to the idle courier


def test_b1_and_b3_differ_only_on_double_assignments():
    differ = np.flatnonzero(B1 != B3)
    assert len(differ) == 9  # section 7 of the frozen model
    assert np.all(N_ASSIGNED[differ, B1[differ]] == 2)


def test_local_policy_shapes(model_of):
    model = model_of(0.5, 0.8)
    assert local_policy(B1, model.states, model.pair_start).shape == (model.n_states,)
    probs = local_policy(B2, model.states, model.pair_start)
    assert probs.shape == (model.n_pairs,)
    assert np.allclose(np.add.reduceat(probs, model.pair_start[:-1]), 1.0)


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_baselines_do_not_beat_the_optimum(model_of, sigma, rho):
    model = model_of(sigma, rho)
    data = average_cost_data(model)
    g_inf = solve_average(*data, model.pair_start).g_inf
    for policy in (B1, B2, B3):
        local = local_policy(policy, model.states, model.pair_start)
        assert evaluate_policy(*data, model.pair_start, local).gain >= g_inf * (1 - 1e-6)


@pytest.mark.parametrize("horizon", [30, 60, 240, 1000])
def test_gamma_calibration_matches_a_simulation_of_b1(model_of, horizon):
    sigma, rho, beta = 1.0, 1.2, 1 / horizon
    gamma, gamma_sensitivity = calibrate_gamma(model_of(sigma, rho), beta)
    assert 0 < gamma_sensitivity <= gamma < 1  # Jensen: E[exp(-beta D)] >= exp(-beta E[D])
    params = load_params(CONFIG, sigma=sigma, rho=rho)
    n = 1_000_000
    streams = make_streams(params, seed=5, n_arrivals=n + 1)
    _, deltas, _, _ = run_policy(B1, n, *streams)
    discounts = np.exp(-beta * deltas[n // 10 :])  # burn-in of 10%
    # Standard error inflated by 3 for the autocorrelation of the epochs.
    assert abs(discounts.mean() - gamma) < 4 * 3 * discounts.std() / np.sqrt(len(discounts))
    # Sensitivity: compare E_ref[Delta] itself (exp(-beta E) hides its error at large H).
    kept = deltas[n // 10 :]
    mean_delta = -np.log(gamma_sensitivity) / beta
    assert abs(kept.mean() - mean_delta) < 4 * 3 * kept.std() / np.sqrt(len(kept))


def test_b2_is_a_full_probability_table():
    assert B2.shape == (N_STATES, MAX_ACTIONS)
