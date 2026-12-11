"""Exact model (version A): S_att, outcome tables and expected costs, with targeted pairs.

The probabilities of the targeted pairs are computed by hand from sections 1.2 and 1.5.
T1 (kernel = simulator) and T10 (communicating S_att) are separate tests.
"""

import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from env.exact_model import (
    GEOMETRIC,
    average_cost_data,
    build_model,
    discounted_data,
)
from env.params import MAX_REMAINING_MIN, load_params
from env.state import (
    COURIER_CLASS,
    COURIER_REMAINING,
    INITIAL_STATE,
    N_ACTIONS,
    N_STATES,
    QUEUE_INDEX,
    busy_courier,
    decode_state,
    encode_state,
    idle_courier,
)

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"
SIGMAS = (0.0, 0.25, 0.5, 1.0)
BETA = 1 / 60


@cache
def _model(sigma: float, rho: float = 0.8):
    return build_model(load_params(CONFIG, sigma=sigma, rho=rho))


def _queue(*orders: int) -> int:
    return QUEUE_INDEX[tuple(orders.count(d) for d in range(3))]


def _outcomes(model, state: int, action: int) -> dict:
    """{(global next state, Delta, refused): probability} of a pair."""
    pair = model.pair_start[model.local_index[state]] + action
    outcomes = {}
    for k in range(model.out_start[pair], model.out_start[pair + 1]):
        key = (
            int(model.states[model.out_next[k]]),
            int(model.out_delta[k]),
            bool(model.out_refused[k]),
        )
        outcomes[key] = outcomes.get(key, 0.0) + float(model.out_prob[k])
    return outcomes


def _pair(model, state: int, action: int) -> int:
    return model.pair_start[model.local_index[state]] + action


# --- Structure of S_att --------------------------------------------------------------------


@pytest.mark.parametrize("sigma", SIGMAS)
def test_reachable_set_is_closed_and_starts_at_x0(sigma):
    model = _model(sigma)
    assert model.states[0] == INITIAL_STATE
    assert len(np.unique(model.states)) == model.n_states
    assert np.array_equal(model.local_index[model.states], np.arange(model.n_states))
    assert np.count_nonzero(model.local_index >= 0) == model.n_states
    assert model.n_pairs == N_ACTIONS[model.states].sum()
    assert np.array_equal(
        model.pair_start[model.pair_state] + model.pair_action, np.arange(model.n_pairs)
    )
    assert model.out_next.min() >= 0  # every successor is in S_att
    assert np.all(model.out_prob > 0)


@pytest.mark.parametrize("sigma", SIGMAS)
def test_outcome_probabilities_sum_to_one(sigma):
    model = _model(sigma)
    sums = np.add.reduceat(model.out_prob, model.out_start[:-1])
    assert np.allclose(sums, 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("sigma", "longest_trip"), [(0.0, 5), (0.25, 7), (0.5, 9), (1.0, 14)])
def test_remaining_times_are_bounded_by_the_longest_trip(sigma, longest_trip):
    model = _model(sigma)
    couriers = np.array([decode_state(s)[:2] for s in model.states]).ravel()
    remaining = COURIER_REMAINING[couriers]
    assert remaining.max() == longest_trip - 1 <= MAX_REMAINING_MIN


@pytest.mark.parametrize("sigma", SIGMAS)
def test_unreachable_examples_of_section_1_3(sigma):
    couriers = np.array([decode_state(s)[:2] for s in _model(sigma).states]).ravel()
    destination, remaining = COURIER_CLASS[couriers], COURIER_REMAINING[couriers]
    busy = remaining > 0
    assert not np.any(busy & (destination == 0) & (remaining >= 9))
    assert not np.any(busy & (destination == 1) & (remaining >= 12))
    if sigma == 0.0:
        assert remaining.max() < 5


def test_support_does_not_depend_on_the_load():
    low, high = _model(0.5, rho=0.5), _model(0.5, rho=1.2)
    assert np.array_equal(low.states, high.states)
    assert np.array_equal(low.out_next, high.out_next)
    assert np.array_equal(low.out_delta, high.out_delta)
    assert not np.allclose(low.out_prob, high.out_prob)


# --- Targeted pairs, computed by hand ------------------------------------------------------


def test_defer_at_x0_waits_for_a_geometric_arrival():
    model = _model(1.0)
    p = model.params.arrival_prob
    q = model.params.distance_probs
    expected = {
        (encode_state(idle_courier(0), idle_courier(0), _queue(c)), GEOMETRIC, False): q[c]
        for c in range(3)
    }
    outcomes = _outcomes(model, INITIAL_STATE, 0)
    assert outcomes.keys() == expected.keys()
    for key, prob in expected.items():
        assert outcomes[key] == pytest.approx(prob, rel=1e-14)
    kernel, mean_cost, mean_delta = average_cost_data(model)
    pair = _pair(model, INITIAL_STATE, 0)
    assert mean_cost[pair] == 0.0
    assert mean_delta[pair] == pytest.approx(1 / p, rel=1e-14)
    _, mean_cost_beta, mean_discount = discounted_data(model, BETA)
    phi = p * math.exp(-BETA) / (1 - (1 - p) * math.exp(-BETA))
    assert mean_discount[pair] == pytest.approx(phi, rel=1e-14)
    assert mean_cost_beta[pair] == pytest.approx(0.0, abs=1e-14)


def test_deferring_with_waiting_orders_costs_n_over_lambda():
    model = _model(0.5)
    state = encode_state(idle_courier(1), idle_courier(2), _queue(1))
    pair = _pair(model, state, 0)
    p, c_rej = model.params.arrival_prob, model.params.rejection_cost
    _, mean_cost, mean_delta = average_cost_data(model)
    assert mean_cost[pair] == pytest.approx(1 / p, rel=1e-14)  # N = 1 during E[Delta] = 1/p
    _, mean_cost_beta, _ = discounted_data(model, BETA)
    phi = p * math.exp(-BETA) / (1 - (1 - p) * math.exp(-BETA))
    assert mean_cost_beta[pair] == pytest.approx((1 - phi) / BETA, rel=1e-12)
    assert c_rej == 30  # a refusal is impossible here: the queue has room


def test_full_queue_edge_case_of_section_1_2():
    # A delivery ends at minute 1; an arrival in the same minute finds the queue full.
    model = _model(1.0, rho=1.2)
    state = encode_state(busy_courier(1, 1), busy_courier(2, 5), _queue(0, 1))
    p, c_rej = model.params.arrival_prob, model.params.rejection_cost
    next_state = encode_state(idle_courier(1), busy_courier(2, 4), _queue(0, 1))
    assert model.local_index[state] >= 0
    assert _outcomes(model, state, 0) == pytest.approx(
        {(next_state, 1, True): p, (next_state, 1, False): 1 - p}, rel=1e-14
    )
    _, mean_cost, mean_delta = average_cost_data(model)
    pair = _pair(model, state, 0)
    assert model.pair_n_orders[pair] == 4
    assert mean_delta[pair] == 1.0
    assert mean_cost[pair] == pytest.approx(4 + c_rej * p, rel=1e-14)


def test_rare_14_minute_trip():
    # Courier idle at class 2 sent to class 2: tau0 = 5, tau in {1, 2, 3, 6, 14} at sigma = 1.
    model = _model(1.0)
    state = encode_state(idle_courier(2), idle_courier(2), _queue(2))
    action = 1  # (2, -)
    p, q = model.params.arrival_prob, model.params.distance_probs
    outcomes = _outcomes(model, state, action)
    for c in range(3):  # arrival at minute 1 during the 14-minute trip (xi_5 only)
        key = (encode_state(busy_courier(2, 13), idle_courier(2), _queue(c)), 1, False)
        assert outcomes[key] == pytest.approx(p * q[c] / 5, rel=1e-12)
    # No arrival during the 14 minutes: the courier is back at class 2, queue empty.
    key = (encode_state(idle_courier(2), idle_courier(2), _queue()), 14, False)
    assert outcomes[key] == pytest.approx((1 - p) ** 14 / 5, rel=1e-12)
    # With xi_1, tau = max(1, floor(5 * 0.117 + 0.5)) = 1: delivered at minute 1, and an
    # arrival in that minute joins the empty queue.
    for c in range(3):
        key = (encode_state(idle_courier(2), idle_courier(2), _queue(c)), 1, False)
        assert outcomes[key] == pytest.approx(p * q[c] / 5, rel=1e-12)


# --- Expected costs and discounted kernel --------------------------------------------------


@pytest.mark.parametrize("sigma", SIGMAS)
def test_expected_costs_and_durations(sigma):
    model = _model(sigma)
    kernel, mean_cost, mean_delta = average_cost_data(model)
    assert kernel.shape == (model.n_pairs, model.n_states)
    assert np.allclose(np.asarray(kernel.sum(axis=1)).ravel(), 1.0, rtol=0, atol=1e-12)
    assert mean_delta.min() >= 1.0 - 1e-12  # sum of probabilities equal to 1 up to rounding
    assert mean_cost.min() >= 0.0
    # C_bar = N Delta_bar + c_rej P(refusal).
    refusal = np.bincount(
        np.repeat(np.arange(model.n_pairs), np.diff(model.out_start)),
        weights=model.out_prob * model.out_refused,
        minlength=model.n_pairs,
    )
    expected = model.pair_n_orders * mean_delta + model.params.rejection_cost * refusal
    assert np.allclose(mean_cost, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sigma", SIGMAS)
def test_discounted_kernel_keeps_the_delta_next_state_dependence(sigma):
    model = _model(sigma)
    kernel, mean_cost, _ = average_cost_data(model)
    discounted_kernel, mean_cost_beta, mean_discount = discounted_data(model, BETA)
    assert np.allclose(np.asarray(discounted_kernel.sum(axis=1)).ravel(), mean_discount, atol=1e-14)
    assert (discounted_kernel - kernel).max() <= 1e-15  # M_beta <= P entrywise
    assert np.all(mean_discount < 1) and np.all(mean_cost_beta <= mean_cost + 1e-12)
    # The factorised kernel E[exp(-beta Delta)] P differs from M_beta (Delta and X' are
    # dependent): this is the forbidden shortcut of section 2.1.
    factorised = sparse.diags(mean_discount) @ kernel
    assert abs(discounted_kernel - factorised).max() > 1e-6


@pytest.mark.parametrize("beta", [1e-4, 1e-7])
def test_discounted_data_tends_to_the_undiscounted_data(beta):
    model = _model(1.0)
    kernel, mean_cost, _ = average_cost_data(model)
    discounted_kernel, mean_cost_beta, _ = discounted_data(model, beta)
    # 1 - exp(-beta d) <= beta d, and the expected durations are at most 14 minutes for a
    # fixed Delta and 1/lambda < 4 for a geometric one: margins of 50 beta and 200 beta.
    assert abs(discounted_kernel - kernel).max() < 50 * beta
    assert np.allclose(mean_cost_beta, mean_cost, rtol=200 * beta, atol=1e-9)


def test_discounted_data_rejects_a_non_positive_beta():
    with pytest.raises(ValueError, match="beta"):
        discounted_data(_model(0.0), 0.0)


def test_model_arrays_are_read_only():
    model = _model(0.0)
    with pytest.raises(ValueError, match="read-only"):
        model.out_prob[0] = 1.0
    assert model.local_index.shape == (N_STATES,)
