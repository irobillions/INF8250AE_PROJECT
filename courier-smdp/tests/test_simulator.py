"""Simulator: common exogenous streams (decision D27) and the hidden queue.

T1 (exact kernel = simulator) is a separate test, written with exact_model.py.
"""

from pathlib import Path

import numpy as np
import pytest

from env.greedy import greedy_policy
from env.params import load_params
from env.simulator import (
    EMPTY_SLOT,
    HIDDEN_SIZE,
    NEXT_ARRIVAL,
    RESIDUAL_MIN,
    initial_hidden,
    make_exploration_draws,
    make_streams,
    run_policy,
    step,
)
from env.state import (
    INITIAL_STATE,
    MAX_ACTIONS,
    N_ACTIONS,
    N_STATES,
    QUEUE_INDEX,
    busy_courier,
    encode_state,
    idle_courier,
)

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"
DEFER = 0
LATE = 50  # a gap longer than any trip


def _streams(gaps, classes, xis):
    """Hand-made streams, typed as make_streams returns them."""
    return (
        np.array(gaps, dtype=np.int64),
        np.array(classes, dtype=np.int64),
        np.array(xis, dtype=np.float64),
    )


def _hidden(queue, next_arrival, residual_min):
    hidden = np.full(HIDDEN_SIZE, EMPTY_SLOT, dtype=np.int64)
    hidden[: len(queue)] = queue
    hidden[NEXT_ARRIVAL] = next_arrival
    hidden[RESIDUAL_MIN] = residual_min
    return hidden


def _queue(*orders):
    return QUEUE_INDEX[tuple(orders.count(d) for d in range(3))]


# --- Streams -------------------------------------------------------------------------------


def test_streams_have_the_scenario_laws():
    params = load_params(CONFIG, sigma=1.0, rho=1.2)
    n = 200_000
    gaps, classes, xis = make_streams(params, seed=0, n_arrivals=n)
    assert gaps.shape == classes.shape == xis.shape == (n,)
    assert gaps.dtype == classes.dtype == np.int64
    assert gaps.min() >= 1  # geometric on {1, 2, ...}: at most one arrival per minute
    # Mean gap 1 / lambda, within 5 standard errors (variance of the gap: (1 - p) / p^2).
    p = params.arrival_prob
    assert abs(gaps.mean() - 1 / p) < 5 * np.sqrt((1 - p) / p**2 / n)
    for d, prob in enumerate(params.distance_probs):
        assert abs(np.mean(classes == d) - prob) < 5 * np.sqrt(prob * (1 - prob) / n)
    assert set(np.unique(xis)) == set(params.xi_values)
    for xi in params.xi_values:
        assert abs(np.mean(xis == xi) - 0.2) < 5 * np.sqrt(0.2 * 0.8 / n)


def test_streams_are_reproducible_and_prefix_stable():
    params = load_params(CONFIG, sigma=0.5, rho=0.8)
    short = make_streams(params, seed=3, n_arrivals=100)
    long = make_streams(params, seed=3, n_arrivals=1000)
    other = make_streams(params, seed=4, n_arrivals=100)
    for a, b, c in zip(short, long, other, strict=True):
        assert np.array_equal(a, b[:100])  # the budget does not change the first arrivals
        assert not np.array_equal(a, c)


def test_streams_of_seed_0_are_pinned():
    # Detects a change of seeding (for example seed + i instead of SeedSequence children) or
    # of the numpy Generator streams, which NEP 19 does not guarantee across versions.
    gaps, classes, xis = make_streams(load_params(CONFIG, sigma=1.0, rho=1.2), 0, 5)
    assert gaps.tolist() == [3, 1, 2, 1, 1]
    assert classes.tolist() == [2, 1, 2, 1, 2]
    assert np.allclose(xis, [1.118585, 2.882174, 0.580732, 0.117012, 2.882174], atol=1e-6)


def test_streams_reject_an_empty_length():
    params = load_params(CONFIG, sigma=0.0, rho=0.5)
    with pytest.raises(ValueError, match="n_arrivals"):
        make_streams(params, seed=0, n_arrivals=0)
    with pytest.raises(ValueError, match="n_transitions"):
        make_exploration_draws(seed=0, n_transitions=0)


def test_exploration_child_leaves_the_exogenous_streams_unchanged():
    # D28: the streams of spawn(4)[0:3] are those of spawn(3); the pinned values of seed 0
    # (test above) were computed with spawn(3).
    children_3 = np.random.SeedSequence(5).spawn(3)
    children_4 = np.random.SeedSequence(5).spawn(4)
    for old, new in zip(children_3, children_4[:3], strict=True):
        assert np.array_equal(
            np.random.default_rng(old).random(10), np.random.default_rng(new).random(10)
        )


def test_exploration_draws_are_reproducible_uniform_and_separate():
    explore_u, explore_v = make_exploration_draws(seed=2, n_transitions=100_000)
    assert explore_u.shape == explore_v.shape == (100_000,)
    assert min(explore_u.min(), explore_v.min()) >= 0
    assert max(explore_u.max(), explore_v.max()) < 1
    assert abs(explore_u.mean() - 0.5) < 5 * np.sqrt(1 / 12 / 100_000)
    assert abs(np.corrcoef(explore_u, explore_v)[0, 1]) < 5 / np.sqrt(100_000)
    again_u, again_v = make_exploration_draws(seed=2, n_transitions=100_000)
    assert np.array_equal(explore_u, again_u) and np.array_equal(explore_v, again_v)
    other_u, _ = make_exploration_draws(seed=3, n_transitions=100_000)
    assert not np.array_equal(explore_u, other_u)
    # Exploration draws do not reuse the bits of the exogenous streams.
    gaps_rng = np.random.default_rng(np.random.SeedSequence(2).spawn(4)[0])
    assert not np.array_equal(gaps_rng.random(10), explore_u[:10])


def test_initial_hidden_state():
    gaps, _, _ = _streams([4, 1], [0, 0], [1.0, 1.0])
    hidden = initial_hidden(gaps)
    assert hidden.tolist() == [EMPTY_SLOT, EMPTY_SLOT, 0, 4]


# --- Hand-made trajectories ----------------------------------------------------------------


def test_refused_order_consumes_its_triple():
    gaps, classes, xis = _streams([2, 3, 1, 4, 7], [1, 2, 0, 1, 2], [1.0] * 5)
    hidden = initial_hidden(gaps)
    state = INITIAL_STATE
    outcomes = []
    for _ in range(4):  # always defer: the queue fills, then the next arrivals are refused
        state, delta, n_orders, refused = step(state, DEFER, hidden, gaps, classes, xis)
        outcomes.append((delta, n_orders, refused))
    assert outcomes == [(2, 0, False), (3, 1, False), (1, 2, True), (4, 2, True)]
    assert hidden.tolist() == [0, 1, 4, 7]  # orders 0 and 1 wait; arrivals 2 and 3 consumed
    assert state == encode_state(idle_courier(0), idle_courier(0), _queue(1, 2))


def test_oldest_order_of_a_class_leaves_first():
    # Two orders towards class 2: the older has xi = 2.0, the newer xi = 0.5.
    gaps, classes, xis = _streams([1, 1, LATE], [2, 2, 0], [2.0, 0.5, 1.0])
    state = encode_state(idle_courier(0), idle_courier(0), _queue(2, 2))
    hidden = _hidden([0, 1], next_arrival=2, residual_min=LATE)
    single = 1  # (2, -): one order to the courier of rank 1
    next_state, delta, _, _ = step(state, single, hidden, gaps, classes, xis)
    # tau0 = 1 + 0 + 2 = 3; with the older order tau = floor(6.5) = 6 (the newer would give 2).
    assert delta == 6
    assert next_state == encode_state(idle_courier(0), idle_courier(2), _queue(2))
    assert hidden.tolist() == [1, EMPTY_SLOT, 2, LATE - 6]


def test_double_assignment_of_one_class_gives_the_oldest_to_rank_1():
    gaps, classes, xis = _streams([1, 1, LATE], [2, 2, 0], [2.0, 0.5, 1.0])
    state = encode_state(idle_courier(0), idle_courier(1), _queue(2, 2))
    hidden = _hidden([0, 1], next_arrival=2, residual_min=LATE)
    double = N_ACTIONS[state] - 1  # (2, 2)
    next_state, delta, n_orders, _ = step(state, double, hidden, gaps, classes, xis)
    # Rank 1 (idle at 0): tau0 = 3, xi = 2.0 -> 6. Rank 2 (idle at 1): tau0 = 4, xi = 0.5 -> 2.
    assert (delta, n_orders) == (2, 2)
    assert next_state == encode_state(idle_courier(2), busy_courier(2, 4), _queue())
    assert hidden.tolist() == [EMPTY_SLOT, EMPTY_SLOT, 2, LATE - 2]


def test_residual_delay_is_kept_when_a_delivery_ends_first():
    gaps, classes, xis = _streams([1, 5, 3], [1, 0, 2], [1.0] * 3)
    state = encode_state(busy_courier(1, 2), idle_courier(0), _queue(1))
    hidden = _hidden([0], next_arrival=1, residual_min=5)
    next_state, delta, _, refused = step(state, DEFER, hidden, gaps, classes, xis)
    assert (delta, refused) == (2, False)
    assert next_state == encode_state(idle_courier(0), idle_courier(1), _queue(1))
    assert hidden.tolist() == [0, EMPTY_SLOT, 1, 3]


def test_hidden_queue_must_match_the_observed_queue():
    gaps, classes, xis = _streams([1, LATE, LATE], [1, 2, 0], [1.0] * 3)
    state = encode_state(idle_courier(0), idle_courier(0), _queue(1))
    hidden = _hidden([], next_arrival=1, residual_min=LATE)  # order 0 missing
    with pytest.raises(AssertionError, match="not in the hidden queue"):
        step(state, 1, hidden, gaps, classes, xis)
    hidden = _hidden([], next_arrival=1, residual_min=1)
    with pytest.raises(AssertionError, match="hidden queue mismatch"):
        step(state, DEFER, hidden, gaps, classes, xis)


def test_streams_exhausted_is_an_error():
    # Always defer: every transition ends with an arrival. Two values allow one transition
    # (B + 1 values for B transitions); the second must fail before reading past the end.
    gaps, classes, xis = _streams([1, 1], [0, 0], [1.0, 1.0])
    defer_everywhere = np.zeros(N_STATES, dtype=np.int64)
    run_policy(defer_everywhere, 1, gaps, classes, xis)
    with pytest.raises(AssertionError, match="exhausted"):
        run_policy(defer_everywhere, 2, gaps, classes, xis)


@pytest.mark.parametrize("action", [-1, 1, 7])
def test_illegal_action_is_rejected_before_the_hidden_queue_changes(action):
    gaps, classes, xis = _streams([1, LATE, LATE], [1, 2, 0], [1.0] * 3)
    state = encode_state(idle_courier(0), busy_courier(0, 3), _queue(1))  # 2 legal actions
    hidden = _hidden([0], next_arrival=1, residual_min=LATE)
    if action == 1:
        action = N_ACTIONS[state]
    with pytest.raises(AssertionError, match="illegal action"):
        step(state, action, hidden, gaps, classes, xis)
    assert hidden.tolist() == [0, EMPTY_SLOT, 1, LATE]


def test_hidden_queue_must_be_oldest_first():
    gaps, classes, xis = _streams([1, 1, LATE, LATE], [1, 2, 0, 0], [1.0] * 4)
    state = encode_state(idle_courier(0), idle_courier(0), _queue(1, 2))
    hidden = _hidden([1, 0], next_arrival=2, residual_min=LATE)
    with pytest.raises(AssertionError, match="hidden queue mismatch"):
        step(state, DEFER, hidden, gaps, classes, xis)


# --- Common streams across policies --------------------------------------------------------


def _arrival_log(policy, n_transitions, gaps, classes, xis):
    """Absolute minute of every arrival seen by a policy, and the class of the order."""
    hidden = initial_hidden(gaps)
    state, clock, log = INITIAL_STATE, 0, []
    for _ in range(n_transitions):
        arrival = hidden[NEXT_ARRIVAL]
        state, delta, _, _ = step(state, policy[state], hidden, gaps, classes, xis)
        clock += delta
        if hidden[NEXT_ARRIVAL] == arrival + 1:
            log.append((int(arrival), clock, int(classes[arrival])))
    return log


def test_two_policies_see_the_same_arrivals():
    params = load_params(CONFIG, sigma=1.0, rho=1.2)
    n_transitions = 20_000
    gaps, classes, xis = make_streams(params, seed=0, n_arrivals=n_transitions + 1)
    maximal = greedy_policy(np.zeros((N_STATES, MAX_ACTIONS)))
    random_legal = np.random.default_rng(7).integers(0, N_ACTIONS)
    assert np.any(maximal != random_legal)
    logs = [_arrival_log(p, n_transitions, gaps, classes, xis) for p in (maximal, random_legal)]
    arrival_minutes = np.cumsum(gaps)
    for log in logs:
        assert [k for k, _, _ in log] == list(range(len(log)))  # one arrival at a time, in order
        assert [minute for _, minute, _ in log] == arrival_minutes[: len(log)].tolist()
    common = min(len(log) for log in logs)
    assert common > n_transitions // 3
    assert logs[0][:common] == logs[1][:common]


def test_run_policy_is_reproducible_and_matches_step():
    params = load_params(CONFIG, sigma=0.5, rho=1.0)
    n_transitions = 5_000
    streams = make_streams(params, seed=11, n_arrivals=n_transitions + 1)
    policy = greedy_policy(np.zeros((N_STATES, MAX_ACTIONS)))
    first = run_policy(policy, n_transitions, *streams)
    second = run_policy(policy, n_transitions, *streams)
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)
    states, deltas, n_orders, refused = first
    assert states[0] == INITIAL_STATE
    assert deltas.min() >= 1
    hidden = initial_hidden(streams[0])
    for n in range(200):  # the compiled loop and step() called from Python agree
        assert step(states[n], policy[states[n]], hidden, *streams) == (
            states[n + 1],
            deltas[n],
            n_orders[n],
            refused[n],
        )
