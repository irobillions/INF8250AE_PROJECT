"""Unit tests of the learners: exploration, checkpoints, conservation law, exact replay."""

import math

import numpy as np
import pytest
import yaml

from agents.diff_q import G_BAR_INITIAL, run_diff_q
from agents.qlearning import (
    EPSILON_DECAY_FRACTION,
    EPSILON_END,
    EPSILON_START,
    PER_DECISION,
    PHYSICAL_TIME,
    Q_INITIAL,
    checkpoint_index,
    choose_action,
    epsilon,
    min_legal,
    run_qlearning,
)
from env.params import load_params
from env.simulator import initial_hidden, make_exploration_draws, make_streams, step
from env.state import (
    INITIAL_STATE,
    MAX_ACTIONS,
    N_ACTIONS,
    N_ASSIGNED,
    N_STATES,
    QUEUE_INDEX,
    encode_state,
    idle_courier,
)
from scenarios import CONFIG

N = 20_000


def test_initial_values_match_the_configuration():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["learning"]
    assert (Q_INITIAL, G_BAR_INITIAL) == (config["q_initial"], config["g_bar_initial"]) == (0, 0)


def test_exploration_constants_match_the_configuration():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["learning"]["epsilon"]
    assert (
        config["start"],
        config["end"],
        config["decay_fraction"],
    ) == (EPSILON_START, EPSILON_END, EPSILON_DECAY_FRACTION)


def test_epsilon_schedule():
    assert epsilon(0, 1000) == 1.0
    assert epsilon(250, 1000) == pytest.approx(0.5)
    assert epsilon(500, 1000) == EPSILON_END
    assert epsilon(999, 1000) == EPSILON_END


def test_checkpoints_are_evenly_spaced():
    hits = [t for t in range(1000) if checkpoint_index(t, 1000, 20) >= 0]
    assert hits == [50 * (k + 1) - 1 for k in range(20)]
    assert checkpoint_index(999, 1000, 20) == 19


def test_exploration_uses_the_common_draws():
    state = encode_state(idle_courier(0), idle_courier(1), QUEUE_INDEX[0, 1, 1])
    n_actions = N_ACTIONS[state]
    q_row = np.zeros(7)
    q_row[3] = -1.0  # greedy action
    explore_u = np.array([0.0, 0.99, 0.0])
    explore_v = np.array([0.999, 0.0, 0.0])
    assert choose_action(q_row, state, 0, 10, explore_u, explore_v) == n_actions - 1  # explores
    assert choose_action(q_row, state, 1, 10, explore_u, explore_v) == 3  # epsilon < 0.99
    assert min_legal(q_row, state) == -1.0


@pytest.fixture(scope="module")
def short_run():
    params = load_params(CONFIG, sigma=1.0, rho=1.2)
    return params, make_streams(params, seed=3, n_arrivals=N + 1), make_exploration_draws(3, N)


def test_differential_q_conserves_g_bar_minus_eta_sum_q(short_run):
    params, streams, explore = short_run
    eta = 0.01
    q, visits, _, g_bar_trace, durations = run_diff_q(
        0.8, eta, params.rejection_cost, N, 4, *streams, *explore
    )
    assert g_bar_trace[-1] == pytest.approx(eta * q.sum(), rel=1e-9, abs=1e-9)
    assert visits.sum() == N
    assert np.all(durations[visits == 0] == 1.0)  # L0 = 1 where never visited
    assert np.all(durations[visits > 0] >= 1.0)  # empirical means of Delta >= 1


def test_learners_are_reproducible_and_count_every_transition(short_run):
    params, streams, explore = short_run
    first = run_qlearning(
        PER_DECISION, 0.9, 0.0, 0.8, params.rejection_cost, N, 4, *streams, *explore
    )
    second = run_qlearning(
        PER_DECISION, 0.9, 0.0, 0.8, params.rejection_cost, N, 4, *streams, *explore
    )
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)
    assert first[1].sum() == N


def test_invalid_hyperparameters_are_rejected(short_run):
    params, streams, explore = short_run
    with pytest.raises(AssertionError, match="kappa"):
        run_qlearning(PER_DECISION, 0.9, 0.0, 0.5, 30.0, 10, 1, *streams, *explore)
    with pytest.raises(AssertionError, match="criterion"):
        run_qlearning(3, 0.9, 0.0, 0.8, 30.0, 10, 1, *streams, *explore)
    with pytest.raises(AssertionError, match="gamma"):
        run_qlearning(PER_DECISION, 1.0, 0.0, 0.8, 30.0, 10, 1, *streams, *explore)
    with pytest.raises(AssertionError, match="checkpoints"):
        run_diff_q(0.8, 0.01, 30.0, 10, 20, *streams, *explore)
    with pytest.raises(AssertionError, match="eta"):
        run_diff_q(0.8, 0.0, 30.0, 10, 1, *streams, *explore)


def _reference_greedy(q_row, state):
    """D26 rewritten in plain Python: min Q, then most assignments, then smallest index."""
    legal = range(N_ACTIONS[state])
    q_min = min(q_row[a] for a in legal)
    ties = [a for a in legal if q_row[a] == q_min]
    most = max(N_ASSIGNED[state, a] for a in ties)
    return min(a for a in ties if N_ASSIGNED[state, a] == most)


def _reference_run(criterion, gamma, beta, kappa, eta, streams, explore, n):
    """Plain-Python rewrite of the three learners (section 3, RL-rule section 3)."""
    explore_u, explore_v = explore
    q = np.zeros((N_STATES, MAX_ACTIONS))
    visits = np.zeros((N_STATES, MAX_ACTIONS), dtype=np.int64)
    durations = np.ones((N_STATES, MAX_ACTIONS))
    g_bar = 0.0
    hidden = initial_hidden(streams[0])
    state = INITIAL_STATE
    for t in range(n):
        eps = max(0.05, 1.0 - t / (0.5 * n))
        if explore_u[t] < eps:
            action = int(explore_v[t] * N_ACTIONS[state])
        else:
            action = _reference_greedy(q[state], state)
        next_state, delta, n_orders, refused = step(state, action, hidden, *streams)
        visits[state, action] += 1
        count = visits[state, action]
        alpha = (1.0 + count) ** -kappa
        future = min(q[next_state, a] for a in range(N_ACTIONS[next_state]))
        cost = n_orders * delta + 30.0 * refused
        if criterion == "iii":
            l_old = durations[state, action]
            td = cost - l_old * g_bar + future - q[state, action]
            q[state, action] += alpha * td / l_old
            g_bar += eta * alpha * td / l_old
            durations[state, action] = l_old + (delta - l_old) / count
        else:
            if criterion == "i":
                target = cost + gamma * future
            else:
                discount = math.exp(-beta * delta)
                target = n_orders * (1 - discount) / beta + discount * 30.0 * refused
                target += discount * future
            q[state, action] += alpha * (target - q[state, action])
        state = next_state
    return q, visits, g_bar, durations


@pytest.mark.parametrize("criterion", ["i", "ii", "iii"])
def test_learners_match_a_plain_python_rewrite(short_run, criterion):
    """Exact replay: catches the order of the updates, alpha, L0 and the greedy rule."""
    params, streams, explore = short_run
    n, gamma, beta, kappa, eta = 3_000, 0.9, 0.05, 0.7, 0.01
    q_ref, visits_ref, g_bar_ref, durations_ref = _reference_run(
        criterion, gamma, beta, kappa, eta, streams, explore, n
    )
    if criterion == "iii":
        q, visits, _, g_bar_trace, durations = run_diff_q(
            kappa, eta, params.rejection_cost, n, 1, *streams, *explore
        )
        assert g_bar_trace[-1] == pytest.approx(g_bar_ref, rel=0, abs=1e-12)
        assert np.allclose(durations, durations_ref, rtol=0, atol=1e-12)
    else:
        code = PER_DECISION if criterion == "i" else PHYSICAL_TIME
        q, visits, _ = run_qlearning(
            code, gamma, beta, kappa, params.rejection_cost, n, 1, *streams, *explore
        )
    assert np.array_equal(visits, visits_ref)
    assert np.allclose(q, q_ref, rtol=0, atol=1e-12)
