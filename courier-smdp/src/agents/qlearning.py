"""Tabular Q-learning for criteria (i) and (ii), and the parts shared by the three learners.

Shared (section 3, RL-rule section 5): one continuing trajectory of n_transitions from x_0
on the common exogenous streams (D27); epsilon-greedy exploration with
epsilon_t = max(0.05, 1 - t / (0.5 B)), drawn from the common exploration arrays
explore_u (epsilon test) and explore_v (uniform legal action), both consumed at every
transition (D28); greedy rule of D26 with atol = 0; step size
alpha = 1 / (1 + n(x, a))**kappa with n counted after the increment; Q0 = 0 (D40).
Targets (costs minimised):
- (i)  C + gamma * min_a' Q(x', a')
- (ii) C_beta + exp(-beta * Delta) * min_a' Q(x', a')   (Bradtke & Duff, 1994)
The greedy policy is recorded at n_checkpoints evenly spaced points, with the visit
counts for the global and decision coverage.

Q tables are indexed by the global state index, shape (N_STATES, MAX_ACTIONS); only the
legal actions of a state are read or written.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.1 and 3).
"""

import math

import numpy as np
from numba import njit

from env.greedy import greedy_action, greedy_policy
from env.simulator import initial_hidden, step
from env.state import INITIAL_STATE, MAX_ACTIONS, N_ACTIONS, N_STATES
from env.transition import discounted_cost, transition_cost

EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_FRACTION = 0.5  # epsilon reaches its floor after 0.5 B transitions
Q_INITIAL = 0.0  # D40 (config: learning.q_initial), all three learners
PER_DECISION = 1  # criterion (i)
PHYSICAL_TIME = 2  # criterion (ii)


@njit
def epsilon(t: int, n_transitions: int) -> float:
    """Exploration rate of transition t: max(0.05, 1 - t / (0.5 B))."""
    return max(EPSILON_END, EPSILON_START - t / (EPSILON_DECAY_FRACTION * n_transitions))


@njit
def min_legal(q_row: np.ndarray, state: int) -> float:
    """min over the legal actions of a state of Q(state, a)."""
    value = q_row[0]
    for action in range(1, N_ACTIONS[state]):
        value = min(value, q_row[action])
    return value


@njit
def choose_action(
    q_row: np.ndarray, state: int, t: int, n_transitions: int, explore_u, explore_v
) -> int:
    """Epsilon-greedy action of transition t from the common exploration draws (D28)."""
    if explore_u[t] < epsilon(t, n_transitions):
        return int(explore_v[t] * N_ACTIONS[state])
    return greedy_action(q_row, state, 0.0)


@njit
def checkpoint_index(t: int, n_transitions: int, n_checkpoints: int) -> int:
    """Index k if transition t is the last one before checkpoint k, else -1."""
    for k in range(n_checkpoints):
        if t + 1 == (k + 1) * n_transitions // n_checkpoints:
            return k
    return -1


@njit
def qlearning_from(
    q: np.ndarray,
    criterion: int,
    gamma: float,
    beta_per_min: float,
    kappa: float,
    rejection_cost: float,
    n_transitions: int,
    n_checkpoints: int,
    gaps: np.ndarray,
    classes: np.ndarray,
    xis: np.ndarray,
    explore_u: np.ndarray,
    explore_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run tabular Q-learning for criterion (i) or (ii) on one seed from a given Q.

    The main experiments call run_qlearning (Q0 = 0, D40); a non-zero start is reserved to
    the numerical diagnostics (Q0 = Q*, investigation A1) and to the optional sensitivity
    analysis of P8.

    Parameters
    ----------
    q : numpy.ndarray
        Initial Q table, shape (N_STATES, MAX_ACTIONS), updated in place.
    criterion : int
        PER_DECISION for (i), PHYSICAL_TIME for (ii).
    gamma : float
        Per-decision discount factor of (i) (calibrated, D19); unused by (ii).
    beta_per_min : float
        beta = 1/H of (ii); unused by (i).
    kappa : float
        Step-size exponent, in (0.5, 1].
    rejection_cost : float
        c_rej.
    n_transitions, n_checkpoints : int
        Budget B and number of evaluation checkpoints.
    gaps, classes, xis : numpy.ndarray
        Exogenous streams of the seed (env.simulator.make_streams).
    explore_u, explore_v : numpy.ndarray
        Exploration draws of the seed (env.simulator.make_exploration_draws).

    Returns
    -------
    q : numpy.ndarray
        Learned Q table, shape (N_STATES, MAX_ACTIONS).
    visits : numpy.ndarray
        n(x, a), shape (N_STATES, MAX_ACTIONS).
    policies : numpy.ndarray
        Greedy policy at each checkpoint, shape (n_checkpoints, N_STATES).
    """
    assert criterion in (PER_DECISION, PHYSICAL_TIME), "unknown criterion"
    assert criterion == PHYSICAL_TIME or 0 < gamma < 1, "gamma must be in (0, 1)"
    assert criterion == PER_DECISION or beta_per_min > 0, "beta must be positive"
    assert 1 <= n_checkpoints <= n_transitions, "need 1 <= n_checkpoints <= n_transitions"
    assert 0.5 < kappa <= 1.0, "kappa must be in (0.5, 1]"
    assert len(explore_u) >= n_transitions and len(explore_v) >= n_transitions
    assert q.shape == (N_STATES, MAX_ACTIONS), "Q table of the wrong shape"
    visits = np.zeros((N_STATES, MAX_ACTIONS), dtype=np.int64)
    policies = np.empty((n_checkpoints, N_STATES), dtype=np.int64)
    hidden = initial_hidden(gaps)
    state = INITIAL_STATE
    for t in range(n_transitions):
        action = choose_action(q[state], state, t, n_transitions, explore_u, explore_v)
        next_state, delta, n_orders, refused = step(state, action, hidden, gaps, classes, xis)
        visits[state, action] += 1
        alpha = 1.0 / (1.0 + visits[state, action]) ** kappa
        future = min_legal(q[next_state], next_state)
        if criterion == PER_DECISION:
            target = transition_cost(n_orders, delta, refused, rejection_cost) + gamma * future
        else:
            target = (
                discounted_cost(n_orders, delta, refused, rejection_cost, beta_per_min)
                + math.exp(-beta_per_min * delta) * future
            )
        q[state, action] += alpha * (target - q[state, action])
        k = checkpoint_index(t, n_transitions, n_checkpoints)
        if k >= 0:
            policies[k] = greedy_policy(q, 0.0)
        state = next_state
    return q, visits, policies


@njit
def run_qlearning(
    criterion: int,
    gamma: float,
    beta_per_min: float,
    kappa: float,
    rejection_cost: float,
    n_transitions: int,
    n_checkpoints: int,
    gaps: np.ndarray,
    classes: np.ndarray,
    xis: np.ndarray,
    explore_u: np.ndarray,
    explore_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run tabular Q-learning for criterion (i) or (ii) from Q0 = 0 (D40).

    Same parameters and returns as qlearning_from, without the initial Q table.
    """
    q = np.full((N_STATES, MAX_ACTIONS), Q_INITIAL)
    return qlearning_from(
        q, criterion, gamma, beta_per_min, kappa, rejection_cost, n_transitions,
        n_checkpoints, gaps, classes, xis, explore_u, explore_v,
    )  # fmt: skip
