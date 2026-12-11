"""Inter-option Differential Q-learning for criterion (iii), written for costs.

Eqs. (6)-(9) of Wan, Naik & Sutton (NeurIPS 2021). Order matters: delta and both updates use
the OLD duration estimate L_n; L is updated last (empirical mean, L0 = 1):
    n(x,a) += 1
    alpha   = 1 / (1 + n(x,a))**kappa
    l_old   = L(x,a)
    delta   = C - l_old * g_bar + min_a' Q(x', a') - Q(x, a)
    Q(x,a) += alpha * delta / l_old
    g_bar  += eta * alpha * delta / l_old
    L(x,a)  = l_old + (Delta - l_old) / n(x,a)
Never use the sampled Delta instead of L in delta or as divisor (rejected version, eqs. 3-5).
The coupled updates conserve g_bar - eta * sum(Q): keep eta small (grid 0.001, 0.01, 0.1)
and never decouple the g_bar step from eta * alpha.

Exploration, step sizes, streams and checkpoints are shared with agents.qlearning.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.1 and 3).
"""

import numpy as np
from numba import njit

from agents.qlearning import Q_INITIAL, checkpoint_index, choose_action, min_legal
from env.greedy import greedy_policy
from env.simulator import initial_hidden, step
from env.state import INITIAL_STATE, MAX_ACTIONS, N_STATES
from env.transition import transition_cost

L_INITIAL = 1.0
G_BAR_INITIAL = 0.0  # D40 (config: learning.g_bar_initial)


@njit
def run_diff_q(
    kappa: float,
    eta: float,
    rejection_cost: float,
    n_transitions: int,
    n_checkpoints: int,
    gaps: np.ndarray,
    classes: np.ndarray,
    xis: np.ndarray,
    explore_u: np.ndarray,
    explore_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Inter-option Differential Q-learning (criterion (iii)) on one seed.

    Parameters
    ----------
    kappa : float
        Step-size exponent, in (0.5, 1].
    eta : float
        Relative step size of g_bar, > 0.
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
        Learned differential Q table, shape (N_STATES, MAX_ACTIONS).
    visits : numpy.ndarray
        n(x, a), shape (N_STATES, MAX_ACTIONS).
    policies : numpy.ndarray
        Greedy policy at each checkpoint, shape (n_checkpoints, N_STATES).
    g_bar_trace : numpy.ndarray
        g_bar at each checkpoint, shape (n_checkpoints,).
    durations : numpy.ndarray
        L(x, a), learned mean durations, shape (N_STATES, MAX_ACTIONS).
    """
    assert 0.5 < kappa <= 1.0, "kappa must be in (0.5, 1]"
    assert eta > 0, "eta must be positive"
    assert 1 <= n_checkpoints <= n_transitions, "need 1 <= n_checkpoints <= n_transitions"
    assert len(explore_u) >= n_transitions and len(explore_v) >= n_transitions
    q = np.full((N_STATES, MAX_ACTIONS), Q_INITIAL)
    durations = np.full((N_STATES, MAX_ACTIONS), L_INITIAL)
    visits = np.zeros((N_STATES, MAX_ACTIONS), dtype=np.int64)
    policies = np.empty((n_checkpoints, N_STATES), dtype=np.int64)
    g_bar_trace = np.empty(n_checkpoints)
    g_bar = G_BAR_INITIAL
    hidden = initial_hidden(gaps)
    state = INITIAL_STATE
    for t in range(n_transitions):
        action = choose_action(q[state], state, t, n_transitions, explore_u, explore_v)
        next_state, delta, n_orders, refused = step(state, action, hidden, gaps, classes, xis)
        visits[state, action] += 1
        n = visits[state, action]
        alpha = 1.0 / (1.0 + n) ** kappa
        l_old = durations[state, action]
        cost = transition_cost(n_orders, delta, refused, rejection_cost)
        td = cost - l_old * g_bar + min_legal(q[next_state], next_state) - q[state, action]
        q[state, action] += alpha * td / l_old
        g_bar += eta * alpha * td / l_old
        durations[state, action] = l_old + (delta - l_old) / n  # eq. 8, last
        k = checkpoint_index(t, n_transitions, n_checkpoints)
        if k >= 0:
            policies[k] = greedy_policy(q, 0.0)
            g_bar_trace[k] = g_bar
        state = next_state
    return q, visits, policies, g_bar_trace, durations
