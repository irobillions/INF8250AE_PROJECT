"""Greedy action selection: the single rule shared by the learners and the exact solutions.

Rule (decision D26, docs/modelisation-figee.md section 1.4). Costs are minimised:

1. minimise Q(x, a) over the legal actions of x;
2. among the minimisers, take the action that assigns the most orders;
3. if a tie remains, take the smallest index in the canonical order of state.py.

Step 2 keeps a state that a learner never visited (all its Q values still equal) from
resolving to "defer", which is action 0 of every state.

An action is a minimiser when its cost is within atol of the minimum (anchored on the
minimum, so the set does not depend on the order of the actions). atol = 0 for the learners
(exact equality). An exact solver passes an absolute tolerance matched to its precision: at
least twice its sup-norm error, otherwise a true tie is not recognised.

With atol > 0 the selected action may cost up to atol more than the minimum: a target or a
Bellman equation always uses the minimum itself, never Q[x, greedy_action(...)].

The functions are compiled without cache=True: the numba cache is not invalidated when the
tables of state.py change, and a stale rule would no longer match the recorded git hash.

Frozen model: docs/modelisation-figee.md is authoritative.
"""

import numpy as np
from numba import njit

from env.state import MAX_ACTIONS, N_ACTIONS, N_ASSIGNED, N_STATES


@njit
def greedy_action(q_values: np.ndarray, state: int, atol: float = 0.0) -> int:
    """Return the greedy action of a state for the given action costs.

    Parameters
    ----------
    q_values : numpy.ndarray
        Costs Q(state, a) of the actions of this state, shape (MAX_ACTIONS,). Only the legal
        entries (a < N_ACTIONS[state]) are read, whatever the padding holds.
    state : int
        State index, in 0..N_STATES-1.
    atol : float
        Absolute tolerance, finite and >= 0: an action is a minimiser if its cost is within
        atol of the minimum.

    Returns
    -------
    int
        Index of the selected action, in 0..N_ACTIONS[state]-1.
    """
    assert 0 <= atol < np.inf, "atol must be finite and non-negative"
    assert 0 <= state < N_STATES, "state index out of range"
    assert q_values.shape[0] == MAX_ACTIONS, "q_values must have MAX_ACTIONS entries"
    n_actions = N_ACTIONS[state]
    q_min = np.inf
    for action in range(n_actions):
        # A NaN would be skipped in silence by the comparisons below.
        assert not np.isnan(q_values[action]), "a legal Q value is NaN"
        q_min = min(q_min, q_values[action])

    best_action = 0
    most_assigned = -1
    for action in range(n_actions):
        # Strict comparison on the number of assignments: the smallest index wins a tie.
        if q_values[action] <= q_min + atol and N_ASSIGNED[state, action] > most_assigned:
            best_action = action
            most_assigned = N_ASSIGNED[state, action]
    return best_action


@njit
def greedy_policy(q: np.ndarray, atol: float = 0.0) -> np.ndarray:
    """Return the greedy action of every state of the bound.

    Parameters
    ----------
    q : numpy.ndarray
        Action costs, shape (N_STATES, MAX_ACTIONS).
    atol : float
        Absolute tolerance on ties, see greedy_action.

    Returns
    -------
    numpy.ndarray
        Selected action index of each state, shape (N_STATES,), integer.
    """
    assert q.shape == (N_STATES, MAX_ACTIONS), "q must have shape (N_STATES, MAX_ACTIONS)"
    policy = np.empty(N_STATES, dtype=np.int64)
    for state in range(N_STATES):
        policy[state] = greedy_action(q[state], state, atol)
    return policy
