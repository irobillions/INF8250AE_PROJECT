"""Non-RL baselines (FIFO is undefined because the queue is unordered).

All three assign immediately the maximal number of orders (never defer when an assignment
is possible). A matching is described by its pairs (class of the idle courier, class of
the order); the courier's distance to the restaurant is its class d, and
tau0 = 1 + d_courier + d_order.

- B1 (reference policy, used to calibrate gamma): the idle courier closest to the
  restaurant takes the order with the closest destination (idle couriers and waiting
  orders sorted by class and paired in order); ties by canonical order.
- B2: uniformly random among the maximal actions (stochastic policy, evaluated exactly).
  Uniform over the deduplicated actions of env.state, so identical matchings count once.
- B3: balanced matching: among maximal actions, minimise max tau0 (the closest courier
  takes the farthest order); ties by canonical order. Minimising sum tau0 would be
  identical to B1 because tau0 is additive; B3 differs from B1 only on double assignments.

Policies are returned for every state of the bound (global indices); restrict them to
S_att with model.states.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.2 and 4).
"""

import numpy as np

from env.params import PICKUP_MIN
from env.state import (
    ACTION_ORDERS,
    COURIER_CLASS,
    COURIER_IS_IDLE,
    N_ACTIONS,
    N_ASSIGNED,
    N_STATES,
    QUEUE_COUNTS,
    decode_state,
)


def _matching(state: int, action: int) -> list[tuple[int, int]]:
    """Sorted pairs (courier class, order class) assigned by an action."""
    couriers = decode_state(state)[:2]
    pairs = []
    for rank in range(2):
        order = ACTION_ORDERS[state, action, rank]
        if order >= 0:
            pairs.append((int(COURIER_CLASS[couriers[rank]]), int(order)))
    return sorted(pairs)


def _maximal_actions(state: int) -> np.ndarray:
    legal = np.arange(N_ACTIONS[state])
    return legal[N_ASSIGNED[state, legal] == N_ASSIGNED[state, legal].max()]


def _b1_target(state: int) -> list[tuple[int, int]]:
    """B1 matching: idle couriers and waiting orders sorted by class, paired in order."""
    courier_1, courier_2, queue = decode_state(state)
    idle = sorted(int(COURIER_CLASS[c]) for c in (courier_1, courier_2) if COURIER_IS_IDLE[c])
    orders = sorted(d for d in range(3) for _ in range(QUEUE_COUNTS[queue, d]))
    return sorted(zip(idle, orders, strict=False))


def b1_policy() -> np.ndarray:
    """Return B1, the reference policy, as an action index per state, shape (N_STATES,)."""
    policy = np.zeros(N_STATES, dtype=np.int64)
    for state in range(N_STATES):
        target = _b1_target(state)
        matches = [a for a in _maximal_actions(state) if _matching(state, a) == target]
        assert matches, "B1 matching not among the legal actions"
        policy[state] = matches[0]  # canonical order
    return policy


def b2_policy() -> np.ndarray:
    """Return B2 as action probabilities, shape (N_STATES, MAX_ACTIONS), uniform on maximal."""
    probs = np.zeros(ACTION_ORDERS.shape[:2])
    for state in range(N_STATES):
        maximal = _maximal_actions(state)
        probs[state, maximal] = 1.0 / len(maximal)
    return probs


def b3_policy() -> np.ndarray:
    """Return B3 as an action index per state, shape (N_STATES,): min max tau0 on maximal."""
    policy = np.zeros(N_STATES, dtype=np.int64)
    for state in range(N_STATES):
        maximal = _maximal_actions(state)
        longest = [
            max((PICKUP_MIN + d_c + d_o for d_c, d_o in _matching(state, a)), default=0)
            for a in maximal
        ]
        policy[state] = maximal[int(np.argmin(longest))]  # first minimum: canonical order
    return policy


def local_policy(policy: np.ndarray, states: np.ndarray, pair_start: np.ndarray) -> np.ndarray:
    """Restrict a global policy to the states of an exact model (local indices).

    Parameters
    ----------
    policy : numpy.ndarray
        Action per state, shape (N_STATES,), or action probabilities, shape
        (N_STATES, MAX_ACTIONS).
    states : numpy.ndarray
        Global index of each local state (ExactModel.states).
    pair_start : numpy.ndarray
        Pair offsets of the local states (ExactModel.pair_start).

    Returns
    -------
    numpy.ndarray
        Local actions, shape (n_states,), or probabilities per pair, shape (n_pairs,), as
        expected by solvers.policy_evaluation.
    """
    if policy.ndim == 1:
        return policy[states]
    n_actions = np.diff(pair_start)
    actions = np.arange(pair_start[-1]) - np.repeat(pair_start[:-1], n_actions)
    return policy[np.repeat(states, n_actions), actions]
