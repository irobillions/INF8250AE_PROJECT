"""Trajectory simulator with common exogenous streams (decision D27).

Per seed, three independent streams are generated once, indexed by the arrival number k:

- gaps[k]: minutes between arrival k-1 and arrival k (geometric on {1, 2, ...} with
  parameter lambda: an exact reparametrisation of Bernoulli arrivals per minute), so
  arrival k happens at the absolute minute gaps[0] + ... + gaps[k] whatever the policy;
- classes[k]: destination distance class of order k;
- xis[k]: trip-time factor of order k, attached at its arrival and revealed only when the
  order is assigned.

A refused order still consumes its triple, and the streams are indexed by arrivals, not
by assignments or acceptances: two policies run with the same seed see the same arrival
times, classes and factors. Each stream comes from its own child of
numpy.random.SeedSequence(seed), so its prefix does not depend on the requested length.

Children 0 to 2 of SeedSequence(seed) are the exogenous streams; child 3 gives the
exploration draws shared by the three learners (decision D28), indexed by transition.
Adding child 3 leaves children 0 to 2 unchanged.

The simulator keeps a hidden state next to the observed state: the arrival numbers of
the orders waiting in the queue (oldest first), the number of the next arrival and the
minutes until it. When the queue holds two orders of the same class, the oldest leaves
first (to the courier of rank 1 in a double assignment of the same class). The rule
never reads xi, so the revealed factor is uniform and independent of the observed past,
as in the exact model.

The dynamics is the single function env.transition.transition. Never run with python -O
or PYTHONOPTIMIZE: the assertions carry the checks of the model.

Frozen model: docs/modelisation-figee.md is authoritative (sections 1.2, 1.5, 3).
"""

import numpy as np
from numba import njit

from env.params import QUEUE_CAPACITY, Params
from env.state import (
    ACTION_ORDERS,
    INITIAL_STATE,
    N_ACTIONS,
    N_STATES,
    NO_ORDER,
    QUEUE_COUNTS,
    decode_state,
)
from env.transition import transition

N_SEED_CHILDREN = 4  # children of SeedSequence(seed): 0-2 exogenous streams, 3 exploration
EXPLORATION_CHILD = 3

# Layout of the hidden state, an int64 array mutated in place by step().
QUEUE_SLOTS = QUEUE_CAPACITY  # entries 0 and 1: arrival numbers in the queue, oldest first
NEXT_ARRIVAL = QUEUE_SLOTS  # number k of the next arrival
RESIDUAL_MIN = QUEUE_SLOTS + 1  # minutes from now until arrival k
HIDDEN_SIZE = QUEUE_SLOTS + 2
EMPTY_SLOT = -1
NO_XI = 1.0  # passed for a courier that receives no order: transition() does not read it


def make_streams(
    params: Params, seed: int, n_arrivals: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate the common exogenous streams of one seed.

    Parameters
    ----------
    params : Params
        Scenario parameters (arrival probability per minute, destination probabilities,
        values of xi).
    seed : int
        Seed of the run; the same seed gives the same streams for every learner.
    n_arrivals : int
        Length of the streams. A transition ends with at most one arrival, so B
        transitions need at most B + 1 values (the last one is the arrival still to come).

    Returns
    -------
    gaps : numpy.ndarray
        Minutes between consecutive arrivals, int64, >= 1, shape (n_arrivals,).
    classes : numpy.ndarray
        Destination class of each order, int64 in {0, 1, 2}, shape (n_arrivals,).
    xis : numpy.ndarray
        Trip-time factor of each order, float64, one of params.xi_values, shape
        (n_arrivals,).
    """
    if n_arrivals < 1:
        raise ValueError(f"n_arrivals must be positive, got {n_arrivals}")
    children = np.random.SeedSequence(seed).spawn(N_SEED_CHILDREN)
    gap_rng, class_rng, xi_rng = (np.random.default_rng(child) for child in children[:3])
    gaps = gap_rng.geometric(params.arrival_prob, size=n_arrivals).astype(np.int64)
    classes = class_rng.choice(len(params.distance_probs), size=n_arrivals, p=params.distance_probs)
    xi_index = xi_rng.integers(len(params.xi_values), size=n_arrivals)
    xis = np.asarray(params.xi_values, dtype=np.float64)[xi_index]
    assert gaps.min() >= 1, "the geometric support must start at 1"
    return gaps, classes.astype(np.int64), xis


def make_exploration_draws(seed: int, n_transitions: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate the exploration draws of one seed, shared by the three learners (D28).

    Parameters
    ----------
    seed : int
        Seed of the run, the same as for make_streams.
    n_transitions : int
        Budget B: one pair of draws per transition.

    Returns
    -------
    explore_u : numpy.ndarray
        Uniform draws on [0, 1) for the epsilon test of transition n, float64, shape
        (n_transitions,).
    explore_v : numpy.ndarray
        Uniform draws on [0, 1) for the choice of the exploratory action of transition n,
        float64, shape (n_transitions,). Both are consumed at every transition, whatever
        the outcome of the epsilon test, so that the learners stay aligned.
    """
    if n_transitions < 1:
        raise ValueError(f"n_transitions must be positive, got {n_transitions}")
    child = np.random.SeedSequence(seed).spawn(N_SEED_CHILDREN)[EXPLORATION_CHILD]
    draws = np.random.default_rng(child).random((2, n_transitions))
    return draws[0].copy(), draws[1].copy()


@njit
def initial_hidden(gaps: np.ndarray) -> np.ndarray:
    """Return the hidden state at x_0: empty queue, first arrival gaps[0] minutes away.

    Parameters
    ----------
    gaps : numpy.ndarray
        Gap stream of the seed (see make_streams).

    Returns
    -------
    numpy.ndarray
        Hidden state, int64, shape (HIDDEN_SIZE,).
    """
    hidden = np.full(HIDDEN_SIZE, EMPTY_SLOT, dtype=np.int64)
    hidden[NEXT_ARRIVAL] = 0
    hidden[RESIDUAL_MIN] = gaps[0]
    return hidden


@njit
def _take_oldest(hidden: np.ndarray, classes: np.ndarray, order_class: int) -> int:
    """Remove the oldest waiting order of a class from the queue and return its number."""
    for slot in range(QUEUE_SLOTS):
        order = hidden[slot]
        if order != EMPTY_SLOT and classes[order] == order_class:
            for later in range(slot, QUEUE_SLOTS - 1):  # keep the queue oldest first
                hidden[later] = hidden[later + 1]
            hidden[QUEUE_SLOTS - 1] = EMPTY_SLOT
            return order
    raise AssertionError("the assigned order is not in the hidden queue")


@njit
def _queue_matches(hidden: np.ndarray, classes: np.ndarray, queue: int) -> bool:
    """True if the hidden queue holds the classes of the observed queue, oldest first."""
    if hidden[0] != EMPTY_SLOT and hidden[1] != EMPTY_SLOT and hidden[0] > hidden[1]:
        return False
    if hidden[0] == EMPTY_SLOT and hidden[1] != EMPTY_SLOT:
        return False
    counts = np.zeros(QUEUE_COUNTS.shape[1], dtype=np.int64)
    for slot in range(QUEUE_SLOTS):
        if hidden[slot] != EMPTY_SLOT:
            counts[classes[hidden[slot]]] += 1
    return np.array_equal(counts, QUEUE_COUNTS[queue])


@njit
def step(
    state: int,
    action: int,
    hidden: np.ndarray,
    gaps: np.ndarray,
    classes: np.ndarray,
    xis: np.ndarray,
) -> tuple[int, int, int, bool]:
    """Simulate one transition: apply the action and advance to the next decision epoch.

    Parameters
    ----------
    state : int
        Observed state index.
    action : int
        Index of a legal action of this state.
    hidden : numpy.ndarray
        Hidden state consistent with the observed state; updated in place.
    gaps, classes, xis : numpy.ndarray
        Exogenous streams of the seed (see make_streams).

    Returns
    -------
    next_state : int
        Observed state index at the next epoch.
    delta_min : int
        Delta, duration of the transition in minutes.
    n_orders : int
        N, accepted orders not yet delivered during the transition.
    refused : bool
        True if the arrival that ends the transition was refused.
    """
    # Checked here, before the action indexes ACTION_ORDERS and changes the hidden queue.
    assert 0 <= state < N_STATES, "state index out of range"
    assert 0 <= action < N_ACTIONS[state], "illegal action"
    order_1 = ACTION_ORDERS[state, action, 0]
    order_2 = ACTION_ORDERS[state, action, 1]
    xi_1 = NO_XI if order_1 == NO_ORDER else xis[_take_oldest(hidden, classes, order_1)]
    xi_2 = NO_XI if order_2 == NO_ORDER else xis[_take_oldest(hidden, classes, order_2)]

    arrival = hidden[NEXT_ARRIVAL]
    next_state, delta_min, n_orders, refused = transition(
        state, action, xi_1, xi_2, hidden[RESIDUAL_MIN], classes[arrival]
    )
    if delta_min == hidden[RESIDUAL_MIN]:  # arrival k ends the transition
        if not refused:
            for slot in range(QUEUE_SLOTS):
                if hidden[slot] == EMPTY_SLOT:
                    hidden[slot] = arrival
                    break
        assert arrival + 1 < len(gaps), "exogenous streams exhausted"
        hidden[NEXT_ARRIVAL] = arrival + 1  # consumed even if refused
        hidden[RESIDUAL_MIN] = gaps[arrival + 1]
    else:
        hidden[RESIDUAL_MIN] -= delta_min
    # This check costs about a third of step() (~0.3 s per run of 2e6 transitions): kept.
    assert _queue_matches(hidden, classes, decode_state(next_state)[2]), "hidden queue mismatch"
    return next_state, delta_min, n_orders, refused


@njit
def run_policy(
    policy: np.ndarray,
    n_transitions: int,
    gaps: np.ndarray,
    classes: np.ndarray,
    xis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a stationary deterministic policy from x_0.

    Parameters
    ----------
    policy : numpy.ndarray
        Action index of every state of the bound, shape (N_STATES,).
    n_transitions : int
        Number of transitions to simulate.
    gaps, classes, xis : numpy.ndarray
        Exogenous streams of the seed (see make_streams), at least n_transitions + 1 long.

    Returns
    -------
    states : numpy.ndarray
        Observed states x_0, ..., x_n, int64, shape (n_transitions + 1,).
    deltas : numpy.ndarray
        Delta of each transition in minutes, int64, shape (n_transitions,).
    n_orders : numpy.ndarray
        N during each transition, int64, shape (n_transitions,).
    refused : numpy.ndarray
        Refusal at the end of each transition, bool, shape (n_transitions,).
    """
    assert policy.shape[0] == N_STATES, "policy must have one action per state of the bound"
    states = np.empty(n_transitions + 1, dtype=np.int64)
    deltas = np.empty(n_transitions, dtype=np.int64)
    n_orders = np.empty(n_transitions, dtype=np.int64)
    refused = np.empty(n_transitions, dtype=np.bool_)
    hidden = initial_hidden(gaps)
    states[0] = INITIAL_STATE
    for n in range(n_transitions):
        states[n + 1], deltas[n], n_orders[n], refused[n] = step(
            states[n], policy[states[n]], hidden, gaps, classes, xis
        )
    return states, deltas, n_orders, refused
