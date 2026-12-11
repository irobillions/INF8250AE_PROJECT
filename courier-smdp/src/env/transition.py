"""The single transition function of the model.

One call goes from a decision epoch to the next one (version A: every minute with at least
one event). Order of the frozen model, section 1.2:

5. the agent applies the matching: each assigned courier leaves for a trip of
   tau = max(1, floor(tau0 * xi + 0.5)) minutes, tau0 = 1 + d_u + d_v;
6. time advances to the next event, Delta minutes later (Delta >= 1);
1. remaining times are decremented by Delta;
2. every delivery that ends becomes a courier idle at the class of its destination;
3. the arrival, if any, joins the queue, or is refused if the queue is full (a refused
   arrival is still an event). Completions do not free the queue: a completion and an
   arrival in the same minute with a full queue give a refusal;
4. the next state is observed.

The exogenous outcomes are arguments, so that the simulator (which draws them) and the
exact model (which enumerates them) call the same code: the factor xi of each assigned
order, and the delay and destination class of the next arrival. The next event is the
first of: a delivery completion, that arrival.

Contract for the callers:

- the arrival happened at the end of the transition if and only if the returned Delta
  equals arrival_delay_min; otherwise it is still to come (the simulator then keeps the
  remaining delay arrival_delay_min - Delta);
- NO_ARRIVAL_MIN is longer than any trip: passed as the delay, it means "no arrival before
  the next delivery completion", and the returned Delta is the time of that completion;
- if the returned Delta equals the delay although the delay is NO_ARRIVAL_MIN or more, no
  courier is busy: the epoch ends with the arrival, and the next state, N and the refusal
  flag do not depend on the delay. The exact model uses this to sum the unbounded
  geometric delay in closed form instead of recomputing the dynamics.

transition() returns N (accepted orders not yet delivered, constant during the
transition), Delta and the refusal flag. The costs of the transition are computed from
them by transition_cost (criteria (i) and (iii)) and discounted_cost (criterion (ii)),
written once here and shared by the simulator, the learners and the exact model.

Assertions carry the checks of the model (legal action, 1 <= tau <= 14): never run with
python -O or PYTHONOPTIMIZE, which remove them from the compiled code.

Compiled without cache=True, like state.py: a stale numba cache would no longer match the
recorded git hash.

Both simulator.py and exact_model.py MUST call this function (rules/code-rule.md).
Frozen model: docs/modelisation-figee.md is authoritative (sections 1.2, 1.3, 1.5, 1.6).
"""

import math

import numpy as np
from numba import njit

from env.params import N_DISTANCE_CLASSES, PICKUP_MIN, QUEUE_CAPACITY, TRIP_MAX_MIN
from env.state import (
    ACTION_ORDERS,
    COURIER_CLASS,
    COURIER_REMAINING,
    N_ACTIONS,
    N_STATES,
    NO_ORDER,
    QUEUE_COUNTS,
    QUEUE_INDEX,
    busy_courier,
    decode_state,
    encode_state,
    idle_courier,
)

# A delay longer than any trip: "no arrival before the next delivery completion".
NO_ARRIVAL_MIN = TRIP_MAX_MIN + 1


@njit
def trip_minutes(nominal_min: int, xi: float) -> int:
    """Return the duration of a trip: the only rounding function of the model.

    Parameters
    ----------
    nominal_min : int
        Nominal duration tau0 = 1 + d_u + d_v, in minutes.
    xi : float
        Trip-time factor of the order.

    Returns
    -------
    int
        tau = max(1, floor(tau0 * xi + 0.5)), in minutes (half minutes round up).
    """
    return max(1, int(math.floor(nominal_min * xi + 0.5)))


@njit
def transition_cost(n_orders: int, delta_min: float, refused: bool, rejection_cost: float) -> float:
    """Return C = N Delta + c_rej 1{refusal}, the cost of a transition (version A).

    Parameters
    ----------
    n_orders : int
        N, accepted orders not yet delivered, constant during the transition.
    delta_min : float
        Delta, duration of the transition in minutes. The exact model also calls the
        function on E[Delta] (C is affine in Delta).
    refused : bool
        True if an arrival was refused at the end of the transition.
    rejection_cost : float
        c_rej, in equivalent waiting minutes.

    Returns
    -------
    float
        Cost in waiting minutes (costs are minimised).
    """
    return n_orders * delta_min + rejection_cost * refused


@njit
def discounted_cost(
    n_orders: int, delta_min: float, refused: bool, rejection_cost: float, beta_per_min: float
) -> float:
    """Return C_beta, the cost of a transition discounted in physical time (criterion (ii)).

    C_beta = N (1 - exp(-beta Delta)) / beta + exp(-beta Delta) c_rej 1{refusal}: the waiting
    cost is discounted inside the interval (continuous formula of Bradtke & Duff, 1994) and
    the refusal at the end of the interval.

    Parameters
    ----------
    n_orders, delta_min, refused, rejection_cost
        See transition_cost. The exact model also calls the function on the Delta whose
        discount is E[exp(-beta Delta)] (C_beta is affine in exp(-beta Delta)).
    beta_per_min : float
        Discount rate beta = 1/H, per minute, > 0.

    Returns
    -------
    float
        Discounted cost; tends to transition_cost when beta tends to 0.
    """
    assert beta_per_min > 0, "beta must be positive"
    # -expm1(-x) = 1 - exp(-x) without cancellation for small beta (test T4 goes to 1e-4).
    waiting = n_orders * -np.expm1(-beta_per_min * delta_min) / beta_per_min
    return waiting + np.exp(-beta_per_min * delta_min) * rejection_cost * refused


@njit
def _after_decision(courier: int, order_class: int, xi: float) -> tuple[int, int]:
    """Return (class, remaining minutes) of a courier right after the decision.

    The remaining time is 0 for an idle courier and may be TRIP_MAX_MIN = 14 for a courier
    that has just left: this intermediate situation has no courier code and is never
    encoded as a state.
    """
    if order_class == NO_ORDER:
        return COURIER_CLASS[courier], COURIER_REMAINING[courier]
    # A NaN or non-positive factor would silently give a one-minute trip.
    assert xi > 0, "xi must be positive"
    trip_min = trip_minutes(PICKUP_MIN + COURIER_CLASS[courier] + order_class, xi)
    assert 1 <= trip_min <= TRIP_MAX_MIN, "trip duration out of range"
    return order_class, trip_min


@njit
def _after_minutes(courier_class: int, remaining_min: int, delta_min: int) -> int:
    """Return the code of a courier delta_min minutes later (no completion is skipped)."""
    if remaining_min == 0 or remaining_min == delta_min:
        return idle_courier(courier_class)  # already idle, or delivered at its destination
    assert remaining_min > delta_min, "a delivery completion was skipped"
    return busy_courier(courier_class, remaining_min - delta_min)


@njit
def transition(
    state: int,
    action: int,
    xi_1: float,
    xi_2: float,
    arrival_delay_min: int,
    arrival_class: int,
) -> tuple[int, int, int, bool]:
    """Apply an action in a state and advance to the next decision epoch.

    Parameters
    ----------
    state : int
        State index observed at the decision epoch.
    action : int
        Index of a legal action of this state, in 0..N_ACTIONS[state]-1.
    xi_1, xi_2 : float
        Trip-time factor (> 0) of the order assigned to the courier of rank 1 and 2; not
        read for a courier that receives no order.
    arrival_delay_min : int
        Minutes until the next arrival, >= 1. If a delivery ends earlier, the epoch ends
        there and this arrival is still to come. NO_ARRIVAL_MIN means no arrival before
        the next delivery completion.
    arrival_class : int
        Destination class of that arrival, in {0, 1, 2}.

    Returns
    -------
    next_state : int
        State index observed at the next epoch.
    delta_min : int
        Delta, duration of the transition in minutes, >= 1. The arrival happened if and
        only if delta_min == arrival_delay_min.
    n_orders : int
        N, accepted orders not yet delivered (waiting or on a courier) during the transition.
    refused : bool
        True if an arrival was refused at the end of the transition (full queue).
    """
    # numba does not check array bounds: the state is validated before it indexes a table.
    assert 0 <= state < N_STATES, "state index out of range"
    assert 0 <= action < N_ACTIONS[state], "illegal action"
    assert arrival_delay_min >= 1, "the next arrival is at least one minute away"
    assert 0 <= arrival_class < N_DISTANCE_CLASSES, "arrival class out of range"
    courier_1, courier_2, queue = decode_state(state)
    order_1 = ACTION_ORDERS[state, action, 0]
    order_2 = ACTION_ORDERS[state, action, 1]

    # Decision: assigned orders leave the queue with their courier.
    class_1, remaining_1 = _after_decision(courier_1, order_1, xi_1)
    class_2, remaining_2 = _after_decision(courier_2, order_2, xi_2)
    waiting = QUEUE_COUNTS[queue].copy()
    if order_1 != NO_ORDER:
        waiting[order_1] -= 1
    if order_2 != NO_ORDER:
        waiting[order_2] -= 1
    n_waiting = waiting.sum()
    n_orders = n_waiting + (remaining_1 > 0) + (remaining_2 > 0)

    # Next event: the first delivery completion or the arrival, whichever comes first.
    delta_min = arrival_delay_min
    if 0 < remaining_1 < delta_min:
        delta_min = remaining_1
    if 0 < remaining_2 < delta_min:
        delta_min = remaining_2

    # Completions first, then the arrival: a courier freed this minute does not make room.
    next_courier_1 = _after_minutes(class_1, remaining_1, delta_min)
    next_courier_2 = _after_minutes(class_2, remaining_2, delta_min)
    refused = False
    if arrival_delay_min == delta_min:
        if n_waiting < QUEUE_CAPACITY:
            waiting[arrival_class] += 1
        else:
            refused = True
    next_queue = QUEUE_INDEX[waiting[0], waiting[1], waiting[2]]
    return encode_state(next_courier_1, next_courier_2, next_queue), delta_min, n_orders, refused
