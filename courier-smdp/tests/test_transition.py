"""The single transition function: named cases, assertions, and a minute-by-minute oracle.

Reference: docs/modelisation-figee.md, sections 1.2 (order within a minute), 1.5 (trip
durations) and 1.6 (N). T1 (kernel = simulator) is a separate test.
"""

import math
from itertools import product

import numpy as np
import pytest

from env.params import (
    MAX_REMAINING_MIN,
    N_DISTANCE_CLASSES,
    QUEUE_CAPACITY,
    TRIP_MAX_MIN,
    calibrate_xi,
)
from env.state import (
    ACTION_ORDERS,
    COURIER_CLASS,
    COURIER_REMAINING,
    INITIAL_STATE,
    MAX_ACTIONS,
    N_ACTIONS,
    N_ASSIGNED,
    N_STATES,
    NO_ORDER,
    QUEUE_COUNTS,
    QUEUE_INDEX,
    busy_courier,
    decode_state,
    encode_state,
    idle_courier,
)
from env.transition import (
    NO_ARRIVAL_MIN,
    discounted_cost,
    transition,
    transition_cost,
    trip_minutes,
)

DISTANCE_PROBS = (1 / 9, 4 / 9, 4 / 9)
LATE = NO_ARRIVAL_MIN  # an arrival that comes after any delivery completion


def _state(courier_a: int, courier_b: int, *orders: int) -> int:
    counts = [orders.count(d) for d in range(N_DISTANCE_CLASSES)]
    return encode_state(courier_a, courier_b, QUEUE_INDEX[tuple(counts)])


def _action(state: int, order_1: int, order_2: int) -> int:
    """Index of the action (o_1, o_2) of a state."""
    return ACTION_ORDERS[state, : N_ACTIONS[state]].tolist().index([order_1, order_2])


# --- Trip durations (section 1.5) ----------------------------------------------------------


def test_rounding_is_half_up_with_a_floor_of_one_minute():
    assert trip_minutes(1, 2.5) == 3  # half minutes round up
    assert trip_minutes(1, 1.5) == 2
    assert trip_minutes(5, 0.5) == 3
    assert trip_minutes(3, 0.83) == 2  # 2.49
    assert trip_minutes(1, 0.117) == 1  # floor(0.617) = 0, raised to 1
    assert trip_minutes(5, 1.0) == 5


@pytest.mark.parametrize(("sigma", "longest"), [(0.0, 5), (0.25, 7), (0.5, 9), (1.0, 14)])
def test_longest_trip_matches_the_frozen_table(sigma, longest):
    durations = [trip_minutes(tau0, xi) for tau0 in range(1, 6) for xi in calibrate_xi(sigma)]
    assert max(durations) == longest
    assert min(durations) >= 1
    assert longest <= TRIP_MAX_MIN


@pytest.mark.parametrize(
    ("sigma", "mean", "cv"),
    [(0.0, 3.667, 0.257), (0.25, 3.746, 0.381), (0.5, 3.768, 0.541), (1.0, 3.790, 1.023)],
)
def test_trip_moments_match_the_frozen_table(sigma, mean, cv):
    # Start and destination classes uniform and independent, xi equiprobable.
    xi_values = calibrate_xi(sigma)
    durations, weights = [], []
    for (d_u, p_u), (d_v, p_v), xi in product(
        enumerate(DISTANCE_PROBS), enumerate(DISTANCE_PROBS), xi_values
    ):
        durations.append(trip_minutes(1 + d_u + d_v, xi))
        weights.append(p_u * p_v / len(xi_values))
    first = np.dot(weights, durations)
    second = np.dot(weights, np.square(durations))
    assert first == pytest.approx(mean, abs=5e-4)
    assert math.sqrt(second - first**2) / first == pytest.approx(cv, abs=5e-4)


# --- Costs (sections 1.6 and 2.1) ---------------------------------------------------------


def test_transition_cost_is_waiting_plus_refusal():
    assert transition_cost(3, 4, False, 30.0) == 12.0
    assert transition_cost(2, 1, True, 30.0) == 32.0
    assert transition_cost(0, 7, False, 30.0) == 0.0


def test_discounted_cost_matches_the_closed_form():
    beta = 1 / 60
    expected = 2 * (1 - math.exp(-3 * beta)) / beta + math.exp(-3 * beta) * 30
    assert discounted_cost(2, 3, True, 30.0, beta) == pytest.approx(expected, rel=1e-14)
    assert discounted_cost(2, 3, False, 30.0, beta) == pytest.approx(
        2 * (1 - math.exp(-3 * beta)) / beta, rel=1e-14
    )


def test_discounted_cost_is_the_integral_of_the_waiting_cost():
    # N during Delta minutes, discounted continuously: integral of N exp(-beta t) dt.
    beta, n_orders, delta = 1 / 30, 3, 7
    t = np.linspace(0, delta, 200_001)
    integral = np.trapezoid(n_orders * np.exp(-beta * t), t)
    assert discounted_cost(n_orders, delta, False, 30.0, beta) == pytest.approx(integral, rel=1e-9)


@pytest.mark.parametrize("beta", [1e-4, 1e-8, 1e-12])
def test_discounted_cost_tends_to_the_undiscounted_cost(beta):
    # No cancellation for small beta: the relative error stays of order beta * Delta.
    for n_orders, delta, refused in [(2, 3, True), (1, 14, False), (4, 1, True)]:
        undiscounted = transition_cost(n_orders, delta, refused, 30.0)
        discounted = discounted_cost(n_orders, delta, refused, 30.0, beta)
        assert discounted <= undiscounted
        assert discounted == pytest.approx(undiscounted, rel=2 * beta * delta)


def test_discounted_cost_requires_a_positive_beta():
    with pytest.raises(AssertionError, match="beta"):
        discounted_cost(1, 1, False, 30.0, 0.0)


# --- Named cases ---------------------------------------------------------------------------


def test_defer_in_the_initial_state_waits_for_the_arrival():
    next_state, delta, n_orders, refused = transition(INITIAL_STATE, 0, 1.0, 1.0, 3, 1)
    assert next_state == _state(idle_courier(0), idle_courier(0), 1)
    assert (delta, n_orders, refused) == (3, 0, False)


def test_single_assignment_ends_with_the_delivery():
    state = _state(idle_courier(0), idle_courier(0), 2)
    action = _action(state, 2, NO_ORDER)
    next_state, delta, n_orders, refused = transition(state, action, 1.0, 1.0, LATE, 0)
    # tau0 = 1 + 0 + 2 = 3; the courier ends idle at class 2; the late arrival is still to come.
    assert next_state == _state(idle_courier(0), idle_courier(2))
    assert (delta, n_orders, refused) == (3, 1, False)


def test_arrival_before_the_delivery_keeps_the_courier_busy():
    state = _state(idle_courier(1), idle_courier(2), 2)
    action = _action(state, 2, NO_ORDER)  # tau0 = 1 + 1 + 2 = 4
    next_state, delta, n_orders, refused = transition(state, action, 1.0, 1.0, 1, 0)
    assert next_state == _state(busy_courier(2, 3), idle_courier(2), 0)
    assert (delta, n_orders, refused) == (1, 1, False)


def test_double_assignment_stops_at_the_first_delivery():
    state = _state(idle_courier(0), idle_courier(1), 1, 2)
    action = _action(state, 1, 2)  # tau0 = 2 for rank 1 and 4 for rank 2
    next_state, delta, n_orders, refused = transition(state, action, 1.0, 1.0, LATE, 0)
    assert next_state == _state(idle_courier(1), busy_courier(2, 2))
    assert (delta, n_orders, refused) == (2, 2, False)


def test_xi_of_each_rank_is_applied_to_its_own_order():
    state = _state(idle_courier(0), idle_courier(1), 1, 2)
    action = _action(state, 1, 2)
    # Rank 1: floor(2 * 2.0 + 0.5) = 4; rank 2: floor(4 * 0.5 + 0.5) = 2.
    next_state, delta, _, _ = transition(state, action, 2.0, 0.5, LATE, 0)
    assert next_state == _state(busy_courier(1, 2), idle_courier(2))
    assert delta == 2


def test_two_deliveries_can_end_in_the_same_minute():
    state = _state(busy_courier(0, 4), busy_courier(2, 4), 1)
    next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, LATE, 0)
    assert next_state == _state(idle_courier(0), idle_courier(2), 1)
    assert (delta, n_orders, refused) == (4, 3, False)


def test_delivery_and_arrival_in_the_same_minute_with_room_in_the_queue():
    state = _state(busy_courier(1, 2), busy_courier(2, 6), 0)
    next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, 2, 2)
    assert next_state == _state(idle_courier(1), busy_courier(2, 4), 0, 2)
    assert (delta, n_orders, refused) == (2, 3, False)


def test_delivery_and_arrival_in_the_same_minute_with_a_full_queue_is_a_refusal():
    # Edge case of section 1.2: the courier freed this minute does not make room in time.
    state = _state(busy_courier(1, 1), busy_courier(2, 5), 0, 1)
    next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, 1, 2)
    assert next_state == _state(idle_courier(1), busy_courier(2, 4), 0, 1)
    assert (delta, n_orders, refused) == (1, 4, True)


def test_refused_arrival_with_idle_couriers_is_still_an_event():
    state = _state(idle_courier(0), idle_courier(0), 1, 1)
    next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, 2, 0)
    assert next_state == state
    assert (delta, n_orders, refused) == (2, 2, True)


def test_assignment_makes_room_for_the_arrival():
    state = _state(idle_courier(0), busy_courier(2, 9), 1, 1)
    action = _action(state, 1, NO_ORDER)
    next_state, delta, n_orders, refused = transition(state, action, 1.0, 1.0, 1, 2)
    assert next_state == _state(busy_courier(1, 1), busy_courier(2, 8), 1, 2)
    assert (delta, n_orders, refused) == (1, 3, False)


def test_a_14_minute_trip_is_observed_with_at_most_13_minutes_left():
    xi_max = calibrate_xi(1.0)[-1]
    state = _state(idle_courier(2), idle_courier(2), 2)
    action = _action(state, 2, NO_ORDER)  # tau0 = 5, tau = 14
    next_state, delta, _, _ = transition(state, action, xi_max, 1.0, 1, 0)
    assert next_state == _state(busy_courier(2, MAX_REMAINING_MIN), idle_courier(2), 0)
    assert delta == 1
    next_state, delta, _, _ = transition(state, action, xi_max, 1.0, LATE, 0)
    assert next_state == _state(idle_courier(2), idle_courier(2))
    assert delta == TRIP_MAX_MIN


# --- Assertions ----------------------------------------------------------------------------


def test_illegal_action_is_rejected():
    for action in (-1, N_ACTIONS[INITIAL_STATE]):
        with pytest.raises(AssertionError):
            transition(INITIAL_STATE, action, 1.0, 1.0, 1, 0)


def test_illegal_action_is_rejected_in_a_state_without_padding():
    # With 7 legal actions there is no padding: only the assertion stops a wrong index.
    state = _state(idle_courier(0), idle_courier(1), 0, 1)
    assert N_ACTIONS[state] == MAX_ACTIONS
    for action in (-1, MAX_ACTIONS):
        with pytest.raises(AssertionError, match="illegal action"):
            transition(state, action, 1.0, 1.0, LATE, 0)


def test_state_out_of_range_is_rejected():
    for state in (-1, N_STATES):
        with pytest.raises(AssertionError):
            transition(state, 0, 1.0, 1.0, 1, 0)


def test_arrival_delay_below_one_minute_is_rejected():
    with pytest.raises(AssertionError):
        transition(INITIAL_STATE, 0, 1.0, 1.0, 0, 0)


@pytest.mark.parametrize("arrival_class", [-1, N_DISTANCE_CLASSES])
def test_arrival_class_out_of_range_is_rejected(arrival_class):
    with pytest.raises(AssertionError):
        transition(INITIAL_STATE, 0, 1.0, 1.0, 1, arrival_class)


def test_trip_longer_than_14_minutes_is_rejected():
    state = _state(idle_courier(2), idle_courier(2), 2)
    action = _action(state, 2, NO_ORDER)
    # floor(5 * 3.0 + 0.5) = 15; with a late arrival nothing else would stop this trip.
    with pytest.raises(AssertionError, match="trip duration out of range"):
        transition(state, action, 3.0, 1.0, LATE, 0)
    assert transition(state, 0, 3.0, 1.0, 1, 0)[1] == 1  # xi is not read without assignment


@pytest.mark.parametrize("xi", [0.0, -1.0, float("nan")])
def test_invalid_xi_of_an_assigned_order_is_rejected(xi):
    state = _state(idle_courier(0), idle_courier(0), 1)
    action = _action(state, 1, NO_ORDER)
    with pytest.raises(AssertionError, match="xi must be positive"):
        transition(state, action, xi, 1.0, LATE, 0)
    assert transition(state, action, 1.0, xi, LATE, 0)[1] == 2  # rank 2 receives no order


# --- Contract used by the exact model ------------------------------------------------------


def test_an_arrival_after_the_next_completion_does_not_change_the_outcome():
    for state in range(N_STATES):
        action = N_ACTIONS[state] - 1  # the last action assigns as much as possible
        reference = transition(state, action, 1.0, 1.0, NO_ARRIVAL_MIN, 0)
        first_completion_min = reference[1]
        if first_completion_min == NO_ARRIVAL_MIN:
            continue  # nobody is busy: see the next test
        for delay, arrival_class in product((first_completion_min + 1, NO_ARRIVAL_MIN + 3), (1, 2)):
            assert transition(state, action, 1.0, 1.0, delay, arrival_class) == reference


def test_without_a_busy_courier_only_delta_depends_on_the_delay():
    n_states_without_busy_courier = 0
    for state in range(N_STATES):
        reference = transition(state, 0, 1.0, 1.0, NO_ARRIVAL_MIN, 1)
        courier_1, courier_2, _ = decode_state(state)
        nobody_busy = COURIER_REMAINING[courier_1] == 0 and COURIER_REMAINING[courier_2] == 0
        # Delta reaches the sentinel delay if and only if no courier is busy.
        assert (reference[1] == NO_ARRIVAL_MIN) == nobody_busy
        if nobody_busy:
            n_states_without_busy_courier += 1
            for delay in (1, 2, 40):
                next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, delay, 1)
                assert delta == delay
                assert (next_state, n_orders, refused) == (reference[0], reference[2], reference[3])
    assert n_states_without_busy_courier == 6 * 10  # 6 pairs of idle couriers, 10 queues


# --- Minute-by-minute oracle ---------------------------------------------------------------


def _oracle(state, action, xi_1, xi_2, arrival_delay_min, arrival_class):
    """The dynamics of section 1.2, one minute at a time, written independently for the test."""
    courier_1, courier_2, queue = decode_state(state)
    couriers = [[COURIER_CLASS[c], COURIER_REMAINING[c]] for c in (courier_1, courier_2)]
    waiting = [d for d in range(N_DISTANCE_CLASSES) for _ in range(QUEUE_COUNTS[queue, d])]

    orders = ACTION_ORDERS[state, action]
    for rank, (order, xi) in enumerate(zip(orders, (xi_1, xi_2), strict=True)):
        if order != NO_ORDER:
            waiting.remove(order)
            nominal_min = 1 + couriers[rank][0] + order
            couriers[rank] = [order, max(1, math.floor(nominal_min * xi + 0.5))]
    n_orders = len(waiting) + sum(remaining > 0 for _, remaining in couriers)

    minute = 0
    event = refused = False
    while not event:
        minute += 1
        for courier in couriers:
            if courier[1] > 0:
                courier[1] -= 1  # 1. the clock advances
                event = event or courier[1] == 0  # 2. delivery completed
        if minute == arrival_delay_min:  # 3. arrival, after the completions
            event = True
            if len(waiting) < QUEUE_CAPACITY:
                waiting.append(arrival_class)
            else:
                refused = True
    codes = [idle_courier(d) if r == 0 else busy_courier(d, r) for d, r in couriers]
    return _state(codes[0], codes[1], *waiting), minute, n_orders, refused


def test_transition_matches_the_oracle_on_every_legal_pair():
    # Python floats: numba dispatches NumPy scalars much more slowly.
    xi_low, xi_high = (float(xi) for xi in calibrate_xi(1.0)[[0, -1]])
    n_checked = 0
    for state in range(N_STATES):
        for action in range(N_ACTIONS[state]):
            # xi only matters when an order is assigned.
            if N_ASSIGNED[state, action] > 0:
                xi_pairs = list(product((xi_low, 1.0, xi_high), repeat=2))
            else:
                xi_pairs = [(1.0, 1.0)]
            for (xi_1, xi_2), delay in product(xi_pairs, range(1, LATE + 1)):
                arrival_class = (state + delay) % N_DISTANCE_CLASSES
                outcome = (xi_1, xi_2, delay, arrival_class)
                result = transition(state, action, *outcome)
                assert result == _oracle(state, action, *outcome), (state, action, outcome)
                assert 1 <= result[1] <= delay
                n_checked += 1
    assert n_checked == (9030 + 9 * (10587 - 9030)) * LATE  # every pair, 15 arrival delays


def test_number_of_orders_is_conserved():
    # N' = N - completed deliveries + accepted arrival, on a sample of the bound.
    for state in range(0, N_STATES, 7):
        for delay in (1, 3, LATE):
            next_state, delta, n_orders, refused = transition(state, 0, 1.0, 1.0, delay, 0)
            before = decode_state(state)
            after = decode_state(next_state)
            busy_before = sum(COURIER_REMAINING[c] > 0 for c in before[:2])
            busy_after = sum(COURIER_REMAINING[c] > 0 for c in after[:2])
            assert n_orders == QUEUE_COUNTS[before[2]].sum() + busy_before
            arrived = delay == delta
            completed = busy_before - busy_after
            n_after = QUEUE_COUNTS[after[2]].sum() + busy_after
            assert n_after == n_orders - completed + (arrived and not refused)
            assert refused == (arrived and QUEUE_COUNTS[before[2]].sum() == QUEUE_CAPACITY)
            assert completed > 0 or arrived  # an epoch ends with at least one event
