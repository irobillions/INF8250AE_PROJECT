"""T11: the state encoding is bijective, couriers are sorted, actions are deduplicated.

Reference counts: docs/modelisation-figee.md, sections 1.3 and 1.4.
"""

from itertools import combinations, permutations, product

import numpy as np
import pytest
from numba import njit

from env.params import MAX_REMAINING_MIN, N_DISTANCE_CLASSES, QUEUE_CAPACITY
from env.state import (
    ACTION_IS_LEGAL,
    ACTION_ORDERS,
    COURIER_CLASS,
    COURIER_IS_IDLE,
    COURIER_REMAINING,
    INITIAL_STATE,
    MAX_ACTIONS,
    N_ACTIONS,
    N_ASSIGNED,
    N_COURIER_CODES,
    N_QUEUES,
    N_STATES,
    NO_ORDER,
    PADDING,
    QUEUE_COUNTS,
    QUEUE_INDEX,
    TABLES,
    busy_courier,
    decode_state,
    encode_state,
    idle_courier,
)

ALL_STATES = range(N_STATES)


def _queue_orders(queue: int) -> list[int]:
    """Destination classes of the orders of a queue, with repetitions."""
    return [d for d in range(N_DISTANCE_CLASSES) for _ in range(QUEUE_COUNTS[queue, d])]


def _signature(couriers: tuple[int, int], orders: tuple[int, ...]) -> tuple:
    """Multiset of (courier code, order class) assignments of a matching (o_1, o_2)."""
    return tuple(sorted((c, o) for c, o in zip(couriers, orders, strict=True) if o != NO_ORDER))


def _brute_force_signatures(couriers: tuple[int, int], queue: int) -> set[tuple]:
    """Every matching of labelled orders to labelled idle couriers, up to equivalence."""
    orders = _queue_orders(queue)
    idle = [c for c in couriers if COURIER_IS_IDLE[c]]
    signatures = set()
    for size in range(min(len(orders), len(idle)) + 1):
        for chosen in combinations(orders, size):
            for takers in permutations(idle, size):
                signatures.add(tuple(sorted(zip(takers, chosen, strict=True))))
    return signatures


# --- Counts on the combinatorial bound (frozen model, sections 1.3 and 1.4) ---------------


def test_bound_has_9030_states():
    assert N_STATES == 9030
    assert N_COURIER_CODES == 42
    assert N_QUEUES == 10


def test_bound_has_1107_decision_states():
    assert np.count_nonzero(N_ACTIONS >= 2) == 1107
    assert np.count_nonzero(N_ACTIONS == 1) == 7923


def test_bound_has_10587_legal_state_action_pairs():
    assert N_ACTIONS.sum() == 10587
    assert N_ACTIONS[N_ACTIONS >= 2].sum() == 2664  # version B: decision states only


def test_only_9_states_have_7_actions():
    assert N_ACTIONS.max() == MAX_ACTIONS == 7
    assert np.count_nonzero(N_ACTIONS == 7) == 9


# --- Bijection -----------------------------------------------------------------------------


def test_courier_codes_are_a_bijection():
    described = {idle_courier(d): (True, d, 0) for d in range(N_DISTANCE_CLASSES)}
    for d, r in product(range(N_DISTANCE_CLASSES), range(1, MAX_REMAINING_MIN + 1)):
        described[busy_courier(d, r)] = (False, d, r)
    assert sorted(described) == list(range(N_COURIER_CODES))
    for code, expected in described.items():
        assert (COURIER_IS_IDLE[code], COURIER_CLASS[code], COURIER_REMAINING[code]) == expected


def test_queue_codes_are_a_bijection():
    assert len({tuple(counts) for counts in QUEUE_COUNTS}) == N_QUEUES
    assert QUEUE_COUNTS.sum(axis=1).max() == QUEUE_CAPACITY
    for queue in range(N_QUEUES):
        assert QUEUE_INDEX[tuple(QUEUE_COUNTS[queue])] == queue
    # Every count vector within the capacity is a queue; the others are marked -1.
    for counts in product(range(QUEUE_CAPACITY + 1), repeat=N_DISTANCE_CLASSES):
        assert (QUEUE_INDEX[counts] >= 0) == (sum(counts) <= QUEUE_CAPACITY)


def test_layout_is_pinned():
    # Policies are saved by state index in results/: the layout documented in state.py
    # must not change silently.
    assert busy_courier(1, 1) == 16
    assert QUEUE_COUNTS.tolist() == [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [2, 0, 0],
        [1, 1, 0],
        [1, 0, 1],
        [0, 2, 0],
        [0, 1, 1],
        [0, 0, 2],
    ]
    assert encode_state(busy_courier(2, 13), idle_courier(1), QUEUE_INDEX[0, 1, 1]) == 828


def test_decode_then_encode_is_identity():
    decoded = [decode_state(state) for state in ALL_STATES]
    assert len(set(decoded)) == N_STATES
    assert all(encode_state(*d) == state for state, d in zip(ALL_STATES, decoded, strict=True))


def test_encode_then_decode_sorts_the_couriers():
    codes = set()
    for a, b, queue in product(range(N_COURIER_CODES), range(N_COURIER_CODES), range(N_QUEUES)):
        state = encode_state(a, b, queue)
        assert state == encode_state(b, a, queue)  # couriers are interchangeable
        assert decode_state(state) == (min(a, b), max(a, b), queue)
        codes.add(state)
    assert codes == set(ALL_STATES)


def test_idle_couriers_come_first_nearest_first():
    far_idle, near_idle, busy = idle_courier(2), idle_courier(0), busy_courier(0, 1)
    assert decode_state(encode_state(busy, far_idle, 0))[:2] == (far_idle, busy)
    assert decode_state(encode_state(far_idle, near_idle, 0))[:2] == (near_idle, far_idle)


def test_initial_state_is_two_idle_couriers_at_the_restaurant():
    courier_1, courier_2, queue = decode_state(INITIAL_STATE)
    assert courier_1 == courier_2 == idle_courier(0)
    assert QUEUE_COUNTS[queue].sum() == 0


@pytest.mark.parametrize(
    "bad",
    [
        (-1, 0, 0),
        (N_COURIER_CODES, 0, 0),
        (0, -1, 0),
        (0, N_COURIER_CODES, 0),
        (0, 0, -1),  # the code QUEUE_INDEX gives to a queue beyond the capacity
        (0, 0, N_QUEUES),
    ],
)
def test_encode_rejects_codes_out_of_range(bad):
    with pytest.raises(AssertionError):
        encode_state(*bad)


@pytest.mark.parametrize("bad", [-1, N_STATES])
def test_decode_rejects_indices_out_of_range(bad):
    with pytest.raises(AssertionError):
        decode_state(bad)


def test_busy_courier_rejects_remaining_time_out_of_range():
    for remaining_min in (0, MAX_REMAINING_MIN + 1):
        with pytest.raises(AssertionError):
            busy_courier(0, remaining_min)


@pytest.mark.parametrize("bad_class", [-1, N_DISTANCE_CLASSES])
def test_courier_codes_reject_classes_out_of_range(bad_class):
    with pytest.raises(AssertionError):
        idle_courier(bad_class)
    with pytest.raises(AssertionError):
        busy_courier(bad_class, 1)


def test_encoding_is_callable_from_numba():
    @njit
    def round_trip(state):
        courier_1, courier_2, queue = decode_state(state)
        return encode_state(courier_2, courier_1, queue)

    assert all(round_trip(state) == state for state in (0, INITIAL_STATE, 828, N_STATES - 1))


# --- Actions -------------------------------------------------------------------------------


def test_only_action_0_defers_and_padding_is_marked():
    defers = np.all(ACTION_ORDERS == NO_ORDER, axis=2)
    assert np.all(defers[:, 0])
    assert not np.any(defers[:, 1:])
    assert np.all(ACTION_ORDERS[~ACTION_IS_LEGAL] == PADDING)
    assert np.all(ACTION_ORDERS[ACTION_IS_LEGAL] != PADDING)


def test_legal_mask_counts_the_actions_of_each_state():
    assert ACTION_IS_LEGAL.shape == (N_STATES, MAX_ACTIONS)
    assert np.array_equal(ACTION_IS_LEGAL.sum(axis=1), N_ACTIONS)
    # Legal actions are the first indices of each state.
    assert np.all(ACTION_IS_LEGAL[:, :-1] >= ACTION_IS_LEGAL[:, 1:])


def test_actions_are_exactly_the_matchings_up_to_equivalence():
    for state in ALL_STATES:
        courier_1, courier_2, queue = decode_state(state)
        couriers = (courier_1, courier_2)
        signatures = [
            _signature(couriers, tuple(ACTION_ORDERS[state, a])) for a in range(N_ACTIONS[state])
        ]
        assert len(set(signatures)) == len(signatures), f"duplicate action in state {state}"
        assert set(signatures) == _brute_force_signatures(couriers, queue), f"state {state}"
        n_assigned = N_ASSIGNED[state, : N_ACTIONS[state]].tolist()
        assert n_assigned == [len(signature) for signature in signatures], f"state {state}"


def test_a_state_has_several_actions_iff_a_courier_is_idle_and_the_queue_is_not_empty():
    for state in ALL_STATES:
        courier_1, courier_2, queue = decode_state(state)
        can_assign = (COURIER_IS_IDLE[courier_1] or COURIER_IS_IDLE[courier_2]) and (
            QUEUE_COUNTS[queue].sum() > 0
        )
        assert (N_ACTIONS[state] >= 2) == can_assign


def test_number_of_assigned_orders():
    assert N_ASSIGNED.shape == (N_STATES, MAX_ACTIONS)
    assert np.all(N_ASSIGNED[:, 0] == 0)  # action 0 defers everywhere
    assert np.all(N_ASSIGNED[~ACTION_IS_LEGAL] == 0)
    state = encode_state(idle_courier(1), idle_courier(0), QUEUE_INDEX[0, 1, 1])
    assert N_ASSIGNED[state].tolist() == [0, 1, 1, 1, 1, 2, 2]
    # In the canonical order, the number of assignments never decreases with the index.
    legal_pairs = ACTION_IS_LEGAL[:, 1:]
    assert np.all((np.diff(N_ASSIGNED, axis=1) >= 0)[legal_pairs])


def test_canonical_order_of_a_7_action_state():
    # Couriers idle at classes 0 and 1, orders towards classes 1 and 2.
    state = encode_state(idle_courier(1), idle_courier(0), int(QUEUE_INDEX[0, 1, 1]))
    expected = [(-1, -1), (1, -1), (2, -1), (-1, 1), (-1, 2), (1, 2), (2, 1)]
    assert N_ACTIONS[state] == 7
    assert ACTION_ORDERS[state].tolist() == [list(orders) for orders in expected]


def test_identical_couriers_and_identical_orders_are_deduplicated():
    both_at_0 = (idle_courier(0), idle_courier(0))
    mixed = encode_state(*both_at_0, int(QUEUE_INDEX[1, 1, 0]))  # orders towards 0 and 1
    assert ACTION_ORDERS[mixed, : N_ACTIONS[mixed]].tolist() == [[-1, -1], [0, -1], [1, -1], [0, 1]]
    same = encode_state(idle_courier(0), idle_courier(2), int(QUEUE_INDEX[0, 2, 0]))  # 1 and 1
    assert ACTION_ORDERS[same, : N_ACTIONS[same]].tolist() == [[-1, -1], [1, -1], [-1, 1], [1, 1]]


def test_tables_are_read_only():
    assert len(TABLES) == 11
    assert not any(table.flags.writeable for table in TABLES)
    with pytest.raises(ValueError, match="read-only"):
        N_ACTIONS[0] = 0
