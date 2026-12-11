"""State encoding (aggregated, exact) and legal actions.

A state is observed before the decision and is encoded as one integer in 0..N_STATES-1
(the combinatorial bound, 9030 states; only the reachable set S_att is used, see
exact_model):

- courier code in 0..41: idle at distance class d -> d; busy towards class d_v with r
  minutes remaining (1 <= r <= 13) -> 3 + 13 d_v + (r - 1);
- the two couriers are interchangeable and stored sorted by code, so idle couriers come
  first, the one closest to the restaurant first (903 sorted pairs);
- queue code in 0..9: unordered multiset of at most 2 destination classes, in the order
  (), (0), (1), (2), (0,0), (0,1), (0,2), (1,1), (1,2), (2,2);
- state = 10 * pair index + queue code.

An action is a simultaneous matching, written (o_1, o_2): o_k is the destination class of
the order given to the courier of rank k, or NO_ORDER. Two matchings that assign the same
multiset of (courier code, order class) pairs are equivalent; only the first one in the
canonical order is kept. A state has at most MAX_ACTIONS = 7 actions, indexed locally from
0, so a Q table has shape (N_STATES, MAX_ACTIONS) and is masked with ACTION_IS_LEGAL.

Canonical order (decision D26): 0 = defer everything; then single assignments by (courier
rank, order class); then double assignments by (o_1, o_2). This module only encodes the
actions: the greedy selection rule and its tie-breaking are in greedy.py.

All tables are built once by enumeration, as read-only NumPy arrays; the tables and the
encoding functions can be used from numba-compiled code.

Frozen model: docs/modelisation-figee.md is authoritative (sections 1.1, 1.3, 1.4).
"""

from itertools import combinations_with_replacement

import numpy as np
from numba import njit

from env.params import MAX_REMAINING_MIN, N_COURIERS, N_DISTANCE_CLASSES, QUEUE_CAPACITY

# The pair encoding and the (o_1, o_2) actions below are written for two couriers and a
# queue of two orders; another size needs another encoding, not another constant.
assert N_COURIERS == 2, "state.py encodes exactly two couriers"
assert QUEUE_CAPACITY == 2, "state.py encodes a queue of at most two orders"

N_COURIER_CODES = N_DISTANCE_CLASSES * (1 + MAX_REMAINING_MIN)  # 3 idle + 3 * 13 busy = 42
MAX_ACTIONS = 7  # largest number of legal actions in a state (asserted below)
NO_ORDER = -1  # in an action: the courier of this rank receives no order
PADDING = -2  # fills ACTION_ORDERS beyond the legal actions, so padding never reads "defer"


# The encoding functions are compiled so that transition.py and simulator.py call them
# from numba instead of rewriting the index arithmetic without its range assertions.
# No cache=True: the numba cache is not invalidated when a constant imported from another
# module changes, and stale compiled code would no longer match the recorded git hash.
@njit
def idle_courier(distance_class: int) -> int:
    """Return the code of an idle courier.

    Parameters
    ----------
    distance_class : int
        Distance class d of the courier's position, in {0, 1, 2}.

    Returns
    -------
    int
        Courier code, in 0..2.
    """
    assert 0 <= distance_class < N_DISTANCE_CLASSES, "distance class out of range"
    return distance_class


@njit
def busy_courier(destination_class: int, remaining_min: int) -> int:
    """Return the code of a courier on a delivery.

    Parameters
    ----------
    destination_class : int
        Distance class d_v of the destination, in {0, 1, 2}.
    remaining_min : int
        Remaining time of the trip in minutes, as observed at a decision epoch: 1..13.

    Returns
    -------
    int
        Courier code, in 3..41.
    """
    assert 0 <= destination_class < N_DISTANCE_CLASSES, "destination class out of range"
    assert 1 <= remaining_min <= MAX_REMAINING_MIN, "remaining time out of range"
    return N_DISTANCE_CLASSES + MAX_REMAINING_MIN * destination_class + remaining_min - 1


def _courier_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode every courier code: idle flag, class (d or d_v), remaining minutes (0 if idle)."""
    is_idle = np.zeros(N_COURIER_CODES, dtype=bool)
    courier_class = np.zeros(N_COURIER_CODES, dtype=np.int64)
    remaining = np.zeros(N_COURIER_CODES, dtype=np.int64)
    for d in range(N_DISTANCE_CLASSES):
        is_idle[idle_courier(d)] = True
        courier_class[idle_courier(d)] = d
        for r in range(1, MAX_REMAINING_MIN + 1):
            courier_class[busy_courier(d, r)] = d
            remaining[busy_courier(d, r)] = r
    return is_idle, courier_class, remaining


def _pair_tables() -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the sorted pairs of courier codes and index them, whatever the order."""
    codes = range(N_COURIER_CODES)
    pairs = np.array([(a, b) for a in codes for b in codes if a <= b], dtype=np.int64)
    index = np.empty((N_COURIER_CODES, N_COURIER_CODES), dtype=np.int64)
    for i, (a, b) in enumerate(pairs):
        index[a, b] = index[b, a] = i
    return pairs, index


def _queue_tables() -> tuple[np.ndarray, np.ndarray]:
    """Enumerate the queues (multisets of at most Q classes) as counts per class."""
    classes = range(N_DISTANCE_CLASSES)
    queues = [
        queue
        for size in range(QUEUE_CAPACITY + 1)
        for queue in combinations_with_replacement(classes, size)
    ]
    counts = np.array([[queue.count(d) for d in classes] for queue in queues], dtype=np.int64)
    index = np.full((QUEUE_CAPACITY + 1,) * N_DISTANCE_CLASSES, -1, dtype=np.int64)
    for code, n in enumerate(counts):
        index[tuple(n)] = code
    return counts, index


# COURIER_IS_IDLE[c], COURIER_CLASS[c] (d if idle, d_v if busy), COURIER_REMAINING[c].
COURIER_IS_IDLE, COURIER_CLASS, COURIER_REMAINING = _courier_tables()
# COURIER_PAIRS[p] = (c_1, c_2) with c_1 <= c_2; PAIR_INDEX[a, b] = PAIR_INDEX[b, a] = p.
COURIER_PAIRS, PAIR_INDEX = _pair_tables()
# QUEUE_COUNTS[q, d] = orders of class d in queue q; QUEUE_INDEX[n_0, n_1, n_2] = q, or -1
# if the counts exceed the capacity (encode_state rejects that -1).
QUEUE_COUNTS, QUEUE_INDEX = _queue_tables()

N_QUEUES = len(QUEUE_COUNTS)
N_STATES = len(COURIER_PAIRS) * N_QUEUES


@njit
def encode_state(courier_a: int, courier_b: int, queue: int) -> int:
    """Return the index of a state.

    Parameters
    ----------
    courier_a, courier_b : int
        Courier codes (see idle_courier and busy_courier), in any order.
    queue : int
        Queue code, in 0..N_QUEUES-1 (see QUEUE_INDEX).

    Returns
    -------
    int
        State index, in 0..N_STATES-1.
    """
    assert 0 <= courier_a < N_COURIER_CODES, "courier code out of range"
    assert 0 <= courier_b < N_COURIER_CODES, "courier code out of range"
    assert 0 <= queue < N_QUEUES, "queue code out of range"
    return int(PAIR_INDEX[courier_a, courier_b]) * N_QUEUES + queue


@njit
def decode_state(state: int) -> tuple[int, int, int]:
    """Return the content of a state.

    Parameters
    ----------
    state : int
        State index, in 0..N_STATES-1.

    Returns
    -------
    tuple of int
        (c_1, c_2, queue code): the two courier codes, sorted (c_1 <= c_2), and the queue.
    """
    assert 0 <= state < N_STATES, "state index out of range"
    pair, queue = divmod(state, N_QUEUES)
    return int(COURIER_PAIRS[pair, 0]), int(COURIER_PAIRS[pair, 1]), queue


def _candidate_actions() -> list[tuple[int, int]]:
    """All matchings (o_1, o_2) in the canonical order: defer, singles, doubles."""
    classes = range(N_DISTANCE_CLASSES)
    single = [(o, NO_ORDER) for o in classes] + [(NO_ORDER, o) for o in classes]
    double = [(o_1, o_2) for o_1 in classes for o_2 in classes]
    return [(NO_ORDER, NO_ORDER)] + single + double


def _legal_actions(courier_a: int, courier_b: int, queue: int) -> list[tuple[int, int]]:
    """Legal actions of a state, deduplicated, in the canonical order."""
    actions = []
    seen = set()
    for orders in _candidate_actions():
        couriers = (courier_a, courier_b)
        assigned = [(c, o) for c, o in zip(couriers, orders, strict=True) if o != NO_ORDER]
        couriers_idle = all(COURIER_IS_IDLE[c] for c, _ in assigned)
        orders_in_queue = all(
            sum(o == d for _, o in assigned) <= QUEUE_COUNTS[queue, d]
            for d in range(N_DISTANCE_CLASSES)
        )
        # Identical couriers or identical orders give the same multiset of assignments.
        signature = tuple(sorted(assigned))
        if couriers_idle and orders_in_queue and signature not in seen:
            seen.add(signature)
            actions.append(orders)
    return actions


def _action_tables() -> tuple[np.ndarray, np.ndarray]:
    """Tabulate the legal actions of every state of the bound."""
    n_actions = np.zeros(N_STATES, dtype=np.int64)
    action_orders = np.full((N_STATES, MAX_ACTIONS, N_COURIERS), PADDING, dtype=np.int64)
    for state in range(N_STATES):
        actions = _legal_actions(*decode_state(state))
        n_actions[state] = len(actions)
        action_orders[state, : len(actions)] = actions
    return n_actions, action_orders


# N_ACTIONS[s] = number of legal actions of state s (1 to MAX_ACTIONS);
# ACTION_ORDERS[s, a] = (o_1, o_2) of its a-th action, PADDING for a >= N_ACTIONS[s].
N_ACTIONS, ACTION_ORDERS = _action_tables()
assert N_ACTIONS.min() == 1, "deferring is legal in every state"
assert N_ACTIONS.max() == MAX_ACTIONS
# ACTION_IS_LEGAL[s, a]: the single mask for solvers and learners (illegal entries of a
# cost table are set to +inf, never left at a finite value).
ACTION_IS_LEGAL = np.arange(MAX_ACTIONS) < N_ACTIONS[:, None]
# N_ASSIGNED[s, a] = number of orders assigned by action a (0 for defer and for padding).
N_ASSIGNED = (ACTION_ORDERS >= 0).sum(axis=2, dtype=np.int64)

# x_0: both couriers idle at the restaurant, empty queue.
INITIAL_STATE = encode_state(idle_courier(0), idle_courier(0), QUEUE_INDEX[0, 0, 0])

TABLES = (
    COURIER_IS_IDLE,
    COURIER_CLASS,
    COURIER_REMAINING,
    COURIER_PAIRS,
    PAIR_INDEX,
    QUEUE_COUNTS,
    QUEUE_INDEX,
    N_ACTIONS,
    ACTION_ORDERS,
    ACTION_IS_LEGAL,
    N_ASSIGNED,
)
for _table in TABLES:
    _table.setflags(write=False)
