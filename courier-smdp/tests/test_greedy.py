"""Greedy selection rule (decision D26): min Q, then most assignments, then smallest index.

Reference: docs/modelisation-figee.md, section 1.4.
"""

import numpy as np
import pytest
from numba import njit

from env.greedy import greedy_action, greedy_policy
from env.state import (
    ACTION_IS_LEGAL,
    INITIAL_STATE,
    MAX_ACTIONS,
    N_ACTIONS,
    N_ASSIGNED,
    N_STATES,
    QUEUE_INDEX,
    encode_state,
    idle_courier,
)

# Couriers idle at classes 0 and 1, orders towards classes 1 and 2: the 7 actions are
# defer, (1,-), (2,-), (-,1), (-,2), (1,2), (2,1).
SEVEN = encode_state(idle_courier(0), idle_courier(1), QUEUE_INDEX[0, 1, 1])
DEFER = 0


def _reference(q_values: np.ndarray, state: int) -> int:
    """The rule with exact ties, written as one lexicographic minimum."""
    legal = range(N_ACTIONS[state])
    return min(legal, key=lambda a: (q_values[a], -N_ASSIGNED[state, a], a))


def test_equal_values_select_a_maximal_assignment():
    policy = greedy_policy(np.zeros((N_STATES, MAX_ACTIONS)))
    most_assigned = N_ASSIGNED.max(axis=1)
    assert np.array_equal(N_ASSIGNED[np.arange(N_STATES), policy], most_assigned)
    # A never-visited decision state is not resolved to "defer".
    assert np.all(policy[N_ACTIONS >= 2] != DEFER)
    assert np.all(policy[N_ACTIONS == 1] == DEFER)


def test_defer_is_selected_when_strictly_optimal():
    q_values = np.ones(MAX_ACTIONS)
    q_values[DEFER] = 0.5
    assert greedy_action(q_values, SEVEN) == DEFER
    # Even by the smallest representable margin, a strict minimum wins with atol = 0.
    q_values[DEFER] = np.nextafter(1.0, 0.0)
    assert greedy_action(q_values, SEVEN) == DEFER


def test_a_strict_minimum_beats_a_larger_assignment():
    q_values = np.array([3.0, 1.0, 2.0, 2.0, 2.0, 1.5, 1.5])
    assert greedy_action(q_values, SEVEN) == 1


def test_illegal_actions_are_never_selected():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(N_STATES, MAX_ACTIONS))
    q[~ACTION_IS_LEGAL] = -1e9  # padding that would win if it were read
    policy = greedy_policy(q)
    assert np.all(policy >= 0)
    assert np.all(policy < N_ACTIONS)
    # Same answer with the padding masked at +inf, as the solvers and learners do.
    q[~ACTION_IS_LEGAL] = np.inf
    assert np.array_equal(greedy_policy(q), policy)


def test_canonical_index_breaks_the_remaining_ties():
    # All values equal: the two double assignments (indices 5 and 6) tie; the first wins.
    assert greedy_action(np.zeros(MAX_ACTIONS), SEVEN) == 5
    # Only the four single assignments (indices 1 to 4) are minimal; the first wins.
    q_values = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert greedy_action(q_values, SEVEN) == 1
    # Among the minimal singles 3 and 4, the first wins.
    q_values = np.array([1.0, 0.5, 0.5, 0.0, 0.0, 1.0, 1.0])
    assert greedy_action(q_values, SEVEN) == 3


def test_tolerance_decides_what_counts_as_a_tie():
    q_values = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 1.0 + 1e-9, 2.0])
    assert greedy_action(q_values, SEVEN) == DEFER  # exact ties only
    assert greedy_action(q_values, SEVEN, 1e-8) == 5  # within the tolerance: most assignments
    assert greedy_action(q_values, SEVEN, 1e-10) == DEFER  # outside the tolerance


def test_tolerance_is_absolute_and_inclusive():
    # Exactly representable costs; the minimum is not 1, so a relative tolerance would differ.
    q_values = np.array([4.0, 9.0, 9.0, 9.0, 9.0, 4.5, 9.0])
    assert greedy_action(q_values, SEVEN, 0.5) == 5  # gap == atol: still a tie
    assert greedy_action(q_values, SEVEN, 0.25) == DEFER  # gap > atol


def test_within_tolerance_the_smallest_index_wins_even_at_a_larger_cost():
    q_values = np.array([9.0, 1.25, 1.0, 9.0, 9.0, 9.0, 9.0])
    assert greedy_action(q_values, SEVEN) == 2
    assert greedy_action(q_values, SEVEN, 0.25) == 1


def test_policy_applies_the_tolerance():
    q = np.ones((N_STATES, MAX_ACTIONS))
    q[:, DEFER] = 0.75
    assert np.all(greedy_policy(q) == DEFER)
    assert np.array_equal(greedy_policy(q, 0.25), greedy_policy(np.zeros_like(q)))


def test_a_legal_action_masked_at_infinity_is_not_selected():
    q_values = np.ones(MAX_ACTIONS)
    q_values[DEFER] = np.inf  # ablation E3: "defer" forbidden in a decision state
    assert greedy_action(q_values, SEVEN) == 5
    q_values[5:] = np.inf
    assert greedy_action(q_values, SEVEN) == 1


def test_rule_is_callable_from_numba_with_the_default_tolerance():
    @njit
    def select(q_values, state):
        return greedy_action(q_values, state)

    assert select(np.zeros(MAX_ACTIONS), SEVEN) == 5


def test_single_action_states_defer():
    q_values = np.full(MAX_ACTIONS, np.inf)
    q_values[DEFER] = 7.0
    assert N_ACTIONS[INITIAL_STATE] == 1
    assert greedy_action(q_values, INITIAL_STATE) == DEFER


def test_rule_matches_the_lexicographic_reference_on_every_state():
    rng = np.random.default_rng(1)
    # Few distinct values, so that exact ties are frequent in every state.
    q = rng.integers(-1, 2, size=(N_STATES, MAX_ACTIONS)).astype(np.float64)
    policy = greedy_policy(q)
    for state in range(N_STATES):
        assert policy[state] == _reference(q[state], state), f"state {state}"
        assert greedy_action(q[state], state) == policy[state]


@pytest.mark.parametrize("atol", [-1.0, np.inf, np.nan])
def test_invalid_tolerance_is_rejected(atol):
    with pytest.raises(AssertionError):
        greedy_action(np.zeros(MAX_ACTIONS), SEVEN, atol)


@pytest.mark.parametrize("state", [-1, N_STATES])
def test_state_out_of_range_is_rejected(state):
    with pytest.raises(AssertionError):
        greedy_action(np.zeros(MAX_ACTIONS), state)


def test_row_of_the_wrong_length_is_rejected():
    with pytest.raises(AssertionError):
        greedy_action(np.zeros(3), SEVEN)


def test_nan_is_rejected():
    for nan_index in range(MAX_ACTIONS):  # one NaN among finite values is enough
        q_values = np.zeros(MAX_ACTIONS)
        q_values[nan_index] = np.nan
        with pytest.raises(AssertionError):
            greedy_action(q_values, SEVEN)
    # A NaN in the padding of a single-action state is not read.
    q_values = np.full(MAX_ACTIONS, np.nan)
    q_values[DEFER] = 1.0
    assert greedy_action(q_values, INITIAL_STATE) == DEFER


@pytest.mark.parametrize("shape", [(N_STATES - 1, MAX_ACTIONS), (N_STATES, MAX_ACTIONS - 2)])
def test_policy_requires_the_full_table(shape):
    with pytest.raises(AssertionError):
        greedy_policy(np.zeros(shape))
