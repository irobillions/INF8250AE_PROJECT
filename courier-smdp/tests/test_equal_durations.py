"""Validation test T2 (reinforced, Proposition 2).

Toy SMDP with i.i.d. random Delta independent of (x, a, x'), c_rej = 0 and
gamma = E[exp(-beta Delta)]: ||V_(ii) - k V_(i)||_inf <= 1e-8 ||V_(ii)||_inf with
k = E[1 - exp(-beta Delta)] / (beta E[Delta]) (not the ratio V_(ii) / V_(i), which may be
undefined), and identical sets of epsilon-optimal actions. The discounted kernel is built
from the joint law of (X', Delta), as in the exact model, not from the factorised form.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.3 and 6).
"""

import numpy as np
import pytest
from scipy import sparse

from solvers.value_iteration import solve_discounted, state_min

DELTA_VALUES = np.array([1, 2, 5, 14])
DELTA_PROBS = np.array([0.4, 0.3, 0.2, 0.1])


def _toy(seed: int):
    """Random SMDP: 8 states, 1 to 4 actions, N per pair, Delta i.i.d. of DELTA_PROBS."""
    rng = np.random.default_rng(seed)
    n_states = 8
    pair_start = np.concatenate(([0], np.cumsum(rng.integers(1, 5, size=n_states))))
    n_pairs = pair_start[-1]
    next_probs = rng.dirichlet(np.full(n_states, 0.5), size=n_pairs)
    n_orders = rng.integers(0, 5, size=n_pairs).astype(float)
    return pair_start, next_probs, n_orders


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("beta", [1 / 30, 1 / 60, 1 / 1000])
def test_t2_discounted_values_are_proportional(seed, beta, record_property):
    pair_start, next_probs, n_orders = _toy(seed)
    discount = np.exp(-beta * DELTA_VALUES)
    gamma = DELTA_PROBS @ discount
    k = DELTA_PROBS @ (1 - discount) / (beta * (DELTA_PROBS @ DELTA_VALUES))

    # Criterion (i): C_bar = N E[Delta], kernel gamma P.
    mean_cost = n_orders * (DELTA_PROBS @ DELTA_VALUES)
    values_1, q_1, _ = solve_discounted(
        sparse.csr_matrix(gamma * next_probs), mean_cost, pair_start
    )
    # Criterion (ii): joint law of (X', Delta), M_beta = sum_d P(x', d) exp(-beta d).
    joint = next_probs[:, :, None] * DELTA_PROBS[None, None, :]
    discounted_kernel = (joint * discount).sum(axis=2)
    mean_cost_beta = n_orders * (DELTA_PROBS @ ((1 - discount) / beta))
    values_2, q_2, _ = solve_discounted(
        sparse.csr_matrix(discounted_kernel), mean_cost_beta, pair_start
    )

    rel_error = np.abs(values_2 - k * values_1).max() / np.abs(values_2).max()
    record_property("rel_error", rel_error)  # archived (D37)
    assert rel_error <= 1e-8
    # Same epsilon-optimal actions in every state.
    eps = 1e-8 * np.abs(values_2).max()
    best_1 = q_1 <= np.repeat(state_min(q_1, pair_start), np.diff(pair_start)) + eps / k
    best_2 = q_2 <= np.repeat(state_min(q_2, pair_start), np.diff(pair_start)) + eps
    assert np.array_equal(best_1, best_2)


def test_t2_detects_a_dependence_between_delta_and_the_next_state():
    # Control: when Delta depends on X', the proportionality fails (the test has power).
    pair_start, next_probs, n_orders = _toy(0)
    beta = 1 / 30
    discount = np.exp(-beta * DELTA_VALUES)
    gamma = DELTA_PROBS @ discount
    k = DELTA_PROBS @ (1 - discount) / (beta * (DELTA_PROBS @ DELTA_VALUES))
    values_1, _, _ = solve_discounted(
        sparse.csr_matrix(gamma * next_probs),
        n_orders * (DELTA_PROBS @ DELTA_VALUES),
        pair_start,
    )
    # Same marginals, but Delta = 14 whenever the next state is 0, rebalanced elsewhere.
    n_states = next_probs.shape[1]
    delta_given_next = np.tile(DELTA_PROBS, (n_states, 1))
    delta_given_next[0] = [0, 0, 0, 1]
    joint = next_probs[:, :, None] * delta_given_next[None, :, :]
    discounted_kernel = (joint * discount).sum(axis=2)
    mean_cost_beta = n_orders * (joint.sum(axis=1) @ ((1 - discount) / beta))
    values_2, _, _ = solve_discounted(
        sparse.csr_matrix(discounted_kernel), mean_cost_beta, pair_start
    )
    assert np.abs(values_2 - k * values_1).max() > 1e-3 * np.abs(values_2).max()
