"""Tie tolerance (D38), epsilon-optimality, disagreement D, deferral types and gaps."""

import numpy as np
import pytest
import yaml

from env.state import MAX_ACTIONS, N_STATES
from eval.metrics import (
    TIE_REL_EPS,
    action_gaps,
    coverage,
    deferral_types,
    disagreement,
    epsilon_optimal,
    optimality_gaps,
    tie_tolerance,
)
from scenarios import CONFIG

# Three states: two decision states (3 and 2 actions), one forced state.
PAIR_START = np.array([0, 3, 5, 6])
Q = np.array([5.0, 5.0 + 1e-9, 7.0, 3.0, 1.0, 100.0])


def test_tie_tolerance_uses_the_span_of_the_values():
    # V = (5, 1, 100): span 99.
    assert tie_tolerance(Q, PAIR_START) == pytest.approx(TIE_REL_EPS * 99)
    assert tie_tolerance(Q, PAIR_START, q_error=1e-3) == pytest.approx(2e-3)
    # Shifting all values (offset of h, or g / beta) does not change the tolerance.
    assert tie_tolerance(Q + 1e6, PAIR_START) == pytest.approx(tie_tolerance(Q, PAIR_START))


def test_epsilon_optimal_mask():
    mask = epsilon_optimal(Q, PAIR_START, tol=1e-8)
    assert mask.tolist() == [True, True, False, False, True, True]


def test_disagreement_counts_only_decision_states():
    mask = epsilon_optimal(Q, PAIR_START, tol=1e-8)
    weights = np.array([0.5, 0.3, 0.2])
    assert disagreement(np.array([1, 1, 0]), mask, PAIR_START, weights) == 0.0
    assert disagreement(np.array([2, 0, 0]), mask, PAIR_START, weights) == pytest.approx(0.8)


def test_deferral_types():
    q = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 9.0])
    policy = np.array([0, 0, 0])
    types = deferral_types(q, policy, PAIR_START, tol=1e-8)
    assert types["imposed"].tolist() == [False, False, True]
    assert types["voluntary"].tolist() == [True, True, False]
    assert types["strictly_optimal"].tolist() == [True, False, False]  # state 1 is a tie


def test_optimality_gaps():
    result = optimality_gaps(10.5, 10.0, g_reference=11.0)
    assert result["gap_abs"] == pytest.approx(0.5)
    assert result["gap_rel"] == pytest.approx(0.05)
    assert result["gap_norm"] == pytest.approx(0.5)
    assert np.isnan(optimality_gaps(10.5, 10.0, g_reference=10.0)["gap_norm"])


def test_coverage_counts_legal_pairs_of_the_reachable_set(model_of):
    model = model_of(0.0, 0.5)
    visits = np.zeros((N_STATES, MAX_ACTIONS), dtype=np.int64)
    assert coverage(visits, model) == (0.0, 0.0)
    visits[:, :] = 100  # illegal entries are ignored
    assert coverage(visits, model) == (1.0, 1.0)
    decision = model.states[np.diff(model.pair_start) >= 2]
    visits[decision, 1] = 99  # second action of every decision state not covered
    global_coverage, decision_coverage = coverage(visits, model)
    n_decision_pairs = np.diff(model.pair_start)[np.diff(model.pair_start) >= 2].sum()
    assert decision_coverage == pytest.approx(1 - len(decision) / n_decision_pairs)
    assert global_coverage == pytest.approx(1 - len(decision) / model.n_pairs)


def test_tie_epsilon_matches_the_configuration():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert config["exact"]["tie_rel_eps"] == TIE_REL_EPS


def test_action_gaps():
    assert action_gaps(Q, PAIR_START).tolist() == pytest.approx([0, 1e-9, 2, 2, 0, 0])
