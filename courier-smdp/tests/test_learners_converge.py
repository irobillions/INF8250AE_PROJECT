"""Validation test T3: the three learners converge on a mini-instance (decision D39).

Mini-instance: the smallest scenario (sigma = 0, rho = 0.5), one trajectory of B = 2e6
transitions on seed 0 with the common streams and exploration of the experiments. Exact
references from the solvers. T3 is an implementation test, not a test of the calibrated
regime (D39; the slow propagation of Q0 = 0 when gamma is close to 1 is investigation A1).

- (i) and (ii) with strong discounting (gamma = 0.5, beta = 0.5 per minute), so that
  Q-learning mixes within the budget. Q_hat close to Q* on well-visited pairs, and on every
  well-visited decision state the greedy action is epsilon-optimal for Q* (tolerance D38):
  the criterion "greedy policy optimal up to ties" of section 6.
- (iii) with eta = 0.001: Q_hat compared to Q* up to an additive constant, g_bar close to
  g*, small Bellman residual of the exact model at (Q_hat, g_bar), L close to Delta_bar.
  The error of g_bar biases the comparison of actions of different durations by
  (g_bar - g*) (L_a - L_b): the greedy action is required within 1 % of span(Q*) of the
  optimum on well-visited decision states, not exactly optimal, with the operational guard
  g(pi_hat) - g* <= 1 % of g* (D39).
The measured errors are archived by experiments/run_validation.py (D37).

Frozen model: docs/modelisation-figee.md is authoritative (sections 3 and 6).
"""

import numpy as np
import pytest

from agents.diff_q import run_diff_q
from agents.qlearning import PER_DECISION, PHYSICAL_TIME, run_qlearning
from env.exact_model import average_cost_data, build_model, discounted_data
from env.params import load_params
from env.simulator import make_exploration_draws, make_streams
from eval.metrics import action_gaps, epsilon_optimal, tie_tolerance
from scenarios import CONFIG
from solvers.policy_evaluation import evaluate_policy
from solvers.value_iteration import (
    exact_average_q,
    greedy_actions,
    solve_average,
    solve_discounted,
    state_min,
)

SIGMA, RHO, SEED = 0.0, 0.5, 0
N_TRANSITIONS = 2_000_000
N_CHECKPOINTS = 20
KAPPA = 0.8
WELL_VISITED = 10_000
GAMMA_FAST, BETA_FAST = 0.5, 0.5
ETA = 0.001
AVERAGE_ACTION_GAP = 0.01  # fraction of span(Q*) allowed for (iii) (D39)
OPERATIONAL_GAP = 0.01  # guard of D39: g(pi_hat) - g* <= 1 % of g* for (iii)


@pytest.fixture(scope="module")
def setting():
    params = load_params(CONFIG, sigma=SIGMA, rho=RHO)
    model = build_model(params)
    streams = make_streams(params, seed=SEED, n_arrivals=N_TRANSITIONS + 1)
    explore = make_exploration_draws(seed=SEED, n_transitions=N_TRANSITIONS)
    n_actions = np.diff(model.pair_start)
    pair_states = np.repeat(model.states, n_actions)
    pair_actions = np.arange(model.n_pairs) - np.repeat(model.pair_start[:-1], n_actions)
    return params, model, streams, explore, pair_states, pair_actions


def _well_visited_decision_states(model, visits):
    n_actions = np.diff(model.pair_start)
    return (n_actions >= 2) & (visits[model.states].sum(axis=1) >= WELL_VISITED)


def _chosen_pairs(model, policy_global):
    return model.pair_start[:-1] + policy_global[model.states]


@pytest.mark.parametrize("criterion", [PER_DECISION, PHYSICAL_TIME])
def test_t3_q_learning_converges(setting, criterion, record_property):
    params, model, streams, explore, pair_states, pair_actions = setting
    kernel, mean_cost, _ = average_cost_data(model)
    if criterion == PER_DECISION:
        data = (GAMMA_FAST * kernel, mean_cost)
    else:
        data = discounted_data(model, BETA_FAST)[:2]
    _, q_star, q_error = solve_discounted(*data, model.pair_start)
    q, visits, policies = run_qlearning(
        criterion, GAMMA_FAST, BETA_FAST, KAPPA, params.rejection_cost,
        N_TRANSITIONS, N_CHECKPOINTS, *streams, *explore,
    )  # fmt: skip
    q_hat = q[pair_states, pair_actions]
    well = visits[pair_states, pair_actions] >= WELL_VISITED
    assert well.sum() >= 30
    relative = np.abs(q_hat - q_star)[well] / np.abs(q_star[well])
    tol = tie_tolerance(q_star, model.pair_start, q_error)
    optimal_pairs = epsilon_optimal(q_star, model.pair_start, tol)
    states = _well_visited_decision_states(model, visits)
    chosen_ok = optimal_pairs[_chosen_pairs(model, policies[-1])][states]
    optimal = greedy_actions(q_star, model.pair_start, model.states, tol)
    g_optimal = evaluate_policy(*average_cost_data(model), model.pair_start, optimal).gain
    g_learned = evaluate_policy(
        *average_cost_data(model), model.pair_start, policies[-1][model.states]
    ).gain
    for name, value in [
        ("well_visited_pairs", int(well.sum())),
        ("median_rel_error", np.median(relative)),
        ("max_rel_error", relative.max()),
        ("decision_states", int(states.sum())),
        ("non_eps_optimal", int((~chosen_ok).sum())),
        ("gain_gap_rel", g_learned / g_optimal - 1),
    ]:
        record_property(name, value)  # archived (D37)
    assert np.median(relative) <= 0.01
    assert relative.max() <= 0.05
    assert states.sum() >= 30
    assert np.all(chosen_ok)
    assert g_learned == pytest.approx(g_optimal, rel=0.01)


def test_t3_differential_q_learning_converges(setting, record_property):
    params, model, streams, explore, pair_states, pair_actions = setting
    data = average_cost_data(model)
    solution = solve_average(*data, model.pair_start)
    pi_hat = greedy_actions(solution.q, model.pair_start, model.states, 0.0)
    g_star, q_star, residual = exact_average_q(*data, model.pair_start, pi_hat)
    pi_hat = greedy_actions(
        q_star, model.pair_start, model.states, tie_tolerance(q_star, model.pair_start, residual)
    )
    g_star, q_star, _ = exact_average_q(*data, model.pair_start, pi_hat)
    q, visits, policies, g_bar_trace, durations = run_diff_q(
        KAPPA, ETA, params.rejection_cost, N_TRANSITIONS, N_CHECKPOINTS, *streams, *explore
    )
    q_hat = q[pair_states, pair_actions]
    well = visits[pair_states, pair_actions] >= WELL_VISITED
    span = q_star.max() - q_star.min()
    shifted = q_hat - q_star
    shifted -= np.median(shifted[well])  # up to an additive constant
    # Bellman residual of the exact model at (Q_hat, g_bar) on the well-visited pairs.
    kernel, mean_cost, mean_delta = data
    residual = (
        mean_cost
        - g_bar_trace[-1] * mean_delta
        + kernel @ state_min(q_hat, model.pair_start)
        - q_hat
    )
    # L(x, a) is the empirical mean duration: close to Delta_bar on well-visited pairs.
    learned = durations[pair_states, pair_actions]
    states = _well_visited_decision_states(model, visits)
    chosen_gaps = action_gaps(q_star, model.pair_start)[_chosen_pairs(model, policies[-1])]
    g_learned = evaluate_policy(*data, model.pair_start, policies[-1][model.states]).gain
    for name, value in [
        ("well_visited_pairs", int(well.sum())),
        ("median_q_error_over_span", np.median(np.abs(shifted[well])) / span),
        ("max_q_error_over_span", np.abs(shifted[well]).max() / span),
        ("g_bar_rel_error", g_bar_trace[-1] / g_star - 1),
        ("median_residual_over_span", np.median(np.abs(residual[well])) / span),
        ("max_duration_rel_error", np.abs(learned[well] / mean_delta[well] - 1).max()),
        ("decision_states", int(states.sum())),
        ("max_action_gap_over_span", chosen_gaps[states].max() / span),
        ("gain_gap_rel", g_learned / g_star - 1),
    ]:
        record_property(name, value)  # archived (D37)
    assert np.median(np.abs(shifted[well])) <= 0.005 * span
    assert np.abs(shifted[well]).max() <= 0.02 * span
    assert g_bar_trace[-1] == pytest.approx(g_star, rel=0.05)
    assert np.median(np.abs(residual[well])) <= 0.005 * span
    assert np.allclose(learned[well], mean_delta[well], rtol=0.02)
    assert states.sum() >= 30
    assert np.all(chosen_gaps[states] <= AVERAGE_ACTION_GAP * span)
    assert g_learned >= g_star * (1 - 1e-6)  # T5
    assert g_learned - g_star <= OPERATIONAL_GAP * g_star  # operational guard (D39)
