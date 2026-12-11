"""Metrics on exact models: tie tolerance, epsilon-optimality, gamma calibration, D, gaps.

Single tolerance rule (D38, implementing D26 and the epsilon of section 4):
    tol = max(TIE_REL_EPS * max(1, span(V)), 2 * q_error)
with V(x) = min_a Q(x, a) and span(V) = max V - min V on the states of the model, and
q_error the error term of Q: for (i) and (ii), the certified a posteriori bound of policy
iteration (contraction argument); for (iii), the Bellman residual returned by
solvers.value_iteration.exact_average_q (exact evaluation of pi_hat), which is a residual
and NOT a certified bound (D38): relative value iteration gives no bound on h.
Archive tol / span(V) to show which term dominates. The span is
the scale of the differences between actions in all three criteria: it removes the
g/beta offset of the discounted values and the arbitrary offset of the bias h. The same
tolerance is used to extract the greedy policy (D26) and to decide which actions are
epsilon-optimal (disagreement D, strictly optimal deferrals of E3).

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.1, 2.2, 4).
"""

import numpy as np
from scipy import sparse

from agents.baselines import b1_policy, local_policy
from env.exact_model import ExactModel, average_cost_data, discounted_data
from env.state import N_ACTIONS
from solvers.policy_evaluation import evaluate_policy, policy_matrix
from solvers.value_iteration import exact_average_q, greedy_actions, solve_average, state_min

TIE_REL_EPS = 1e-8  # epsilon of section 4 (config: exact.tie_rel_eps)
DEFER = 0


def tie_tolerance(q: np.ndarray, pair_start: np.ndarray, q_error: float = 0.0) -> float:
    """Return the tie tolerance of D38 for pair values q of one criterion.

    Parameters
    ----------
    q : numpy.ndarray
        Pair values Q(x, a), shape (n_pairs,).
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    q_error : float
        Error term of Q: certified bound of policy iteration ((i), (ii)) or Bellman
        residual of exact_average_q ((iii), not a certified bound; D38).

    Returns
    -------
    float
        Absolute tolerance, used for extraction and epsilon-optimality.
    """
    values = state_min(q, pair_start)
    return max(TIE_REL_EPS * max(1.0, values.max() - values.min()), 2.0 * q_error)


def average_optimum(
    data: tuple, pair_start: np.ndarray, global_states: np.ndarray, max_rel_gap: float
) -> dict:
    """Return pi_hat of (iii) with its exact Q, Bellman residual (D38) and evaluation.

    RVI, extraction (D26), exact Q of the extracted policy, extraction again with the
    tolerance of D38 using its residual. Checks the certificate T8 and that pi_hat is
    unichain (section 2.3).

    Parameters
    ----------
    data : tuple
        average_cost_data(model): kernel, mean cost, mean duration.
    pair_start : numpy.ndarray
        Pair offsets of the states.
    global_states : numpy.ndarray
        Global index of each local state (model.states).
    max_rel_gap : float
        T8 threshold on (g(pi_hat) - g_inf) / g(pi_hat) (config: exact.certificate_max_rel_gap).

    Returns
    -------
    dict
        policy, q, residual, tol, g_inf, evaluation, eps_opt.
    """
    solution = solve_average(*data, pair_start)
    policy = greedy_actions(
        solution.q, pair_start, global_states, tie_tolerance(solution.q, pair_start)
    )
    _, q, residual = exact_average_q(*data, pair_start, policy)
    policy = greedy_actions(q, pair_start, global_states, tie_tolerance(q, pair_start, residual))
    _, q, residual = exact_average_q(*data, pair_start, policy)
    evaluation = evaluate_policy(*data, pair_start, policy)
    eps_opt = (evaluation.gain - solution.g_inf) / evaluation.gain
    assert eps_opt <= max_rel_gap, f"T8 fails: eps_opt = {eps_opt}"
    assert evaluation.n_closed_classes == 1, "pi_hat is not unichain"
    return {
        "policy": policy, "q": q, "residual": residual,
        "tol": tie_tolerance(q, pair_start, residual), "g_inf": solution.g_inf,
        "evaluation": evaluation, "eps_opt": eps_opt,
    }  # fmt: skip


def action_gaps(q: np.ndarray, pair_start: np.ndarray) -> np.ndarray:
    """Return Q(x, a) - min_a' Q(x, a') for every pair, shape (n_pairs,)."""
    return q - np.repeat(state_min(q, pair_start), np.diff(pair_start))


def epsilon_optimal(q: np.ndarray, pair_start: np.ndarray, tol: float) -> np.ndarray:
    """Return the mask of epsilon-optimal pairs: Q(x, a) <= min_a' Q(x, a') + tol."""
    return action_gaps(q, pair_start) <= tol


def disagreement(
    policy: np.ndarray,
    optimal_mask: np.ndarray,
    pair_start: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Return D: mass of the decision states where the action of policy is not eps-optimal.

    Parameters
    ----------
    policy : numpy.ndarray
        Local action per state of the policy compared (e.g. pi*_(i)), shape (n_states,).
    optimal_mask : numpy.ndarray
        Epsilon-optimal pairs of the reference criterion (epsilon_optimal), shape (n_pairs,).
    pair_start : numpy.ndarray
        Pair offsets of the states.
    weights : numpy.ndarray
        Distribution over the states: mu*, the law of the epochs of pi* from x_0
        (Evaluation.stationary, D42), shape (n_states,).

    Returns
    -------
    float
        D in [0, 1].
    """
    decision = np.diff(pair_start) >= 2
    wrong = ~optimal_mask[pair_start[:-1] + policy]
    return float(weights[decision & wrong].sum())


def conditional_disagreement(d: float, stationary: np.ndarray, pair_start: np.ndarray) -> float:
    """Return D_cond = D / mu(decision states): D conditional on the decision states (D42)."""
    decision_mass = float(stationary[np.diff(pair_start) >= 2].sum())
    assert decision_mass > 0, "no decision state has positive mass"
    return d / decision_mass


def deferral_types(
    q: np.ndarray, policy: np.ndarray, pair_start: np.ndarray, tol: float
) -> dict[str, np.ndarray]:
    """Classify the deferrals of a policy (D26, plan P5).

    Returns masks over the states: 'imposed' (defer is the only action), 'voluntary'
    (defer chosen by policy in a decision state) and 'strictly_optimal' (in a decision
    state, defer is better than every other action by more than tol). 'strictly_optimal'
    is a property of q, not of the policy: for an exact policy extracted from q by D26 with
    the same tol, the strictly optimal deferrals are voluntary; the two masks differ for
    learned policies or for ties within tol.
    """
    n_actions = np.diff(pair_start)
    decision = n_actions >= 2
    defer_q = q[pair_start[:-1] + DEFER]
    others = np.where(np.arange(len(q)) == np.repeat(pair_start[:-1], n_actions), np.inf, q)
    best_other = state_min(others, pair_start)
    return {
        "imposed": ~decision,
        "voluntary": decision & (policy == DEFER),
        "strictly_optimal": decision & (defer_q < best_other - tol),
    }


def epoch_mean(
    pair_values: np.ndarray, stationary: np.ndarray, weights: sparse.csr_matrix
) -> float:
    """Mean over the epochs of a pair quantity under a policy: sum_x mu(x) (W v)(x).

    weights is the policy matrix W (solvers.policy_evaluation.policy_matrix), stationary
    the law of the epochs mu under the policy.
    """
    return float(stationary @ (weights @ pair_values))


def calibrate_gamma(model: ExactModel, beta_per_min: float) -> tuple[float, float]:
    """Return gamma = E_ref[exp(-beta Delta)] and the sensitivity exp(-beta E_ref[Delta]).

    Means over the epochs, under the stationary distribution of the reference policy B1
    reached from x_0 (section 2.2).

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario.
    beta_per_min : float
        beta = 1/H, per minute.

    Returns
    -------
    gamma : float
        Main calibration E_ref[exp(-beta Delta)].
    gamma_sensitivity : float
        exp(-beta E_ref[Delta]).
    """
    kernel, mean_cost, mean_delta = average_cost_data(model)
    _, _, mean_discount = discounted_data(model, beta_per_min)
    reference = local_policy(b1_policy(), model.states, model.pair_start)
    evaluation = evaluate_policy(kernel, mean_cost, mean_delta, model.pair_start, reference)
    weights = policy_matrix(model.pair_start, reference)
    gamma = epoch_mean(mean_discount, evaluation.stationary, weights)
    mean_epoch = epoch_mean(mean_delta, evaluation.stationary, weights)
    return gamma, float(np.exp(-beta_per_min * mean_epoch))


def optimality_gaps(
    gain: float, g_star: float, g_reference: float | None = None
) -> dict[str, float]:
    """Absolute, relative and normalised gaps of a gain to g* (section 4).

    The normalised gap (g - g*) / (g_ref - g*) is defined only if g_ref - g* > 1e-6 g*.
    """
    result = {"gap_abs": gain - g_star, "gap_rel": (gain - g_star) / g_star}
    if g_reference is not None and g_reference - g_star > 1e-6 * g_star:
        result["gap_norm"] = (gain - g_star) / (g_reference - g_star)
    else:
        result["gap_norm"] = float("nan")
    return result


def coverage(visits: np.ndarray, model: ExactModel, min_visits: int = 100) -> tuple[float, float]:
    """Return the global and decision coverage of a learner (RL-rule section 6).

    Parameters
    ----------
    visits : numpy.ndarray
        n(x, a) of a learner, shape (N_STATES, MAX_ACTIONS).
    model : ExactModel
        Exact model of the scenario (S_att and its legal pairs).
    min_visits : int
        A pair is covered if visited at least min_visits times (config:
        learning.coverage_min_visits).

    Returns
    -------
    global_coverage : float
        Fraction of the legal pairs of S_att that are covered.
    decision_coverage : float
        Same fraction over the pairs of the decision states (at least two actions).
    """
    n_actions = np.diff(model.pair_start)
    actions = np.arange(model.n_pairs) - np.repeat(model.pair_start[:-1], n_actions)
    covered = visits[np.repeat(model.states, n_actions), actions] >= min_visits
    decision = np.repeat(n_actions >= 2, n_actions)
    return float(covered.mean()), float(covered[decision].mean())


def n_decision_states(model: ExactModel) -> int:
    """Number of decision states (at least two legal actions) of S_att."""
    return int((N_ACTIONS[model.states] >= 2).sum())
