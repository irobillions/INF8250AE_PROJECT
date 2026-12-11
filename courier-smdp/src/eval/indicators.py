"""Operational and mechanism indicators of a policy on the exact model (E1, E3, E4).

Weighting (D42):
- per-minute (physical time) means for the operational metrics: an epoch of pair (x, a)
  weighs mu(x) W(x, a) Delta_bar(x, a), since N and the busy couriers are constant during
  the interval. E[N], refusal rate b, W = E[N] / (lambda (1 - b)) (Little), utilisation
  U = E[busy couriers after the assignment] / K.
- per-epoch means (law mu of the epochs) for the decision frequencies and the mechanism
  indicators: frequency of "defer", frequency of the phantom epochs (states with a single
  action), CV(Delta), R_inter = Var_mu(E[Delta | x, a]) / Var(Delta), CV(tau) over the
  assignments, CV(xi).

mu is the stationary law of the epochs from the start x_0 (solvers.policy_evaluation). The
per-minute ratios are only defined for a unichain policy: for a multichain one, mu mixes the
closed classes and the ratio of mixed sums is not the mixture of the per-class ratios.

Frozen model: docs/modelisation-figee.md is authoritative (sections 1.5, 1.6 and 4).
"""

from dataclasses import dataclass

import numpy as np

from env.exact_model import GEOMETRIC, ExactModel
from env.params import N_COURIERS, PICKUP_MIN
from env.state import ACTION_ORDERS, COURIER_CLASS, COURIER_IS_IDLE, COURIER_PAIRS, N_QUEUES
from env.transition import trip_minutes
from solvers.policy_evaluation import Evaluation, policy_matrix

DEFER = 0
ZERO_RATE = 1e-12  # rates below this (per minute) are treated as zero


@dataclass(frozen=True)
class PairIndicators:
    """Per-pair quantities of the exact model, shape (n_pairs,) each.

    delta_mean, delta_sq: E[Delta | x, a] and E[Delta^2 | x, a]; refuse_prob: probability of a
    refusal at the end of the transition; n_orders: N during the interval; busy_after: busy
    couriers after the assignment; n_assigned: orders assigned; tau_sum, tau_sq: sums over
    the assigned orders of E_xi[tau] and E_xi[tau^2].
    """

    delta_mean: np.ndarray
    delta_sq: np.ndarray
    refuse_prob: np.ndarray
    n_orders: np.ndarray
    busy_after: np.ndarray
    n_assigned: np.ndarray
    tau_sum: np.ndarray
    tau_sq: np.ndarray


def busy_couriers(global_state: int) -> int:
    """Number of busy couriers in a state, before the decision."""
    pair = global_state // N_QUEUES
    return int((~COURIER_IS_IDLE[COURIER_PAIRS[pair]]).sum())


def pair_indicators(model: ExactModel) -> PairIndicators:
    """Compute the per-pair quantities of the exact model."""
    params = model.params
    lam = params.arrival_prob
    out_pair = np.repeat(np.arange(model.n_pairs), np.diff(model.out_start))
    geometric = model.out_delta == GEOMETRIC
    delta = np.where(geometric, 1.0 / lam, model.out_delta)
    delta_sq = np.where(geometric, (2.0 - lam) / lam**2, model.out_delta.astype(float) ** 2)
    per_pair = lambda values: np.bincount(  # noqa: E731
        out_pair, weights=model.out_prob * values, minlength=model.n_pairs
    )
    n_actions = np.diff(model.pair_start)
    actions = np.arange(model.n_pairs) - np.repeat(model.pair_start[:-1], n_actions)
    states = np.repeat(model.states, n_actions)
    xis = np.array(params.xi_values)
    trip_mean = np.zeros((3, 3))
    trip_sq = np.zeros((3, 3))
    for courier_class in range(3):
        for order_class in range(3):
            taus = np.array(
                [trip_minutes(PICKUP_MIN + courier_class + order_class, xi) for xi in xis]
            )
            trip_mean[courier_class, order_class] = taus.mean()
            trip_sq[courier_class, order_class] = (taus.astype(float) ** 2).mean()
    tau_sum = np.zeros(model.n_pairs)
    tau_sq = np.zeros(model.n_pairs)
    n_assigned = np.zeros(model.n_pairs, dtype=np.int64)
    busy_after = np.zeros(model.n_pairs, dtype=np.int64)
    for k, (state, action) in enumerate(zip(states, actions, strict=True)):
        couriers = COURIER_PAIRS[state // N_QUEUES]
        busy_after[k] = busy_couriers(state)
        for rank in range(2):
            order = ACTION_ORDERS[state, action, rank]
            if order >= 0:
                courier_class = COURIER_CLASS[couriers[rank]]
                tau_sum[k] += trip_mean[courier_class, order]
                tau_sq[k] += trip_sq[courier_class, order]
                n_assigned[k] += 1
                busy_after[k] += 1
    return PairIndicators(
        delta_mean=per_pair(delta),
        delta_sq=per_pair(delta_sq),
        refuse_prob=per_pair(model.out_refused.astype(float)),
        n_orders=model.pair_n_orders.astype(float),
        busy_after=busy_after,
        n_assigned=n_assigned,
        tau_sum=tau_sum,
        tau_sq=tau_sq,
    )


def pair_weights(model: ExactModel, policy: np.ndarray, stationary: np.ndarray) -> np.ndarray:
    """Law of the epochs over the pairs: mu(x) W(x, a), shape (n_pairs,)."""
    return policy_matrix(model.pair_start, policy).T @ stationary


def defer_frequency(model: ExactModel, weights: np.ndarray, stationary: np.ndarray) -> tuple:
    """Frequency of "defer" in the decision states, per epoch and given a decision state.

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario.
    weights : numpy.ndarray
        Law over the pairs, mu(x) W(x, a) (pair_weights), shape (n_pairs,).
    stationary : numpy.ndarray
        The law mu over the states used for weights, shape (n_states,).

    Returns
    -------
    tuple of float
        (mass of the defer pairs of the decision states, same mass / mu(decision states)).
    """
    decision = np.diff(model.pair_start) >= 2
    defer_mass = float(weights[model.pair_start[:-1][decision] + DEFER].sum())
    return defer_mass, defer_mass / float(stationary[decision].sum())


def policy_indicators(
    model: ExactModel,
    pairs: PairIndicators,
    policy: np.ndarray,
    evaluation: Evaluation,
) -> dict[str, float]:
    """Operational (per minute) and mechanism (per epoch) indicators of a policy (D42).

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario.
    pairs : PairIndicators
        pair_indicators(model).
    policy : numpy.ndarray
        Local policy: action per state, or probabilities per pair.
    evaluation : Evaluation
        evaluate_policy of this policy from x_0; its law of the epochs weighs the pairs.

    Returns
    -------
    dict
        mean_N, reject_rate, W, utilisation (per minute); mean_delta, cv_delta, r_inter,
        phantom_freq, defer_freq, defer_freq_decision, cv_tau, cv_xi (per epoch).

    Raises
    ------
    ValueError
        If the policy is multichain (per-minute ratios undefined, see the module docstring).
    """
    if evaluation.n_closed_classes != 1:
        raise ValueError("per-minute indicators need a unichain policy")
    stationary = evaluation.stationary
    lam = model.params.arrival_prob
    weights = pair_weights(model, policy, stationary)
    minutes = weights @ pairs.delta_mean  # mean duration of an epoch
    mean_n = weights @ (pairs.n_orders * pairs.delta_mean) / minutes
    reject_rate = (weights @ pairs.refuse_prob) / minutes / lam
    utilisation = weights @ (pairs.busy_after * pairs.delta_mean) / minutes / N_COURIERS
    var_delta = weights @ pairs.delta_sq - minutes**2
    var_between = weights @ pairs.delta_mean**2 - minutes**2
    defer_freq, defer_freq_decision = defer_frequency(model, weights, stationary)
    assignments = weights @ pairs.n_assigned
    if assignments > ZERO_RATE:
        tau_mean = weights @ pairs.tau_sum / assignments
        tau_var = weights @ pairs.tau_sq / assignments - tau_mean**2
        cv_tau = float(np.sqrt(max(tau_var, 0.0)) / tau_mean)
    else:  # no assignment
        cv_tau = float("nan")
    accepted = lam * (1.0 - reject_rate)
    xis = np.array(model.params.xi_values)
    return {
        "mean_N": float(mean_n),
        "reject_rate": float(reject_rate),
        "W": float(mean_n / accepted) if accepted > ZERO_RATE else float("nan"),
        "utilisation": float(utilisation),
        "mean_delta": float(minutes),
        "cv_delta": float(np.sqrt(max(var_delta, 0.0)) / minutes),
        "r_inter": float(var_between / var_delta) if var_delta > 0 else float("nan"),
        "phantom_freq": float(stationary[np.diff(model.pair_start) < 2].sum()),
        "defer_freq": defer_freq,
        "defer_freq_decision": defer_freq_decision,
        "cv_tau": cv_tau,
        "cv_xi": float(xis.std() / xis.mean()),
    }
