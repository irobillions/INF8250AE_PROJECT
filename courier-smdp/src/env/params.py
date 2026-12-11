"""Scenario parameters.

Loads an experiment YAML into an immutable parameter object. Computes the Bernoulli arrival
probability lambda = rho * K / E[tau0] (= 6 rho / 11 for the frozen model) and the 5
equiprobable values of the trip-time factor xi by log-space calibration:
xi_i = n exp(kappa z_i) / sum_j exp(kappa z_j), z_i = normal quantile-bin medians, kappa
solved so that CV(xi) = sigma exactly (asserted).

Frozen model: docs/modelisation-figee.md is authoritative (sections 1.1, 1.3, 1.5, 1.6).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq
from scipy.stats import norm

# Structural constants of the frozen model. The state encoding (state.py) is specialised to
# these values, so they are not configurable: load_params only checks that the YAML agrees.
N_COURIERS = 2  # K
QUEUE_CAPACITY = 2  # Q
N_DISTANCE_CLASSES = 3  # distance to the restaurant, d in {0, 1, 2}
PICKUP_MIN = 1  # constant term of the nominal trip time tau0 = PICKUP_MIN + d_u + d_v
N_XI_VALUES = 5  # equiprobable values of the trip-time factor xi
# The longest trip, max(1, floor(5 xi_max + 0.5)), is 14 minutes at sigma = 1 and would be
# 15 from sigma ~ 1.008: the bound below holds only together with the three constants above.
SIGMA_MAX = 1.0
TRIP_MAX_MIN = 14
MAX_REMAINING_MIN = TRIP_MAX_MIN - 1  # remaining time observed at an epoch (Delta >= 1)

# Tolerance of the asserted identities mean(xi) = 1 and CV(xi) = sigma.
XI_TOL = 1e-12
# Tolerance on the sum of the destination probabilities read from the YAML.
PROB_TOL = 1e-12
# Root search on the calibration exponent kappa of xi (not the step-size exponent of the
# learners): CV(xi) is 0 at kappa = 0 and increases with kappa. The absolute tolerance on
# kappa is tighter than the brentq default (2e-12), which would not guarantee XI_TOL.
XI_KAPPA_MAX = 50.0
XI_KAPPA_XTOL = 1e-15


@dataclass(frozen=True)
class Params:
    """Parameters of one scenario (sigma, rho). Time is in minutes; costs are minimised.

    Attributes
    ----------
    sigma : float
        Trip-time variability, CV of xi.
    rho : float
        Nominal load.
    arrival_prob : float
        lambda: probability of one order arrival per minute (Bernoulli).
    xi_values : tuple of float
        Equiprobable values of the trip-time factor xi, increasing, mean 1, CV = sigma.
    distance_probs : tuple of float
        Probability of each destination distance class d = 0, 1, 2.
    rejection_cost : float
        c_rej, cost of a refused order, in equivalent waiting minutes.
    """

    sigma: float
    rho: float
    arrival_prob: float
    xi_values: tuple[float, ...]
    distance_probs: tuple[float, ...]
    rejection_cost: float


def arrival_probability(rho: float, distance_probs: tuple[float, ...]) -> float:
    """Return lambda, the arrival probability per minute for which the nominal load is rho.

    At most one order arrives per minute, so the arrival rate is a Bernoulli probability.
    rho = lambda * E[tau0] / K, with E[tau0] = PICKUP_MIN + 2 E[d]: by the telescoping
    argument, the start class of a trip is distributed like a served destination, whatever
    the policy. The frozen model gives E[tau0] = 11/3, hence lambda = 6 rho / 11.

    Parameters
    ----------
    rho : float
        Nominal load, > 0.
    distance_probs : tuple of float
        Probability of each destination distance class d = 0, 1, 2.

    Returns
    -------
    float
        Arrival probability per minute, in (0, 1].

    Raises
    ------
    ValueError
        If rho is not positive or gives a probability above 1.
    """
    if rho <= 0:
        raise ValueError(f"rho must be positive, got {rho}")
    mean_distance = float(np.dot(np.arange(len(distance_probs)), distance_probs))
    arrival_prob = rho * N_COURIERS / (PICKUP_MIN + 2 * mean_distance)
    if arrival_prob > 1:
        raise ValueError(f"rho = {rho} gives a Bernoulli arrival probability {arrival_prob} > 1")
    return arrival_prob


def _xi_from_kappa(kappa: float, z: np.ndarray) -> np.ndarray:
    """Return the values n exp(kappa z_i) / sum_j exp(kappa z_j), whose mean is 1."""
    weights = np.exp(kappa * z)
    return len(z) * weights / weights.sum()


def _cv(values: np.ndarray) -> float:
    """Coefficient of variation of equiprobable values (population standard deviation)."""
    return float(values.std() / values.mean())


def calibrate_xi(sigma: float) -> np.ndarray:
    """Return the N_XI_VALUES equiprobable values of xi, with mean 1 and CV exactly sigma.

    Log-space calibration: xi_i = n exp(kappa z_i) / sum_j exp(kappa z_j), where z_i is the
    median of the i-th of n equiprobable bins of the standard normal law, and kappa >= 0 is
    solved so that CV(xi) = sigma.

    Parameters
    ----------
    sigma : float
        Target coefficient of variation, 0 <= sigma < 2 (the CV of 5 equiprobable values
        with mean 1 is below sqrt(5 - 1)).

    Returns
    -------
    numpy.ndarray
        Increasing values of xi, shape (N_XI_VALUES,).

    Raises
    ------
    ValueError
        If sigma is outside the reachable range.
    """
    z = norm.ppf((np.arange(N_XI_VALUES) + 0.5) / N_XI_VALUES)
    cv_max = _cv(_xi_from_kappa(XI_KAPPA_MAX, z))
    if not 0 <= sigma < cv_max:
        raise ValueError(f"sigma must be in [0, {cv_max:.3f}), got {sigma}")
    if sigma == 0:
        kappa = 0.0
    else:
        kappa = brentq(
            lambda k: _cv(_xi_from_kappa(k, z)) - sigma, 0.0, XI_KAPPA_MAX, xtol=XI_KAPPA_XTOL
        )
    xi = _xi_from_kappa(kappa, z)
    assert abs(xi.mean() - 1) < XI_TOL, f"mean(xi) = {xi.mean()} is not 1"
    assert abs(_cv(xi) - sigma) < XI_TOL, f"CV(xi) = {_cv(xi)} is not sigma = {sigma}"
    return xi


def _check_frozen(env: dict) -> None:
    """Fail early if the YAML disagrees with the structural constants of the frozen model."""
    expected = {
        "n_couriers": N_COURIERS,
        "queue_capacity": QUEUE_CAPACITY,
        "distance_classes": list(range(N_DISTANCE_CLASSES)),
        "pickup_minutes": PICKUP_MIN,
        "xi_n_values": N_XI_VALUES,
        "trip_max_minutes": TRIP_MAX_MIN,
        "tick_minutes": 1,
        "rounding": "half_up",
        "arrivals": "bernoulli",
    }
    for key, value in expected.items():
        if env.get(key) != value:  # a missing key fails with the same clear message
            raise ValueError(
                f"env.{key} = {env.get(key)!r}, but the frozen model requires {value!r} "
                "(docs/modelisation-figee.md)"
            )


def load_params(config_path: str | Path, sigma: float, rho: float) -> Params:
    """Load the environment section of an experiment YAML for the scenario (sigma, rho).

    Parameters
    ----------
    config_path : str or pathlib.Path
        Path of the YAML file (for example experiments/configs/default.yaml).
    sigma : float
        Trip-time variability, CV of xi, in [0, SIGMA_MAX].
    rho : float
        Nominal load.

    Returns
    -------
    Params
        Immutable scenario parameters, with lambda and the values of xi computed.

    Raises
    ------
    ValueError
        If the YAML disagrees with the frozen model, if the destination probabilities or
        the rejection cost are invalid, or if sigma or rho is out of range.
    """
    with open(config_path, encoding="utf-8") as file:
        env = yaml.safe_load(file)["env"]
    _check_frozen(env)
    if sigma > SIGMA_MAX:
        raise ValueError(
            f"sigma = {sigma} > {SIGMA_MAX}: trips could exceed {TRIP_MAX_MIN} minutes, "
            "which the state encoding does not represent"
        )

    distance_probs = tuple(float(p) for p in env["distance_probs"])
    if len(distance_probs) != N_DISTANCE_CLASSES or min(distance_probs) < 0:
        raise ValueError(f"env.distance_probs must be {N_DISTANCE_CLASSES} probabilities")
    if abs(sum(distance_probs) - 1) > PROB_TOL:
        raise ValueError(f"env.distance_probs sums to {sum(distance_probs)}, not 1")
    if env["rejection_cost"] < 0:
        raise ValueError(f"env.rejection_cost must be >= 0, got {env['rejection_cost']}")

    return Params(
        sigma=float(sigma),
        rho=float(rho),
        arrival_prob=arrival_probability(rho, distance_probs),
        xi_values=tuple(float(x) for x in calibrate_xi(sigma)),
        distance_probs=distance_probs,
        rejection_cost=float(env["rejection_cost"]),
    )
