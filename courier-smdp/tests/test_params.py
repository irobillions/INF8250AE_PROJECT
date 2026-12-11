"""Scenario parameters: lambda = 6 rho / 11 and the calibration of xi.

Reference values: docs/modelisation-figee.md, sections 1.3 and 1.5.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from env.params import (
    MAX_REMAINING_MIN,
    TRIP_MAX_MIN,
    XI_TOL,
    Params,
    arrival_probability,
    calibrate_xi,
    load_params,
)

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"

# Table "Valeurs de xi" of the frozen model, given to 3 decimals.
XI_TABLE = {
    0.0: (1.0, 1.0, 1.0, 1.0, 1.0),
    0.25: (0.671, 0.834, 0.969, 1.126, 1.400),
    0.5: (0.418, 0.649, 0.881, 1.195, 1.857),
    1.0: (0.117, 0.301, 0.581, 1.119, 2.882),
}
# Row "Taux d'arrivee" of the frozen model, given to 4 decimals.
LAMBDA_TABLE = {0.5: 0.2727, 0.8: 0.4364, 1.0: 0.5455, 1.2: 0.6545}

# One wrong value for each key that the frozen model fixes.
WRONG_FROZEN_VALUES = {
    "n_couriers": 3,
    "queue_capacity": 3,
    "distance_classes": [0, 1],
    "pickup_minutes": 2,
    "xi_n_values": 7,
    "trip_max_minutes": 15,
    "tick_minutes": 2,
    "rounding": "half_even",
    "arrivals": "poisson",
}


def _config() -> dict:
    with open(CONFIG, encoding="utf-8") as file:
        return yaml.safe_load(file)


def _write(config: dict, tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_tables_cover_the_configured_scenarios():
    scenarios = _config()["scenarios"]
    assert sorted(XI_TABLE) == scenarios["sigma"]
    assert sorted(LAMBDA_TABLE) == scenarios["rho"]


def test_trip_and_remaining_time_bounds():
    # Section 1.3: a trip lasts at most 14 min and Delta >= 1, so r <= 13 at an epoch.
    assert (TRIP_MAX_MIN, MAX_REMAINING_MIN) == (14, 13)


@pytest.mark.parametrize("rho", sorted(LAMBDA_TABLE))
def test_arrival_probability_is_6_rho_over_11(rho):
    params = load_params(CONFIG, sigma=0.0, rho=rho)
    assert params.arrival_prob == pytest.approx(6 * rho / 11, rel=1e-12)
    assert round(params.arrival_prob, 4) == LAMBDA_TABLE[rho]


@pytest.mark.parametrize("sigma", sorted(XI_TABLE))
def test_xi_matches_the_frozen_table(sigma):
    xi = np.array(load_params(CONFIG, sigma=sigma, rho=0.8).xi_values)
    assert np.allclose(xi, XI_TABLE[sigma], rtol=0, atol=5e-4)  # 3 decimals
    assert abs(xi.mean() - 1) < XI_TOL
    assert abs(xi.std() - sigma) < XI_TOL  # mean is 1, so the CV is the standard deviation
    assert np.all(np.diff(xi) >= 0)


def test_xi_is_exactly_one_without_variability():
    assert calibrate_xi(0.0).tolist() == [1.0] * 5


@pytest.mark.parametrize("sigma", [-0.1, 2.0])
def test_xi_rejects_unreachable_cv(sigma):
    # Five equiprobable values with mean 1 have a CV below sqrt(5 - 1) = 2.
    with pytest.raises(ValueError, match="sigma"):
        calibrate_xi(sigma)


def test_sigma_above_one_is_rejected():
    # From sigma ~ 1.008 the longest trip is 15 min, beyond the state encoding (r <= 13).
    with pytest.raises(ValueError, match="sigma"):
        load_params(CONFIG, sigma=1.01, rho=0.8)


def test_arrival_probability_rejects_invalid_load():
    probs = load_params(CONFIG, sigma=0.0, rho=0.5).distance_probs
    with pytest.raises(ValueError, match="rho"):
        arrival_probability(0.0, probs)
    with pytest.raises(ValueError, match="arrival probability"):
        arrival_probability(2.0, probs)  # lambda = 12/11 > 1


def test_params_are_immutable_and_complete():
    params = load_params(CONFIG, sigma=0.5, rho=1.2)
    assert isinstance(params, Params)
    assert (params.sigma, params.rho) == (0.5, 1.2)
    assert params.rejection_cost == 30
    assert params.distance_probs == pytest.approx((1 / 9, 4 / 9, 4 / 9))
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.rho = 1.0


@pytest.mark.parametrize("key", sorted(WRONG_FROZEN_VALUES))
def test_config_must_agree_with_the_frozen_model(key, tmp_path):
    config = _config()
    config["env"][key] = WRONG_FROZEN_VALUES[key]
    with pytest.raises(ValueError, match=key):
        load_params(_write(config, tmp_path), sigma=0.0, rho=0.5)


def test_missing_frozen_key_is_reported(tmp_path):
    config = _config()
    del config["env"]["rounding"]
    with pytest.raises(ValueError, match="rounding"):
        load_params(_write(config, tmp_path), sigma=0.0, rho=0.5)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("distance_probs", [0.5, 0.5]),  # wrong length
        ("distance_probs", [-0.1, 0.6, 0.5]),  # negative probability
        ("distance_probs", [0.2, 0.45, 0.45]),  # sums to 1.1
        ("rejection_cost", -1),
    ],
)
def test_invalid_config_values_are_rejected(key, value, tmp_path):
    config = _config()
    config["env"][key] = value
    with pytest.raises(ValueError, match=key):
        load_params(_write(config, tmp_path), sigma=0.0, rho=0.5)
