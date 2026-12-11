"""Shared fixtures: exact models built once per test session."""

from functools import cache

import pytest

from env.exact_model import build_model
from env.params import load_params
from scenarios import CONFIG


@cache
def exact_model(sigma: float, rho: float):
    """Exact model of a scenario, built once per test session."""
    return build_model(load_params(CONFIG, sigma=sigma, rho=rho))


@pytest.fixture
def model_of():
    """Return the cached builder of exact models."""
    return exact_model
