"""Scenario grid and configuration path shared by the tests."""

from pathlib import Path

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"
SIGMAS = (0.0, 0.25, 0.5, 1.0)
RHOS = (0.5, 0.8, 1.0, 1.2)
