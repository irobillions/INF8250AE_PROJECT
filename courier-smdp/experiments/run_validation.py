"""Archive the validation of T1 to T11 (decision D37).

Runs the test suite (pytest, JUnit report) and writes:
- measurements.csv: the errors that the tests record themselves (record_property: T1
  statistics, T2 proportionality error, T3 learner errors, T6 values, T10 components),
  with the seeds and parameters in the test ids;
- scenarios.csv: per scenario, the sizes of S_att, the certificate of T8 (g(pi_hat), g_inf,
  eps_opt, unichain), the error of Q of (iii) and tol / span (D38), the invariance gaps of
  T9, the gamma calibration;
- t4_small_beta.csv: the gaps of T4;
- config.yaml, meta.json (versions, git hash, dirty flag) and git_diff.patch if the tree
  differs from the commit.
Output: results/validation/<timestamp>/.

Usage, from courier-smdp/:  python experiments/run_validation.py
"""

import csv
import json
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numba
import numpy as np
import pytest
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env.exact_model import (  # noqa: E402
    average_cost_data,
    build_model,
    discounted_data,
    macro_data,
)
from env.params import load_params  # noqa: E402
from eval.metrics import calibrate_gamma, n_decision_states, tie_tolerance  # noqa: E402
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import (  # noqa: E402
    exact_average_q,
    greedy_actions,
    solve_average,
    solve_discounted,
    state_min,
)

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
T4_BETAS = (1e-1, 1e-2, 1e-3, 1e-4)
BETA_MAIN = 1 / 60


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _macro_pair_start(model, macro):
    return np.concatenate(([0], np.cumsum(np.diff(model.pair_start)[macro.decision_states])))


def scenario_rows(config: dict) -> list[dict]:
    """Sizes, certificate T8, invariance T9 and gamma calibration for every scenario."""
    rows = []
    for sigma in config["scenarios"]["sigma"]:
        for rho in config["scenarios"]["rho"]:
            model = build_model(load_params(CONFIG, sigma=sigma, rho=rho))
            data = average_cost_data(model)
            solution = solve_average(*data, model.pair_start)
            tol = tie_tolerance(solution.q, model.pair_start)
            policy = greedy_actions(solution.q, model.pair_start, model.states, tol)
            evaluation = evaluate_policy(*data, model.pair_start, policy)
            _, q_exact, residual_iii = exact_average_q(*data, model.pair_start, policy)
            tol_iii = tie_tolerance(q_exact, model.pair_start, residual_iii)
            values = state_min(q_exact, model.pair_start)
            macro = macro_data(model, BETA_MAIN)
            macro_start = _macro_pair_start(model, macro)
            data_b = (macro.kernel, macro.mean_cost, macro.mean_delta)
            g_b = solve_average(*data_b, macro_start).g_sup
            values_a, _, q_error = solve_discounted(
                *discounted_data(model, BETA_MAIN)[:2], model.pair_start
            )
            values_b, _, _ = solve_discounted(
                macro.discounted_kernel, macro.mean_cost_beta, macro_start
            )
            kept = values_a[macro.decision_states]
            gammas = {
                f"gamma_H{h}": calibrate_gamma(model, 1 / h)[0]
                for h in config["criteria"]["horizons_minutes"]
            }
            rows.append(
                {
                    "sigma": sigma,
                    "rho": rho,
                    "n_states": model.n_states,
                    "n_pairs": model.n_pairs,
                    "n_decision_states": n_decision_states(model),
                    "n_pairs_B": len(macro.decision_pairs),
                    "g_pi_hat": evaluation.gain,
                    "g_inf": solution.g_inf,
                    "eps_opt": (evaluation.gain - solution.g_inf) / evaluation.gain,
                    "unichain": evaluation.n_closed_classes == 1,
                    "rvi_iterations": solution.n_iterations,
                    "bellman_residual_iii": residual_iii,  # not a certified bound (D38)
                    "tol_over_span_iii": tol_iii / (values.max() - values.min()),
                    "t9b_rel_gap": float(np.abs(values_b - kept).max() / np.abs(kept).max()),
                    "t9c_rel_gap": abs(g_b - solution.g_sup) / solution.g_sup,
                    "q_error_bound_ii_H60": q_error,  # certified bound (D38)
                    "blocking_gain": evaluate_policy(
                        *data, model.pair_start, np.zeros(model.n_states, dtype=np.int64)
                    ).gain,
                    **gammas,
                }
            )
            print(f"scenario sigma={sigma} rho={rho} done", flush=True)
    return rows


def t4_rows() -> list[dict]:
    """Relative gap g(pi*_beta) - g* for beta -> 0 (scenarios of the test)."""
    rows = []
    for sigma, rho in [(0.0, 0.5), (1.0, 1.2), (0.5, 0.8)]:
        model = build_model(load_params(CONFIG, sigma=sigma, rho=rho))
        data = average_cost_data(model)
        g_star = solve_average(*data, model.pair_start).g_sup
        for beta in T4_BETAS:
            _, q, q_error = solve_discounted(*discounted_data(model, beta)[:2], model.pair_start)
            policy = greedy_actions(
                q, model.pair_start, model.states, tie_tolerance(q, model.pair_start, q_error)
            )
            gain = evaluate_policy(*data, model.pair_start, policy).gain
            rows.append(
                {"sigma": sigma, "rho": rho, "beta": beta, "gap_rel": (gain - g_star) / g_star}
            )
    return rows


def measurement_rows(junit_xml: Path) -> list[dict]:
    """Values recorded by the tests with record_property, one row per test and value."""
    rows = []
    for case in ET.parse(junit_xml).iter("testcase"):
        for prop in case.iter("property"):
            rows.append(
                {
                    "test": f"{case.get('classname')}::{case.get('name')}",
                    "name": prop.get("name"),
                    "value": prop.get("value"),
                }
            )
    return rows


def main() -> None:
    """Run pytest and write the validation archive."""
    out = ROOT / "results" / "validation" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    shutil.copy(CONFIG, out / "config.yaml")
    pytest_run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", f"--junitxml={out / 'pytest.xml'}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    (out / "pytest.log").write_text(pytest_run.stdout + pytest_run.stderr, encoding="utf-8")
    _write_csv(out / "scenarios.csv", scenario_rows(config))
    _write_csv(out / "t4_small_beta.csv", t4_rows())
    measurements = measurement_rows(out / "pytest.xml")
    assert measurements, "no recorded measurement: check junit_family in pyproject.toml"
    _write_csv(out / "measurements.csv", measurements)
    diff = _git("diff", "HEAD", "--", "src", "tests", "experiments", "pyproject.toml")
    if diff:
        (out / "git_diff.patch").write_text(diff + "\n", encoding="utf-8")
    meta = {
        "timestamp": out.name,
        "git_hash": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "src", "tests", "experiments")),
        "pytest": pytest.__version__,
        "pytest_exit_code": pytest_run.returncode,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "pyyaml": yaml.__version__,
        "seeds": "in the test ids of measurements.csv (T1, T3)",
        "beta_main_per_min": BETA_MAIN,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"pytest exit code {pytest_run.returncode}; archive written to {out}")
    if pytest_run.returncode != 0:
        sys.exit(pytest_run.returncode)


if __name__ == "__main__":
    main()
