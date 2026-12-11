"""Diagnostic of investigation A1 (decision D40): bias of Q-learning at the calibrated gamma.

Common random streams and exploration draws (seed 0, sigma = 0, rho = 0.5, criterion (i),
gamma calibrated at H = 60)
from Q0 = 0 and from Q0 = Q* (exact; the trajectories diverge once the greedy actions
differ), for kappa in {0.6, 0.8, 1.0} and B in {2e6, 8e6}.
Writes the signed relative error of Q per stratum of visits and the gap of the final greedy
policy. Q0 = Q* is a numerical diagnostic only, never used in the main experiments (D40).
Output: results/diagnostics/a1/<timestamp>/a1.csv, config.yaml and meta.json.

Usage, from courier-smdp/:  python experiments/diagnose_a1.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.qlearning import PER_DECISION, Q_INITIAL, qlearning_from  # noqa: E402
from env.exact_model import average_cost_data, build_model  # noqa: E402
from env.params import load_params  # noqa: E402
from env.simulator import make_exploration_draws, make_streams  # noqa: E402
from env.state import MAX_ACTIONS, N_STATES  # noqa: E402
from eval.archive import new_run_dir, write_csv, write_meta  # noqa: E402
from eval.metrics import average_optimum, calibrate_gamma  # noqa: E402
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import solve_discounted  # noqa: E402

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
SIGMA, RHO, SEED, HORIZON = 0.0, 0.5, 0, 60
KAPPAS = (0.6, 0.8, 1.0)
BUDGETS = (2_000_000, 8_000_000)
STRATA = ((100, 1_000), (1_000, 10_000), (10_000, None))


def main() -> None:
    """Run the diagnostic and write the archive."""
    out = new_run_dir("diagnostics/a1", CONFIG)
    params = load_params(CONFIG, sigma=SIGMA, rho=RHO)
    model = build_model(params)
    data = average_cost_data(model)
    gamma, _ = calibrate_gamma(model, 1 / HORIZON)
    _, q_star, _ = solve_discounted(gamma * data[0], data[1], model.pair_start)
    g_star = average_optimum(data, model.pair_start, model.states, 1e-6)["evaluation"].gain
    n_actions = np.diff(model.pair_start)
    pair_states = np.repeat(model.states, n_actions)
    pair_actions = np.arange(model.n_pairs) - np.repeat(model.pair_start[:-1], n_actions)
    rows = []
    for budget in BUDGETS:
        streams = make_streams(params, seed=SEED, n_arrivals=budget + 1)
        explore = make_exploration_draws(seed=SEED, n_transitions=budget)
        for kappa in KAPPAS:
            for start in ("zero", "q_star"):
                q = np.full((N_STATES, MAX_ACTIONS), Q_INITIAL)
                if start == "q_star":
                    q[pair_states, pair_actions] = q_star
                q, visits, policies = qlearning_from(
                    q, PER_DECISION, gamma, 0.0, kappa, params.rejection_cost, budget, 1,
                    *streams, *explore,
                )  # fmt: skip
                gain = evaluate_policy(*data, model.pair_start, policies[-1][model.states]).gain
                relative = (q[pair_states, pair_actions] - q_star) / q_star
                visited = visits[pair_states, pair_actions]
                for low, high in STRATA:
                    mask = (visited >= low) & (visited < (high or np.inf))
                    rows.append({
                        "budget": budget, "kappa": kappa, "q0": start,
                        "visits_min": low, "visits_max": high or "inf",
                        "n_pairs": int(mask.sum()),
                        "mean_signed_rel_error": float(relative[mask].mean()),
                        "median_abs_rel_error": float(np.median(np.abs(relative[mask]))),
                        "policy_gap_rel": (gain - g_star) / g_star,
                    })  # fmt: skip
                print(f"B={budget} kappa={kappa} q0={start} done", flush=True)
    write_csv(out / "a1.csv", rows)
    write_meta(out, {"experiment": "A1 diagnostic (D40)", "sigma": SIGMA, "rho": RHO,
                     "seed": SEED, "horizon_min": HORIZON, "gamma": gamma,
                     "g_star": g_star})  # fmt: skip
    print(f"archive written to {out}")


if __name__ == "__main__":
    main()
