"""Diagnostic of R3 (exploratory, plan P9): through which channel does (i) lose in version B?

For each of the 16 scenarios at H = 60 and each policy pi in {pi*, pi_(i)-A, pi_(i)-B and
pi_(i)-B without defer at the gamma of A (main comparison of R3), the same two at the gamma
recalibrated on B (sensitivity), pi_epoch-B (optimal average cost per true decision in B,
ties broken by D26)}, "without defer" being the counterfactual where defer is removed in every
decision state before (i)-B is solved again, each evaluated exactly in A from x_0 (D33):
- g(pi) and its gap to g*;
- r_A(pi) = epochs per minute, r_B(pi) = true decisions per minute (mu(decision) / sum mu Delta);
- cost per true decision g / r_B;
- frequency of defer under the policy's own law of the epochs (per decision state);
- refusal rate b and W (operational indicators, D42).
Signatures of the explanation formulated AFTER the preliminary measurements of R3 (journal
S12; exploratory, not a prediction): (a) r_B of (i)-B much larger than r_B of pi*, more than g
is; (b) (i)-B defers much more than pi*; (c) r_A varies little across policies, r_B a lot.
Counterfactual: if (i)-B without defer falls back near the gap of A, the main channel is
"defer". This is a diagnostic, not a change of the model.

Output: results/diagnostics/r3/<timestamp>/r3_mechanism.csv, config.yaml, meta.json.
Usage, from courier-smdp/:  python experiments/diagnose_r3.py
"""

import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from env.exact_model import average_cost_data, build_model, macro_data  # noqa: E402
from env.params import load_params  # noqa: E402
from eval.archive import new_run_dir, write_csv, write_meta  # noqa: E402
from eval.indicators import pair_indicators, policy_indicators  # noqa: E402
from eval.metrics import average_optimum, calibrate_gamma, tie_tolerance  # noqa: E402
from run_robustness import HORIZON, discounted_optimum, gamma_b_reference  # noqa: E402
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import greedy_actions, solve_discounted  # noqa: E402

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
DEFER = 0


def solve_b(model, macro, macro_start: np.ndarray, gamma: float, defer: bool) -> np.ndarray:
    """Optimal policy of (i) in version B, mapped to A (D33); defer removed if not allowed."""
    decision = macro.decision_states
    kernel_b = gamma * sparse.csr_matrix(macro.kernel)
    if defer:
        policy_b, _ = discounted_optimum(kernel_b, macro.mean_cost, macro_start,
                                         model.states[decision])  # fmt: skip
    else:  # counterfactual: defer removed in every decision state of B (all states of B)
        keep = np.ones(len(macro.mean_cost), dtype=bool)
        keep[macro_start[:-1] + DEFER] = False
        sub_start = macro_start - np.arange(len(macro_start))
        _, q_sub, error = solve_discounted(kernel_b[keep], macro.mean_cost[keep], sub_start)
        q_full = np.full(len(macro.mean_cost), np.inf)
        q_full[keep] = q_sub
        policy_b = greedy_actions(q_full, macro_start, model.states[decision],
                                  tie_tolerance(q_sub, sub_start, error))  # fmt: skip
    return to_a(model, decision, policy_b)


def to_a(model, decision: np.ndarray, policy_b: np.ndarray) -> np.ndarray:
    """Policy of version B on the state space of A; forced states take action 0 (D33)."""
    policy = np.zeros(model.n_states, dtype=np.int64)
    policy[decision] = policy_b
    return policy


def scenario_rows(sigma: float, rho: float, max_gap: float) -> list[dict]:
    """Indicators of the seven policies of one scenario, evaluated in A from x_0 (D33)."""
    model = build_model(load_params(CONFIG, sigma=sigma, rho=rho))
    data = average_cost_data(model)
    ps, states = model.pair_start, model.states
    star = average_optimum(data, ps, states, max_gap)
    g_star = star["evaluation"].gain
    beta = 1.0 / HORIZON
    macro = macro_data(model, beta)
    decision = macro.decision_states
    macro_start = np.concatenate(([0], np.cumsum(np.diff(ps)[decision])))
    gamma_a, _ = calibrate_gamma(model, beta)
    gamma_b = gamma_b_reference(model, macro, macro_start)
    policy_ia, _ = discounted_optimum(gamma_a * data[0], data[1], ps, states)
    per_decision = (sparse.csr_matrix(macro.kernel), macro.mean_cost,
                    np.ones_like(macro.mean_delta))  # fmt: skip
    epoch_b = average_optimum(per_decision, macro_start, states[decision], max_gap)
    policies = {
        "pi_star": star["policy"],
        "i_A": policy_ia,
        "i_B": solve_b(model, macro, macro_start, gamma_a, defer=True),  # main comparison
        "i_B_no_defer": solve_b(model, macro, macro_start, gamma_a, defer=False),
        "i_B_recal": solve_b(model, macro, macro_start, gamma_b, defer=True),  # sensitivity
        "i_B_recal_no_defer": solve_b(model, macro, macro_start, gamma_b, defer=False),
        "epoch_B": to_a(model, decision, epoch_b["policy"]),
    }
    pairs = pair_indicators(model)
    is_decision = np.diff(ps) >= 2
    rows = []
    for name, policy in policies.items():
        evaluation = evaluate_policy(*data, ps, policy)
        row = {"sigma": sigma, "rho": rho, "policy": name, "gamma_a": gamma_a,
               "gamma_b": gamma_b, "g": evaluation.gain,
               "gap_rel": (evaluation.gain - g_star) / g_star,
               "n_closed_classes": evaluation.n_closed_classes}  # fmt: skip
        if evaluation.n_closed_classes == 1:
            ind = policy_indicators(model, pairs, policy, evaluation)
            minutes = ind["mean_delta"]
            r_b = float(evaluation.stationary[is_decision].sum()) / minutes
            row.update({"r_A_per_min": 1.0 / minutes, "r_B_per_min": r_b,
                        "cost_per_true_decision": evaluation.gain / r_b,
                        "defer_freq_decision": ind["defer_freq_decision"],
                        "reject_rate": ind["reject_rate"], "W": ind["W"],
                        "mean_N": ind["mean_N"]})  # fmt: skip
        rows.append(row)
    return rows


def main() -> None:
    """Run the diagnostic on the 16 scenarios and archive it."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    max_gap = config["exact"]["certificate_max_rel_gap"]
    out = new_run_dir("diagnostics/r3", CONFIG)
    rows = []
    for sigma in config["scenarios"]["sigma"]:
        for rho in config["scenarios"]["rho"]:
            rows += scenario_rows(sigma, rho, max_gap)
            print(f"sigma={sigma} rho={rho} done", flush=True)
    write_csv(out / "r3_mechanism.csv", rows)
    write_meta(out, {"experiment": "R3 mechanism diagnostic (exploratory)", "horizon_min": HORIZON})
    print(f"archive written to {out}")


if __name__ == "__main__":
    main()
