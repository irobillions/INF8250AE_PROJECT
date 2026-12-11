"""Exact robustness analyses R1 to R4 (plan P7).

R1, oracle gamma: for each of the 16 scenarios, gamma* = argmin g(pi*_(i),gamma) over the grid
   criteria.gamma_oracle_grid; g(pi*_(i),gamma*) compared with g(pi*_(ii)) for each H and with
   pi*_(i) at the calibrated gamma. Conclusion valid "on the tested range" only.
R2, rejection cost c_rej in {15, 30, 60} on sigma in {0, 1} x rho in {1, 1.2}, H = 60: E1-a
   quantities (gaps, D) for the three criteria.
R3, epochs A/B (16 scenarios, H = 60): gap of (i) in version B with the gamma of A, then with
   gamma recalibrated on B (E_B1[exp(-beta T)] over the macro-transitions). Policies of B are
   rebuilt in the state space of A (D33). T9 is checked on the way: g*_(iii) and g(pi*_(ii))
   are the same in A and B.
R4, sensitivity calibration gamma = exp(-beta E_ref[Delta]): E1-a at H = 60.

Exact results: no confidence interval (plan P9). Outputs in results/robustness/<timestamp>/:
r1.csv, r1_summary.csv, r2.csv, r3.csv, r4.csv, config.yaml, meta.json.

Usage, from courier-smdp/:  python experiments/run_robustness.py
Frozen model: docs/modelisation-figee.md is authoritative (sections 2.2, 2.4 and 7).
"""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.baselines import b1_policy, local_policy  # noqa: E402
from env.exact_model import (  # noqa: E402
    average_cost_data,
    build_model,
    discounted_data,
    macro_data,
)
from env.params import load_params  # noqa: E402
from eval.archive import new_run_dir, write_csv, write_meta  # noqa: E402
from eval.indicators import defer_frequency, pair_weights  # noqa: E402
from eval.metrics import (  # noqa: E402
    average_optimum,
    calibrate_gamma,
    disagreement,
    epsilon_optimal,
    optimality_gaps,
    tie_tolerance,
)
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import greedy_actions, solve_average, solve_discounted  # noqa: E402

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
_CONFIG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
HORIZON = _CONFIG["robustness"]["epochs_ab_horizon_minutes"]  # also the H of R2 and R4
INVARIANCE_REL_TOL = _CONFIG["exact"]["invariance_rel_tol"]  # T9: 10 x the solver tolerance
assert _CONFIG["robustness"]["rejection_cost_scenarios"]["horizon_minutes"] == HORIZON


def discounted_optimum(kernel, cost, pair_start, global_states) -> tuple:
    """Greedy policy (D26, tolerance D38) and epsilon-optimal mask of a discounted criterion."""
    _, q, error = solve_discounted(kernel, cost, pair_start)
    tol = tie_tolerance(q, pair_start, error)
    return greedy_actions(q, pair_start, global_states, tol), epsilon_optimal(q, pair_start, tol)


def e1a_rows(model, gamma, star, g_ref, label: dict) -> list[dict]:
    """Gaps and disagreements of the three criteria at H = 60 for a given gamma of (i)."""
    data = average_cost_data(model)
    ps, states = model.pair_start, model.states
    beta = 1.0 / HORIZON
    pol_i, mask_i = discounted_optimum(gamma * data[0], data[1], ps, states)
    pol_ii, mask_ii = discounted_optimum(*discounted_data(model, beta)[:2], ps, states)
    policies = {"i": pol_i, "ii": pol_ii, "iii": star["policy"]}
    masks = {"i": mask_i, "ii": mask_ii, "iii": epsilon_optimal(star["q"], ps, star["tol"])}
    mu_star = star["evaluation"].stationary
    g_star = star["evaluation"].gain
    rows = []
    for criterion, policy in policies.items():
        g = evaluate_policy(*data, ps, policy).gain
        rows.append({**label, "gamma": gamma, "criterion": criterion, "g": g,
                     **optimality_gaps(g, g_star, g_ref),
                     **{f"D_vs_{o}": disagreement(policy, masks[o], ps, mu_star)
                        for o in policies}})  # fmt: skip
    return rows


def reference_gain(model) -> float:
    """Exact g of B1."""
    policy = local_policy(b1_policy(), model.states, model.pair_start)
    return evaluate_policy(*average_cost_data(model), model.pair_start, policy).gain


def r1(model, config, star, rows, summary) -> None:
    """Oracle gamma for (i)."""
    data = average_cost_data(model)
    ps, states = model.pair_start, model.states
    g_star = star["evaluation"].gain
    label = {"sigma": model.params.sigma, "rho": model.params.rho}
    gains = {}
    for gamma in config["criteria"]["gamma_oracle_grid"]:
        policy, _ = discounted_optimum(gamma * data[0], data[1], ps, states)
        gains[gamma] = evaluate_policy(*data, ps, policy).gain
        rows.append({**label, "gamma": gamma, "g": gains[gamma],
                     "gap_rel": (gains[gamma] - g_star) / g_star})  # fmt: skip
    gamma_star = min(gains, key=gains.get)
    entry = {**label, "gamma_oracle": gamma_star,
             "gap_i_oracle": (gains[gamma_star] - g_star) / g_star}  # fmt: skip
    for horizon in config["criteria"]["horizons_minutes"]:
        beta = 1.0 / horizon
        gamma, _ = calibrate_gamma(model, beta)
        policy_i, _ = discounted_optimum(gamma * data[0], data[1], ps, states)
        policy_ii, _ = discounted_optimum(*discounted_data(model, beta)[:2], ps, states)
        entry[f"gamma_calibrated_H{horizon}"] = gamma
        entry[f"gap_i_calibrated_H{horizon}"] = (
            evaluate_policy(*data, ps, policy_i).gain - g_star
        ) / g_star
        entry[f"gap_ii_H{horizon}"] = (evaluate_policy(*data, ps, policy_ii).gain - g_star) / g_star
    summary.append(entry)


def gamma_b_reference(model, macro, macro_start: np.ndarray) -> float:
    """gamma of version B: E_B1[exp(-beta T)] over the macro-transitions, law of B1 in B."""
    decision = macro.decision_states
    b1_b = local_policy(b1_policy(), model.states, model.pair_start)[decision]
    kernel_b = sparse.csr_matrix(macro.kernel)
    evaluation = evaluate_policy(kernel_b, macro.mean_cost, macro.mean_delta, macro_start, b1_b)
    assert evaluation.n_closed_classes == 1, "B1 is not unichain in version B"
    discount_b = np.asarray(macro.discounted_kernel.sum(axis=1)).ravel()
    return float(evaluation.stationary @ discount_b[macro_start[:-1] + b1_b])


def r3(model, star, rows) -> None:
    """Epochs A/B for (i); T9 checked for (ii) and (iii)."""
    beta = 1.0 / HORIZON
    data = average_cost_data(model)
    ps, states = model.pair_start, model.states
    g_star = star["evaluation"].gain
    macro = macro_data(model, beta)
    decision = macro.decision_states
    macro_start = np.concatenate(([0], np.cumsum(np.diff(ps)[decision])))
    kernel_b = sparse.csr_matrix(macro.kernel)

    def to_a(policy_b: np.ndarray) -> np.ndarray:  # D33: forced states keep their single action
        policy = np.zeros(model.n_states, dtype=np.int64)
        policy[decision] = policy_b
        return policy

    def gap(policy_b: np.ndarray) -> float:
        return (evaluate_policy(*data, ps, to_a(policy_b)).gain - g_star) / g_star

    gamma_b = gamma_b_reference(model, macro, macro_start)
    gamma_a, _ = calibrate_gamma(model, beta)
    policy_ia, _ = discounted_optimum(gamma_a * data[0], data[1], ps, states)
    policy_ib_same, _ = discounted_optimum(gamma_a * kernel_b, macro.mean_cost, macro_start,
                                           states[decision])  # fmt: skip
    policy_ib_recal, _ = discounted_optimum(gamma_b * kernel_b, macro.mean_cost, macro_start,
                                            states[decision])  # fmt: skip
    policy_iib, _ = discounted_optimum(macro.discounted_kernel, macro.mean_cost_beta, macro_start,
                                       states[decision])  # fmt: skip
    policy_iia, _ = discounted_optimum(*discounted_data(model, beta)[:2], ps, states)
    g_star_b = solve_average(kernel_b, macro.mean_cost, macro.mean_delta, macro_start).g_sup
    g_ii_a = evaluate_policy(*data, ps, policy_iia).gain
    g_ii_b = evaluate_policy(*data, ps, to_a(policy_iib)).gain
    t9_iii = abs(g_star_b - star["evaluation"].gain) / star["evaluation"].gain
    t9_ii = abs(g_ii_b - g_ii_a) / g_ii_a
    assert t9_iii <= INVARIANCE_REL_TOL and t9_ii <= INVARIANCE_REL_TOL, "T9 fails"
    mu_star = star["evaluation"].stationary
    ib_a = to_a(policy_ib_recal)
    evaluation_ib = evaluate_policy(*data, ps, ib_a)
    differ = (np.diff(ps) >= 2) & (ib_a != policy_ia)
    defer_own = defer_frequency(model, pair_weights(model, ib_a, evaluation_ib.stationary),
                                evaluation_ib.stationary)  # fmt: skip
    defer_mu_star = defer_frequency(model, pair_weights(model, ib_a, mu_star), mu_star)
    rows.append({
        "sigma": model.params.sigma, "rho": model.params.rho, "gamma_a": gamma_a,
        "gamma_b": gamma_b, "gap_i_a": (evaluate_policy(*data, ps, policy_ia).gain - g_star)
        / g_star, "gap_i_b_gamma_a": gap(policy_ib_same), "gap_i_b_recalibrated":
        gap(policy_ib_recal),
        "mass_mu_star_i_a_ne_b_recalibrated": float(mu_star[differ].sum()),  # D42 weighting
        "defer_freq_i_b_own_law": defer_own[0], "defer_freq_i_b_mu_star": defer_mu_star[0],
        "n_closed_classes_i_b": evaluation_ib.n_closed_classes,
        "t9_rel_diff_iii": t9_iii, "t9_rel_diff_ii": t9_ii,
    })  # fmt: skip


def main() -> None:
    """Run R1 to R4 and archive the outputs."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    max_gap = config["exact"]["certificate_max_rel_gap"]
    out = new_run_dir("robustness", CONFIG)
    r1_rows, r1_summary, r2_rows, r3_rows, r4_rows = [], [], [], [], []
    robust = config["robustness"]
    r2_scenarios = robust["rejection_cost_scenarios"]
    for sigma in config["scenarios"]["sigma"]:
        for rho in config["scenarios"]["rho"]:
            params = load_params(CONFIG, sigma=sigma, rho=rho)
            model = build_model(params)
            data = average_cost_data(model)
            star = average_optimum(data, model.pair_start, model.states, max_gap)
            g_ref = reference_gain(model)
            r1(model, config, star, r1_rows, r1_summary)
            r3(model, star, r3_rows)
            gamma, gamma_sensitivity = calibrate_gamma(model, 1.0 / HORIZON)
            label = {"sigma": sigma, "rho": rho, "H": HORIZON}
            for name, value in (("calibrated", gamma), ("sensitivity", gamma_sensitivity)):
                r4_rows += e1a_rows(model, value, star, g_ref, {**label, "calibration": name})
            if sigma in r2_scenarios["sigma"] and rho in r2_scenarios["rho"]:
                for c_rej in robust["rejection_cost_values"]:
                    model_c = build_model(dataclasses.replace(params, rejection_cost=float(c_rej)))
                    data_c = average_cost_data(model_c)
                    star_c = average_optimum(data_c, model_c.pair_start, model_c.states, max_gap)
                    gamma_c, _ = calibrate_gamma(model_c, 1.0 / HORIZON)
                    r2_rows += e1a_rows(model_c, gamma_c, star_c, reference_gain(model_c),
                                        {**label, "rejection_cost": c_rej})  # fmt: skip
            print(f"sigma={sigma} rho={rho} done", flush=True)
    for name, rows in (("r1", r1_rows), ("r1_summary", r1_summary), ("r2", r2_rows),
                       ("r3", r3_rows), ("r4", r4_rows)):  # fmt: skip
        write_csv(out / f"{name}.csv", rows)
    write_meta(out, {"experiments": ["R1", "R2", "R3", "R4"], "horizon_min": HORIZON})
    print(f"archive written to {out}")


if __name__ == "__main__":
    main()
