"""Exact experiments E1, E3 and E4 (plan P3 to P5).

E1: 16 scenarios x 4 horizons, three criteria; certificate T8 of g*; exact gains; gaps;
disagreement D (law of the epochs mu* of pi*, D42) and D_cond; operational indicators of
each policy in physical time (D42), with its frequency of defer under its own law of the
epochs and under mu* (D42); mechanism indicators under mu*. Sensitivity of D to the
tie tolerance x {0.1, 1, 10, 100} (D38). E1-d: disagreement by N and busy couriers (H = 60).
E3: ablation of defer in the decision states (g*_without), deferral types under pi*,
certified lower bound of v_diff,
sensitivity of the counts to the tolerance, most frequent strictly optimal deferral state.
E4: baselines B1 to B3, exact gains, T5, states where B1 and B3 differ.
R1 to R4 (robustness) are not implemented yet.

Outputs in results/exact/<timestamp>/: e1.csv, e1_tol_sensitivity.csv, e1d.csv, e3.csv,
e3_tol_sensitivity.csv, e4.csv, config.yaml, meta.json.

Usage, from courier-smdp/:  python experiments/run_exact.py
Frozen model: docs/modelisation-figee.md is authoritative (sections 2, 4 and 7).
"""

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.baselines import b1_policy, b2_policy, b3_policy, local_policy  # noqa: E402
from env.exact_model import average_cost_data, build_model, discounted_data  # noqa: E402
from env.params import load_params  # noqa: E402
from env.state import (  # noqa: E402
    COURIER_CLASS,
    COURIER_IS_IDLE,
    COURIER_REMAINING,
    QUEUE_COUNTS,
    decode_state,
)
from eval.archive import new_run_dir, write_csv, write_meta  # noqa: E402
from eval.indicators import (  # noqa: E402
    busy_couriers,
    defer_frequency,
    pair_indicators,
    pair_weights,
    policy_indicators,
)
from eval.metrics import (  # noqa: E402
    average_optimum,
    calibrate_gamma,
    conditional_disagreement,
    deferral_types,
    disagreement,
    epsilon_optimal,
    optimality_gaps,
    tie_tolerance,
)
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import (  # noqa: E402
    exact_average_q,
    greedy_actions,
    solve_average,
    solve_discounted,
    state_min,
)

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
CRITERIA = ("i", "ii", "iii")
OPERATIONAL = ("mean_N", "reject_rate", "W", "utilisation", "defer_freq", "defer_freq_decision")
MECHANISM = ("mean_delta", "cv_delta", "cv_tau", "cv_xi", "r_inter", "phantom_freq")
E1D_HORIZON = 60
DEFER = 0


def describe_state(global_state: int) -> str:
    """Plain description of a state: couriers and queue."""
    couriers, queue = decode_state(global_state)[:2], decode_state(global_state)[2]
    parts = []
    for code in couriers:
        if COURIER_IS_IDLE[code]:
            parts.append(f"courier idle at class {COURIER_CLASS[code]}")
        else:
            parts.append(
                f"courier busy towards class {COURIER_CLASS[code]}, "
                f"{COURIER_REMAINING[code]} min left"
            )
    counts = QUEUE_COUNTS[queue]
    waiting = [f"{counts[d]} to class {d}" for d in range(3) if counts[d] > 0]
    parts.append("queue: " + (", ".join(waiting) if waiting else "empty"))
    return "; ".join(parts)


def n_in_system(global_state: int) -> int:
    """N before the decision: waiting orders plus busy couriers."""
    return int(QUEUE_COUNTS[decode_state(global_state)[2]].sum()) + busy_couriers(global_state)


def e1_scenario(model, config, star, g_ref, pairs, rows, tol_rows, e1d_rows) -> None:
    """E1 for one scenario and the four horizons."""
    sigma, rho = model.params.sigma, model.params.rho
    data = average_cost_data(model)
    ps = model.pair_start
    mu_star = star["evaluation"].stationary
    mechanism = policy_indicators(model, pairs, star["policy"], star["evaluation"])
    multipliers = config["exact"]["tie_sensitivity_multipliers"]
    for horizon in config["criteria"]["horizons_minutes"]:
        beta = 1.0 / horizon
        gamma, gamma_sensitivity = calibrate_gamma(model, beta)
        _, q1, err1 = solve_discounted(gamma * data[0], data[1], ps)
        _, q2, err2 = solve_discounted(*discounted_data(model, beta)[:2], ps)
        solved = {
            "i": (q1, tie_tolerance(q1, ps, err1), err1, "certified_bound"),
            "ii": (q2, tie_tolerance(q2, ps, err2), err2, "certified_bound"),
            "iii": (star["q"], star["tol"], star["residual"], "bellman_residual"),
        }
        policies = {
            c: greedy_actions(q, ps, model.states, tol) for c, (q, tol, _, _) in solved.items()
        }
        masks = {c: epsilon_optimal(q, ps, tol) for c, (q, tol, _, _) in solved.items()}
        for criterion in CRITERIA:
            policy = policies[criterion]
            evaluation = evaluate_policy(*data, ps, policy)
            ind = policy_indicators(model, pairs, policy, evaluation)
            defer_mu_star = defer_frequency(model, pair_weights(model, policy, mu_star), mu_star)
            row = {
                "sigma": sigma, "rho": rho, "H": horizon, "beta": beta, "gamma": gamma,
                "gamma_sensitivity": gamma_sensitivity, "criterion": criterion,
                "g": evaluation.gain, "g_inf": star["g_inf"], "eps_opt": star["eps_opt"],
                "n_closed_classes": evaluation.n_closed_classes,
                **optimality_gaps(evaluation.gain, star["evaluation"].gain, g_ref),
            }  # fmt: skip
            for other in CRITERIA:
                d = disagreement(policy, masks[other], ps, mu_star)
                row[f"D_vs_{other}"] = d
                row[f"D_cond_vs_{other}"] = conditional_disagreement(d, mu_star, ps)
            q, tol, err, err_kind = solved[criterion]
            row.update({k: ind[k] for k in OPERATIONAL})  # defer_freq*: own law of the epochs
            row["defer_freq_mu_star"], row["defer_freq_decision_mu_star"] = defer_mu_star  # D42
            row.update({f"{k}_mu_star": mechanism[k] for k in MECHANISM})
            v = state_min(q, ps)
            row.update({"tol": tol, "tol_over_span_v": tol / (v.max() - v.min()),
                        "q_error": err, "q_error_kind": err_kind})  # fmt: skip
            rows.append(row)
        for a, b in (("i", "ii"), ("i", "iii"), ("ii", "iii")):
            q_b, tol_b, _, _ = solved[b]
            ds = [disagreement(policies[a], epsilon_optimal(q_b, ps, tol_b * m), ps, mu_star)
                  for m in multipliers]  # fmt: skip
            for m, d in zip(multipliers, ds, strict=True):
                tol_rows.append({"sigma": sigma, "rho": rho, "H": horizon, "policy": a,
                                 "reference": b, "multiplier": m, "D": d,
                                 "tolerance_sensitive": max(ds) > min(ds)})  # fmt: skip
        if horizon == E1D_HORIZON:
            decision = np.diff(ps) >= 2
            n_sys = np.array([n_in_system(s) for s in model.states])
            busy = np.array([busy_couriers(s) for s in model.states])
            wrong = {b: ~masks[b][ps[:-1] + policies["i"]] for b in ("ii", "iii")}
            for n in np.unique(n_sys):
                for k in np.unique(busy):
                    cell = decision & (n_sys == n) & (busy == k)
                    if not cell.any():
                        continue
                    e1d_rows.append({
                        "sigma": sigma, "rho": rho, "H": horizon, "N": int(n), "busy": int(k),
                        "n_states": int(cell.sum()), "mass_mu_star": float(mu_star[cell].sum()),
                        "D_i_vs_ii": float(mu_star[cell & wrong["ii"]].sum()),
                        "D_i_vs_iii": float(mu_star[cell & wrong["iii"]].sum()),
                    })  # fmt: skip


def e3_scenario(model, config, star, rows, tol_rows) -> None:
    """E3: g* without defer in the decision states; deferral types of pi*."""
    ps = model.pair_start
    data = average_cost_data(model)
    n_actions = np.diff(ps)
    keep = np.ones(model.n_pairs, dtype=bool)
    keep[ps[:-1][n_actions >= 2] + DEFER] = False
    shift = (n_actions >= 2).astype(np.int64)  # local index without defer = canonical - 1
    sub_start = np.concatenate(([0], np.cumsum(n_actions - shift)))
    sub_data = (data[0][keep], data[1][keep], data[2][keep])
    solution = solve_average(*sub_data, sub_start)

    def extract(q_sub: np.ndarray, tol: float) -> np.ndarray:
        # D26 reads the canonical action indices: extract on the full structure, defer = +inf.
        q_full = np.full(model.n_pairs, np.inf)
        q_full[keep] = q_sub
        return greedy_actions(q_full, ps, model.states, tol) - shift

    policy = extract(solution.q, tie_tolerance(solution.q, sub_start))
    _, q_sub, residual = exact_average_q(*sub_data, sub_start, policy)
    policy = extract(q_sub, tie_tolerance(q_sub, sub_start, residual))
    evaluation = evaluate_policy(*sub_data, sub_start, policy)
    without = {"evaluation": evaluation,
               "eps_opt": (evaluation.gain - solution.g_inf) / evaluation.gain}  # fmt: skip
    g_star = star["evaluation"].gain
    mu = star["evaluation"].stationary
    types = deferral_types(star["q"], star["policy"], ps, star["tol"])
    strict = types["strictly_optimal"]
    example = ""
    if strict.any():
        best = np.flatnonzero(strict)[np.argmax(mu[strict])]
        example = describe_state(int(model.states[best]))
    rows.append({
        "sigma": model.params.sigma, "rho": model.params.rho, "g_star": g_star,
        "g_star_without_defer": without["evaluation"].gain,
        "eps_opt_without": without["eps_opt"],
        "n_closed_classes_without": without["evaluation"].n_closed_classes,
        "v_diff": (without["evaluation"].gain - g_star) / g_star,
        "v_diff_lower": (solution.g_inf - g_star) / g_star,  # certified lower bound (T8)
        "imposed_mass": float(mu[types["imposed"]].sum()),
        "voluntary_mass": float(mu[types["voluntary"]].sum()),
        "strictly_optimal_mass": float(mu[strict].sum()),
        "n_voluntary_states": int(types["voluntary"].sum()),
        "n_strictly_optimal_states": int(strict.sum()),
        "example_strictly_optimal_state": example,
        "example_mass": float(mu[strict].max()) if strict.any() else 0.0,
    })  # fmt: skip
    for m in config["exact"]["tie_sensitivity_multipliers"]:
        strict_m = deferral_types(star["q"], star["policy"], ps, star["tol"] * m)[
            "strictly_optimal"
        ]
        tol_rows.append({"sigma": model.params.sigma, "rho": model.params.rho, "multiplier": m,
                         "n_strictly_optimal_states": int(strict_m.sum()),
                         "strictly_optimal_mass": float(mu[strict_m].sum())})  # fmt: skip


def e4_scenario(model, star, pairs, rows) -> None:
    """E4: exact gains of B1 to B3 and the states where B1 and B3 differ."""
    data = average_cost_data(model)
    ps = model.pair_start
    g_star = star["evaluation"].gain
    b1 = local_policy(b1_policy(), model.states, ps)
    b3 = local_policy(b3_policy(), model.states, ps)
    evaluations = {}
    for name, policy in (("B1", b1), ("B2", local_policy(b2_policy(), model.states, ps)),
                         ("B3", b3)):  # fmt: skip
        evaluations[name] = evaluate_policy(*data, ps, policy)
        ind = policy_indicators(model, pairs, policy, evaluations[name])
        gain = evaluations[name].gain
        rows.append({
            "sigma": model.params.sigma, "rho": model.params.rho, "policy": name, "g": gain,
            **optimality_gaps(gain, g_star, evaluations["B1"].gain),
            "t5_ok": gain >= star["g_inf"] * (1 - 1e-6),
            "n_closed_classes": evaluations[name].n_closed_classes,
            "n_states_b1_ne_b3": int((b1 != b3).sum()),
            "mass_b1_ne_b3": float(evaluations["B1"].stationary[b1 != b3].sum()),
            **{k: ind[k] for k in OPERATIONAL},
        })  # fmt: skip


def main() -> None:
    """Run E1, E3 and E4 on the 16 scenarios and archive the outputs."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = new_run_dir("exact", CONFIG)
    e1, e1_tol, e1d, e3, e3_tol, e4 = [], [], [], [], [], []
    for sigma in config["scenarios"]["sigma"]:
        for rho in config["scenarios"]["rho"]:
            model = build_model(load_params(CONFIG, sigma=sigma, rho=rho))
            data = average_cost_data(model)
            star = average_optimum(
                data, model.pair_start, model.states, config["exact"]["certificate_max_rel_gap"]
            )
            pairs = pair_indicators(model)
            g_ref = evaluate_policy(
                *data, model.pair_start, local_policy(b1_policy(), model.states, model.pair_start)
            ).gain
            e1_scenario(model, config, star, g_ref, pairs, e1, e1_tol, e1d)
            e3_scenario(model, config, star, e3, e3_tol)
            e4_scenario(model, star, pairs, e4)
            print(f"sigma={sigma} rho={rho} done", flush=True)
    for name, rows in (("e1", e1), ("e1_tol_sensitivity", e1_tol), ("e1d", e1d), ("e3", e3),
                       ("e3_tol_sensitivity", e3_tol), ("e4", e4)):  # fmt: skip
        write_csv(out / f"{name}.csv", rows)
    write_meta(out, {"experiments": ["E1", "E3", "E4"], "mu_star": "law of the epochs (D42)"})
    print(f"archive written to {out}")


if __name__ == "__main__":
    main()
