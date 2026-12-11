"""Analysis of the exact experiments E1, E3, E4 and R1 to R4: decision criteria of P3 to P5, P7.

Reads an archive results/exact/<timestamp>/ (default: the latest) and writes into its
analysis/ subdirectory (tables and verdicts are produced here, never copied by hand):
- h1.csv: per (H, rho), D(i, ii) and gap of pi*_(i) over sigma, monotone or not;
- verdicts.json: H1 (criterion fixed in plan P3), H3 (plan P5), E4 facts, D38 flags;
- remark1.csv: gaps of pi*_(i) and pi*_(ii) per H, and (exploratory) the gap of the policy
  optimal for the cost per epoch (Delta_bar replaced by 1), the limit of (i) when gamma -> 1;
- e1b.csv (exploratory): mechanism indicators under mu* and D(i, ii) at H = 60, share of
  D(i, ii) in the cell "one order, two idle couriers" (E1-d table);
- e1b_states.csv (exploratory): the 5 most probable states (under mu*) where pi*_(i) is not
  epsilon-optimal for (ii), at H = 60, with the actions of (i) and (ii);
- e3_states.csv: strictly optimal deferral states of pi* with the gap of the best assignment.
If a robustness archive results/robustness/<timestamp>/ is given as second argument (default:
the latest), its analysis/ subdirectory receives robustness.json: H1 verdict with the
sensitivity calibration (R4), D and gap at sigma = 0 and 1 for each c_rej (R2), oracle gamma
(R1), epochs A/B (R3).
Operationalisation of "grows with sigma" (plan P3, stated here because the plan does not
spell it out): non-decreasing over sigma = 0, 0.25, 0.5, 1 with at least one strict
increase. The end-point comparison (sigma = 1 against sigma = 0) is archived as well.

Usage, from courier-smdp/:
    python experiments/analyse_exact.py [results/exact/<ts>] [results/robustness/<ts>]
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env.exact_model import average_cost_data, build_model, discounted_data  # noqa: E402
from env.params import load_params  # noqa: E402
from eval.archive import CODE_PATHS, git, write_csv  # noqa: E402
from eval.metrics import (  # noqa: E402
    action_gaps,
    average_optimum,
    calibrate_gamma,
    deferral_types,
    epsilon_optimal,
    tie_tolerance,
)
from run_exact import describe_state  # noqa: E402
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import greedy_actions, solve_discounted  # noqa: E402

H1_HORIZON = 60
GAP_TOL = 1e-6  # gaps closer than the certificate of g* (T8) are not a change
VALUE_TOL = 1e-6  # v_diff differences below this do not count as a variation with rho
N_TOP_STATES = 5
DEFER = 0


def read(path: Path) -> list[dict]:
    """Rows of a CSV file, numbers converted to float where possible."""

    def convert(value: str):
        try:
            return float(value)
        except ValueError:
            return value

    with path.open(encoding="utf-8") as handle:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def grows(values: list[float], tol: float = 0.0) -> bool:
    """Non-decreasing with at least one strict increase, steps within tol counted as flat."""
    steps = np.diff(values)
    return bool((steps >= -tol).all() and (steps > tol).any())


def h1_verdict(rows_at_60: list[dict], max_gap: float, threshold: float) -> tuple:
    """Verdict of H1 (plan P3) from the per-rho rows at H = 60 (keys D_grows, gap_grows)."""
    n_both = sum(r["D_grows"] and r["gap_grows"] for r in rows_at_60)
    n_d = sum(r["D_grows"] for r in rows_at_60)
    if n_both >= 3 and max_gap >= threshold:
        return "supported", n_both, n_d
    if n_d >= 3 and max_gap < threshold:
        return "partially supported", n_both, n_d
    return "not supported", n_both, n_d


def mechanism_states(model, star) -> tuple[list[dict], list[dict]]:
    """Top disagreement states (i) vs (ii) at H = 60 and strictly optimal deferral states."""
    data = average_cost_data(model)
    ps, states = model.pair_start, model.states
    beta = 1.0 / H1_HORIZON
    gamma, _ = calibrate_gamma(model, beta)
    _, q1, e1 = solve_discounted(gamma * data[0], data[1], ps)
    policy_i = greedy_actions(q1, ps, states, tie_tolerance(q1, ps, e1))
    _, q2, e2 = solve_discounted(*discounted_data(model, beta)[:2], ps)
    tol2 = tie_tolerance(q2, ps, e2)
    policy_ii = greedy_actions(q2, ps, states, tol2)
    mask_ii = epsilon_optimal(q2, ps, tol2)
    mu = star["evaluation"].stationary
    decision = np.diff(ps) >= 2
    wrong = decision & ~mask_ii[ps[:-1] + policy_i]
    label = {"sigma": model.params.sigma, "rho": model.params.rho}
    top = []
    total = float(mu[wrong].sum())
    gaps_ii = action_gaps(q2, ps)
    for x in np.flatnonzero(wrong)[np.argsort(-mu[wrong])][:N_TOP_STATES]:
        top.append({**label, "state": describe_state(int(states[x])), "mass_mu_star": mu[x],
                    "share_of_D": mu[x] / total, "action_i": int(policy_i[x]),
                    "action_ii": int(policy_ii[x]), "action_pi_star": int(star["policy"][x]),
                    "gap_ii_of_action_i": float(gaps_ii[ps[x] + policy_i[x]])})  # fmt: skip
    strict = deferral_types(star["q"], star["policy"], ps, star["tol"])["strictly_optimal"]
    gaps = action_gaps(star["q"], ps)
    deferral = []
    for x in np.flatnonzero(strict):
        others = gaps[ps[x] + 1 : ps[x + 1]]
        deferral.append({**label, "state": describe_state(int(states[x])), "mass_mu_star": mu[x],
                         "best_assignment_gap": float(others.min()),
                         "best_assignment": int(np.argmin(others)) + 1})  # fmt: skip
    return top, deferral


def robustness(archive: Path, sigmas: list, rhos: list, threshold: float) -> dict:
    """Summaries of R1 to R4 (exact, no confidence interval)."""
    r1s, r2, r3, r4 = (read(archive / f"{n}.csv") for n in ("r1_summary", "r2", "r3", "r4"))
    sens = [r for r in r4 if r["calibration"] == "sensitivity"]
    rows = []
    for rho in rhos:
        sub_i = sorted([r for r in sens if r["criterion"] == "i" and r["rho"] == rho],
                       key=lambda r: r["sigma"])  # fmt: skip
        d, gap = [r["D_vs_ii"] for r in sub_i], [r["gap_rel"] for r in sub_i]
        rows.append({"rho": rho, "D_grows": grows(d), "gap_grows": grows(gap, GAP_TOL),
                     "argmax_sigma_D": sigmas[int(np.argmax(d))]})  # fmt: skip
    max_gap = max(r["gap_rel"] for r in sens if r["criterion"] == "i")
    r2_view = {}
    for r in r2:
        if r["criterion"] == "i":
            r2_view.setdefault(f"c_rej={int(r['rejection_cost'])} rho={r['rho']}", {})[
                f"sigma={r['sigma']}"
            ] = {"D_i_vs_ii": r["D_vs_ii"], "gap_i": r["gap_rel"]}
    return {
        "archive": archive.name,
        "R4_H1": dict(zip(("verdict", "n_rho_both_grow", "n_rho_D_grows"),
                          h1_verdict(rows, max_gap, threshold), strict=True)) | {
            "max_gap_i": max_gap, "argmax_sigma_D_by_rho": [r["argmax_sigma_D"] for r in rows]},
        "R2_i_by_crej_rho_sigma": r2_view,
        "R1": {"max_gap_i_oracle": max(r["gap_i_oracle"] for r in r1s),
               "n_scenarios_oracle_better_than_ii_H60": sum(
                   r["gap_i_oracle"] < r["gap_ii_H60"] for r in r1s),
               "gamma_oracle_values": sorted({r["gamma_oracle"] for r in r1s})},
        "R3": {"gap_i_a_range": [min(r["gap_i_a"] for r in r3), max(r["gap_i_a"] for r in r3)],
               "gap_i_b_gamma_a_range": [min(r["gap_i_b_gamma_a"] for r in r3),
                                         max(r["gap_i_b_gamma_a"] for r in r3)],
               "gap_i_b_recalibrated_range": [min(r["gap_i_b_recalibrated"] for r in r3),
                                              max(r["gap_i_b_recalibrated"] for r in r3)],
               "max_t9_rel_diff": max(max(r["t9_rel_diff_iii"], r["t9_rel_diff_ii"])
                                      for r in r3)},
    }  # fmt: skip


def main() -> None:
    """Compute the decision criteria and write the analysis files."""
    archive = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted(
        (ROOT / "results" / "exact").iterdir())[-1]  # fmt: skip
    out = archive / "analysis"
    out.mkdir(exist_ok=True)
    e1, e3, e4 = (read(archive / f"{n}.csv") for n in ("e1", "e3", "e4"))
    tol = read(archive / "e1_tol_sensitivity.csv")
    config = yaml.safe_load((archive / "config.yaml").read_text(encoding="utf-8"))
    sigmas, rhos = config["scenarios"]["sigma"], config["scenarios"]["rho"]

    def pick(criterion, horizon, rho):
        rows = [r for r in e1 if r["criterion"] == criterion and r["H"] == horizon
                and r["rho"] == rho]  # fmt: skip
        return sorted(rows, key=lambda r: r["sigma"])

    h1_rows = []
    for horizon in config["criteria"]["horizons_minutes"]:
        for rho in rhos:
            rows = pick("i", horizon, rho)
            d = [r["D_vs_ii"] for r in rows]
            gap = [r["gap_rel"] for r in rows]
            h1_rows.append({
                "H": horizon, "rho": rho,
                **{f"D_sigma_{s}": v for s, v in zip(sigmas, d, strict=True)},
                **{f"gap_i_sigma_{s}": v for s, v in zip(sigmas, gap, strict=True)},
                "D_grows": grows(d), "gap_grows": grows(gap, GAP_TOL),
                "D_end_higher": d[-1] > d[0], "gap_end_higher": gap[-1] > gap[0],
                "argmax_sigma_D": sigmas[int(np.argmax(d))],
                "argmax_sigma_gap": sigmas[int(np.argmax(gap))],
            })  # fmt: skip
    write_csv(out / "h1.csv", h1_rows)
    at60 = [r for r in h1_rows if r["H"] == H1_HORIZON]
    threshold = config["evaluation"]["practical_threshold_rel"]
    max_gap = max(r["gap_rel"] for r in e1 if r["criterion"] == "i" and r["H"] == H1_HORIZON)
    h1, n_both, n_d = h1_verdict(at60, max_gap, threshold)

    v_diff = {(r["sigma"], r["rho"]): r["v_diff"] for r in e3}
    lower = {(r["sigma"], r["rho"]): r["v_diff_lower"] for r in e3}
    positive = [k for k, v in lower.items() if v > 0]  # certified: g_inf without defer > g*
    varies_with_rho = any(
        max(v_diff[s, rho] for rho in rhos) - min(v_diff[s, rho] for rho in rhos) > VALUE_TOL
        for s in sigmas
    )
    gains = {(r["sigma"], r["rho"], r["policy"]): r["g"] for r in e4}
    sensitive = sorted({(r["sigma"], r["rho"], r["H"], r["policy"], r["reference"])
                        for r in tol if r["tolerance_sensitive"] == "True"})  # fmt: skip
    worse_than_b1 = [(r["sigma"], r["rho"], r["H"], r["criterion"], r["gap_norm"])
                     for r in e1 if r["gap_norm"] > 1]  # fmt: skip
    verdicts = {
        "archive": archive.name,
        "analysis_git_hash": git("rev-parse", "HEAD"),
        "analysis_git_dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS)),
        "H1": {"verdict": h1, "rule": "plan P3 at H = 60; grows = non-decreasing with one "
               f"strict increase (gap steps within {GAP_TOL} flat); 1 % threshold at H = 60",
               "n_rho_both_grow": n_both, "n_rho_D_grows": n_d, "max_gap_i_H60": max_gap,
               "max_gap_i_all_H": max(r["gap_rel"] for r in e1 if r["criterion"] == "i")},
        "H3": {"verdict": "supported" if positive and varies_with_rho else "not supported",
               "n_scenarios_v_diff_positive": len(positive), "max_v_diff": max(v_diff.values()),
               "max_v_diff_lower_bound": max(r["v_diff_lower"] for r in e3),
               "max_strictly_optimal_mass": max(r["strictly_optimal_mass"] for r in e3),
               "rule": "certified v_diff lower bound > 0 somewhere, variation with rho > "
               f"{VALUE_TOL}", "practical_threshold": threshold},
        "E4": {"b1_gap_range": [min(r["gap_rel"] for r in e4 if r["policy"] == "B1"),
                                max(r["gap_rel"] for r in e4 if r["policy"] == "B1")],
               "b3_beats_b1": [k[:2] for k in gains if k[2] == "B3"
                               and gains[k] < gains[k[0], k[1], "B1"]],
               "b2_beats_b1": [k[:2] for k in gains if k[2] == "B2"
                               and gains[k] < gains[k[0], k[1], "B1"]],
               "t5_all": all(r["t5_ok"] == "True" for r in e4)},
        "E1_policies_worse_than_B1": worse_than_b1,
        "D38_tolerance_sensitive": sensitive,
    }  # fmt: skip

    remark, e1b, top_states, deferral_states = [], [], [], []
    e1d = read(archive / "e1d.csv")
    for sigma in sigmas:
        for rho in rhos:
            model = build_model(load_params(archive / "config.yaml", sigma=sigma, rho=rho))
            data = average_cost_data(model)
            per_epoch = (data[0], data[1], np.ones_like(data[2]))
            max_rel_gap = config["exact"]["certificate_max_rel_gap"]
            star_epoch = average_optimum(per_epoch, model.pair_start, model.states, max_rel_gap)
            star = average_optimum(data, model.pair_start, model.states, max_rel_gap)
            top, deferral = mechanism_states(model, star)
            top_states += top
            deferral_states += deferral
            g_epoch = evaluate_policy(*data, model.pair_start, star_epoch["policy"]).gain
            rows = [r for r in e1 if r["sigma"] == sigma and r["rho"] == rho]
            g_star = next(r["g"] for r in rows if r["criterion"] == "iii" and r["H"] == H1_HORIZON)
            row = {"sigma": sigma, "rho": rho,
                   "gap_per_epoch_policy": (g_epoch - g_star) / g_star}  # fmt: skip
            for r in rows:
                if r["criterion"] in ("i", "ii"):
                    row[f"gap_{r['criterion']}_H{int(r['H'])}"] = r["gap_rel"]
            remark.append(row)
            ref = next(r for r in rows if r["criterion"] == "i" and r["H"] == H1_HORIZON)
            cells = [c for c in e1d if c["sigma"] == sigma and c["rho"] == rho]
            one_order_two_idle = sum(c["D_i_vs_ii"] for c in cells if c["N"] == 1
                                     and c["busy"] == 0)  # fmt: skip
            e1b.append({"sigma": sigma, "rho": rho, "D_i_vs_ii": ref["D_vs_ii"],
                        "gap_i": ref["gap_rel"],
                        "share_D_one_order_two_idle": one_order_two_idle / ref["D_vs_ii"]
                        if ref["D_vs_ii"] > 0 else float("nan"),
                        **{k: ref[k] for k in ref if k.endswith("_mu_star")}})  # fmt: skip
    write_csv(out / "remark1.csv", remark)
    write_csv(out / "e1b.csv", e1b)
    write_csv(out / "e1b_states.csv", top_states)
    write_csv(out / "e3_states.csv", deferral_states)
    d = np.array([r["D_i_vs_ii"] for r in e1b])
    verdicts["E1b_exploratory"] = {
        f"corr_D_{k}": float(np.corrcoef(d, [r[k] for r in e1b])[0, 1])
        for k in ("cv_delta_mu_star", "r_inter_mu_star", "cv_tau_mu_star")
    }
    verdicts["remark1_exploratory_max_abs_diff_i_H1000_vs_per_epoch"] = max(
        abs(r["gap_i_H1000"] - r["gap_per_epoch_policy"]) for r in remark
    )
    (out / "verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    print(json.dumps(verdicts, indent=2))
    robustness_dir = ROOT / "results" / "robustness"
    if len(sys.argv) > 2:
        robust_archive = Path(sys.argv[2])
    elif robustness_dir.exists():
        robust_archive = sorted(robustness_dir.iterdir())[-1]
    else:
        return
    summary = robustness(robust_archive, sigmas, rhos, threshold)
    (robust_archive / "analysis").mkdir(exist_ok=True)
    (robust_archive / "analysis" / "robustness.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
