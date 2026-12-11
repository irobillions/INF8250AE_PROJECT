"""Experiment E2 (learning): pilot, stability check and main runs (plan P6, decision D43).

Modes (first argument):
- pilot: on the tuning scenario sigma = 0.5, rho = 0.8, H = 60, seeds 1000 to 1002 (never
  reused). Timing of 1e6 transitions per learner (stream generation included). For each budget
  of learning.pilot_budgets, fair tuning, 3 configurations per learner: (i) and (ii) kappa in
  {0.6, 0.8, 1.0}; (iii) kappa = best kappa of (ii) at the same budget and eta in
  {0.001, 0.01, 0.1}; Q0 = 0, g_bar_0 = 0 (D40); the best configuration minimises the mean over
  the seeds of g(pi_hat) at the last checkpoint (exact evaluation). Outputs: pilot.csv,
  selection.csv, budget.csv, timing.csv.
- stability: configuration of D43 (kappa, eta) on the 4 main scenarios, seeds STABILITY_SEEDS
  (used nowhere else, no tuning), at the budget B of D43 and at the next pilot budget.
  Output: stability.csv.
- main: E2 main, 4 scenarios x 3 learners x 20 seeds (0 to 19) at the budget B of D43.
  Output: e2.csv, one row per checkpoint.

Plateau rule of D43 (threshold learning.plateau_tolerance_rel x g*), on g_k, the mean over the
seeds of g(pi_hat) at checkpoint k:
- within a run: max over k = 15..20 of |g_k - g_20| / g* <= threshold (two-sided);
- across budgets: |g_B - g_B'| / g* <= threshold, B' the next budget (two-sided).
A plateau is an indicator of stability at a finite budget, not a proof of convergence.
Each checkpoint row carries the decomposition g - g* = (g(pi*_criterion) - g*) +
(g - g(pi*_criterion)) (section 4); the coverages are those of the final Q table.
Rows of the main runs also carry D_vs_own and D_vs_ii: disagreement of pi_hat with the
epsilon-optimal actions of the exact solution of its own criterion and of (ii), under mu*.

Outputs in results/learning/<timestamp>/ with config.yaml and meta.json.
Usage, from courier-smdp/:  python experiments/run_learning.py pilot|stability|main
Frozen model: docs/modelisation-figee.md is authoritative (section 3).
"""

import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.diff_q import run_diff_q  # noqa: E402
from agents.qlearning import PER_DECISION, PHYSICAL_TIME, run_qlearning  # noqa: E402
from env.exact_model import average_cost_data, build_model, discounted_data  # noqa: E402
from env.params import load_params  # noqa: E402
from env.simulator import make_exploration_draws, make_streams  # noqa: E402
from eval.archive import new_run_dir, write_csv, write_meta  # noqa: E402
from eval.metrics import (  # noqa: E402
    average_optimum,
    calibrate_gamma,
    coverage,
    disagreement,
    epsilon_optimal,
    tie_tolerance,
)
from solvers.policy_evaluation import evaluate_policy  # noqa: E402
from solvers.value_iteration import greedy_actions, solve_discounted  # noqa: E402

CONFIG = ROOT / "experiments" / "configs" / "default.yaml"
TIMING_TRANSITIONS = 1_000_000
STABILITY_SEEDS = (2000, 2001, 2002)  # stability check only, used nowhere else
LEARNERS = ("i", "ii", "iii")
PLATEAU_TEXT = ("D43: within, max_k>=first |g_k - g_last| / g* <= tol; across, "
                "|g_B - g_next| / g* <= tol (g_k: mean over the seeds)")  # fmt: skip


def scenario(sigma: float, rho: float, config: dict) -> dict:
    """Exact references and learning inputs of one scenario at the learning horizon."""
    params = load_params(CONFIG, sigma=sigma, rho=rho)
    model = build_model(params)
    data = average_cost_data(model)
    ps = model.pair_start
    beta = 1.0 / config["learning"]["horizon_minutes"]
    gamma, _ = calibrate_gamma(model, beta)
    star = average_optimum(data, ps, model.states, config["exact"]["certificate_max_rel_gap"])
    g_criterion = {"iii": star["evaluation"].gain}
    masks = {"iii": epsilon_optimal(star["q"], ps, star["tol"])}
    for name, discounted in (("i", (gamma * data[0], data[1])),
                             ("ii", discounted_data(model, beta)[:2])):  # fmt: skip
        _, q, error = solve_discounted(*discounted, ps)
        tol = tie_tolerance(q, ps, error)
        optimal = greedy_actions(q, ps, model.states, tol)
        g_criterion[name] = evaluate_policy(*data, ps, optimal).gain
        masks[name] = epsilon_optimal(q, ps, tol)
    return {"params": params, "model": model, "data": data, "beta": beta, "gamma": gamma,
            "g_star": star["evaluation"].gain, "g_criterion": g_criterion, "masks": masks,
            "mu_star": star["evaluation"].stationary}  # fmt: skip


def gain(sc: dict, global_policy: np.ndarray) -> float:
    """Exact g of a greedy policy given on the global states."""
    model = sc["model"]
    return evaluate_policy(*sc["data"], model.pair_start, global_policy[model.states]).gain


def run_one(sc: dict, learner: str, kappa: float, eta: float, seed: int, n_transitions: int,
            n_checkpoints: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Run one learner on one seed; return the checkpoint policies and the final visits."""
    params = sc["params"]
    streams = make_streams(params, seed=seed, n_arrivals=n_transitions + 1)
    explore = make_exploration_draws(seed=seed, n_transitions=n_transitions)
    common = (params.rejection_cost, n_transitions, n_checkpoints, *streams, *explore)
    if learner == "iii":
        _, visits, policies, _, _ = run_diff_q(kappa, eta, *common)
    else:
        criterion = PER_DECISION if learner == "i" else PHYSICAL_TIME
        _, visits, policies = run_qlearning(criterion, sc["gamma"], sc["beta"], kappa, *common)
    return policies, visits


def checkpoint_rows(sc, budget, learner, kappa, eta, seed, policies, visits, config,
                    with_disagreement: bool = False) -> list:  # fmt: skip
    """One row per checkpoint, with the decomposition of the gap and the final coverage."""
    g_star, g_crit = sc["g_star"], sc["g_criterion"][learner]
    min_visits = config["learning"]["coverage_min_visits"]
    cov_global, cov_decision = coverage(visits, sc["model"], min_visits)
    rows = []
    for k, policy in enumerate(policies):
        g = gain(sc, policy)
        last = k == len(policies) - 1
        rows.append({
            "budget": budget, "learner": learner, "kappa": kappa, "eta": eta, "seed": seed,
            "step": k + 1, "g": g, "gap_rel": (g - g_star) / g_star,
            "gap_criterion": (g_crit - g_star) / g_star, "gap_learning": (g - g_crit) / g_star,
            "coverage_global": cov_global if last else "",
            "coverage_decision": cov_decision if last else "",
        })  # fmt: skip
        if with_disagreement:
            local = policy[sc["model"].states]
            ps, mu = sc["model"].pair_start, sc["mu_star"]
            rows[-1]["D_vs_own"] = disagreement(local, sc["masks"][learner], ps, mu)
            rows[-1]["D_vs_ii"] = disagreement(local, sc["masks"]["ii"], ps, mu)
    return rows


def summarise(rows: list, g_star: float, n_checkpoints: int, plateau: dict) -> dict:
    """Mean final g, spread over the seeds and within-run plateau of one configuration."""
    by_step = [[r["g"] for r in rows if r["step"] == k] for k in range(1, n_checkpoints + 1)]
    means = np.array([np.mean(values) for values in by_step])
    final = np.array(by_step[-1])
    first = plateau["first"]
    drift = np.abs(means[first - 1 :] - means[-1]).max() / g_star
    return {
        "mean_final_g": float(means[-1]),
        "mean_final_gap_rel": float((means[-1] - g_star) / g_star),
        "sd_final_gap_rel": float(final.std(ddof=1) / g_star),
        "mean_gap_rel_window": float((means[first - 1 :].mean() - g_star) / g_star),
        "plateau_drift": float(drift),
        "plateau_within": bool(drift <= plateau["tolerance"]),
    }


def plateau_rule(learning: dict) -> dict:
    """Plateau window and threshold of D43."""
    return {"first": learning["plateau_first_checkpoint"],
            "tolerance": learning["plateau_tolerance_rel"]}  # fmt: skip


def pilot(config: dict) -> None:
    """Pilot of E2: timing, tuning at each budget, plateau."""
    learning = config["learning"]
    plateau = plateau_rule(learning)
    budgets = learning["pilot_budgets"]
    tuning = learning["tuning"]
    seeds = range(tuning["seeds"][0], tuning["seeds"][1] + 1)
    n_checkpoints = learning["n_checkpoints"]
    out = new_run_dir("learning", CONFIG)
    sc = scenario(tuning["sigma"], tuning["rho"], config)
    g_star = sc["g_star"]

    timing = []
    for learner in LEARNERS:
        run_one(sc, learner, 0.8, 0.01, seeds[0], 1000, 1)  # compile
        start = time.perf_counter()
        run_one(sc, learner, 0.8, 0.01, seeds[0], TIMING_TRANSITIONS, 1)
        timing.append({"learner": learner, "transitions": TIMING_TRANSITIONS,
                       "seconds_with_stream_generation": time.perf_counter() - start})  # fmt: skip
    write_csv(out / "timing.csv", timing)

    rows, selection, best = [], [], {}
    for budget in budgets:

        def tune(learner: str, configs: list, budget: int = budget) -> tuple:
            summaries = {}
            for kappa, eta in configs:
                config_rows = []
                for seed in seeds:
                    policies, visits = run_one(sc, learner, kappa, eta or 0.0, seed, budget,
                                               n_checkpoints)  # fmt: skip
                    config_rows += checkpoint_rows(sc, budget, learner, kappa, eta or "", seed,
                                                   policies, visits, config)  # fmt: skip
                rows.extend(config_rows)
                summaries[kappa, eta or ""] = summarise(config_rows, g_star, n_checkpoints,
                                                        plateau)  # fmt: skip
                print(f"B={budget:.0e} {learner} kappa={kappa} eta={eta} done", flush=True)
            chosen = min(summaries, key=lambda c: summaries[c]["mean_final_g"])
            for (kappa, eta), summary in summaries.items():
                selection.append({"budget": budget, "learner": learner, "kappa": kappa,
                                  "eta": eta, **summary,
                                  "selected": (kappa, eta) == chosen})  # fmt: skip
            best[budget, learner] = summaries[chosen] | {"kappa": chosen[0], "eta": chosen[1]}
            return chosen

        kappas = learning["alpha_exponent_grid"]
        tune("i", [(k, None) for k in kappas])
        kappa_ii = tune("ii", [(k, None) for k in kappas])[0]
        tune("iii", [(kappa_ii, eta) for eta in learning["eta_grid"]])
        write_csv(out / "pilot.csv", rows)  # rewritten after each budget
        write_csv(out / "selection.csv", selection)

    budget_rows = []
    for learner in LEARNERS:
        for b, budget in enumerate(budgets):
            entry = best[budget, learner]
            row = {"learner": learner, "budget": budget, "kappa": entry["kappa"],
                   "eta": entry["eta"], "mean_final_gap_rel": entry["mean_final_gap_rel"],
                   "sd_final_gap_rel": entry["sd_final_gap_rel"],
                   "plateau_within": entry["plateau_within"],
                   "improvement_to_next_budget": "", "plateau_across": ""}  # fmt: skip
            if b + 1 < len(budgets):
                after = best[budgets[b + 1], learner]["mean_final_g"]
                improvement = (entry["mean_final_g"] - after) / g_star
                row["improvement_to_next_budget"] = improvement
                row["plateau_across"] = bool(abs(improvement) <= plateau["tolerance"])
            budget_rows.append(row)
    write_csv(out / "budget.csv", budget_rows)
    write_meta(out, {
        "experiment": "E2 pilot", "seeds": list(seeds), "budgets": budgets,
        "g_star": g_star, "g_criterion": sc["g_criterion"], "gamma": sc["gamma"],
        "plateau_rule": PLATEAU_TEXT,
    })  # fmt: skip
    print(f"archive written to {out}")


def run_fixed(config: dict, sc: dict, budget: int, seeds, with_disagreement: bool) -> list:
    """Run the three learners with the configuration of D43 on one scenario."""
    learning = config["learning"]
    rows = []
    for learner in LEARNERS:
        eta = learning["eta"] if learner == "iii" else ""
        for seed in seeds:
            policies, visits = run_one(sc, learner, learning["kappa"], eta or 0.0, seed, budget,
                                       learning["n_checkpoints"])  # fmt: skip
            rows += checkpoint_rows(sc, budget, learner, learning["kappa"], eta, seed, policies,
                                    visits, config, with_disagreement)  # fmt: skip
        print(f"sigma={sc['params'].sigma} rho={sc['params'].rho} B={budget:.0e} {learner} done",
              flush=True)  # fmt: skip
    for row in rows:
        row["sigma"], row["rho"] = sc["params"].sigma, sc["params"].rho
        row["g_star"] = sc["g_star"]
    return rows


def main_scenarios(config: dict):
    """The 4 scenarios of E2 main."""
    main = config["learning"]["main_scenarios"]
    return [(sigma, rho) for sigma in main["sigma"] for rho in main["rho"]]


def stability(config: dict) -> None:
    """Configuration of D43 on the 4 main scenarios, at B and at the next pilot budget."""
    learning = config["learning"]
    budget = learning["n_transitions"]
    budgets = learning["pilot_budgets"]
    following = budgets[budgets.index(budget) + 1]
    out = new_run_dir("learning", CONFIG)
    rows = []
    for sigma, rho in main_scenarios(config):
        sc = scenario(sigma, rho, config)
        for b in (budget, following):
            rows += run_fixed(config, sc, b, STABILITY_SEEDS, with_disagreement=False)
        write_csv(out / "stability.csv", rows)  # rewritten after each scenario
    write_meta(out, {"experiment": "E2 stability check (D43)", "seeds": list(STABILITY_SEEDS),
                     "budgets": [budget, following], "plateau_rule": PLATEAU_TEXT})  # fmt: skip
    print(f"archive written to {out}")


def main_runs(config: dict) -> None:
    """E2 main: 4 scenarios x 3 learners x 20 seeds at the budget of D43."""
    learning = config["learning"]
    seeds = range(learning["seeds"][0], learning["seeds"][1] + 1)
    out = new_run_dir("learning", CONFIG)
    rows, references = [], []
    for sigma, rho in main_scenarios(config):
        sc = scenario(sigma, rho, config)
        rows += run_fixed(config, sc, learning["n_transitions"], seeds, with_disagreement=True)
        criteria = {f"g_pi_star_{c}": g for c, g in sc["g_criterion"].items()}
        references.append({"sigma": sigma, "rho": rho, "g_star": sc["g_star"],
                           "gamma": sc["gamma"], "beta": sc["beta"], **criteria})  # fmt: skip
        write_csv(out / "e2.csv", rows)  # rewritten after each scenario
        write_csv(out / "references.csv", references)
    write_meta(out, {"experiment": "E2 main (D43)", "seeds": list(seeds),
                     "n_transitions": learning["n_transitions"], "kappa": learning["kappa"],
                     "eta": learning["eta"]})  # fmt: skip
    print(f"archive written to {out}")


def main() -> None:
    """Dispatch on the mode given as first argument."""
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    modes = {"pilot": pilot, "stability": stability, "main": main_runs}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        raise SystemExit("usage: python experiments/run_learning.py pilot|stability|main")
    modes[sys.argv[1]](config)


if __name__ == "__main__":
    main()
