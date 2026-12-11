"""Analysis of E2: H2, H1 for the learned policies, decomposition, coverage, plateau (P6, D43).

Reads the two learning archives given as arguments (main runs with e2.csv, stability check
with stability.csv; explicit paths only, never "the latest"), and writes into analysis/ of the main
archive (tables and verdicts are produced here, never copied by hand):
- h2.csv: per scenario, paired differences at the last checkpoint, in fraction of g*:
  (iii) - (i) and (iii) - (ii), separately; paired Student-t 95 % interval over the 20 seeds;
  non-inferiority of (iii) if the upper bound < practical threshold (1 %). A CI containing 0
  does not prove equivalence.
- h1_learned.csv: per rho, paired difference [g(pi_hat_(i)) - g(pi_hat_(ii))] / g* at
  sigma = 0 and sigma = 1, and its change from sigma = 0 to sigma = 1 (paired by seed).
- h2_rho_trend.csv (exploratory, P9): per sigma, change of (g_iii - g_other) / g* from the
  lowest to the highest rho, paired by seed ("does the advantage grow with rho?").
- learners.csv: per scenario and learner, mean gap with its paired-t interval, median and
  quartiles, number of trapped seeds, decomposition criterion + learning, both coverages (flag
  if either is below 90 %), within-run plateau of D43. The Student interval is the protocol's
  test; on bimodal final gaps (trapped seeds) its symmetric bounds can leave the admissible
  range (g < g*), which is reported, not truncated.
- final_seeds.csv: per scenario, learner and seed, final g, gap and the trapped flag: the
  final greedy policy has the gain of the blocking policy, g = 2 + lambda c_rej (test T7).
- stability.csv: per scenario and learner, mean final g at B and at the next budget; the two
  plateau conditions of D43 at B, and the within-run condition at the next budget (the
  across-budget condition there needs a larger budget, not run: reported as not evaluable).
- trapping_descriptive.csv and h2_descriptive.csv (descriptive only, decision of the research
  leads of 10 December; no test, no verdict): on checkpoints 11 to 20, the fraction of trapped
  checkpoints per seed (the seed is the unit: checkpoints of one seed are dependent) and, per
  checkpoint, the number of trapped seeds; per checkpoint, the signs and the median of the
  paired differences (g_iii - g_other) / g*.
- verdicts_learning.json.

Usage, from courier-smdp/:
    python experiments/analyse_learning.py results/learning/<main> results/learning/<stability>
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env.params import QUEUE_CAPACITY, load_params  # noqa: E402
from eval.archive import CODE_PATHS, git, write_csv  # noqa: E402
from eval.bootstrap import paired_t_interval  # noqa: E402

COVERAGE_FLAG = 0.9  # plan P6: coverages below 90 % make the conclusions fragile
TRAPPED_REL_TOL = 1e-9  # g equal to the blocking gain up to the precision of the evaluation
DESCRIPTIVE_CHECKPOINTS = range(11, 21)  # decision of the research leads, 10 December


def read(path: Path) -> list[dict]:
    """Rows of a CSV file, numbers converted to float where possible."""

    def convert(value: str):
        try:
            return float(value)
        except ValueError:
            return value

    with path.open(encoding="utf-8") as handle:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def final_by_seed(rows: list[dict], sigma: float, rho: float, learner: str) -> dict:
    """Seed -> g at the last checkpoint."""
    last = max(r["step"] for r in rows)
    return {r["seed"]: r["g"] for r in rows if r["sigma"] == sigma and r["rho"] == rho
            and r["learner"] == learner and r["step"] == last}  # fmt: skip


def paired(a: dict, b: dict, scale: float) -> np.ndarray:
    """Per-seed differences (a - b) / scale, on the common seeds."""
    seeds = sorted(a)
    assert seeds == sorted(b), "the learners must share the seeds"
    return np.array([(a[s] - b[s]) / scale for s in seeds])


def descriptive_rows(rows: list[dict], scenarios: list, g_star: dict, trapped) -> tuple:
    """Descriptive complements on checkpoints 11 to 20 (no test, no verdict): trapping per
    seed (the seed is the unit) and per checkpoint; signs and median of the paired
    differences (g_iii - g_other) / g*. Steps are floats: 11.0 in range(11, 21) holds."""

    trap_rows, sign_rows = [], []
    for sigma, rho in scenarios:
        sub = [r for r in rows if r["sigma"] == sigma and r["rho"] == rho
               and r["step"] in DESCRIPTIVE_CHECKPOINTS]  # fmt: skip
        g_at = {(r["learner"], r["seed"], r["step"]): r["g"] for r in sub}
        seeds = sorted({r["seed"] for r in sub})
        for learner in ("i", "ii", "iii"):
            caught = np.array([[trapped(g_at[learner, seed, k], sigma, rho)
                                for k in DESCRIPTIVE_CHECKPOINTS] for seed in seeds])  # fmt: skip
            per_seed = caught.mean(axis=1)  # one value per seed
            per_checkpoint = caught.sum(axis=0)
            q1, med, q3 = np.quantile(per_seed, [0.25, 0.5, 0.75])
            trap_rows.append({
                "sigma": sigma, "rho": rho, "learner": learner,
                "checkpoints": f"{DESCRIPTIVE_CHECKPOINTS[0]}-{DESCRIPTIVE_CHECKPOINTS[-1]}",
                "n_seeds": len(seeds), "frac_trapped_mean": float(per_seed.mean()),
                "frac_trapped_median": med, "frac_trapped_q1": q1, "frac_trapped_q3": q3,
                "n_seeds_ever_trapped": int((per_seed > 0).sum()),
                "n_trapped_per_checkpoint_min": int(per_checkpoint.min()),
                "n_trapped_per_checkpoint_max": int(per_checkpoint.max()),
            })  # fmt: skip
        for other in ("i", "ii"):
            for k in DESCRIPTIVE_CHECKPOINTS:
                diff = np.array([(g_at["iii", seed, k] - g_at[other, seed, k]) / g_star[sigma, rho]
                                 for seed in seeds])  # fmt: skip
                sign_rows.append({
                    "sigma": sigma, "rho": rho, "comparison": f"iii - {other}", "checkpoint": k,
                    "n_seeds": len(seeds), "n_negative": int((diff < 0).sum()),
                    "n_zero": int((diff == 0).sum()), "n_positive": int((diff > 0).sum()),
                    "median_diff": float(np.median(diff)),
                })  # fmt: skip
    return trap_rows, sign_rows


def main() -> None:
    """Compute the criteria of E2 and write the analysis files."""
    assert len(sys.argv) == 3, "usage: analyse_learning.py <main archive> <stability archive>"
    main_archive, stability_archive = Path(sys.argv[1]), Path(sys.argv[2])
    out = main_archive / "analysis"
    out.mkdir(exist_ok=True)
    config = yaml.safe_load((main_archive / "config.yaml").read_text(encoding="utf-8"))
    learning = config["learning"]
    threshold = config["evaluation"]["practical_threshold_rel"]
    level = config["evaluation"]["confidence_level"]
    first, tol = learning["plateau_first_checkpoint"], learning["plateau_tolerance_rel"]
    rows = read(main_archive / "e2.csv")
    scenarios = sorted({(r["sigma"], r["rho"]) for r in rows})
    g_star = {(r["sigma"], r["rho"]): r["g_star"] for r in rows}
    blocking = {}
    for sigma, rho in scenarios:
        params = load_params(main_archive / "config.yaml", sigma=sigma, rho=rho)
        # T7: full queue, couriers idle, every arrival refused
        blocking[sigma, rho] = QUEUE_CAPACITY + params.arrival_prob * params.rejection_cost

    def trapped(g: float, sigma: float, rho: float) -> bool:
        return abs(g - blocking[sigma, rho]) <= TRAPPED_REL_TOL * blocking[sigma, rho]

    h2, learners, seeds_rows = [], [], []
    for sigma, rho in scenarios:
        gs = g_star[sigma, rho]
        final = {c: final_by_seed(rows, sigma, rho, c) for c in ("i", "ii", "iii")}
        for other in ("i", "ii"):
            ci = paired_t_interval(paired(final["iii"], final[other], gs), level)
            h2.append({"sigma": sigma, "rho": rho, "comparison": f"iii - {other}", **ci,
                       "non_inferior": ci["high"] < threshold,
                       "iii_better": ci["high"] < 0})  # fmt: skip
        for learner in ("i", "ii", "iii"):
            sub = [r for r in rows if r["sigma"] == sigma and r["rho"] == rho
                   and r["learner"] == learner]  # fmt: skip
            last = max(r["step"] for r in sub)
            end = [r for r in sub if r["step"] == last]
            gaps = np.array([r["gap_rel"] for r in end])
            gap = paired_t_interval(gaps, level)
            q1, median, q3 = np.quantile(gaps, [0.25, 0.5, 0.75])
            caught = [trapped(r["g"], sigma, rho) for r in end]
            n_trapped = sum(caught)
            seeds_rows += [{"sigma": sigma, "rho": rho, "learner": learner, "seed": r["seed"],
                            "g": r["g"], "gap_rel": r["gap_rel"], "trapped": c}
                           for r, c in zip(end, caught, strict=True)]  # fmt: skip
            means = np.array([np.mean([r["g"] for r in sub if r["step"] == k])
                              for k in range(1, int(last) + 1)])  # fmt: skip
            drift = float(np.abs(means[first - 1 :] - means[-1]).max() / gs)
            cov_d = np.array([r["coverage_decision"] for r in end])
            cov_g = np.array([r["coverage_global"] for r in end])
            learners.append({
                "sigma": sigma, "rho": rho, "learner": learner, "gap_mean": gap["mean"],
                "gap_low": gap["low"], "gap_high": gap["high"], "gap_median": median,
                "gap_q1": q1, "gap_q3": q3, "gap_min": float(gaps.min()),
                "gap_max": float(gaps.max()), "n_seeds": len(end), "n_trapped": n_trapped,
                "low_below_admissible": bool(gap["low"] < 0),
                "gap_criterion": end[0]["gap_criterion"],
                "gap_learning_mean": float(np.mean([r["gap_learning"] for r in end])),
                "coverage_global_mean": float(cov_g.mean()),
                "coverage_decision_mean": float(cov_d.mean()),
                "coverage_global_below_90": bool(cov_g.mean() < COVERAGE_FLAG),
                "coverage_decision_below_90": bool(cov_d.mean() < COVERAGE_FLAG),
                "coverage_below_90": bool(min(cov_g.mean(), cov_d.mean()) < COVERAGE_FLAG),
                "D_vs_own_mean": float(np.mean([r["D_vs_own"] for r in end])),
                "D_vs_ii_mean": float(np.mean([r["D_vs_ii"] for r in end])),
                "plateau_drift": drift, "plateau_within": drift <= tol,
            })  # fmt: skip
    write_csv(out / "h2.csv", h2)
    write_csv(out / "learners.csv", learners)
    write_csv(out / "final_seeds.csv", seeds_rows)

    h1 = []
    rhos = sorted({rho for _, rho in scenarios})
    sigmas = sorted({sigma for sigma, _ in scenarios})
    for rho in rhos:
        diffs = {}
        for sigma in sigmas:
            fi = final_by_seed(rows, sigma, rho, "i")
            fii = final_by_seed(rows, sigma, rho, "ii")
            diffs[sigma] = paired(fi, fii, g_star[sigma, rho])
            assert sorted(fi) == sorted(final_by_seed(rows, sigmas[0], rho, "i")), "seeds differ"
            h1.append({"rho": rho, "sigma": sigma, "quantity": "(g_i - g_ii) / g*",
                       **paired_t_interval(diffs[sigma], level)})  # fmt: skip
        h1.append({"rho": rho, "sigma": f"{sigmas[-1]} - {sigmas[0]}",
                   "quantity": "change of (g_i - g_ii) / g* with sigma",
                   **paired_t_interval(diffs[sigmas[-1]] - diffs[sigmas[0]], level)})  # fmt: skip
    write_csv(out / "h1_learned.csv", h1)

    trend = []
    for sigma in sigmas:
        for other in ("i", "ii"):
            low, high = (paired(final_by_seed(rows, sigma, rho, "iii"),
                                final_by_seed(rows, sigma, rho, other), g_star[sigma, rho])
                         for rho in (rhos[0], rhos[-1]))  # fmt: skip
            trend.append({"sigma": sigma, "comparison": f"iii - {other}",
                          "quantity": f"rho {rhos[-1]} minus rho {rhos[0]} (exploratory)",
                          **paired_t_interval(high - low, level)})  # fmt: skip
    write_csv(out / "h2_rho_trend.csv", trend)
    trap_rows, sign_rows = descriptive_rows(rows, scenarios, g_star, trapped)
    write_csv(out / "trapping_descriptive.csv", trap_rows)
    write_csv(out / "h2_descriptive.csv", sign_rows)

    verdicts = {
        "archive": main_archive.name,
        "analysis_git_hash": git("rev-parse", "HEAD"),
        "analysis_git_dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS)),
        "H2": [
            {k: r[k] for k in ("sigma", "rho", "comparison", "mean", "low", "high", "non_inferior")}
            for r in h2
        ],  # fmt: skip
        "H2_all_non_inferior": all(r["non_inferior"] for r in h2),
        "coverage_below_90": [
            (r["sigma"], r["rho"], r["learner"]) for r in learners if r["coverage_below_90"]
        ],  # fmt: skip
        "coverage_rule": "flag if the global or the decision coverage is below 90 % (P6)",
        "trapped_seeds": [
            (r["sigma"], r["rho"], r["learner"], r["n_trapped"]) for r in learners if r["n_trapped"]
        ],  # fmt: skip
        "ci_low_below_admissible": [
            (r["sigma"], r["rho"], r["learner"]) for r in learners if r["low_below_admissible"]
        ],  # fmt: skip
        "no_plateau_within": [
            (r["sigma"], r["rho"], r["learner"]) for r in learners if not r["plateau_within"]
        ],  # fmt: skip
    }
    # stability check (explicit archive)
    stab = read(stability_archive / "stability.csv")
    budgets = sorted({r["budget"] for r in stab})
    stab_rows = []
    for sigma, rho in sorted({(r["sigma"], r["rho"]) for r in stab}):
        for learner in ("i", "ii", "iii"):
            mean_final, drift = {}, {}
            for b in budgets:
                sub = [r for r in stab if r["sigma"] == sigma and r["rho"] == rho
                       and r["learner"] == learner and r["budget"] == b]  # fmt: skip
                last = max(r["step"] for r in sub)
                means = np.array([np.mean([r["g"] for r in sub if r["step"] == k])
                                  for k in range(1, int(last) + 1)])  # fmt: skip
                gs = sub[0]["g_star"]
                mean_final[b] = means[-1]
                drift[b] = float(np.abs(means[first - 1 :] - means[-1]).max() / gs)
            across = abs(mean_final[budgets[0]] - mean_final[budgets[1]]) / gs
            stab_rows.append({
                "sigma": sigma, "rho": rho, "learner": learner, "budget": budgets[0],
                "next_budget": budgets[1],
                "gap_final": (mean_final[budgets[0]] - gs) / gs,
                "gap_final_next": (mean_final[budgets[1]] - gs) / gs,
                "plateau_drift": drift[budgets[0]], "plateau_within": drift[budgets[0]] <= tol,
                "across_abs_diff": across, "plateau_across": across <= tol,
                "plateau_drift_next": drift[budgets[1]],
                "plateau_within_next": drift[budgets[1]] <= tol,
                "plateau_across_next": "not evaluable (no larger budget run)",
            })  # fmt: skip
    write_csv(out / "stability.csv", stab_rows)
    verdicts["stability_archive"] = stability_archive.name
    verdicts["stability_failures"] = [
        (r["sigma"], r["rho"], r["learner"]) for r in stab_rows
        if not (r["plateau_within"] and r["plateau_across"])
    ]  # fmt: skip
    verdicts["stability_next_budget_within_failures"] = [
        (r["sigma"], r["rho"], r["learner"]) for r in stab_rows if not r["plateau_within_next"]
    ]  # fmt: skip
    text = json.dumps(verdicts, indent=2, default=lambda value: value.item())  # numpy scalars
    (out / "verdicts_learning.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
