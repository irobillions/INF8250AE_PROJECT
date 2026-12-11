# Which time scale for courier dispatching?

**Per-decision discounting, physical-time discounting and average cost**

INF8250AE Reinforcement Learning, Polytechnique Montréal, Fall 2026.
Christ Bouka and Beaurel Fohom.

Report: [`docs/report.pdf`](docs/report.pdf). Supplementary material (proofs, model and protocol
details, validation, additional results, full limitations): [`docs/supplementary.pdf`](docs/supplementary.pdf).

A meal-delivery platform assigns orders to motorcycle couriers, or defers its decision. Decisions
happen at events (an order arrives, a courier finishes a delivery) that are unevenly spaced in time,
so the problem is a semi-Markov decision process (SMDP). On exactly the same dynamics, we compare
three criteria for learning the dispatching policy: (i) discounting per decision, (ii) discounting in
physical time, and (iii) the average cost per minute (Inter-option Differential Q-learning,
Wan et al., 2021). Every policy, exact or learned, is evaluated with the same measure: its long-run
average cost per minute g(π). The code builds a small model (3×3 neighbourhood aggregated by
distance, 2 couriers, queue of 2 orders), solves it exactly for the three criteria with a certified
optimum, trains the three tabular learners on the same simulator with common random streams, and
produces every figure and table of the report from archived results.

## Repository layout

```
.
├── README.md                     this file
├── docs/
│   ├── report.pdf                final report
│   ├── supplementary.pdf         supplementary material (S1 to S8)
│   ├── frozen-model_en.md        design document (English translation, see below)
│   ├── modelisation-figee.md     design document (French original, authoritative)
│   └── INF8250AE_Proposal_report_en.pdf   project proposal
└── courier-smdp/
    ├── requirements.txt          dependencies (execution and development)
    ├── pyproject.toml            pytest and ruff configuration
    ├── src/
    │   ├── env/                  the model
    │   │   ├── params.py           scenario parameters (λ, values of ξ) read from the YAML file
    │   │   ├── state.py            state encoding (aggregated, exact) and legal actions
    │   │   ├── transition.py       the single transition function of the model
    │   │   ├── simulator.py        trajectory simulator with common exogenous streams
    │   │   ├── exact_model.py      reachable set, kernel and expected costs (versions A and B)
    │   │   └── greedy.py           greedy action selection shared by learners and exact solutions
    │   ├── solvers/              exact references
    │   │   ├── value_iteration.py  exact optimal solutions of criteria (i), (ii) and (iii)
    │   │   └── policy_evaluation.py  exact evaluation g(π) of any tabular policy (renewal-reward)
    │   ├── agents/               policies
    │   │   ├── qlearning.py        Q-learning for (i) and (ii), parts shared by the three learners
    │   │   ├── diff_q.py           Inter-option Differential Q-learning for (iii)
    │   │   └── baselines.py        non-RL baselines B1, B2, B3
    │   └── eval/                 analysis
    │       ├── metrics.py          tie tolerance, ε-optimality, γ calibration, disagreement D, gaps
    │       ├── indicators.py       operational and mechanism indicators of a policy
    │       ├── bootstrap.py        statistics of the learning experiments
    │       └── archive.py          run archives: CSV tables, configuration, metadata (git hash)
    ├── experiments/
    │   ├── configs/default.yaml  reference configuration (frozen model)
    │   ├── run_validation.py     archives the validation checks T1 to T11
    │   ├── run_exact.py          exact experiments E1, E3, E4
    │   ├── run_robustness.py     exact robustness analyses R1 to R4
    │   ├── run_learning.py       learning experiment E2 (modes pilot, stability, main)
    │   ├── analyse_exact.py      verdicts of H1 and H3, E4, R1 to R4
    │   ├── analyse_learning.py   verdicts of H2, H1 for learned policies, decomposition, plateau
    │   ├── diagnose_a1.py        diagnostic A1 (bias of Q-learning at the calibrated γ)
    │   ├── diagnose_r3.py        exploratory diagnostic of R3 (the "defer" channel)
    │   └── make_figures.py       figures and tables of the report, from results/ only
    ├── tests/                    validation checks T1 to T11 and unit tests (see tests/README.md)
    └── results/                  archived runs used in the report (see below)
```

`make_figures.py` writes into `docs/report/figures/` and `docs/report/tables/` (or `figures_en/` and
`tables_en/` with `--lang en`), created next to `courier-smdp/`.

## Installation

The results were produced under Windows 11 with Python 3.12.5, NumPy 2.5.5, SciPy 1.18.1 and
Numba 0.68.1. `pyproject.toml` accepts Python 3.10 to 3.13.

Clone the repository with git: the experiment scripts record the git hash of the code in their
archive (`src/eval/archive.py`) and need `courier-smdp/` to be inside a git checkout.

```bash
git clone https://github.com/irobillions/INF8250AE_PROJECT.git
cd INF8250AE_PROJECT/courier-smdp
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All commands below are run from `courier-smdp/`.

## Tests

```bash
pytest
```

299 tests; the archived run took about 26 s of test time (about 43 s for `run_validation.py`,
including the archive). The checks T1 to T11 are described in
[`courier-smdp/tests/README.md`](courier-smdp/tests/README.md). Never run the tests or the
experiments with `python -O`: the model assertions would be removed.

## Reproducing the results

Each run writes a new folder `results/<kind>/<timestamp>/` with its tables, `config.yaml` and
`meta.json` (git hash, dirty flag, library versions). Durations are indicative, measured on the
machine described in the supplementary material, S8 (Intel Core i9-13900F); "not timed" means that we did not record it.

| Step | Command | Output folder | Duration | In the report or supplement |
|---|---|---|---|---|
| Validation T1–T11 | `python experiments/run_validation.py` | `results/validation/<ts>/` | about 43 s | Tables S2 and S3 (S5) |
| Exact E1, E3, E4 | `python experiments/run_exact.py` | `results/exact/<ts>/` | about 27 s | Fig. 2; Fig. S2, S3; Table S5; Sec. 6 |
| Robustness R1–R4 | `python experiments/run_robustness.py` | `results/robustness/<ts>/` | about 56 s | Fig. 3; Sec. 6; S6 |
| Learning: tuning (pilot) | `python experiments/run_learning.py pilot` | `results/learning/<ts>/` | about 12 min | S4 |
| Learning: stability check | `python experiments/run_learning.py stability` | `results/learning/<ts>/` | about 18 min | Sec. 7; S6 |
| Learning: main runs E2 | `python experiments/run_learning.py main` | `results/learning/<ts>/` | about 24 min | Fig. 4; Table 3; Fig. S4; Table S4 |
| Analysis of the exact runs | `python experiments/analyse_exact.py results/exact/<ts> results/robustness/<ts>` | `analysis/` of each archive | not timed | Table 2; Sec. 6; S6 |
| Analysis of learning | `python experiments/analyse_learning.py results/learning/<main ts> results/learning/<stability ts>` | `analysis/` of the main archive | not timed | Tables 2 and 3; Sec. 6, 7; S6 |
| Diagnostic R3 (exploratory) | `python experiments/diagnose_r3.py` | `results/diagnostics/r3/<ts>/` | about 15 s | Fig. 3 (counterfactual without "defer") |
| Diagnostic A1 | `python experiments/diagnose_a1.py` | `results/diagnostics/a1/<ts>/` | not timed | not used in the report (tuning-stage diagnostic) |
| Figures and tables | `python experiments/make_figures.py --lang en` | `../docs/report/figures_en/`, `../docs/report/tables_en/` | not timed | Fig. 2–4, Table 3; Fig. S2–S4, Tables S3–S5 |

Numbers without a prefix refer to `docs/report.pdf`, numbers with the prefix S to
`docs/supplementary.pdf`, as follows:

| In the PDF | File written by `make_figures.py` |
|---|---|
| Report, Figure 2 | `figures_en/F3_e1_sigma.pdf` |
| Report, Figure 3 | `figures_en/F6_r3_epochs.pdf` |
| Report, Figure 4 | `figures_en/F5_e2_learning_curves.pdf` (lower panels only, cropped in LaTeX) |
| Report, Table 3 | `tables_en/TAB4_h2.tex` |
| Supplement, Figure S2 | `figures_en/F2_e1_heatmaps.pdf` |
| Supplement, Figure S3 | `figures_en/F4_e1d_by_n.pdf` |
| Supplement, Figure S4 | `figures_en/F5_e2_learning_curves.pdf` (complete) |
| Supplement, Table S3 | `tables_en/TAB1_sizes.tex` |
| Supplement, Table S4 | `tables_en/TAB2_final_g.tex` |
| Supplement, Table S5 | `tables_en/TAB3_e3.tex` |

Figure 1 and Figure S1 (problem sketch) and Tables 1, 2, S1 and S2 (experiments, summary of
findings, parameters, validation summary) are written in the LaTeX sources; their numbers come from
the archives listed below.

`analyse_exact.py` without arguments reads the latest exact and robustness archives;
`analyse_learning.py` requires both paths explicitly. `make_figures.py` does not recompute anything: it
reads the archives pinned in its `REFERENCE` dictionary (the archives below), so a new run is used by
the figures only after its folder name is written there.

## Archived results

`courier-smdp/results/` contains the runs used in the report (about 3 MB), so that the analyses and
figures can be regenerated without running the experiments again:

| Archive | Content |
|---|---|
| `validation/20261210-002212` | validation T1–T11 used in the report |
| `exact/20261210-002256` | E1, E3, E4, with `analysis/` |
| `robustness/20261210-002325` | R1 to R4, with `analysis/` |
| `learning/20261210-002433` | tuning (pilot) |
| `learning/20261210-003632` | stability check |
| `learning/20261210-005444` | main learning runs E2, with `analysis/` |
| `diagnostics/r3/20261210-021729` | exploratory diagnostic of R3 |
| `diagnostics/a1/20261209-235428`, `diagnostics/a1-20261209-232453` | diagnostic A1 |

The archives listed in the first six rows were produced from the same commit of the code, with a
clean tree (`meta.json`). The other folders of `results/` are earlier runs kept for traceability; the
report does not use them.

## Configuration

`experiments/configs/default.yaml` holds the reference configuration of the frozen model. Key
parameters:

| Key | Value | Meaning |
|---|---|---|
| `env.n_couriers`, `env.queue_capacity` | 2, 2 | K couriers, Q waiting orders |
| `env.rejection_cost` | 30 | c_rej, in equivalent minutes of waiting |
| `env.epochs` | A | A: all epochs; B: real choices only |
| `scenarios.sigma`, `scenarios.rho` | [0, 0.25, 0.5, 1], [0.5, 0.8, 1, 1.2] | travel variability σ and load ρ |
| `criteria.horizons_minutes` | [30, 60, 240, 1000] | H, with β = 1/H |
| `criteria.gamma_calibration` | `mean_discount_factor` | γ = E_ref[exp(−βΔ)] |
| `learning.main_scenarios` | σ ∈ {0, 1} × ρ ∈ {0.5, 1.2} | scenarios of E2 |
| `learning.seeds` | [0, 19] | 20 seeds |
| `learning.n_transitions` | 20000000 | budget B per run |
| `learning.kappa`, `learning.eta` | 0.6, 0.1 | step-size exponent κ, step ratio η of (iii) |

The scripts loop over the scenarios of the configuration; to study another scenario, edit the lists
`scenarios.sigma` and `scenarios.rho` (exact experiments) or `learning.main_scenarios` (learning). The
structural values of `env` (number of couriers, queue capacity, distance classes, trip bounds,
rounding, arrivals) are checked against the frozen model when the file is loaded: changing them makes
the loading fail.

## From the report's notation to the code

| Report | Code |
|---|---|
| σ, ρ | `sigma`, `rho` |
| λ (arrival probability per minute) | `Params.arrival_prob` |
| ξ (trip-time factor) | `Params.xi_values`, `calibrate_xi` |
| s (calibration exponent of ξ) | `kappa` in `env/params.py` (not the step-size exponent) |
| c_rej | `rejection_cost` |
| H, β = 1/H | `horizons_minutes`, `beta_per_min` |
| γ (calibrated) | `calibrate_gamma` in `eval/metrics.py` |
| Δ (sojourn time) | `delta_min` |
| κ (step-size exponent), η | `learning.kappa`, `learning.eta` |
| g(π), g\* | `evaluate_policy`, `solve_average` |
| D (disagreement) | `disagreement` in `eval/metrics.py` |
| B1, B2, B3 | `b1_policy`, `b2_policy`, `b3_policy` |

## Design document

[`docs/frozen-model_en.md`](docs/frozen-model_en.md) translates the design document
[`docs/modelisation-figee.md`](docs/modelisation-figee.md), frozen before the experiments; the French
original is authoritative. The docstrings cite its sections ("section 2.4"), whose numbers are the
same in both files. The decisions that evolved after it was frozen are listed in its preface and
described in the report.

## Use of generative AI

The code of this project (simulator, exact solvers, learners and analysis scripts) was written by a
large language model, Anthropic's Claude (through Claude Code), under our supervision: we specified the
model and the experiments, reviewed the code and its tests, and checked every result before including
it. The revision of the writing of the report was also done with this model. The conclusions are ours,
and we take full responsibility for them.
