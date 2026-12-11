# Tests

All of them must pass **before** any experiment. The procedures and criteria are those of
`docs/modelisation-figee.md`, section 6, which is authoritative (English translation:
`docs/frozen-model_en.md`, same section numbers).

| # | File | What is checked |
|---|---|---|
| T1 | `test_kernel_vs_simulator.py` | Monte Carlo frequencies of (x′, Δ, C) = exact kernel, including the edge case of a delivery completion + arrival with a full queue |
| T2 | `test_equal_durations.py` | Proposition 2: random i.i.d. Δ, c_rej = 0, γ = E[e^(−βΔ)] ⇒ ‖V₂ − k·V₁‖∞ ≈ 0 and same ε-optimal actions |
| T3 | `test_learners_converge.py` | Convergence on a mini-instance; (iii) compared up to an additive constant, ḡ ≈ g\*, small Bellman residual |
| T4 | `test_small_beta_limit.py` | β → 0: g(π\*_β) − g\* → 0 (no requirement of 100 % agreement of the actions) |
| T5 | `test_certificate.py` | g(π) ≥ g\* − tolerance of T8, for random policies, the blocking policy and a stochastic policy (to be repeated in `run_exact.py` for every evaluated policy) |
| T6 | `test_proposition1.py` | Counterexample: 29.048; 26.703; 29; 35 |
| T7 | `test_blocking_policy.py` | Multichain evaluation: g = 2 + λ·c_rej |
| T8 | `test_certificate.py` | Certificate g_inf ≤ g\* ≤ g(π̂), relative gap ≤ 10⁻⁶ |
| T9 | `test_phantom_invariance.py` | A/B invariance of (ii) and (iii) (T9a, T9b, T9c) |
| T10 | `test_communicating.py` | 𝒮_att communicating (a single strongly connected component) |
| T11 | `test_state_encoding.py` | Bijective encoding, sorted couriers, deduplicated actions |

**T1 (D29)**: trajectories with uniformly random legal actions for the global validation, targeted
tests for rare transitions and edge cases, joint law (next state, duration, cost). The threshold of
4 standard deviations is interpreted taking multiple comparisons into account.

Never run the tests or the experiments with `python -O` or `PYTHONOPTIMIZE`: the model assertions
(legal action, 1 ≤ τ ≤ 14, index bounds) would disappear from the compiled code.

Unit tests outside the numbering:
- `test_params.py`: λ = 6ρ/11, calibration of ξ consistent with the table of section 1.5,
  validation of the configuration;
- `test_greedy.py`: greedy selection rule D26 (min Q, then more assignments, then smallest
  canonical index), legal actions only;
- `test_transition.py`: rounding and table 1.5 (maximal τ, moments of τ), edge case of section 1.2
  (rejection before reassignment), assertions (1 ≤ τ ≤ 14, legal action), comparison with a
  minute-by-minute oracle on all legal pairs;
- `test_exact_model.py`: 𝒮_att closed, probabilities summing to 1, targeted pairs computed by hand
  (defer in x₀, edge case of section 1.2, rare 14-minute trip), C̄, Δ̄, M_β (different from the
  forbidden factorised form), limit β → 0, variant B;
- `test_simulator.py`: common exogenous streams (D27) — laws of the streams, identical streams for
  two policies with the same seed, a rejected order consumes its triplet, oldest order of the class
  served first, consistency of the hidden queue.

Other unit tests:

- `test_baselines.py`: B1 to B3 (maximality, 9 states where B1 ≠ B3, none beats g\*) and exact
  calibration of γ under B1, checked against a simulation;
- `test_metrics.py`: tolerance rule D38, ε-optimality, disagreement D, types of deferrals, gaps,
  coverage;
- `test_learners.py`: ε schedule, checkpoints, conservation law of ḡ and exact pure-Python
  rewrite of the three learners (order of the updates, α, L₀, rule D26).

T1 to T11 are implemented. T3 (`test_learners_converge.py`) is an implementation test on the
smallest instance (D39). The measured errors are recorded by the tests (`record_property`) and
archived by `experiments/run_validation.py` in `results/validation/<timestamp>/` (D37).
