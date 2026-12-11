# Frozen model

> **Preface.** This document was frozen *before* the experiments; it fixes the model, the criteria,
> the protocol, the metrics and the validation tests. It faithfully translates the authoritative
> French original, `docs/modelisation-figee.md`, with unchanged section numbers (cited by the code).
> D26, D43, etc. are entries of the team's internal decision log, not included here. Markers give
> the status at freezing time: [verified], [to measure] (by the code), [to check] (before citing).
> Three points evolved afterwards. (1) Budget: the planned 2·10⁶ transitions showed no plateau in
> the pilot, so B = 2·10⁷ was retained (section 3). (2) Deviation from the protocol: the stability
> check failed at ρ = 1.2 for learners (i) and (ii); the protocol then called for a larger budget,
> but through a procedural error the main experiments ran at B = 2·10⁷, which was kept for all
> learners, so the results at ρ = 1.2 compare learners at equal and finite budget, with (i) and
> (ii) off-plateau; see the report (section Negative Results and Limitations). (3) Convergence of
> (iii): the report claims no guarantee, since the step size (n+1)^(−0.6) violates the regularity
> condition of the available theorems.
> The optional items of section 7 (priority 4) are not part of the reported results.

---

## 1. Environment

### 1.1 Space and agents

| Item | Frozen value |
|---|---|
| Grid | 3×3, restaurant at the centre c |
| Spatial representation | **Exact aggregation by distance to the restaurant**, d ∈ {0, 1, 2}. Probabilities for a uniform destination: 1/9, 4/9, 4/9 |
| Couriers | K = 2, interchangeable, stored in a canonical order |
| Queue | Q = 2 orders at most, **unordered** (multiset of distance classes) |
| Initial state x₀ | Both couriers idle at the centre (d = 0), empty queue |

**Why the aggregation is exact.** The nominal duration τ⁰ = 1 + d(u,c) + d(c,v) depends only on
the distances to the restaurant. Destinations are uniform. No other component (cost, dynamics,
actions) depends on the coordinates. Two states that differ only by the exact position are
therefore indistinguishable.

### 1.2 Time and events

- Discrete time, **1 step = 1 minute**.
- **Event** = arrival of an order (accepted or rejected), or completion of a delivery.
- **Processing order within a minute** (identical in the simulator and in the exact model):
  1. advance the clock and decrement the remaining times;
  2. process all delivery completions (the courier becomes idle at the class d_v of its
     destination);
  3. process the possible arrival: if the queue is full, the order is **rejected** (cost
     c_rej); a rejected arrival is still an event;
  4. the agent observes the state;
  5. the agent chooses a matching;
  6. advance to the next event.

  Edge case to be reproduced identically: a delivery completion and an arrival in the same minute
  with a full queue give a **rejection before the reassignment**.
- **Decision epochs:**
  - **Version A (main)**: every minute in which at least one event occurs.
  - **Version B (variant, exact analysis only)**: only the states with at least 2 legal actions;
    the intermediate transitions are aggregated (section 2.4).

### 1.3 State (observed before the decision)

- Each courier: **idle** at class d, or **busy** towards class d_v with a remaining time
  r ∈ {1, …, 13}. A trip lasts at most 14 min and Δ ≥ 1, so r ≤ 13 at the next epoch.
- Queue: multiset of at most 2 distance classes.
- **Combinatorial bound: 9,030 states** = (3 + 3·13 = 42 states per courier → 903 sorted pairs) × 10
  queue configurations [verified].
- **States actually used: 𝒮_att**, the states reachable from x₀ under all legal actions, computed
  by **breadth-first search, for each σ** [to measure]. Many of the 9,030 states are unreachable
  [verified]. Examples:
  - courier busy towards d_v = 0 with r ≥ 9 (τ⁰ ≤ 3, hence τ ≤ round(3 × 2.882) = 9);
  - courier busy towards d_v = 1 with r ≥ 12;
  - at σ = 0, every state with r ≥ 5.

### 1.4 Actions

- **Simultaneous matching**: defer everything, or assign one order, or assign two orders at the
  same time. Δ ≥ 1 is preserved.
- Equivalent actions (orders of the same class, identical couriers) are deduplicated.
- Count on the bound [verified]:
  - 7,923 single-action states ("defer"), 1,107 decision states;
  - **10,587 legal (state, action) pairs** (2,664 in version B);
  - only 9 states have 7 actions.

  The exact figures on 𝒮_att remain to be measured [to measure].
- **Canonical order of the actions** (fixed in `state.py`, D26): index 0 = defer; then single
  assignments, by (courier rank, order class); then double assignments, by (o₁, o₂).
- **Greedy selection and tie-breaking** (D26, `greedy.py`), identical for the three learners and
  for the deterministic extraction of the optimal policies:
  1. minimise Q(x,a) over the legal actions;
  2. in case of a tie (exact for the learners; to within the numerical tolerance of the solver for
     the exact solutions), choose the action that assigns the most orders;
  3. if the tie persists, choose the smallest canonical index.

  The encoding of the actions is thus decoupled from the selection rule: a never-visited state is
  not resolved as "defer", and action 0 remains "defer" everywhere (masking, ablation E3).

### 1.5 Dynamics

| Item | Frozen value |
|---|---|
| Arrivals | Bernoulli: at most one per minute, probability p = λ; uniform destination (class 0, 1 or 2 with probabilities 1/9, 4/9, 4/9) |
| Load | ρ ∈ {0.5, 0.8, 1.0, 1.2} |
| Arrival rate | **λ = 6ρ/11**: 0.2727, 0.4364, 0.5455, 0.6545 orders/min [verified] |
| Trip | τ⁰ = 1 + d_u + d_v; τ = max(1, ⌊τ⁰·ξ + 0.5⌋) (rounding to the nearest integer, halves rounded up, same function everywhere) |
| Factor ξ | 5 equiprobable values, **logarithmic calibration**: ξᵢ = 5·e^(κzᵢ) / Σⱼ e^(κzⱼ), zᵢ = medians of the quintile classes of the normal distribution, κ adjusted so that CV(ξ) = σ exactly |
| Variability | σ ∈ {0, 0.25, 0.5, 1} |
| Draw of ξ | One value per order, at its arrival (common seeds), **hidden from the agent** until the assignment |

**Values of ξ** [verified] (exact mean 1 and CV; maximal trip 5, 7, 9 and 14 min):

| σ | ξ₁ | ξ₂ | ξ₃ | ξ₄ | ξ₅ | maximal τ |
|---|---|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 | 1 | 5 |
| 0.25 | 0.671 | 0.834 | 0.969 | 1.126 | 1.400 | 7 |
| 0.5 | 0.418 | 0.649 | 0.881 | 1.195 | 1.857 | 9 |
| 1 | 0.117 | 0.301 | 0.581 | 1.119 | 2.882 | 14 |

**Moments of τ** under the reference distribution (u and v uniform, independent), for information
only [verified]:

| σ | 0 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|
| E[τ] | 3.667 | 3.746 | 3.768 | 3.790 |
| CV(τ) | 0.257 | 0.381 | 0.541 | 1.023 |

Rounding and the floor change the moments **in no predetermined direction**. CV(τ) can exceed σ,
because the geometry of the trips adds its own variability. **CV(ξ), CV(τ) and CV(Δ)** are reported
separately: they are three different phenomena.

**Justification of λ (telescoping argument).** Each trip starts where the previous trip of the same
courier ended. The mean of d(u,c) over the completed trips is therefore equal to that of the served
destinations, namely 4/3, whatever the policy. This assumes that admission does not depend on the
destination (true: a rejection depends only on the queue being full), that the delivery throughput
is positive **and that every accepted order is eventually delivered** (otherwise a policy that
always serves the closest order could leave a distant order waiting indefinitely, and the served
destinations would no longer be uniform). We distinguish ρ_nominal (above), the offered load
λE_π[τ]/K and the actual utilisation U_π = E[busy couriers]/K ≤ 1.

### 1.6 Cost

- N(t) = accepted orders not yet delivered (queue + in delivery), constant between two epochs.
- Version A: Cₙ = Nₙ·Δₙ + c_rej·1{rejection at tₙ₊₁}. There is at most one rejection per
  transition, at its end.
- **c_rej = 30** (equivalent minutes of waiting). Sensitivity c_rej ∈ {15, 30, 60} in the exact
  analysis.
- **Justification:** c_rej is compared with the **marginal cost of admission**, which includes the
  delay imposed on the other orders, not only with the sojourn time W. Little's law gives
  g = λ(1 − b)W + λb·c_rej, where b is the rejection rate. W ≈ 5 to 8 min is an order of
  magnitude [to measure].

---

## 2. The three criteria

### 2.1 Optimality equations (costs are minimised)

- **(i) Per decision:** V₁(x) = min_a E[ C + γ·V₁(X′) | x, a ]
- **(ii) Physical time:** V₂(x) = min_a E[ C_β + e^(−βΔ)·V₂(X′) | x, a ], with
  C_β = N·(1 − e^(−βΔ))/β + e^(−βΔ)·c_rej·1{rejection}
  (continuous formula of Bradtke & Duff; the rejection is discounted at the instant of the end of
  its interval)
- **(iii) Average cost per minute:** h(x) = min_a E[ C − g·Δ + h(X′) | x, a ]

**Implementation of (ii): the discounted kernel is mandatory.** We build
M_β(x,a,x′) = Σ_d P(X′ = x′, Δ = d | x,a)·e^(−βd) and C̄_β(x,a) = E[C_β | x,a], then
V₂(x) = min_a [ C̄_β(x,a) + Σ_x′ M_β(x,a,x′)·V₂(x′) ].
**Forbidden:** E[e^(−βΔ) | x,a] · Σ_x′ P(x′ | x,a)·V₂(x′). This factorisation removes the dependence
between Δ and X′, which is precisely one of the sources of disagreement under study (section 5).
E[e^(−βΔ) | x,a] is used only to calibrate γ. In variant B, M_β is built from the
macro-transitions, with time-stamped costs.

**Common evaluation of all policies:** g(π) = Σ μ_π C̄ / Σ μ_π Δ̄ (renewal formula), computed
**exactly**. If π has several recurrent classes (for example the blocking policy), g is computed on
each class, weighted by the probability of reaching it from x₀.

### 2.2 Calibration of γ and β

- Horizons H ∈ {30, 60, 240, 1000} min, with β = 1/H. H = 60 for learning; H = 1000 tests
  Remark 1 (γ close to 1).
- **Reference policy** π_ref, denoted **B1**:
  - immediate assignment of the maximal number of orders;
  - the idle courier closest to the restaurant takes the order with the closest destination;
  - ties broken by the canonical order.
- **Main calibration:** γ = E_ref[e^(−βΔ)], mean under the stationary distribution of π_ref (exact
  computation).
- **Sensitivity:** γ = e^(−β·E_ref[Δ]). It aligns the mean logarithmic discount rate.
- **Oracle γ** (reference favourable to (i)): γ\* = argmin g(π\*₁,γ) over the grid
  **{0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999}**. Permitted conclusion: "the loss
  persists despite the optimisation of γ **over the tested range**", never a universal proof.
- No calibration "removes the bias": each one aligns a particular mean.

### 2.3 Established theoretical results

- **Proposition 1** (report, theoretical analysis section) [verified]: two actions of different
  durations leading to the same state. (i) always prefers the shorter one; (ii) prefers the longer
  one iff V_β(x′) > N/β; (iii) iff g > N; (ii) joins (iii) as β → 0.
- **Proposition 2 (equivalence), new** [verified] (proved and checked numerically). In a finite
  SMDP with bounded costs where N is constant during each transition, if:
  1. the law of Δ is the same for all pairs (x, a);
  2. Δ is independent of X′ given (x, a);
  3. γ = E[e^(−βΔ)];
  4. the costs are proportional (for example c_rej = 0);

  then V₂\* = k·V₁\*, with k = E[1 − e^(−βΔ)] / (β·E[Δ]) > 0, and the sets of optimal actions
  are identical.

  **Consequence: the variance of Δ is not enough, on its own, to create a disagreement.** It also
  motivates the main calibration, as a **sufficient condition** for equivalence (not as the only
  possible value).
- **Remark 1**: under the stationary assumptions, (1 − γ)·V₁^π → g_epoch(π) = g(π)·E_π[Δ]
  as γ → 1. (i) therefore minimises the cost **per epoch**, not per minute: **(i) does not join
  (iii) in general.** It is (ii) that joins (iii) as β → 0. The residual gap depends on how E_π[Δ]
  varies from one policy to another. In A: arrivals (independent of the policy) + delivery
  completions (throughput linked to rejections) − coincidences within the same minute. In B:
  frequency of the real choices. It is **measured** (experiment E1), not presumed.
- **Remark 2 (counterexample: Δ depends on the state only)** [verified]. From s, two actions of the
  same duration lead either to y (N = 2, Δ = 1, loop) or to z (N = 1, Δ = 10, loop).
  - (i): V(y) = 2/(1−γ) < V(z) = 10/(1−γ), so (i) chooses y, **for every γ**;
  - (ii): V(y) = 2/β > V(z) = 1/β, so (ii) chooses z.

  **No γ corrects this disagreement**, because (i) compares a cost per epoch (2 against 10) and
  (ii) a cost per minute (2 against 1).

### 2.4 Variant B (phantom epochs removed)

A macro-transition goes from one real choice to the next:
- **(i)**: sum of the intermediate costs, **a single factor γ**;
- **(ii)**: each sub-interval and each rejection is discounted at its **exact physical
  instant**;
- **(iii)**: sum of the costs and sum of the durations.

(ii) and (iii) are **invariant** under this merging, since e^(−βΔ₁)·e^(−βΔ₂) = e^(−β(Δ₁+Δ₂)) and
costs and durations add up. **(i) is not**, since γᵏ ≠ γ. The A/B comparison therefore measures the
dependence of (i) on an arbitrary modelling choice. It is carried out twice: with the same γ as in
A, then with γ recalibrated on B.

---

## 3. Learning

| Item | Frozen value |
|---|---|
| (i), (ii) | Tabular Q-learning; only the target changes (section 2.1) |
| (iii) | **Inter-option Differential Q-learning**, Eqs. (6)–(9) of Wan, Naik & Sutton (2021), in minimisation form |
| Exploration | ε_t = max(0.05, 1 − t/(0.5·B)), common to the three learners |
| Step size | α = 1/(1 + n(x,a))^κ, with n counted after the increment (first visit: α = 2^(−κ)); κ ∈ (0.5, 1] (Robbins–Monro) |
| Tuning: **3 configurations per learner** | (i): κ ∈ {0.6, 0.8, 1.0} · (ii): κ ∈ {0.6, 0.8, 1.0} · (iii): κ = best κ of (ii), **η ∈ {0.001, 0.01, 0.1}**. Residual asymmetry reported in the report: (iii) inherits a κ tuned on (ii) |
| Tuning scenario | σ = 0.5, ρ = 0.8, seeds 1000 to 1002 (never reused) |
| Budget B | Planned: 2·10⁶ transitions per run, to be increased if the pilot shows no plateau. **Retained (D43): 2·10⁷ transitions**, κ = 0.6 for the three learners, η = 0.1 for (iii). Plateau (threshold 0.005·g\*): two-sided stability of the mean of g(π̂) over checkpoints 15 to 20 and between the budget and the next larger budget; an indicator of stability at finite budget, not a proof of convergence |
| Seeds | **20** (0 to 19), common exogenous streams: arrivals, destinations and ξ per order |
| Scenarios | Main: σ ∈ {0, 1} × ρ ∈ {0.5, 1.2}, H = 60. Extended (if time permits): the 16 scenarios |
| Evaluation | Greedy policy, **exactly** (renewal), 20 checkpoints |
| Initialisation (D40) | Q₀ = 0 for the three learners, ḡ₀ = 0 for (iii); plateau judged on g(π̂). Q₀ = Q\* reserved for numerical diagnostics |

**Differential Q-learning, exact form in minimisation:**

```
n(x,a) ← n(x,a) + 1
α      = 1 / (1 + n(x,a))^κ
ℓ      = L(x,a)                                   # OLD value Lₙ (Eqs. 6, 7 and 9)
δ      = C − ℓ·ḡ + min_a′ Q(x′,a′) − Q(x,a)
Q(x,a) ← Q(x,a) + α·δ / ℓ
ḡ      ← ḡ + η·α·δ / ℓ
L(x,a) ← ℓ + (Δ − ℓ) / n(x,a)                     # Eq. 8 last; empirical mean, L₀ = 1
```

The empirical mean is legitimate because E[Δ | x, a] depends only on the environment.

**Order consistent with the paper:** δ and both updates use Lₙ; L is updated only last. At the
first visit, ℓ = L₀ = 1, as in the paper. A review suggested using the already-updated L: this is
rejected, because it would be a variant that does not conform to Eqs. (6)–(9).

**Conservation law:** the coupled updates give exactly
ḡ_t − ḡ₀ = η·Σ_(x,a) (Q_t − Q₀) (checked numerically). A large η would make ḡ oscillate at every
large correction of a single Q, hence the low grid {0.001, 0.01, 0.1}. The step size of ḡ is never
decoupled from η·α.

**Convergence:** presented as an **experimentally verified property**. Supporting arguments:
- the SMDP restricted to 𝒮_att is **communicating**, which is checked on the graph (test T10);
- Wan & Sutton (2022, preprint, arXiv:2209.15141) prove the convergence of average-cost
  option-learning algorithms if the induced SMDP is weakly communicating [verified];
- complements: Wan, Yu & Sutton (2024, arXiv:2408.16262) and Yu, Wan & Sutton (2025,
  arXiv:2512.06218, SMDP) [verified] existence checked;
- [to check] the exact statement applicable to Inter-Option Differential Q-learning remains to be
  checked before it is cited.

**Coverage: two measures** (the report gives both):
- **global coverage**: all the legal pairs of 𝒮_att, because the values of the single-action
  states feed the targets of the preceding states;
- **decision coverage**: the states with at least 2 actions, to analyse policy errors and
  disagreements.

---

## 4. Metrics

| Metric | Definition |
|---|---|
| Main | g(π); absolute gap g − g\*; relative gap (g − g\*)/g\* |
| Normalised | (g − g\*)/(g_ref − g\*), only if g_ref − g\* > 10⁻⁶·g\* |
| Decomposition | E_π[N], rejection rate b_π, W_π = E[N]/(λ(1 − b)), utilisation U_π; means over physical durations, busy couriers counted after the assignment (D42) |
| Disagreement D | Mass μ\* (stationary law **at the epochs** of the average-cost optimal policy, D42) of the decision states where the action of (i) is **not ε-optimal** for (ii); relative ε = 10⁻⁸ of the range of V, at least twice the error on Q (D38); D_cond, conditional on the decision states, is also archived |
| Mechanism | CV(ξ), CV(τ), CV(Δ); between-state share R_inter = Var_μ(E[Δ \| x,a]) / Var(Δ) (undefined if Var(Δ) = 0; partial indicator, it does not capture the Δ–X′ coupling); frequency of the phantom epochs under μ |
| Decomposition of the learned gap | g(π̂) − g\* = [g(π\*_same criterion) − g\*] (criterion) + [g(π̂) − g(π\*_same criterion)] (learning, which may be negative); the exact gap is always shown next to the learned gap |

**Statistics:** paired Student 95 % CI over 20 seeds, with the individual seeds displayed.
Practical effect: gap ≥ 1 % (threshold fixed a priori, by convention). **Concluding that an effect
exceeds 1 % requires the lower bound of the CI to exceed 1 %.** Exact results have no CI.

---

## 5. Research question and hypotheses (final formulation)

**Research question.** In a dynamic courier-assignment problem where decisions occur at irregular
intervals, to what extent does the choice of the temporal criterion (per-decision discounting,
physical-time discounting or average cost per minute) influence the optimal policies, the learned
policies and their long-run operational performance, measured for all of them by the same cost per
minute? How does this influence evolve with σ, ρ and the segmentation of epochs? In one sentence:
does a policy that counts the future in decisions take the same decisions as a policy that counts
it in minutes, and if not, how much does it cost?

- **H1 (temporal variability):** an increase in σ tends to amplify the disagreement between the
  optimal policies of (i) and (ii), as well as the optimality gap of (i) relative to g\*. This
  effect depends on the **conditional temporal structure of the transitions** (and not on the
  variance of Δ alone: Proposition 2), on the load and on the segmentation of epochs. We also
  examine whether it persists for the learned policies. No ranking between (i) and (ii) is
  presupposed.
- **H2 (finite budget):** at equal budget, the policies of Differential Q-learning are
  **non-inferior** to those of the two discounted criteria; we examine whether the advantage grows
  with ρ, knowing that heavy congestion can also make exploration, the estimation of g and the
  learning of relative values harder. The comparison is less controlled (κ inherited from (ii), an
  additional step-size parameter η). **Test:** **separate** paired differences (iii) − (i) and
  (iii) − (ii). "At least as good" requires the upper bound of the CI to be < 0.01·g\*
  (non-inferiority margin). A CI that contains 0 does not prove equivalence.
- **H3 (decision flexibility):** the value of deferring depends on the load and on the upcoming
  availability of couriers; this flexibility can improve the average cost, with no monotonicity in
  ρ assumed.

**Four possible sources of disagreement between (i) and (ii)** (mechanisms to be verified, not
established causal relations):
1. heterogeneity of the law of Δ across (x, a);
2. dependence between Δ and the next state X′: a small Δ often corresponds to an arrival, a large
   Δ to a delivery completion;
3. different weighting of the intermediate costs: waiting weighted by (1 − e^(−βΔ))/(βΔ),
   rejection by e^(−βΔ). The (optional) hybrid criterion isolates it;
4. segmentation of epochs (A/B), which affects only (i).

---

## 6. Validation tests (all must pass before the experiments)

| Test | Checks | Criterion |
|---|---|---|
| T1 | Exact kernel = simulator (transitions, costs, edge case of section 1.2) | Deviations ≤ 4 Monte Carlo standard deviations |
| T2 strengthened | Proposition 2: toy SMDP, **random** i.i.d. Δ, c_rej = 0, γ = E[e^(−βΔ)] | ‖V₂ − k·V₁‖∞ ≤ 10⁻⁸·‖V₂‖∞ (and not the ratio V₂/V₁, which may be undefined); identical sets of ε-optimal actions |
| T3 | Convergence of the three learners on a mini-instance (implementation test, D39) | (i), (ii): ‖Q̂ − Q\*‖ small on the well-visited pairs. (iii): Q̂ compared **up to an additive constant**, ḡ ≈ g\*, small Bellman residual. For all: greedy policy optimal up to ties; for (iii), within 1 % of the range of Q\* and g(π̂) − g\* ≤ 1 % (D39) |
| T4 | β → 0: (ii) joins (iii) | g(π\*_β) − g\* → 0 over β ∈ {10⁻¹, 10⁻², 10⁻³, 10⁻⁴}. No requirement of 100 % agreement of the actions (ties are possible) |
| T5 | g\* ≤ g(π) for every evaluated policy | g(π) ≥ g\* − numerical tolerance of the T8 certificate |
| T6 | Counterexample of Proposition 1 | 29.048; 26.703; 29; 35 |
| T7 | Blocking policy (multichain evaluation) | g = 2 + λ·c_rej (21.636 at ρ = 1.2) |
| **T8** | **Certificate of g\***: g_inf = min over x ∈ 𝒮_att and **all** a ∈ 𝒜(x) of [C̄ + Σ P h − h(x)] / Δ̄ | g_inf ≤ g\* ≤ g(π̂); ε_opt = (g(π̂) − g_inf)/g(π̂) ≤ 10⁻⁶ |
| T9a | The same policy represented in A and in B | g_A(π) = g_B(π) |
| T9b | Optimum of (ii) in A and in B | V₂,A\* = V₂,B\* on the retained states |
| T9c | Optimum of (iii) in A and in B | g\*_A = g\*_B |
| T10 | Communicating property of 𝒮_att (per σ) | A single strongly connected component (`scipy.sparse.csgraph`) |
| T11 | State encoding | Bijection; sorted couriers |

**Tolerance of T9:** 10 times the solver tolerance (for example 10⁻⁸ in relative terms), not
10⁻¹² in absolute terms. **Unichain property of π\***: checked for each scenario.

---

## 7. Experiments and priorities

| Priority | Content |
|---|---|
| **1. Essential** | Breadth-first search of 𝒮_att; tests T1–T11; E1 (exact analysis, 16 scenarios × 4 horizons); E3 (ablation of "defer"); E4 (baselines) |
| **2. Learning** | Main E2: 4 scenarios × 3 learners × 20 seeds = 240 runs; coverages; CIs |
| **3. Robustness** (exact analysis, inexpensive) | Oracle γ; c_rej ∈ {15, 60} on σ ∈ {0, 1} × ρ ∈ {1, 1.2}; A/B comparison (16 scenarios, H = 60); sensitivity calibration of γ |
| **4. Optional** | Hybrid criterion V = min E[C_β + γV(X′)]; E2 extended to the 16 scenarios |

**Baselines (E4)**: since the queue is unordered, "first come, first served" is not definable. The
baselines become:
- **B1**: the reference policy (section 2.2);
- **B2**: maximal immediate assignment, with a matching **drawn uniformly at random** among the
  distinct maximal matchings after deduplication (D41; stochastic policy, evaluated exactly);
- **B3**: **balanced** matching: among the matchings of maximal size, minimise max τ⁰ (the closest
  courier takes the **farthest** order), never deferring.
  *Why not "min Σ τ⁰": τ⁰ is additive, so the two double matchings always have the same sum
  (checked on the 36 cases). "Min Σ τ⁰" coincided with B1 up to the tie-breaking order.*
  B3 differs from B1 only on double assignments (9 cases out of 36): report their actual
  difference.

---

## 8. Out of scope (decided; not covered)

Poisson arrivals, time-varying demand λ(t), order age or ordered queue, function approximation,
10×10 grid, more than 20 seeds, estimated rather than known remaining time.

We will mention them in the limitations of the report:
- Bernoulli arrivals (lower variance than Poisson at high load);
- remaining time known exactly;
- unordered queue: no fairness between orders, a distant order may wait a long time;
- small, synthetic environment.

---
