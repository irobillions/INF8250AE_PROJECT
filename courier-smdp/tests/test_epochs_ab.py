"""Check of R3 (robustness, epochs A/B): criterion (i) in version B, built independently.

Version B solved in the state space of A: V(x) = min_a [C(x,a) + sum_x' P(x'|x,a) w(x') V(x')],
with w = gamma on the decision states and 1 on the forced states. A forced state has a single
action, so its value accumulates the intermediate costs without discount: one gamma per
macro-transition, as in section 2.4. The values on the decision states must equal those of the
macro-transition data (env.exact_model.macro_data); the gamma of B (law of B1 in B) must equal
the one obtained from the law of B1 in A restricted to the decision states.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.2 and 2.4).
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import splu

from agents.baselines import b1_policy, local_policy
from env.exact_model import average_cost_data, macro_data
from solvers.policy_evaluation import evaluate_policy, policy_matrix
from solvers.value_iteration import solve_discounted

BETA = 1 / 60
GAMMA = 0.95


def _values(kernel, cost, pair_start, policy):
    """V of a fixed policy: (I - W K) V = W C, solved directly (no contraction assumption)."""
    w = policy_matrix(pair_start, policy)
    n = len(pair_start) - 1
    return splu(sparse.identity(n, format="csc") - sparse.csc_matrix(w @ kernel)).solve(w @ cost)


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_version_b_criterion_i_matches_the_construction_in_a(model_of, sigma, rho):
    model = model_of(sigma, rho)
    kernel, cost, _ = average_cost_data(model)
    ps = model.pair_start
    macro = macro_data(model)
    decision = macro.decision_states
    macro_start = np.concatenate(([0], np.cumsum(np.diff(ps)[decision])))
    v_b, _, _ = solve_discounted(GAMMA * sparse.csr_matrix(macro.kernel), macro.mean_cost,
                                 macro_start)  # fmt: skip
    q_b = macro.mean_cost + GAMMA * (macro.kernel @ v_b)
    policy_b = np.array(
        [np.argmin(q_b[s:e]) for s, e in zip(macro_start[:-1], macro_start[1:], strict=True)]
    )
    policy_a = np.zeros(model.n_states, dtype=np.int64)
    policy_a[decision] = policy_b
    weight = np.ones(model.n_states)
    weight[decision] = GAMMA
    v_a = _values(kernel @ sparse.diags(weight), cost, ps, policy_a)
    assert v_a[decision] == pytest.approx(v_b, rel=1e-9)
    # optimality of the same policy in the construction in A (Bellman, decision states)
    q_a = cost + (kernel @ sparse.diags(weight)) @ v_a
    best = np.array([q_a[s:e].min() for s, e in zip(ps[:-1], ps[1:], strict=True)])
    assert best[decision] == pytest.approx(v_a[decision], rel=1e-9)


@pytest.mark.parametrize(("sigma", "rho"), [(0.0, 0.5), (1.0, 1.2)])
def test_gamma_of_version_b(model_of, sigma, rho):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import run_robustness  # noqa: PLC0415

    model = model_of(sigma, rho)
    data = average_cost_data(model)
    ps = model.pair_start
    macro = macro_data(model, BETA)
    decision = macro.decision_states
    macro_start = np.concatenate(([0], np.cumsum(np.diff(ps)[decision])))
    gamma_b = run_robustness.gamma_b_reference(model, macro, macro_start)
    b1 = local_policy(b1_policy(), model.states, ps)
    mu_a = evaluate_policy(*data, ps, b1).stationary[decision]
    # censored chain: the law of B1 in B is the law in A restricted to the decision states
    discount_b = np.asarray(macro.discounted_kernel.sum(axis=1)).ravel()
    reference = float((mu_a / mu_a.sum()) @ discount_b[macro_start[:-1] + b1[decision]])
    assert gamma_b == pytest.approx(reference, rel=1e-10)
