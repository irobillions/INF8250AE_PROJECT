"""Exact optimal solutions of the three criteria (costs are minimised).

An SMDP is given by its pairs (see solvers.policy_evaluation): the pairs of state x are
pair_start[x] to pair_start[x + 1] - 1.

- (i):   V = min_a [C_bar + gamma P V]          -> solve_discounted(gamma * P, C_bar)
- (ii):  V = min_a [C_bar_beta + M_beta V]      -> solve_discounted(M_beta, C_bar_beta),
         with the discounted kernel M_beta, never E[exp(-beta Delta)] * P (section 2.1)
- (iii): h = min_a [C_bar - g Delta_bar + P h]  -> solve_average, relative value iteration
         after the SMDP data transformation (Puterman 1994, section 11.4)

The discounted criteria are solved by policy iteration rather than value iteration: each
evaluation is a sparse linear solve, so the values are exact up to rounding, and the
solver returns an a posteriori bound on the error of Q (residual / (1 - max row sum)).
Callers extract policies with atol = eval.metrics.tie_tolerance(q, pair_start, q_error)
(single rule D38, at least 2 * q_error as D26 requires).

The average criterion returns the bounds
g_inf <= g* <= g_sup of the transformed problem; g_inf is the certificate of test T8,
min over all states and all legal actions of (C_bar + P h - h(x)) / Delta_bar.

Policies are extracted by the single greedy rule of D26 (env.greedy) with an absolute
tolerance atol that the caller sets to at least twice the error of the solver.

Frozen model: docs/modelisation-figee.md is authoritative (sections 2.1, 2.4, 6).
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from env.greedy import greedy_policy
from env.state import MAX_ACTIONS, N_STATES
from solvers.policy_evaluation import policy_matrix

MAX_POLICY_ITERATIONS = 1000
TRANSFORM_FRACTION = 0.9  # tau = 0.9 min Delta_bar < min Delta_bar keeps the chain aperiodic


def state_min(pair_values: np.ndarray, pair_start: np.ndarray) -> np.ndarray:
    """Minimum over the legal actions of each state, shape (n_states,)."""
    return np.minimum.reduceat(pair_values, pair_start[:-1])


def _pair_state(pair_start: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(pair_start) - 1), np.diff(pair_start))


def greedy_actions(
    q: np.ndarray, pair_start: np.ndarray, global_states: np.ndarray, atol: float
) -> np.ndarray:
    """Extract a deterministic policy from pair values with the greedy rule of D26.

    Parameters
    ----------
    q : numpy.ndarray
        Value of each pair, shape (n_pairs,).
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    global_states : numpy.ndarray
        Global state index of each local state, shape (n_states,); the pairs of a state
        are its legal actions in canonical order.
    atol : float
        Absolute tolerance of the tie-breaking, at least twice the error of the solver.

    Returns
    -------
    numpy.ndarray
        Local action index of each state, shape (n_states,).
    """
    table = np.full((N_STATES, MAX_ACTIONS), np.inf)
    n_actions = np.diff(pair_start)
    actions = np.arange(len(q)) - np.repeat(pair_start[:-1], n_actions)
    table[np.repeat(global_states, n_actions), actions] = q
    return greedy_policy(table, atol)[global_states]


def _improve(q: np.ndarray, pair_start: np.ndarray, policy: np.ndarray, tol: np.ndarray):
    """Keep the current action unless another one is better by more than tol (no cycling)."""
    best = np.array(
        [np.argmin(q[s:e]) for s, e in zip(pair_start[:-1], pair_start[1:], strict=True)]
    )
    current = q[pair_start[:-1] + policy]
    better = q[pair_start[:-1] + best] < current - tol
    return np.where(better, best, policy)


def solve_discounted(
    kernel: sparse.spmatrix, mean_cost: np.ndarray, pair_start: np.ndarray, rel_tol: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve V = min_a [cost + K V] by policy iteration (each row of K sums to < 1).

    Parameters
    ----------
    kernel : scipy.sparse matrix
        Discounted kernel K: gamma P for (i), M_beta for (ii), shape (n_pairs, n_states).
    mean_cost : numpy.ndarray
        Expected cost of each pair: C_bar for (i), C_bar_beta for (ii).
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    rel_tol : float
        An action is changed only if it improves the value by more than rel_tol ||V||.

    Returns
    -------
    values : numpy.ndarray
        V*, shape (n_states,).
    q : numpy.ndarray
        Q*(x, a) = cost + K V* for every pair, shape (n_pairs,).
    q_error : float
        Bound on ||q - Q*||_inf: max(residual, 1e-15 ||V||) / (1 - max row sum of K), with
        residual = ||min_a q - V||_inf (contraction argument). Pass atol =
        eval.metrics.tie_tolerance(q, pair_start, q_error) to greedy_actions (D26, D38).
    """
    kernel = sparse.csr_matrix(kernel)
    max_row_sum = np.asarray(kernel.sum(axis=1)).max()
    assert max_row_sum < 1, "the kernel must be discounted"
    n_states = len(pair_start) - 1
    policy = np.zeros(n_states, dtype=np.int64)
    for _ in range(MAX_POLICY_ITERATIONS):
        weights = policy_matrix(pair_start, policy)
        system = sparse.identity(n_states, format="csc") - sparse.csc_matrix(weights @ kernel)
        values = splu(system).solve(weights @ mean_cost)
        q = mean_cost + kernel @ values
        tol = rel_tol * max(1.0, np.abs(values).max())
        new_policy = _improve(q, pair_start, policy, tol)
        if np.array_equal(new_policy, policy):
            residual = np.abs(state_min(q, pair_start) - values).max()
            assert residual <= 10 * tol, "policy iteration did not reach the Bellman equation"
            scale = np.abs(values).max()
            return values, q, max(residual, 1e-15 * scale) / (1.0 - max_row_sum)
        policy = new_policy
    raise RuntimeError("policy iteration did not converge")


@dataclass(frozen=True)
class AverageSolution:
    """Solution of the average-cost criterion (iii).

    Attributes
    ----------
    g_inf, g_sup : float
        Bounds g_inf <= g* <= g_sup; g_inf is the certificate of test T8.
    bias : numpy.ndarray
        h, relative values with h(ref) = 0, shape (n_states,).
    q : numpy.ndarray
        Q(x, a) = C_bar - g Delta_bar + P h, with g the midpoint of the bounds.
    n_iterations : int
        Number of iterations.
    """

    g_inf: float
    g_sup: float
    bias: np.ndarray
    q: np.ndarray
    n_iterations: int


def solve_average(
    kernel: sparse.spmatrix,
    mean_cost: np.ndarray,
    mean_delta: np.ndarray,
    pair_start: np.ndarray,
    rel_tol: float = 1e-10,
    max_iterations: int = 200_000,
    ref: int = 0,
) -> AverageSolution:
    """Solve h = min_a [C_bar - g Delta_bar + P h] by relative value iteration.

    The SMDP is transformed into an MDP with costs C_bar / Delta_bar and kernel
    tau / Delta_bar (P - I) + I (Puterman 1994, section 11.4). With h the bias in minutes,
    an iteration is h <- h + tau min_a [(C_bar + P h - h(x)) / Delta_bar], and the min and
    max over x of the bracket bound g*.

    Parameters
    ----------
    kernel : scipy.sparse matrix
        P(x' | pair), shape (n_pairs, n_states).
    mean_cost, mean_delta : numpy.ndarray
        C_bar and Delta_bar of each pair.
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    rel_tol : float
        Stop when g_sup - g_inf <= rel_tol * g_sup.
    max_iterations : int
        Maximum number of iterations.
    ref : int
        Reference state with h(ref) = 0.

    Returns
    -------
    AverageSolution
        Bounds on g*, bias and pair values.
    """
    kernel = sparse.csr_matrix(kernel)
    pair_state = _pair_state(pair_start)
    tau = TRANSFORM_FRACTION * mean_delta.min()
    bias = np.zeros(len(pair_start) - 1)
    for iteration in range(1, max_iterations + 1):
        ratio = (mean_cost + kernel @ bias - bias[pair_state]) / mean_delta
        bracket = state_min(ratio, pair_start)
        g_inf, g_sup = bracket.min(), bracket.max()
        if g_sup - g_inf <= rel_tol * abs(g_sup):
            g_mid = 0.5 * (g_inf + g_sup)
            q = mean_cost - g_mid * mean_delta + kernel @ bias
            return AverageSolution(g_inf, g_sup, bias, q, iteration)
        bias = bias + tau * bracket
        bias -= bias[ref]
    raise RuntimeError("relative value iteration did not converge")


def exact_average_q(
    kernel: sparse.csr_matrix,
    mean_cost: np.ndarray,
    mean_delta: np.ndarray,
    pair_start: np.ndarray,
    policy: np.ndarray,
    ref: int = 0,
) -> tuple[float, np.ndarray, float]:
    """Pair values of criterion (iii) from the exact evaluation of a unichain policy.

    Solves h + g Delta_pi = C_pi + P_pi h with h[ref] = 0 (one sparse solve), then
    Q = C_bar - g Delta_bar + P h. Also returns the Bellman residual of the optimality
    equation at (g, h), max_x |min_a Q(x, a) - h(x)|: the linear-solve residual if the
    policy is greedy for Q (then (g, h) solves the optimality equation), larger if an
    improvement is still available. It is a residual, NOT a certified bound on the error of
    Q (no contraction for the average criterion; D38). It enters the tie tolerance of (iii)
    in place of the error of Q, which relative value iteration does not bound.

    Parameters
    ----------
    kernel, mean_cost, mean_delta, pair_start : see solve_average.
    policy : numpy.ndarray
        Local action of each state (deterministic, unichain), shape (n_states,).
    ref : int
        Reference state, h[ref] = 0.

    Returns
    -------
    gain : float
        g(pi).
    q : numpy.ndarray
        Pair values, shape (n_pairs,).
    bellman_residual : float
        Residual of the optimality equation at (g, h) (not a bound on the error of Q).
    """
    kernel = sparse.csr_matrix(kernel)
    n_states = len(pair_start) - 1
    chosen = pair_start[:-1] + np.asarray(policy)
    assert np.all(chosen < pair_start[1:]), "illegal action in the policy"
    system = (sparse.identity(n_states, format="csc") - kernel[chosen].tocsc()).tolil()
    system[:, ref] = mean_delta[chosen].reshape(-1, 1)  # column of h[ref] = 0 carries g
    solution = splu(system.tocsc()).solve(mean_cost[chosen])
    gain = solution[ref]
    bias = solution.copy()
    bias[ref] = 0.0
    q = mean_cost - gain * mean_delta + kernel @ bias
    bellman_residual = float(np.abs(state_min(q, pair_start) - bias).max())
    return gain, q, bellman_residual
