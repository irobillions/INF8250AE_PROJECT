"""Exact model, version A: reachable set S_att, kernel and expected costs per (state, action).

For every pair (x, a) the outcomes of the single transition function are enumerated with
their probabilities:

- the factor xi of each assigned order (equiprobable values, independent; the law of a
  draw at the assignment, equal to the law of the factor attached at the arrival, D27);
- the delay of the next arrival, geometric on {1, 2, ...} with parameter lambda, truncated
  at the first delivery completion m: an arrival at minute d <= m (probability
  (1 - lambda)^(d-1) lambda, times the class probability), or no arrival before m
  (probability (1 - lambda)^m);
- when no courier is busy after the decision, the epoch ends with the arrival: Delta is
  geometric and unbounded, but the next state, N and the refusal only depend on the
  class of the arrival (contract of transition()). Such outcomes are stored with
  delta = GEOMETRIC and their expectations use the closed forms E[Delta] = 1/lambda and
  E[exp(-beta Delta)] = lambda exp(-beta) / (1 - (1 - lambda) exp(-beta)). Nothing is
  truncated.

Outcomes with the same (next state, Delta, refusal) are merged. N is the same for every
outcome of a pair (it is fixed by the state and the action).

S_att is the set of states reachable from x_0 under all legal actions (breadth-first
search); its support does not depend on rho (0 < lambda < 1), only its probabilities do.

The criteria use:
- (i) and (iii): P(x' | x, a), C_bar = E[C | x, a], Delta_bar = E[Delta | x, a];
- (ii): the DISCOUNTED kernel M_beta(x, a, x') = sum_d P(x', Delta = d | x, a) exp(-beta d)
  and C_bar_beta = E[C_beta | x, a]. Never E[exp(-beta Delta) | x, a] * P(x' | x, a): that
  factorisation removes the Delta-X' dependence under study. E[exp(-beta Delta) | x, a]
  is returned only to calibrate gamma.

Costs are computed by transition_cost and discounted_cost, never rewritten here.

Version B (section 2.4, exact analysis only) keeps only the decision states (at least two
legal actions). A macro-transition goes from a decision pair to the next decision state
through the forced states (one legal action, defer), which form a transient set: from
every forced state a decision state is reached with probability 1. With F the forced and
D the decision states, H = (I - P_FF)^-1 P_FD gives the hitting law, and the same
resolvent sums the intermediate costs and durations; (ii) uses the discounted kernel, so
every sub-interval and refusal is discounted at its exact physical time.

Frozen model: docs/modelisation-figee.md is authoritative (sections 1.2 to 1.6, 2.1).
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.linalg import splu

from env.params import N_DISTANCE_CLASSES, PROB_TOL, Params
from env.state import ACTION_ORDERS, INITIAL_STATE, N_ACTIONS, N_STATES, NO_ORDER
from env.transition import NO_ARRIVAL_MIN, discounted_cost, transition, transition_cost

GEOMETRIC = 0  # out_delta of an outcome whose Delta is geometric(lambda) on {1, 2, ...}


@dataclass(frozen=True)
class ExactModel:
    """Exact model of one scenario on S_att (version A). Local indices are BFS order.

    Attributes
    ----------
    params : Params
        Scenario parameters.
    states : numpy.ndarray
        Global state index of each local state, x_0 first, shape (n_states,).
    local_index : numpy.ndarray
        Local index of each state of the bound, -1 outside S_att, shape (N_STATES,).
    pair_start : numpy.ndarray
        The pairs of local state i are pair_start[i] + a for its legal actions a,
        shape (n_states + 1,).
    pair_state, pair_action : numpy.ndarray
        Local state and action of each pair, shape (n_pairs,).
    pair_n_orders : numpy.ndarray
        N during the transitions of each pair, shape (n_pairs,).
    out_start : numpy.ndarray
        The outcomes of pair p are out_start[p] to out_start[p + 1] - 1, shape (n_pairs + 1,).
    out_next, out_delta, out_refused, out_prob : numpy.ndarray
        Local next state, Delta in minutes (GEOMETRIC for an unbounded geometric Delta),
        refusal flag and probability of each outcome, shape (n_outcomes,).
    """

    params: Params
    states: np.ndarray
    local_index: np.ndarray
    pair_start: np.ndarray
    pair_state: np.ndarray
    pair_action: np.ndarray
    pair_n_orders: np.ndarray
    out_start: np.ndarray
    out_next: np.ndarray
    out_delta: np.ndarray
    out_refused: np.ndarray
    out_prob: np.ndarray

    @property
    def n_states(self) -> int:
        """Number of states of S_att."""
        return len(self.states)

    @property
    def n_pairs(self) -> int:
        """Number of legal (state, action) pairs of S_att."""
        return len(self.pair_state)


@njit
def _pair_outcomes(
    state: int,
    action: int,
    xi_values: np.ndarray,
    arrival_prob: float,
    distance_probs: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate and merge the outcomes of one pair: (N, next states, Delta, refusal, prob)."""
    assigned_1 = ACTION_ORDERS[state, action, 0] != NO_ORDER
    assigned_2 = ACTION_ORDERS[state, action, 1] != NO_ORDER
    n_xi_1 = len(xi_values) if assigned_1 else 1
    n_xi_2 = len(xi_values) if assigned_2 else 1
    max_outcomes = n_xi_1 * n_xi_2 * (NO_ARRIVAL_MIN * N_DISTANCE_CLASSES + 1)
    nexts = np.empty(max_outcomes, dtype=np.int64)
    deltas = np.empty(max_outcomes, dtype=np.int64)
    refusals = np.empty(max_outcomes, dtype=np.bool_)
    probs = np.empty(max_outcomes, dtype=np.float64)
    no_arrival = 1.0 - arrival_prob
    n_orders = -1
    count = 0
    for i_1 in range(n_xi_1):
        for i_2 in range(n_xi_2):
            xi_1 = xi_values[i_1] if assigned_1 else 1.0
            xi_2 = xi_values[i_2] if assigned_2 else 1.0
            prob_xi = 1.0 / (n_xi_1 * n_xi_2)
            next_state, delta, n_orders, refused = transition(
                state, action, xi_1, xi_2, NO_ARRIVAL_MIN, 0
            )
            if delta == NO_ARRIVAL_MIN:  # nobody busy: the epoch ends with the arrival
                for arrival_class in range(N_DISTANCE_CLASSES):
                    nexts[count], _, _, refusals[count] = transition(
                        state, action, xi_1, xi_2, 1, arrival_class
                    )
                    deltas[count] = GEOMETRIC
                    probs[count] = prob_xi * distance_probs[arrival_class]
                    count += 1
                continue
            first_completion = delta
            nexts[count], deltas[count], refusals[count] = next_state, delta, refused
            probs[count] = prob_xi * no_arrival**first_completion
            count += 1
            for arrival_min in range(1, first_completion + 1):
                prob_min = prob_xi * no_arrival ** (arrival_min - 1) * arrival_prob
                for arrival_class in range(N_DISTANCE_CLASSES):
                    nexts[count], deltas[count], _, refusals[count] = transition(
                        state, action, xi_1, xi_2, arrival_min, arrival_class
                    )
                    probs[count] = prob_min * distance_probs[arrival_class]
                    count += 1

    return (
        n_orders,
        *_merge_outcomes(nexts[:count], deltas[:count], refusals[:count], probs[:count]),
    )


@njit
def _merge_outcomes(
    nexts: np.ndarray, deltas: np.ndarray, refusals: np.ndarray, probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge the outcomes that share (next state, Delta, refusal); check the total is 1."""
    assert deltas.min() >= 0 and deltas.max() <= NO_ARRIVAL_MIN, "Delta out of the key range"
    count = len(nexts)
    keys = (nexts * (NO_ARRIVAL_MIN + 1) + deltas) * 2 + refusals
    order = np.argsort(keys)
    n_merged = 0
    merged_next = np.empty(count, dtype=np.int64)
    merged_delta = np.empty(count, dtype=np.int64)
    merged_refused = np.empty(count, dtype=np.bool_)
    merged_prob = np.zeros(count, dtype=np.float64)
    for i in range(count):
        j = order[i]
        if n_merged == 0 or keys[j] != keys[order[i - 1]]:
            merged_next[n_merged] = nexts[j]
            merged_delta[n_merged] = deltas[j]
            merged_refused[n_merged] = refusals[j]
            n_merged += 1
        merged_prob[n_merged - 1] += probs[j]
    total = merged_prob[:n_merged].sum()
    assert abs(total - 1.0) < PROB_TOL, "outcome probabilities do not sum to 1"
    return (
        merged_next[:n_merged],
        merged_delta[:n_merged],
        merged_refused[:n_merged],
        merged_prob[:n_merged],
    )


def build_model(params: Params) -> ExactModel:
    """Build the exact model of a scenario: BFS of S_att from x_0 and outcome tables.

    Parameters
    ----------
    params : Params
        Scenario parameters (lambda, values of xi, destination probabilities, c_rej).

    Returns
    -------
    ExactModel
        S_att in BFS order (x_0 has local index 0) and the outcomes of every legal pair.
    """
    xi_values = np.asarray(params.xi_values, dtype=np.float64)
    distance_probs = np.asarray(params.distance_probs, dtype=np.float64)
    local_index = np.full(N_STATES, -1, dtype=np.int64)
    local_index[INITIAL_STATE] = 0
    states = [INITIAL_STATE]
    pair_state, pair_action, pair_n_orders = [], [], []
    out_next, out_delta, out_refused, out_prob, out_count = [], [], [], [], []

    head = 0
    while head < len(states):
        state = states[head]
        for action in range(N_ACTIONS[state]):
            n_orders, nexts, deltas, refusals, probs = _pair_outcomes(
                state, action, xi_values, params.arrival_prob, distance_probs
            )
            for discovered in np.unique(nexts[local_index[nexts] < 0]):
                local_index[discovered] = len(states)
                states.append(int(discovered))
            pair_state.append(head)
            pair_action.append(action)
            pair_n_orders.append(n_orders)
            out_next.append(nexts)
            out_delta.append(deltas)
            out_refused.append(refusals)
            out_prob.append(probs)
            out_count.append(len(nexts))
        head += 1

    states_array = np.array(states, dtype=np.int64)
    out_next_global = np.concatenate(out_next)
    model = ExactModel(
        params=params,
        states=states_array,
        local_index=local_index,
        pair_start=np.concatenate(([0], np.cumsum(N_ACTIONS[states_array]))).astype(np.int64),
        pair_state=np.array(pair_state, dtype=np.int64),
        pair_action=np.array(pair_action, dtype=np.int64),
        pair_n_orders=np.array(pair_n_orders, dtype=np.int64),
        out_start=np.concatenate(([0], np.cumsum(out_count))).astype(np.int64),
        out_next=local_index[out_next_global],
        out_delta=np.concatenate(out_delta),
        out_refused=np.concatenate(out_refused),
        out_prob=np.concatenate(out_prob),
    )
    assert model.out_next.min() >= 0, "S_att is not closed under the transitions"
    for array in vars(model).values():
        if isinstance(array, np.ndarray):
            array.setflags(write=False)
    return model


@njit
def _outcome_moments(
    out_delta: np.ndarray,
    out_refused: np.ndarray,
    out_n_orders: np.ndarray,
    arrival_prob: float,
    rejection_cost: float,
    beta_per_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per outcome: E[Delta], E[C], E[exp(-beta Delta)], E[C_beta] (beta > 0)."""
    n_outcomes = len(out_delta)
    mean_delta = np.empty(n_outcomes)
    mean_cost = np.empty(n_outcomes)
    mean_discount = np.empty(n_outcomes)
    mean_cost_beta = np.empty(n_outcomes)
    discount_one_min = np.exp(-beta_per_min)
    geometric_discount = (
        arrival_prob * discount_one_min / (1.0 - (1.0 - arrival_prob) * discount_one_min)
    )
    for k in range(n_outcomes):
        if out_delta[k] == GEOMETRIC:
            # C is affine in Delta and C_beta in exp(-beta Delta): their expectations are
            # the costs at E[Delta] and at the Delta whose discount is E[exp(-beta Delta)].
            mean_delta[k] = 1.0 / arrival_prob
            mean_discount[k] = geometric_discount
            equivalent_delta = -np.log(geometric_discount) / beta_per_min
        else:
            mean_delta[k] = out_delta[k]
            mean_discount[k] = np.exp(-beta_per_min * out_delta[k])
            equivalent_delta = float(out_delta[k])
        mean_cost[k] = transition_cost(
            out_n_orders[k], mean_delta[k], out_refused[k], rejection_cost
        )
        mean_cost_beta[k] = discounted_cost(
            out_n_orders[k], equivalent_delta, out_refused[k], rejection_cost, beta_per_min
        )
    return mean_delta, mean_cost, mean_discount, mean_cost_beta


def _moments(model: ExactModel, beta_per_min: float) -> tuple[np.ndarray, ...]:
    out_pair = np.repeat(np.arange(model.n_pairs), np.diff(model.out_start))
    return out_pair, *_outcome_moments(
        model.out_delta,
        model.out_refused,
        model.pair_n_orders[out_pair],
        model.params.arrival_prob,
        model.params.rejection_cost,
        beta_per_min,
    )


def _per_pair(model: ExactModel, out_pair: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.bincount(out_pair, weights=model.out_prob * values, minlength=model.n_pairs)


def _kernel(model: ExactModel, out_pair: np.ndarray, weights: np.ndarray) -> sparse.csr_matrix:
    shape = (model.n_pairs, model.n_states)
    return sparse.csr_matrix((weights, (out_pair, model.out_next)), shape=shape)


# Any beta > 0 gives the same E[Delta] and E[C]; this one only feeds the unused columns.
_UNUSED_BETA = 1.0


def average_cost_data(model: ExactModel) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return the data of criteria (i) and (iii).

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario.

    Returns
    -------
    kernel : scipy.sparse.csr_matrix
        P(x' | x, a), shape (n_pairs, n_states); each row sums to 1.
    mean_cost : numpy.ndarray
        C_bar(x, a) = E[N Delta + c_rej 1{refusal} | x, a], shape (n_pairs,).
    mean_delta : numpy.ndarray
        Delta_bar(x, a) = E[Delta | x, a] in minutes, shape (n_pairs,).
    """
    out_pair, mean_delta, mean_cost, _, _ = _moments(model, _UNUSED_BETA)
    kernel = _kernel(model, out_pair, model.out_prob)
    return kernel, _per_pair(model, out_pair, mean_cost), _per_pair(model, out_pair, mean_delta)


def discounted_data(
    model: ExactModel, beta_per_min: float
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return the data of criterion (ii) for a discount rate beta.

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario.
    beta_per_min : float
        beta = 1/H, per minute, > 0.

    Returns
    -------
    discounted_kernel : scipy.sparse.csr_matrix
        M_beta(x, a, x') = sum_d P(x', Delta = d | x, a) exp(-beta d), shape
        (n_pairs, n_states).
    mean_cost_beta : numpy.ndarray
        C_bar_beta(x, a) = E[C_beta | x, a], shape (n_pairs,).
    mean_discount : numpy.ndarray
        E[exp(-beta Delta) | x, a], the row sums of M_beta, shape (n_pairs,). Only for the
        calibration of gamma, never as a factor of P.
    """
    if beta_per_min <= 0:
        raise ValueError(f"beta must be positive, got {beta_per_min}")
    out_pair, _, _, mean_discount, mean_cost_beta = _moments(model, beta_per_min)
    discounted_kernel = _kernel(model, out_pair, model.out_prob * mean_discount)
    return (
        discounted_kernel,
        _per_pair(model, out_pair, mean_cost_beta),
        _per_pair(model, out_pair, mean_discount),
    )


@dataclass(frozen=True)
class MacroData:
    """Data of version B: macro-transitions between decision states.

    Attributes
    ----------
    decision_states : numpy.ndarray
        Local indices (in the ExactModel) of the decision states, shape (n_decision,).
    decision_pairs : numpy.ndarray
        Pair indices (in the ExactModel) of the legal pairs of the decision states, in the
        same order as the pairs of version A, shape (n_macro_pairs,).
    kernel : scipy.sparse.csr_matrix
        P^B(y | x, a): law of the next decision state y, shape (n_macro_pairs, n_decision).
    mean_cost : numpy.ndarray
        E[sum of the intermediate costs C | x, a], shape (n_macro_pairs,).
    mean_delta : numpy.ndarray
        E[total duration of the macro-transition | x, a] in minutes, shape (n_macro_pairs,).
    discounted_kernel : scipy.sparse.csr_matrix or None
        M^B_beta(x, a, y) = E[exp(-beta T) 1{Y = y} | x, a], T the total duration; None
        if no beta was given.
    mean_cost_beta : numpy.ndarray or None
        E[sum_k exp(-beta T_k) C_beta,k | x, a], T_k the start time of sub-interval k;
        None if no beta was given.
    """

    decision_states: np.ndarray
    decision_pairs: np.ndarray
    kernel: sparse.csr_matrix
    mean_cost: np.ndarray
    mean_delta: np.ndarray
    discounted_kernel: sparse.csr_matrix | None
    mean_cost_beta: np.ndarray | None


def _absorb(
    kernel: sparse.csr_matrix,
    costs: tuple[np.ndarray, ...],
    forced: np.ndarray,
    decision: np.ndarray,
    rows: np.ndarray,
    forced_pairs: np.ndarray,
) -> tuple[sparse.csr_matrix, list[np.ndarray]]:
    """Hitting law of the decision states and accumulated costs, from the pairs in rows."""
    from_forced = kernel[forced_pairs].tocsc()  # rows sliced on the CSR, columns on the CSC
    resolvent = splu(sparse.identity(len(forced), format="csc") - from_forced[:, forced])
    hit = resolvent.solve(from_forced[:, decision].toarray())
    from_rows = kernel[rows].tocsc()
    to_forced = from_rows[:, forced]
    macro_kernel = sparse.csr_matrix(from_rows[:, decision].toarray() + to_forced @ hit)
    macro_costs = [cost[rows] + to_forced @ resolvent.solve(cost[forced_pairs]) for cost in costs]
    return macro_kernel, macro_costs


def macro_data(model: ExactModel, beta_per_min: float | None = None) -> MacroData:
    """Return the data of version B (section 2.4) for criteria (i), (iii) and, with beta, (ii).

    Parameters
    ----------
    model : ExactModel
        Exact model of the scenario (version A).
    beta_per_min : float, optional
        beta = 1/H, per minute, > 0, for the discounted data of criterion (ii).

    Returns
    -------
    MacroData
        Macro-transition data on the decision states of S_att.
    """
    n_actions = np.diff(model.pair_start)
    decision = np.flatnonzero(n_actions >= 2)
    forced = np.flatnonzero(n_actions == 1)
    forced_pairs = model.pair_start[forced]  # the single (defer) pair of each forced state
    decision_pairs = np.flatnonzero(n_actions[model.pair_state] >= 2)

    kernel, mean_cost, mean_delta = average_cost_data(model)
    macro_kernel, (macro_cost, macro_delta) = _absorb(
        kernel, (mean_cost, mean_delta), forced, decision, decision_pairs, forced_pairs
    )
    macro_discounted, macro_cost_beta = None, None
    if beta_per_min is not None:
        discounted_kernel, mean_cost_beta, _ = discounted_data(model, beta_per_min)
        macro_discounted, (macro_cost_beta,) = _absorb(
            discounted_kernel, (mean_cost_beta,), forced, decision, decision_pairs, forced_pairs
        )
    assert np.allclose(np.asarray(macro_kernel.sum(axis=1)).ravel(), 1.0, rtol=0, atol=1e-10), (
        "a macro-transition does not reach a decision state with probability 1"
    )
    return MacroData(
        decision_states=decision,
        decision_pairs=decision_pairs,
        kernel=macro_kernel,
        mean_cost=macro_cost,
        mean_delta=macro_delta,
        discounted_kernel=macro_discounted,
        mean_cost_beta=macro_cost_beta,
    )
