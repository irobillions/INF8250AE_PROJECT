"""Validation test T1: the exact kernel and the simulator describe the same dynamics.

Protocol D29: trajectories with uniformly random legal actions (the action of transition n
is chosen with the exploration draw explore_v[n], D28); the joint law of (next state,
Delta, cost) of every visited pair is compared with the enumerated outcomes. Given the pair,
the cost is fixed by (Delta, refusal) and N, so the cells are (next state, Delta, refusal)
and N is checked exactly. For pairs whose Delta is geometric (nobody busy), the cell
ignores Delta and the law of Delta is tested by a chi-square on 1, 2, 3, >= 4 minutes.

Multiple comparisons: under the exact kernel, each cell exceeds 4 standard deviations
with probability 2 * Phi(-4) ~ 6.3e-5; the number of exceedances is compared with the
0.999 quantile of the Poisson law of that mean. An outcome absent from the kernel, or a
wrong N, fails the test immediately. Targeted rare transitions and edge cases are in
test_exact_model.py.
"""

from pathlib import Path

import numpy as np
import pytest
from numba import njit
from scipy import stats

from env.exact_model import GEOMETRIC, build_model
from env.params import load_params
from env.simulator import initial_hidden, make_exploration_draws, make_streams, step
from env.state import INITIAL_STATE, N_ACTIONS

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"
N_TRANSITIONS = 2_000_000
Z_THRESHOLD = 4.0
MIN_EXPECTED = 10.0  # normal approximation of a cell count
GEOMETRIC_BINS = 4  # law of a geometric Delta tested on 1, 2, 3, >= 4 minutes


@njit
def _count_outcomes(
    local_index, pair_start, pair_n_orders, out_start, out_next, out_delta, out_refused,
    gaps, classes, xis, explore_v,
):  # fmt: skip
    n_pairs = len(pair_n_orders)
    counts = np.zeros(len(out_next), dtype=np.int64)
    visits = np.zeros(n_pairs, dtype=np.int64)
    impossible = 0
    wrong_n = 0
    geometric_hist = np.zeros(GEOMETRIC_BINS, dtype=np.int64)  # Delta = 1, 2, 3, >= 4
    hidden = initial_hidden(gaps)
    state = INITIAL_STATE
    for n in range(len(explore_v)):
        action = int(explore_v[n] * N_ACTIONS[state])
        pair = pair_start[local_index[state]] + action
        next_state, delta, n_orders, refused = step(state, action, hidden, gaps, classes, xis)
        visits[pair] += 1
        if n_orders != pair_n_orders[pair]:
            wrong_n += 1
        geometric = out_delta[out_start[pair]] == GEOMETRIC
        cell_delta = GEOMETRIC if geometric else delta
        if geometric:
            geometric_hist[min(delta, GEOMETRIC_BINS) - 1] += 1
        found = -1
        for k in range(out_start[pair], out_start[pair + 1]):
            if (
                out_next[k] == local_index[next_state]
                and out_delta[k] == cell_delta
                and out_refused[k] == refused
            ):
                found = k
                break
        if found < 0:
            impossible += 1
        else:
            counts[found] += 1
        state = next_state
    return counts, visits, impossible, wrong_n, geometric_hist


@pytest.mark.parametrize(("sigma", "rho", "seed"), [(1.0, 1.2, 0), (0.25, 0.5, 1)])
def test_t1_kernel_matches_simulator(sigma, rho, seed, record_property):
    params = load_params(CONFIG, sigma=sigma, rho=rho)
    model = build_model(params)
    streams = make_streams(params, seed=seed, n_arrivals=N_TRANSITIONS + 1)
    _, explore_v = make_exploration_draws(seed=seed, n_transitions=N_TRANSITIONS)
    counts, visits, impossible, wrong_n, geometric_hist = _count_outcomes(
        model.local_index, model.pair_start, model.pair_n_orders, model.out_start,
        model.out_next, model.out_delta, model.out_refused, *streams, explore_v,
    )  # fmt: skip
    assert impossible == 0, "the simulator produced an outcome absent from the kernel"
    assert wrong_n == 0, "N differs between the simulator and the kernel"
    assert counts.sum() == N_TRANSITIONS

    # Cell counts against the kernel, accounting for multiple comparisons.
    out_pair = np.repeat(np.arange(model.n_pairs), np.diff(model.out_start))
    n_visits = visits[out_pair]
    expected = n_visits * model.out_prob
    tested = (expected >= MIN_EXPECTED) & (n_visits - expected >= MIN_EXPECTED)
    std = np.sqrt(expected * (1 - model.out_prob))
    z = (counts - expected)[tested] / std[tested]
    tail = 2 * stats.norm.sf(Z_THRESHOLD)
    allowed = stats.poisson.ppf(0.999, tested.sum() * tail)
    n_exceed = int(np.count_nonzero(np.abs(z) > Z_THRESHOLD))
    p = params.arrival_prob
    law = (1 - p) ** np.arange(GEOMETRIC_BINS - 1) * p
    law = np.append(law, 1 - law.sum())
    geometric_pvalue = stats.chisquare(geometric_hist, geometric_hist.sum() * law).pvalue
    for name, value in [
        ("transitions", N_TRANSITIONS),
        ("pairs_visited", int(np.count_nonzero(visits))),
        ("n_pairs", model.n_pairs),
        ("impossible", impossible),
        ("wrong_n", wrong_n),
        ("cells_tested", int(tested.sum())),
        ("beyond_4sd", n_exceed),
        ("allowed", allowed),
        ("max_abs_z", float(np.abs(z).max())),
        ("mean_z2", float(np.mean(z**2))),
        ("geometric_epochs", int(geometric_hist.sum())),
        ("geometric_pvalue", geometric_pvalue),
    ]:
        record_property(name, value)  # archived by experiments/run_validation.py (D37)
    assert n_exceed <= allowed, f"{n_exceed} cells beyond 4 sd, {allowed} allowed"
    assert tested.sum() > 1000  # enough cells to make the comparison meaningful

    # Global chi-square on the tested cells: z^2 summed is close to its number of terms.
    assert abs(np.mean(z**2) - 1) < 0.1

    # Geometric Delta (nobody busy): law (1 - lambda)^(d - 1) lambda on d = 1, 2, 3, >= 4.
    assert geometric_hist.sum() > 10_000
    assert geometric_pvalue > 1e-4
