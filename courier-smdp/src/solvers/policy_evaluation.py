"""Exact evaluation of any tabular policy, deterministic or stochastic (renewal-reward).

An SMDP is given by its pairs: the pairs of state x are pair_start[x] to
pair_start[x + 1] - 1, with the kernel P(x' | pair), the expected cost C_bar and the
expected duration Delta_bar of each pair (version A from env.exact_model.average_cost_data,
version B from env.exact_model.macro_data).

g(pi) = sum mu C_bar / sum mu Delta_bar on each closed recurrent class of the chain induced
by pi; with several closed classes (e.g. the blocking policy), the class gains are
weighted by the probability of reaching each class from the start state (section 2.1).

Frozen model: docs/modelisation-figee.md is authoritative (section 2.1).
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

STATIONARY_TOL = 1e-10  # tolerance on the stationary equations, checked after each solve


@dataclass(frozen=True)
class Evaluation:
    """Exact evaluation of a policy from a start state.

    Attributes
    ----------
    gain : float
        g(pi), long-run cost per minute from the start state.
    stationary : numpy.ndarray
        Long-run distribution of the epochs from the start state (embedded chain): mixture
        of the stationary laws of the closed classes, shape (n_states,).
    n_closed_classes : int
        Number of closed recurrent classes of the induced chain on all states; the
        policy is unichain if and only if it is 1.
    class_gains : numpy.ndarray
        Gain of each closed class, shape (n_closed_classes,).
    class_probs : numpy.ndarray
        Probability of reaching each closed class from the start state, sums to 1.
    """

    gain: float
    stationary: np.ndarray
    n_closed_classes: int
    class_gains: np.ndarray
    class_probs: np.ndarray


def policy_matrix(pair_start: np.ndarray, policy: np.ndarray) -> sparse.csr_matrix:
    """Return W, the (n_states, n_pairs) matrix of the action probabilities of a policy.

    Parameters
    ----------
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    policy : numpy.ndarray
        Either an integer array of local action indices, shape (n_states,) (deterministic
        policy), or a float array of action probabilities per pair, shape (n_pairs,),
        summing to 1 over the pairs of each state (stochastic policy).

    Returns
    -------
    scipy.sparse.csr_matrix
        W[x, p] = probability of pair p in state x.
    """
    n_states = len(pair_start) - 1
    n_pairs = int(pair_start[-1])
    n_actions = np.diff(pair_start)
    policy = np.asarray(policy)
    if np.issubdtype(policy.dtype, np.integer):
        if policy.shape != (n_states,):
            raise ValueError("a deterministic policy needs one action per state")
        if np.any(policy < 0) or np.any(policy >= n_actions):
            raise ValueError("illegal action in the policy")
        pairs = pair_start[:-1] + policy
        return sparse.csr_matrix(
            (np.ones(n_states), (np.arange(n_states), pairs)), shape=(n_states, n_pairs)
        )
    if policy.shape != (n_pairs,):
        raise ValueError("a stochastic policy needs one probability per pair")
    if np.any(policy < 0) or not np.allclose(np.add.reduceat(policy, pair_start[:-1]), 1.0):
        raise ValueError("the action probabilities of a state must sum to 1")
    pair_state = np.repeat(np.arange(n_states), n_actions)
    return sparse.csr_matrix((policy, (pair_state, np.arange(n_pairs))), shape=(n_states, n_pairs))


def _stationary(chain: sparse.csr_matrix) -> np.ndarray:
    """Stationary law of an irreducible chain: mu (P - I) = 0, sum mu = 1."""
    n = chain.shape[0]
    if n == 1:
        return np.ones(1)
    system = (chain.T - sparse.identity(n)).tolil()
    system[n - 1, :] = np.ones(n)  # replace one redundant equation by the normalisation
    rhs = np.zeros(n)
    rhs[n - 1] = 1.0
    mu = splu(system.tocsc()).solve(rhs)
    assert np.abs(mu @ chain - mu).max() <= STATIONARY_TOL, "stationary law not accurate"
    assert mu.min() >= -STATIONARY_TOL, "negative stationary probability"
    return np.maximum(mu, 0.0) / np.maximum(mu, 0.0).sum()


def evaluate_policy(
    kernel: sparse.spmatrix,
    mean_cost: np.ndarray,
    mean_delta: np.ndarray,
    pair_start: np.ndarray,
    policy: np.ndarray,
    start: int = 0,
) -> Evaluation:
    """Evaluate g(pi) exactly, with the multichain method when needed.

    Parameters
    ----------
    kernel : scipy.sparse matrix
        P(x' | pair), shape (n_pairs, n_states).
    mean_cost, mean_delta : numpy.ndarray
        C_bar and Delta_bar of each pair, shape (n_pairs,).
    pair_start : numpy.ndarray
        Pair offsets of the states, shape (n_states + 1,).
    policy : numpy.ndarray
        Deterministic or stochastic policy (see policy_matrix).
    start : int
        Start state (local index); x_0 is 0 in version A.

    Returns
    -------
    Evaluation
        Gain, long-run distribution and closed classes.
    """
    weights = policy_matrix(pair_start, policy)
    chain = sparse.csr_matrix(weights @ kernel)
    assert np.allclose(np.asarray(chain.sum(axis=1)).ravel(), 1.0, rtol=0, atol=1e-10), (
        "the rows of the induced chain must sum to 1"
    )
    cost = weights @ mean_cost
    delta = weights @ mean_delta
    n_states = chain.shape[0]

    graph = chain.copy()
    graph.data = (graph.data > 0).astype(np.float64)
    graph.eliminate_zeros()
    _, labels = connected_components(graph, directed=True, connection="strong")
    rows, cols = graph.nonzero()
    leaving = np.unique(labels[rows[labels[rows] != labels[cols]]])
    closed = np.setdiff1d(np.unique(labels), leaving)

    class_gains = np.empty(len(closed))
    stationary_laws = []
    for k, label in enumerate(closed):
        members = np.flatnonzero(labels == label)
        mu = _stationary(chain[members][:, members])
        class_gains[k] = (mu @ cost[members]) / (mu @ delta[members])
        stationary_laws.append((members, mu))

    # Probability of absorption in each closed class, from every transient state.
    in_class = np.full(n_states, -1)
    for k, (members, _) in enumerate(stationary_laws):
        in_class[members] = k
    if in_class[start] >= 0:
        class_probs = np.zeros(len(closed))
        class_probs[in_class[start]] = 1.0
    else:
        transient = np.flatnonzero(in_class < 0)
        recurrent = np.flatnonzero(in_class >= 0)
        to_class = sparse.csr_matrix(
            (np.ones(len(recurrent)), (np.arange(len(recurrent)), in_class[recurrent])),
            shape=(len(recurrent), len(closed)),
        )
        rhs = (chain[transient][:, recurrent] @ to_class).toarray()
        system = sparse.identity(len(transient), format="csc") - chain[transient][:, transient]
        absorption = splu(system.tocsc()).solve(rhs)
        class_probs = absorption[np.searchsorted(transient, start)]
        assert abs(class_probs.sum() - 1.0) <= 1e-9, "absorption probabilities do not sum to 1"
        class_probs = np.maximum(class_probs, 0.0) / np.maximum(class_probs, 0.0).sum()

    stationary = np.zeros(n_states)
    for prob, (members, mu) in zip(class_probs, stationary_laws, strict=True):
        stationary[members] += prob * mu
    return Evaluation(
        gain=float(class_probs @ class_gains),
        stationary=stationary,
        n_closed_classes=len(closed),
        class_gains=class_gains,
        class_probs=class_probs,
    )
