"""Statistics of the learning experiments (plan P9).

Paired Student-t confidence intervals over the seeds (common random numbers): the
difference between two learners is taken seed by seed, then
mean +- t_{n-1, (1+level)/2} * sd / sqrt(n). An effect above the practical threshold needs
the lower bound above it; non-inferiority of A against B with margin m needs the upper bound
of mean(A - B) below m. A CI that contains 0 does not prove equivalence.
The module name is historical: no bootstrap is used (plan P9 fixes the Student interval).

Frozen model: docs/modelisation-figee.md is authoritative (section 4).
"""

import numpy as np
from scipy import stats


def paired_t_interval(differences: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Return the paired Student-t confidence interval of the mean of per-seed differences.

    Parameters
    ----------
    differences : numpy.ndarray
        One difference per seed, shape (n,), n >= 2.
    level : float
        Confidence level in (0, 1).

    Returns
    -------
    dict
        n, mean, sd (ddof = 1), low, high.
    """
    differences = np.asarray(differences, dtype=float)
    n = differences.size
    assert n >= 2 and 0 < level < 1, "need at least two seeds and a level in (0, 1)"
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    half = float(stats.t.ppf((1 + level) / 2, n - 1)) * sd / np.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "low": mean - half, "high": mean + half}
