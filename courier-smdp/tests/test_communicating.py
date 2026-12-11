"""Validation test T10: S_att is communicating, for each sigma.

The graph has an edge x -> x' when some legal action of x reaches x' with positive
probability; S_att must form a single strongly connected component
(scipy.sparse.csgraph). The support of the kernel does not depend on rho.

Frozen model: docs/modelisation-figee.md is authoritative (sections 3 and 6).
"""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from env.exact_model import build_model
from env.params import load_params

CONFIG = Path(__file__).parents[1] / "experiments" / "configs" / "default.yaml"


@pytest.mark.parametrize("sigma", [0.0, 0.25, 0.5, 1.0])
def test_t10_reachable_set_is_strongly_connected(sigma, record_property):
    model = build_model(load_params(CONFIG, sigma=sigma, rho=0.8))
    out_pair = np.repeat(np.arange(model.n_pairs), np.diff(model.out_start))
    rows = model.pair_state[out_pair]
    graph = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, model.out_next)), shape=(model.n_states, model.n_states)
    )
    n_components, _ = connected_components(graph, directed=True, connection="strong")
    record_property("n_components", n_components)  # archived (D37)
    record_property("n_states", model.n_states)
    assert n_components == 1
