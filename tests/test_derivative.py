import numpy as np
import pytest
from scipy.spatial import cKDTree

from volna import derivative as dv


def _stencil(n=3000, k=32, seed=5):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, 100, (n, 3))
    dist, nbr = cKDTree(pos).query(pos, k=k + 1)
    hsml = rng.uniform(0.5, 1.5, n) * dist[:, -1]
    return pos, hsml, np.ascontiguousarray(dist[:, 1:]), np.ascontiguousarray(nbr[:, 1:]), rng


def test_numpy_gradient_of_linear_field_is_exact():
    pos, hsml, dist, nbr, _ = _stencil()
    g = np.array([[0.3, -1.2, 2.0], [5.0, 0.0, -0.7]])
    fields = pos @ g.T + np.array([1.0, -4.0])
    G = dv.lsq_gradients_numpy(pos, hsml, fields, nbr, dist)
    assert np.allclose(G, g[None], rtol=0, atol=1e-6)


@pytest.mark.skipif(not dv.HAVE_NUMBA, reason="Numba not installed")
def test_numba_matches_numpy():
    pos, hsml, dist, nbr, rng = _stencil()
    fields = np.column_stack([np.sin(pos[:, 0] / 7), np.log1p(pos[:, 1]), rng.normal(size=(len(pos), 3))])
    G_np = dv.lsq_gradients_numpy(pos, hsml, fields, nbr, dist)
    G_nb = dv.lsq_gradients(pos, hsml, fields, nbr, dist, threads=2)
    assert G_nb.shape == G_np.shape
    np.testing.assert_allclose(G_nb, G_np, rtol=1e-9, atol=1e-12 * np.abs(G_np).max())

    vel = rng.normal(0, 300, (len(pos), 3))
    np.testing.assert_allclose(dv.stencil_sigma_v(vel, nbr), dv.stencil_sigma_v_numpy(vel, nbr), rtol=1e-12)
    # non-contiguous and float32 inputs are accepted
    G32 = dv.lsq_gradients(pos.astype(np.float32), hsml, fields, np.hstack([nbr, nbr])[:, :32], dist)
    assert np.all(np.isfinite(G32))
