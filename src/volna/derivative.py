import numpy as np


def cubic_spline(q: np.ndarray) -> np.ndarray:
    """Un-normalised cubic spline kernel with compact support q in [0,1]."""
    w = np.zeros_like(q)
    m1 = q < 0.5
    m2 = (q >= 0.5) & (q < 1.0)
    w[m1] = 1.0 - 6.0 * q[m1] ** 2 + 6.0 * q[m1] ** 3
    w[m2] = 2.0 * (1.0 - q[m2]) ** 3
    return w


def lsq_gradients(pos: np.ndarray, hsml: np.ndarray, fields: np.ndarray,
                  nbr: np.ndarray, dist: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Kernel-weighted linear least-squares gradient of each column of
    `fields` at every particle.  Returns (N, F, 3)."""
    N, F = fields.shape
    k = nbr.shape[1]
    grads = np.empty((N, F, 3), dtype=np.float64)
    eye = np.eye(3)[None]
    for s in range(0, N, chunk):
        sl = slice(s, min(s + chunk, N))
        ii = nbr[sl]                                   # (n,k)
        dx = pos[ii] - pos[sl][:, None, :]             # (n,k,3)
        r = dist[sl]
        Heff = np.maximum(hsml[sl], r[:, -1] * 1.001)[:, None]
        w = cubic_spline(r / Heff) + 1e-3              # small floor: every neighbour counts
        df = fields[ii] - fields[sl][:, None, :]       # (n,k,F)
        A = np.einsum("nk,nki,nkj->nij", w, dx, dx)    # (n,3,3)
        B = np.einsum("nk,nki,nkf->nif", w, dx, df)    # (n,3,F)
        tr = np.einsum("nii->n", A)[:, None, None]
        A = A + 1e-8 * tr * eye
        G = np.linalg.solve(A, B)                       # (n,3,F)
        grads[sl] = G.transpose(0, 2, 1)
    return grads