"""Stencil quantities: kernel-weighted least-squares gradients and the local
velocity dispersion.

Each has a NumPy version and, if Numba is installed, a compiled version that
works one particle at a time on all the CPUs it is given.  The two agree to
rounding.  `lsq_gradients` and `stencil_sigma_v` use Numba when it is
available; set VOLNA_NO_NUMBA=1 to force the NumPy versions.
"""
import os

import numpy as np

try:
    if os.environ.get("VOLNA_NO_NUMBA", "") not in ("", "0"):
        raise ImportError("disabled by VOLNA_NO_NUMBA")
    import numba
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


def backend() -> str:
    """'numba' or 'numpy': what lsq_gradients and stencil_sigma_v will use."""
    return "numba" if HAVE_NUMBA else "numpy"


def cubic_spline(q: np.ndarray) -> np.ndarray:
    """Un-normalised cubic spline kernel with compact support q in [0,1]."""
    w = np.zeros_like(q)
    m1 = q < 0.5
    m2 = (q >= 0.5) & (q < 1.0)
    w[m1] = 1.0 - 6.0 * q[m1] ** 2 + 6.0 * q[m1] ** 3
    w[m2] = 2.0 * (1.0 - q[m2]) ** 3
    return w


# ---------------------------------------------------------------------------
# NumPy versions
# ---------------------------------------------------------------------------

def lsq_gradients_numpy(pos: np.ndarray, hsml: np.ndarray, fields: np.ndarray,
                        nbr: np.ndarray, dist: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Kernel-weighted linear least-squares gradient of each column of
    `fields` at every particle.  Returns (N, F, 3)."""
    N, F = fields.shape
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


def stencil_sigma_v_numpy(vel: np.ndarray, nbr: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    """RMS velocity of each particle's neighbours about their mean (the
    particle itself excluded): a local turbulence proxy, in vel's units."""
    N = nbr.shape[0]
    sigma_v = np.empty(N)
    for s in range(0, N, chunk):
        sl = slice(s, min(s + chunk, N))
        vj = vel[nbr[sl]]                                       # (n,k,3)
        vm = vj.mean(axis=1, keepdims=True)
        sigma_v[sl] = np.sqrt(((vj - vm) ** 2).sum(axis=2).mean(axis=1))
    return sigma_v


# ---------------------------------------------------------------------------
# Numba versions: the same sums, one particle at a time
# ---------------------------------------------------------------------------

if HAVE_NUMBA:
    @njit(cache=True)
    def _spline(q):
        if q < 0.5:
            return 1.0 - 6.0 * q * q + 6.0 * q * q * q
        if q < 1.0:
            t = 1.0 - q
            return 2.0 * t * t * t
        return 0.0

    @njit(parallel=True, cache=True)
    def _lsq_gradients_nb(pos, hsml, fields, nbr, dist):
        N, F = fields.shape
        k = nbr.shape[1]
        out = np.empty((N, F, 3))
        for i in prange(N):
            heff = max(hsml[i], dist[i, k - 1] * 1.001)
            a00 = 0.0
            a01 = 0.0
            a02 = 0.0
            a11 = 0.0
            a12 = 0.0
            a22 = 0.0
            B = np.zeros((3, F))
            for jj in range(k):
                j = nbr[i, jj]
                w = _spline(dist[i, jj] / heff) + 1e-3
                dx0 = pos[j, 0] - pos[i, 0]
                dx1 = pos[j, 1] - pos[i, 1]
                dx2 = pos[j, 2] - pos[i, 2]
                a00 += w * dx0 * dx0
                a01 += w * dx0 * dx1
                a02 += w * dx0 * dx2
                a11 += w * dx1 * dx1
                a12 += w * dx1 * dx2
                a22 += w * dx2 * dx2
                for f in range(F):
                    df = w * (fields[j, f] - fields[i, f])
                    B[0, f] += dx0 * df
                    B[1, f] += dx1 * df
                    B[2, f] += dx2 * df
            eps = 1e-8 * (a00 + a11 + a22)
            a00 += eps
            a11 += eps
            a22 += eps
            # A is symmetric positive definite: solve A g = b by Cholesky, A = L L^T
            l00 = np.sqrt(a00)
            l10 = a01 / l00
            l20 = a02 / l00
            l11 = np.sqrt(a11 - l10 * l10)
            l21 = (a12 - l20 * l10) / l11
            l22 = np.sqrt(a22 - l20 * l20 - l21 * l21)
            for f in range(F):
                y0 = B[0, f] / l00
                y1 = (B[1, f] - l10 * y0) / l11
                y2 = (B[2, f] - l20 * y0 - l21 * y1) / l22
                x2 = y2 / l22
                x1 = (y1 - l21 * x2) / l11
                x0 = (y0 - l10 * x1 - l20 * x2) / l00
                out[i, f, 0] = x0
                out[i, f, 1] = x1
                out[i, f, 2] = x2
        return out

    @njit(parallel=True, cache=True)
    def _stencil_sigma_v_nb(vel, nbr):
        N, k = nbr.shape
        out = np.empty(N)
        for i in prange(N):
            m0 = 0.0
            m1 = 0.0
            m2 = 0.0
            for jj in range(k):
                j = nbr[i, jj]
                m0 += vel[j, 0]
                m1 += vel[j, 1]
                m2 += vel[j, 2]
            m0 /= k
            m1 /= k
            m2 /= k
            s = 0.0
            for jj in range(k):
                j = nbr[i, jj]
                s += (vel[j, 0] - m0) ** 2 + (vel[j, 1] - m1) ** 2 + (vel[j, 2] - m2) ** 2
            out[i] = np.sqrt(s / k)
        return out


def _set_threads(threads: int | None) -> None:
    if threads is not None and threads > 0:
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


# ---------------------------------------------------------------------------
# Called functions
# ---------------------------------------------------------------------------

def lsq_gradients(pos: np.ndarray, hsml: np.ndarray, fields: np.ndarray,
                  nbr: np.ndarray, dist: np.ndarray, threads: int | None = None) -> np.ndarray:
    """Kernel-weighted linear least-squares gradient of each column of
    `fields` at every particle, from its neighbours `nbr` at distances `dist`
    (nearest first, the particle itself excluded).  Returns (N, F, 3).
    `threads` caps Numba's threads; the NumPy version ignores it."""
    if not HAVE_NUMBA:
        return lsq_gradients_numpy(pos, hsml, fields, nbr, dist)
    _set_threads(threads)
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)  # noqa: E731
    return _lsq_gradients_nb(f64(pos), f64(hsml), f64(fields),
                             np.ascontiguousarray(nbr, dtype=np.int64), f64(dist))


def stencil_sigma_v(vel: np.ndarray, nbr: np.ndarray, threads: int | None = None) -> np.ndarray:
    """RMS velocity of each particle's neighbours about their mean (the
    particle itself excluded): a local turbulence proxy, in vel's units."""
    if not HAVE_NUMBA:
        return stencil_sigma_v_numpy(vel, nbr)
    _set_threads(threads)
    return _stencil_sigma_v_nb(np.ascontiguousarray(vel, dtype=np.float64),
                               np.ascontiguousarray(nbr, dtype=np.int64))
