"""
volna-find (volna.shock_finder) -- find connected shock surfaces in the intracluster medium
of a GADGET/GIZMO-style HDF5 snapshot.

Lagrangian, particle based; follows Ryu et al. 2003, Skillman et al.
2008 and Schaal & Springel 2015, adapted to an SPH/MFM particle set.

Outputs: a HDF5 file with per-particle results, a CSV table with one row
per surface, and a diagnostic figure.

Units: snapshot data are converted on reading to comoving kpc/h, 1e10 Msun/h
and km/s (the GADGET/GIZMO defaults), and everything written is in those
units.  The snapshot's own units are taken from its attributes
(UnitLength_in_cm etc. in Header, Parameters or Units, or the datasets'
to_cgs factors); --unit-length, --unit-mass and --unit-velocity give them for
a snapshot that doesn't record them.  Energetics and areas in the surface
table are in physical cgs.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# k-d tree threads: the CPUs this process may run on (respects taskset and
# SLURM's cpuset), not every core on the node, which is what workers=-1 uses.
# VOLNA_WORKERS overrides it.
WORKERS = int(os.environ.get("VOLNA_WORKERS", 0)) or (
    len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else -1)

from .dclasses import Gas, ShockResult
from .ioshocks import read_header, load_gas, write_outputs
from .halo import find_center, select_tracers, tracer_center, find_r200
from .utils import log, set_plot_style, label_circle, los_tag, critical_density_at_a
from .derivative import lsq_gradients

from .units import (GAMMA, G_CGS, K_B, KM, KPC, M_P, MSUN, UNIT_LENGTH_CM, UNIT_MASS_G,  # noqa: F401
                    UNIT_VEL_CMS, comoving_integration, snapshot_units)

# ----------------------------------------------------------------------------
# Rankine-Hugoniot helpers
# ----------------------------------------------------------------------------
def mach_from_T_jump(rT: np.ndarray) -> np.ndarray:
    """T2/T1 = (5M^2-1)(M^2+3)/(16 M^2), gamma = 5/3, inverted for M."""
    rT = np.asarray(rT, dtype=np.float64)
    b = 16.0 * rT - 14.0
    M2 = (b + np.sqrt(b * b + 60.0)) / 10.0
    M = np.sqrt(np.maximum(M2, 0.0))
    M[~(rT > 1.0)] = 0.0
    return M


def mach_from_rho_jump(rR: np.ndarray, cap: float = 100.0) -> np.ndarray:
    """rho2/rho1 = 4M^2/(M^2+3)."""
    rR = np.asarray(rR, dtype=np.float64)
    M = np.zeros_like(rR)
    ok = (rR > 1.0) & (rR < 4.0)
    M[ok] = np.sqrt(3.0 * rR[ok] / (4.0 - rR[ok]))
    M[rR >= 4.0] = cap
    return np.minimum(M, cap)


def mach_from_velocity_jump(dvn: np.ndarray, cs1: np.ndarray) -> np.ndarray:
    """(v2-v1).n = 3 c1 (M^2-1)/(4M) in the lab frame, solved for M."""
    dvn = np.maximum(np.asarray(dvn, dtype=np.float64), 0.0)
    c = np.maximum(cs1, 1e-30)
    return (4.0 * dvn + np.sqrt(16.0 * dvn**2 + 36.0 * c**2)) / (6.0 * c)


def rh_T_ratio(M: np.ndarray) -> np.ndarray:
    M2 = np.maximum(M, 1.0) ** 2
    return (5.0 * M2 - 1.0) * (M2 + 3.0) / (16.0 * M2)


def rh_rho_ratio(M: np.ndarray) -> np.ndarray:
    M2 = np.maximum(M, 1.0) ** 2
    return 4.0 * M2 / (M2 + 3.0)


# ----------------------------------------------------------------------------
# Core finder
# ----------------------------------------------------------------------------

def walk_and_sample(gas: Gas, tree: cKDTree, zone: np.ndarray, normal: np.ndarray,
                    divv: np.ndarray, cand: np.ndarray, sign: float, step: float,
                    max_walk: float, min_walk: float, ksamp: int):
    """Walk from every candidate along sign*normal until the walk leaves the
    shock zone.  Returns the sampled (T, u, rho, v) state at the end of the
    walk, the walk length (kernel radii) and the most negative velocity
    divergence met among zone particles along the ray."""
    samp_fields = np.column_stack([gas.T, gas.u, gas.rho, gas.vel])  # (N,6)
    nsteps = int(round(max_walk / step))
    out = np.full((len(cand), samp_fields.shape[1]), np.nan)
    walked = np.full(len(cand), np.nan)
    ray_min = np.full(len(cand), np.inf)
    active = np.arange(len(cand))
    for istep in range(1, nsteps + 1):
        if len(active) == 0:
            break
        s = istep * step
        cand_active = cand[active]
        p = gas.pos[cand_active] + sign * (s * gas.hsml[cand_active])[:, None] * normal[cand_active]
        d, j = tree.query(p, k=ksamp, workers=WORKERS)
        w = 1.0 / (d + 1e-3 * gas.hsml[cand_active][:, None])
        w /= w.sum(axis=1, keepdims=True)
        val = np.einsum("nk,nkf->nf", w, samp_fields[j])
        j0 = j[:, 0]
        in_zone = zone[j0] & (j0 != cand_active)
        ray_min[active] = np.minimum(ray_min[active], np.where(in_zone, divv[j0], np.inf))
        done = (~in_zone & (s >= min_walk)) | (istep == nsteps)
        out[active[done]] = val[done]
        walked[active[done]] = s
        active = active[~done]
    return out, walked, ray_min


def find_shocks(gas: Gas, k: int = 32, min_mach: float = 1.3, mach_from: str = "T",
                min_compression: float = 0.05, min_dlnT: float = 0.02,
                walk_step: float = 0.5, max_walk: float = 4.0, min_walk: float = 1.0,
                ksamp: int = 8, thin: str = "both", nms_cos: float = 0.7,
                min_mach_v: float = 1.15, min_mach_rho: float = 0.0,
                link_factor: float = 0.6, link_knn: int = 2, link_max: float = 1.0,
                min_normal_dot: float = 0.5,
                max_mach_ratio: float = 3.0, min_size: int = 20) -> ShockResult:
    """Run the full finder on a Gas selection.

    min_mach_v / min_mach_rho : additional lower limits on the Mach number
                      derived independently from the velocity and density
                      jumps.  Numerical noise in the hot core produces
                      apparent temperature jumps with no matching velocity
                      jump; requiring consistency removes those.
    link_factor     : two surface particles are linked if their separation is
                      below link_factor * H_i.
    link_knn / link_max : in addition, each surface particle is linked to its
                      link_knn nearest surface particles that lie within
                      link_max * H_i.  This closes the gaps that thinning
                      leaves in a one-particle-thick sheet without letting a
                      dense network of distinct fronts percolate.
    max_mach_ratio  : linked particles must have Mach numbers within this
                      factor of each other (keeps crossing shocks of very
                      different strength apart).

    min_compression : minimum -div(v) * H / c_s for a zone particle, i.e. the
                      velocity must drop by this fraction of the sound speed
                      per kernel radius.  Rejects quiescent gas whose tiny
                      gradients happen to satisfy the sign criteria.
    min_dlnT        : minimum |grad ln T| * H (fractional T change per kernel radius).
    thin            : 'stencil' keeps particles whose div v is the minimum among
                      zone neighbours inside a cone around the normal; 'ray'
                      keeps particles whose div v is the minimum along the whole
                      pre/post walk; 'both' requires both; 'none' keeps the zone.
    """
    N = len(gas.T)
    log(f"building k-d tree over {N:,} gas particles")
    tree = cKDTree(gas.pos)
    log(f"querying {k} nearest neighbours")
    dist, nbr = tree.query(gas.pos, k=k + 1, workers=WORKERS)
    dist, nbr = dist[:, 1:], nbr[:, 1:]

    log("least-squares gradients of ln rho, ln T, v")
    fields = np.column_stack([np.log(gas.rho), np.log(gas.T), gas.vel])
    G = lsq_gradients(gas.pos, gas.hsml, fields, nbr, dist)
    grad_lnrho = G[:, 0]
    grad_lnT = G[:, 1]
    divv = G[:, 2, 0] + G[:, 3, 1] + G[:, 4, 2]
    grad_lnS = grad_lnT - (GAMMA - 1.0) * grad_lnrho
    del G, fields

    # local velocity dispersion of the gas over the stencil (turbulence proxy, km/s)
    sigma_v = np.empty(N)
    for s in range(0, N, 200_000):
        sl = slice(s, min(s + 200_000, N))
        vj = gas.vel[nbr[sl]]                                   # (n,k,3)
        vm = vj.mean(axis=1, keepdims=True)
        sigma_v[sl] = np.sqrt(((vj - vm) ** 2).sum(axis=2).mean(axis=1))

    gT_mag = np.linalg.norm(grad_lnT, axis=1)
    normal = np.zeros_like(grad_lnT)
    okn = gT_mag > 0
    normal[okn] = -grad_lnT[okn] / gT_mag[okn][:, None]

    cs_local = np.sqrt(GAMMA * (GAMMA - 1.0) * gas.u)
    zone = ((divv < 0.0)
            & (np.einsum("ij,ij->i", grad_lnT, grad_lnrho) > 0.0)
            & (np.einsum("ij,ij->i", grad_lnT, grad_lnS) > 0.0)
            & (-divv * gas.hsml / cs_local > min_compression)
            & (gT_mag * gas.hsml > min_dlnT)
            & okn & ~gas.excluded)
    log(f"shock-zone candidates (gradient criteria): {zone.sum():,} "
        f"({100 * zone.mean():.2f}% of particles)")

    cand = np.where(zone)[0]
    log("walking along normals to sample pre-/post-shock states")
    pre, wpre, rmin_pre = walk_and_sample(gas, tree, zone, normal, divv, cand, +1.0,
                                          walk_step, max_walk, min_walk, ksamp)
    post, wpost, rmin_post = walk_and_sample(gas, tree, zone, normal, divv, cand, -1.0,
                                             walk_step, max_walk, min_walk, ksamp)
    ray_min = np.minimum(rmin_pre, rmin_post)

    T_pre, u_pre, rho_pre, v_pre = pre[:, 0], pre[:, 1], pre[:, 2], pre[:, 3:6]
    T_post, _, rho_post, v_post = post[:, 0], post[:, 1], post[:, 2], post[:, 3:6]
    cs_pre = np.sqrt(GAMMA * (GAMMA - 1.0) * u_pre)                # km/s
    dvn = np.einsum("ij,ij->i", v_post - v_pre, normal[cand])
    vn_pre = np.einsum("ij,ij->i", v_pre, normal[cand])        # upstream gas motion along n
    mT = mach_from_T_jump(T_post / T_pre)
    mR = mach_from_rho_jump(rho_post / rho_pre)
    mV = mach_from_velocity_jump(dvn, cs_pre)
    m_use = {"T": mT, "rho": mR, "v": mV}[mach_from]

    def full(vals, fill=np.nan):
        arr = np.full(N, fill)
        arr[cand] = vals
        return arr

    mach = full(m_use)
    v_pre_full = np.full((N, 3), np.nan)
    v_pre_full[cand] = v_pre
    shocked = zone & (mach >= min_mach)
    log(f"particles with M >= {min_mach}: {shocked.sum():,}")
    if min_mach_v > 0 or min_mach_rho > 0:
        shocked &= (full(mV) >= min_mach_v) & (full(mR) >= min_mach_rho)
        log(f"... and M_v >= {min_mach_v}, M_rho >= {min_mach_rho}: {shocked.sum():,}")

    # thinning: keep local minima of div v along the normal
    surface = shocked.copy()
    if thin in ("stencil", "both"):
        si = np.where(shocked)[0]
        jj = nbr[si]                                         # (n,k)
        dx = gas.pos[jj] - gas.pos[si][:, None, :]
        dn = np.abs(np.einsum("nkj,nj->nk", dx, normal[si]))
        along = dn >= nms_cos * np.linalg.norm(dx, axis=2)
        better = divv[jj] < divv[si][:, None]
        suppressed = np.any(along & shocked[jj] & better, axis=1)
        surface[si[suppressed]] = False
        log(f"surface particles after stencil thinning: {surface.sum():,}")
    if thin in ("ray", "both"):
        surface &= full(divv[cand] <= ray_min, False).astype(bool)
        log(f"surface particles after ray thinning: {surface.sum():,}")

    # connected components among surface particles
    si = np.where(surface)[0]
    surface_id = np.full(N, -1, dtype=np.int64)
    if len(si) > 0:
        stree = cKDTree(gas.pos[si])
        balls = stree.query_ball_point(gas.pos[si], r=link_factor * gas.hsml[si], workers=WORKERS)
        rows = np.repeat(np.arange(len(si)), [len(b) for b in balls])
        cols = np.concatenate([np.asarray(b, dtype=np.int64) for b in balls])
        if link_knn > 0 and len(si) > link_knn:
            dk, jk = stree.query(gas.pos[si], k=link_knn + 1, workers=WORKERS)
            dk, jk = dk[:, 1:], jk[:, 1:]
            okk = dk <= link_max * gas.hsml[si][:, None]
            rows = np.concatenate([rows, np.repeat(np.arange(len(si)), link_knn)[okk.ravel()]])
            cols = np.concatenate([cols, jk[okk]])
        keep = rows != cols
        if min_normal_dot > -1.0:
            dots = np.einsum("ij,ij->i", normal[si[rows]], normal[si[cols]])
            keep &= dots >= min_normal_dot
        if max_mach_ratio > 1.0:
            lm = np.log(mach[si])
            keep &= np.abs(lm[rows] - lm[cols]) <= np.log(max_mach_ratio)
        rows, cols = rows[keep], cols[keep]
        A = sparse.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                              shape=(len(si), len(si))).tocsr()
        ncomp, labels = connected_components(A, directed=False)
        counts = np.bincount(labels, minlength=ncomp)
        # only count particles inside the analysis region toward the size cut
        counts_inner = np.bincount(labels, weights=gas.inner[si], minlength=ncomp)
        good = np.where((counts >= min_size) & (counts_inner > 0))[0]
        order = good[np.argsort(-counts[good])]
        remap = np.full(ncomp, -1, dtype=np.int64)
        remap[order] = np.arange(len(order))
        surface_id[si] = remap[labels]
        log(f"connected surfaces: {ncomp:,} raw, {len(order):,} with >= {min_size} particles")

    # energetics (physical cgs) for surface particles
    rho_pre_cgs = full(rho_pre) * UNIT_MASS_G * gas.h**2 / (UNIT_LENGTH_CM**3 * gas.a**3)
    cs_cgs = full(cs_pre) * KM
    rT_rh = rh_T_ratio(mach)
    rR_rh = rh_rho_ratio(mach)
    ediss = rho_pre_cgs * cs_cgs**3 * mach * (rT_rh - rR_rh ** (GAMMA - 1.0)) / (GAMMA * (GAMMA - 1.0))
    ediss = np.where(np.isfinite(ediss) & (mach >= 1.0), ediss, 0.0)
    vol_phys = gas.mass / gas.rho * gas.a**3 / gas.h**3 * KPC**3      # cm^3
    area = vol_phys ** (2.0 / 3.0)

    return ShockResult(zone=zone, shocked=shocked, surface=surface, surface_id=surface_id,
                       normal=normal, divv=divv, grad_lnT=grad_lnT, grad_lnrho=grad_lnrho,
                       mach_T=full(mT), mach_rho=full(mR), mach_v=full(mV), mach=mach,
                       T_pre=full(T_pre), T_post=full(T_post), rho_pre=full(rho_pre),
                       rho_post=full(rho_post), cs_pre=full(cs_pre), vn_pre=full(vn_pre),
                       v_pre=v_pre_full, sigma_v=sigma_v,
                       walk_pre=full(wpre), walk_post=full(wpost), ediss_flux=ediss, area=area)


# ----------------------------------------------------------------------------
# Surface catalogue
# ----------------------------------------------------------------------------
def surface_table(gas: Gas, res: ShockResult, center: np.ndarray, r200: float) -> list[dict]:
    rows = []
    ids = res.surface_id
    nsurf = ids.max() + 1 if ids.size else 0
    rhat = gas.pos - center
    rhat /= np.maximum(np.linalg.norm(rhat, axis=1), 1e-6)[:, None]
    radial = np.einsum("ij,ij->i", res.normal, rhat)
    for s in range(nsurf):
        m = ids == s
        A = res.area[m]
        wA = A / A.sum()
        M = res.mach[m]
        o = np.argsort(M)
        cdf = np.cumsum(wA[o])
        M_med = M[o][np.searchsorted(cdf, 0.5)]
        cen = np.average(gas.pos[m], axis=0, weights=wA)
        nmean = np.average(res.normal[m], axis=0, weights=wA)
        nmean /= max(np.linalg.norm(nmean), 1e-12)
        ext = gas.pos[m].max(axis=0) - gas.pos[m].min(axis=0)
        rows.append({
            "surface_id": s,
            "n_particles": int(m.sum()),
            "n_inner": int((m & gas.inner).sum()),
            "area_kpc2": float(A.sum() / KPC**2),
            "mach_median_area": float(M_med),
            "mach_mean_area": float(np.average(M, weights=wA)),
            "mach_max": float(M.max()),
            "T_pre_median_K": float(np.median(res.T_pre[m])),
            "T_post_median_K": float(np.median(res.T_post[m])),
            "ediss_erg_s": float(np.sum(res.ediss_flux[m] * A)),
            "r_centroid_kpch": float(np.linalg.norm(cen - center)),
            "r_centroid_r200": float(np.linalg.norm(cen - center) / r200),
            "r_min_r200": float(gas.r[m].min() / r200),
            "r_max_r200": float(gas.r[m].max() / r200),
            "extent_kpch": float(np.linalg.norm(ext)),
            "cx": float(cen[0]), "cy": float(cen[1]), "cz": float(cen[2]),
            "nx": float(nmean[0]), "ny": float(nmean[1]), "nz": float(nmean[2]),
            "radial_orientation": float(np.average(radial[m], weights=wA)),
        })
    return rows


def propagation_direction(gas: Gas, res: ShockResult) -> np.ndarray:
    """Dissipation-weighted mean |shock normal| per axis, over the analysed
    (gas.inner) surface particles: not the mean vector, which cancels for a
    pair of opposite fronts, but the mean of |n| per component. The axis
    the fronts propagate along *least* is the best line of sight to see
    them edge-on. Weighting by dissipated energy naturally favours strong
    fronts without an extra Mach cut, since a weak shock dissipates negligible
    energy. Returns nan(3) if there are no surface particles."""
    m = (res.surface_id >= 0) & gas.inner
    if not m.any():
        return np.full(3, np.nan)
    ediss = res.ediss_flux[m] * res.area[m]
    w = ediss / max(ediss.sum(), 1e-300)
    return (np.abs(res.normal[m]) * w[:, None]).sum(axis=0)



AXIS_NAMES = "xyz"


def _temp_mach_data(gas: Gas, center: np.ndarray, r200: float, L: float, los: int):
    """Precompute this los's temperature-slab map and the |Delta los| < 0.15
    R200 selection -- split out from _plot_temp_mach so make_figure can find
    the shared T colour scale (max over all three axes) before any panel is
    actually drawn."""
    i0, i1 = (a for a in range(3) if a != los)
    slab = np.abs(gas.pos[:, los] - center[los]) < 0.15 * r200
    x = gas.pos[slab, i0] - center[i0]
    y = gas.pos[slab, i1] - center[i1]
    nb = 300
    H, _, _ = np.histogram2d(x, y, bins=nb, range=[[-L, L], [-L, L]], weights=gas.T[slab])
    C, _, _ = np.histogram2d(x, y, bins=nb, range=[[-L, L], [-L, L]])
    Tmap = np.where(C > 0, H / np.maximum(C, 1), np.nan).T
    return Tmap, slab, i0, i1


def _plot_temp_mach(ax, gas: Gas, res: ShockResult, center: np.ndarray, r200: float, L: float, los: int,
                    Tmap: np.ndarray, slab: np.ndarray, i0: int, i1: int, vmax_t: float):
    """T in a thin slab perpendicular to `los`, with the shock-surface
    particles overlaid coloured by Mach number. `vmax_t` (shared across all
    three los, computed by make_figure) is this panel's T colour scale --
    the Mach scale is already fixed (1-10) and needs no such sharing.
    Returns (im, sc) so make_figure can draw one shared colourbar for each
    across all three panels instead of one pair per panel."""
    from matplotlib.colors import LogNorm

    n0, n1, nlos = AXIS_NAMES[i0], AXIS_NAMES[i1], AXIS_NAMES[los]
    im = ax.imshow(Tmap, origin="lower", extent=[-L, L, -L, L], cmap="inferno", norm=LogNorm(vmin=1e5, vmax=vmax_t))
    ss = slab & (res.surface_id >= 0)
    sc = ax.scatter(gas.pos[ss, i0] - center[i0], gas.pos[ss, i1] - center[i1], c=res.mach[ss],
                    s=2, cmap="cool", vmin=1, vmax=10, linewidths=0)
    label_circle(ax, r200, "lime")   # not in inferno or cool, so it stays visible over both
    los_tag(ax, nlos)
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal", adjustable="datalim"); ax.set_box_aspect(1)
    ax.set_title(rf"$T$ ($|\Delta {nlos}| < 0.15\ R_{{200}}$)")
    ax.set_xlabel(rf"${n0} - {n0}_c\ [\mathrm{{ckpc}}/h]$")
    ax.set_ylabel(rf"${n1} - {n1}_c\ [\mathrm{{ckpc}}/h]$")
    return im, sc


def _plot_surfaces(ax, gas: Gas, res: ShockResult, rows: list[dict], center: np.ndarray, r200: float, L: float,
                   los: int, legend: bool):
    """Projection of all connected shock surfaces, coloured by surface id."""
    import matplotlib.pyplot as plt
    i0, i1 = (a for a in range(3) if a != los)
    n0, n1, nlos = AXIS_NAMES[i0], AXIS_NAMES[i1], AXIS_NAMES[los]
    ids = res.surface_id
    top = min(20, ids.max() + 1)
    rest = (ids >= top) & gas.inner
    ax.scatter(gas.pos[rest, i0] - center[i0], gas.pos[rest, i1] - center[i1], c="0.75", s=0.5, linewidths=0)
    cmap = plt.get_cmap("tab20")
    for s in range(top):
        m = (ids == s) & gas.inner
        ax.scatter(gas.pos[m, i0] - center[i0], gas.pos[m, i1] - center[i1], color=cmap(s % 20), s=1.5,
                   linewidths=0, label=rf"#{s} $\mathcal{{M}}\sim{rows[s]['mach_median_area']:.1f}$")
    label_circle(ax, r200, "k")
    los_tag(ax, nlos)   # upper-left; the optional legend sits lower-left, so they never collide
    ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal", adjustable="datalim"); ax.set_box_aspect(1)
    ax.set_title(rf"{ids.max() + 1} connected surfaces (largest 20 coloured)")
    ax.set_xlabel(rf"${n0} - {n0}_c\ [\mathrm{{ckpc}}/h]$")
    ax.set_ylabel(rf"${n1} - {n1}_c\ [\mathrm{{ckpc}}/h]$")
    if legend:
        ax.legend(fontsize=7, markerscale=6, ncol=2, loc="lower left")
    return ax


def make_figure(prefix: str, gas: Gas, res: ShockResult, rows: list[dict],
                center: np.ndarray, r200: float, r_sel: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_plot_style()
    # projected along z (the original view), then x and y, since a merger
    # aligned close to one axis is hard to read in that axis's own projection
    los_axes = [2, 0, 1]
    L = r_sel
    fig = plt.figure(figsize=(17, 15.5), layout="compressed")
    # three independently-compressed rows (via subfigures) rather than one
    # gridspec for the whole figure: a colourbar appended to just one row
    # (e.g. row 0's shared T/Mach bars) only shrinks *that* row's panels to
    # make room, and under a single shared gridspec that leaves it and the
    # other rows' panels out of column alignment, with a wide gap between
    # the last panel and its colourbar (matplotlib doesn't re-balance
    # sibling rows around one row's own colourbar) -- each row getting its
    # own compressed-layout resolution avoids that entirely
    fig_tm, fig_surf, fig_hist = fig.subfigures(3, 1, height_ratios=[1, 1, 0.8])

    # T's colour scale (Mach's is already fixed, 1-10) is shared across all
    # three los, found before any panel is drawn, so one T and one Mach
    # colourbar can cover all three temperature/Mach panels instead of a
    # separate pair per panel
    tm_data = [_temp_mach_data(gas, center, r200, L, los) for los in los_axes]
    vmax_t = max((np.nanmax(tm[0]) for tm in tm_data if np.isfinite(tm[0]).any()), default=1e8)
    tm_ax = fig_tm.subplots(1, 3)
    surf_ax = fig_surf.subplots(1, 3)
    ims, scs = [], []
    for col, los in enumerate(los_axes):
        Tmap, slab, i0, i1 = tm_data[col]
        im, sc = _plot_temp_mach(tm_ax[col], gas, res, center, r200, L, los, Tmap, slab, i0, i1, vmax_t)
        ims.append(im); scs.append(sc)
        _plot_surfaces(surf_ax[col], gas, res, rows, center, r200, L, los, legend=(col == 0))
    cb_t = fig_tm.colorbar(ims[-1], ax=tm_ax.tolist(), fraction=0.025, pad=0.02)
    cb_t.set_label(r"$T\ [\mathrm{K}]$")
    cb_m = fig_tm.colorbar(scs[-1], ax=tm_ax.tolist(), fraction=0.025, pad=0.08)
    cb_m.set_label(r"$\mathcal{M}$")

    # area-weighted Mach distribution and dissipation (axis-independent, spans the bottom row)
    ax = fig_hist.subplots(1, 1)
    m = res.surface_id >= 0
    bins = np.logspace(0, 2, 41)
    ax.hist(res.mach[m], bins=bins, weights=res.area[m] / KPC**2, histtype="step", lw=1.5,
            color="C0", label=r"surface area $[\mathrm{kpc}^2]$")
    ax2 = ax.twinx()
    ax2.hist(res.mach[m], bins=bins, weights=res.ediss_flux[m] * res.area[m], histtype="step",
             lw=1.5, color="C3", label=r"dissipated energy $[\mathrm{erg/s}]$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax2.set_yscale("log")
    ax.set_xlabel(r"$\mathcal{M}$")
    ax.set_ylabel(r"area per bin $[\mathrm{kpc}^2]$", color="C0")
    ax2.set_ylabel(r"dissipation per bin $[\mathrm{erg/s}]$", color="C3")
    ax.set_title("Mach distribution of surface particles")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=9)

    fig.savefig(prefix + "_overview.png", dpi=130, bbox_inches="tight")
    log(f"wrote {prefix}_overview.png")


# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("snapshot", nargs="+",
                   help="snapshot file(s); with several, --out is a directory and a time-ordered series.json is written")
    p.add_argument("-o", "--out", default="shocks",
                   help="output prefix for one snapshot, output directory for several (default: shocks)")
    p.add_argument("--center", type=float, nargs=3, metavar=("X", "Y", "Z"),
                   help="cluster centre in the snapshot's length unit (default: found automatically)")
    p.add_argument("--unit-length", type=float, default=None, metavar="CM",
                   help="the snapshot's length unit in cm/h, as GADGET's UnitLength_in_cm (default: read from "
                        "the snapshot, else 3.085678e21, i.e. 1 kpc/h)")
    p.add_argument("--unit-mass", type=float, default=None, metavar="G",
                   help="the snapshot's mass unit in g/h, as UnitMass_in_g (default: read from the snapshot, "
                        "else 1.989e43, i.e. 1e10 Msun/h)")
    p.add_argument("--unit-velocity", type=float, default=None, metavar="CM_PER_S",
                   help="the snapshot's velocity unit in cm/s, as UnitVelocity_in_cm_per_s (default: read from "
                        "the snapshot, else 1e5, i.e. 1 km/s)")
    p.add_argument("--no-track", action="store_true",
                   help="batch mode: centre every snapshot on its own potential minimum instead of "
                        "following the core of the earliest snapshot via its most-bound dark-matter particles")
    p.add_argument("--r200", type=float, default=None, metavar="R",
                   help="R200c in comoving kpc/h. Skips the spherical-"
                        "overdensity search, which reads every particle type; M200c is then "
                        "200 rho_c(z) 4/3 pi R^3. Use with --center for one snapshot")
    p.add_argument("--radius", type=float, default=3.0,
                   help="analysis radius in units of R200c (default 3)")
    p.add_argument("--radius-kpc", type=float, default=None,
                   help="analysis radius in comoving kpc/h (overrides --radius)")
    p.add_argument("--margin", type=float, default=1.15,
                   help="padding factor on the analysis radius for the neighbour stencil")
    p.add_argument("-k", "--neighbours", type=int, default=32, help="stencil size for gradients")
    p.add_argument("--min-mach", type=float, default=1.3)
    p.add_argument("--mach-from", choices=["T", "rho", "v"], default="T",
                   help="jump condition used for the Mach number (default T)")
    p.add_argument("--walk-step", type=float, default=0.5, help="walk step in kernel radii")
    p.add_argument("--max-walk", type=float, default=4.0, help="max walk in kernel radii")
    p.add_argument("--min-walk", type=float, default=1.0, help="min walk in kernel radii")
    p.add_argument("--min-compression", type=float, default=0.05,
                   help="minimum -div(v) H / c_s for a zone particle (default 0.05)")
    p.add_argument("--min-dlnt", type=float, default=0.02,
                   help="minimum |grad ln T| H for a zone particle (default 0.02)")
    p.add_argument("--thin", choices=["both", "stencil", "ray", "none"], default="both",
                   help="how to thin the shock zone to a surface (default both)")
    p.add_argument("--nms-cos", type=float, default=0.7,
                   help="cosine of the cone half-angle used for thinning")
    p.add_argument("--min-mach-v", type=float, default=1.15,
                   help="also require this Mach number from the velocity jump (0 disables)")
    p.add_argument("--min-mach-rho", type=float, default=0.0,
                   help="also require this Mach number from the density jump (0 disables)")
    p.add_argument("--link-factor", type=float, default=0.6,
                   help="link surface particles closer than this times the kernel radius")
    p.add_argument("--link-knn", type=int, default=2,
                   help="also link each surface particle to this many nearest surface particles (0 disables)")
    p.add_argument("--link-max", type=float, default=1.0,
                   help="nearest-neighbour links are only made within this times the kernel radius")
    p.add_argument("--min-normal-dot", type=float, default=0.5,
                   help="minimum n_i.n_j to link two surface particles (-1 disables)")
    p.add_argument("--max-mach-ratio", type=float, default=3.0,
                   help="linked particles must have Mach numbers within this factor (<=1 disables)")
    p.add_argument("--min-size", type=int, default=20, help="minimum particles per surface")
    p.add_argument("--nh-max", type=float, default=0.1,
                   help="exclude gas denser than this hydrogen number density [cm^-3]")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--no-snapshot-fields", action="store_true",
                   help="don't save Coordinates/Density/Temperature to *_particles.h5 to save disk space. "
                        "ParticleIDs and SnapshotIndex are always kept.")
    p.add_argument("--slim", action="store_true",
                   help="smaller *_particles.h5 (~40%% of the default size): leave out the diagnostics "
                        "GradLnT, GradLnRho and DivVelocity, and store ShockNormal and sigma_v only in the "
                        "shock zone (NaN elsewhere).")
    return p.parse_args(argv)


def run_one(args, snapshot: str, prefix: str, tracers: np.ndarray | None = None,
            want_tracers: bool = False, prev_center: np.ndarray | None = None) -> tuple[dict, np.ndarray | None]:
    """Run the finder on one snapshot, write outputs under `prefix`, and
    return a manifest entry (plus tracer IDs of the core if requested).
    With `tracers`, the centre starts from the tracers' median position
    instead of the potential minimum, so a series follows one core."""
    t0 = time.time()
    new_tracers = None
    with h5py.File(snapshot, "r") as f:
        hdr = read_header(f)
        log(f"{os.path.basename(snapshot)}: z = {hdr['Redshift']:.3f}, a = {hdr['Time']:.4f}, h = {hdr['HubbleParam']}")
        if comoving_integration(f) is False:
            raise SystemExit(f"{snapshot} is from a non-cosmological run (ComovingIntegrationOn = 0); volna "
                             f"needs comoving coordinates and a scale factor")
        units = snapshot_units(f, args.unit_length, args.unit_mass, args.unit_velocity, warn=log)
        log(f"snapshot units: {units.describe()}"
            + ("" if units.is_identity else f"; converting to comoving kpc/h, 1e10 Msun/h, km/s (x {units.length:.6g}, "
                                            f"{units.mass:.6g}, {units.velocity:.6g})"))
        if args.center:
            center = np.asarray(args.center, dtype=np.float64) * units.length
        elif tracers is not None:
            start = tracer_center(f, tracers, units=units)
            if start is None and prev_center is not None:
                log("tracers not usable in this snapshot (different run?); starting from the previous centre")
                start = prev_center
            elif start is None:
                log("tracers not found in this snapshot; falling back to the potential minimum")
            center = find_center(f, start, units=units)
            log(f"centre (tracked core) = {center} ckpc/h")
        else:
            center = find_center(f, units=units)
            log(f"centre = {center} ckpc/h")
        if want_tracers:
            new_tracers = select_tracers(f, center, units=units)
        if args.r200:
            r200 = float(args.r200)
            rho_c = critical_density_at_a(hdr["Time"], hdr["Omega0"], hdr["OmegaLambda"])
            m200 = float(200.0 * rho_c * 4.0 / 3.0 * np.pi * r200 ** 3)
            log(f"R200c = {r200:.1f} ckpc/h (given), M200c = {m200 * 1e10 / hdr['HubbleParam']:.3e} Msun")
        else:
            r200, m200 = find_r200(f, center, hdr, units=units)
            log(f"R200c = {r200:.1f} ckpc/h, M200c = {m200 * 1e10 / hdr['HubbleParam']:.3e} Msun")
        r_sel = args.radius_kpc if args.radius_kpc else args.radius * r200
        gas = load_gas(f, center, r_sel, r_sel * args.margin, args.nh_max, units=units)
    log(f"loaded {len(gas.T):,} gas particles within {r_sel * args.margin:.0f} ckpc/h "
        f"({gas.inner.sum():,} inside {r_sel:.0f}); {gas.excluded.sum():,} excluded (SF/wind/ISM)")

    res = find_shocks(gas, k=args.neighbours, min_mach=args.min_mach, mach_from=args.mach_from,
                      min_compression=args.min_compression, min_dlnT=args.min_dlnt,
                      walk_step=args.walk_step, max_walk=args.max_walk, min_walk=args.min_walk,
                      thin=args.thin, nms_cos=args.nms_cos,
                      min_mach_v=args.min_mach_v, min_mach_rho=args.min_mach_rho,
                      link_factor=args.link_factor, link_knn=args.link_knn, link_max=args.link_max,
                      min_normal_dot=args.min_normal_dot,
                      max_mach_ratio=args.max_mach_ratio, min_size=args.min_size)
    rows = surface_table(gas, res, center, r200)
    mean_abs_n = propagation_direction(gas, res)
    if np.isfinite(mean_abs_n).all():
        for row in rows:
            row["mean_abs_nx"], row["mean_abs_ny"], row["mean_abs_nz"] = (float(v) for v in mean_abs_n)
        log(f"fronts propagate mostly along {AXIS_NAMES[int(np.argmax(mean_abs_n))]} (dissipation-weighted mean "
            f"|n| = {np.round(mean_abs_n, 2)}); {AXIS_NAMES[int(np.argmin(mean_abs_n))]}-axis line of sight shows "
            f"them most edge-on")
    write_outputs(prefix, gas, res, rows, center, r200, m200, args, hdr, mean_abs_normal=mean_abs_n,
                 snapshot_path=snapshot, save_snapshot_fields=not args.no_snapshot_fields, slim=args.slim,
                 units=units)
    if not args.no_plot:
        make_figure(prefix, gas, res, rows, center, r200, r_sel)

    m = res.surface_id >= 0
    log(f"summary: {len(rows)} surfaces, {m.sum():,} surface particles, "
        f"total area {res.area[m].sum() / KPC**2:.3e} kpc^2, "
        f"total dissipation {np.sum(res.ediss_flux[m] * res.area[m]):.3e} erg/s")
    print("\nLargest surfaces:")
    print(f"{'id':>4} {'N':>7} {'area[kpc2]':>11} {'M_med':>6} {'M_max':>6} "
          f"{'r/R200':>7} {'radial':>7} {'E_diss[erg/s]':>13}")
    for r in rows[:15]:
        print(f"{r['surface_id']:>4} {r['n_particles']:>7} {r['area_kpc2']:>11.3e} "
              f"{r['mach_median_area']:>6.2f} {r['mach_max']:>6.1f} {r['r_centroid_r200']:>7.2f} "
              f"{r['radial_orientation']:>+7.2f} {r['ediss_erg_s']:>13.3e}")
    log(f"done in {time.time() - t0:.1f} s\n")
    entry = {"snapshot": os.path.abspath(snapshot), "particles": os.path.abspath(prefix + "_particles.h5"),
             "surfaces": os.path.abspath(prefix + "_surfaces.csv"), "time": float(hdr["Time"]),
             "redshift": float(hdr["Redshift"]), "center": [float(c) for c in center],
             "r200_kpch": r200, "m200_1e10msunh": m200, "n_surfaces": len(rows)}
    return entry, new_tracers


def main(argv=None):
    args = parse_args(argv)
    if args.r200 and len(args.snapshot) > 1:
        raise SystemExit("--r200 applies to one snapshot; run snapshots separately")
    if len(args.snapshot) == 1:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        run_one(args, args.snapshot[0], args.out)
        return
    # batch mode: --out is a directory, one prefix per snapshot, plus a time-ordered manifest.
    # Snapshots are processed in time order so that one core can be tracked through the series.
    os.makedirs(args.out, exist_ok=True)
    times = []
    for snap in args.snapshot:
        with h5py.File(snap, "r") as f:
            times.append(float(f["Header"].attrs["Time"]))
    order = np.argsort(times)
    entries = []
    tracers = None
    track = not args.no_track and not args.center
    for k, i in enumerate(order):
        snap = args.snapshot[i]
        prefix = os.path.join(args.out, os.path.splitext(os.path.basename(snap))[0])
        prev_center = np.asarray(entries[-1]["center"]) if entries else None
        entry, new_tracers = run_one(args, snap, prefix, tracers=tracers, want_tracers=track and k == 0,
                                     prev_center=prev_center)
        if new_tracers is not None:
            tracers = new_tracers
            log(f"tracking the core with {len(tracers)} most-bound dark-matter particles from {os.path.basename(snap)}")
        entries.append(entry)
    entries.sort(key=lambda e: e["time"])
    manifest = os.path.join(args.out, "series.json")
    with open(manifest, "w") as fh:
        json.dump({"frames": entries}, fh, indent=2)
    log(f"wrote {manifest} ({len(entries)} snapshots, a = {entries[0]['time']:.4f} .. {entries[-1]['time']:.4f})")


if __name__ == "__main__":
    main()
