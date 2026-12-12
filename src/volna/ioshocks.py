import csv
import os
from importlib.metadata import PackageNotFoundError, version

import h5py
import numpy as np

from .dclasses import Gas, ShockResult
from .units import GAMMA, K_B, KPC, M_P, UNIT_LENGTH_CM, UNIT_MASS_G, UNIT_VEL_CMS, SnapshotUnits
from .utils import log


# --slim layout (see write_outputs)
SLIM_FORMAT = 1
SLIM_DROPPED = ("GradLnT", "GradLnRho", "DivVelocity")
SLIM_ZONE_ONLY = ("ShockNormal", "sigma_v")


def volna_version() -> str:
    """The installed volna's version, or 'unknown' when running from a source tree that was never installed."""
    try:
        return version("volna")
    except PackageNotFoundError:
        return "unknown"


def read_header(f: h5py.File) -> dict:
    return {k: v for k, v in f["Header"].attrs.items()}

# Rows per block when reading gas datasets. Gas inside the analysis sphere is
# scattered through the file, so every block is read anyway, but reading in
# blocks keeps memory at (block + selected rows) instead of whole datasets.
READ_BLOCK = 1 << 20


def _read_selected(dset, sel: np.ndarray, ncols: int | None = None) -> np.ndarray:
    """dset[sel] (first `ncols` columns only, if given), read block by block."""
    n = dset.shape[0]
    parts = []
    for i0 in range(0, n, READ_BLOCK):
        i1 = min(i0 + READ_BLOCK, n)
        m = sel[i0:i1]
        if not m.any():
            continue
        blk = dset[i0:i1] if ncols is None else dset[i0:i1, :ncols]
        parts.append(blk[m])
    if parts:
        return np.concatenate(parts)
    shape = (0,) + dset.shape[1:] if ncols is None else (0, ncols)
    return np.empty(shape, dtype=dset.dtype)


def load_gas(f: h5py.File, center: np.ndarray, r_inner: float, r_outer: float,
             nh_max: float, units: SnapshotUnits | None = None) -> Gas:
    """Gas within r_outer of `center`. `center` and the radii are in volna's
    units (comoving kpc/h); every field is converted from the snapshot's
    `units` (default: the GADGET/GIZMO defaults) to volna's units."""
    units = units or SnapshotUnits()
    hdr = read_header(f)
    a, h = float(hdr["Time"]), float(hdr["HubbleParam"])
    g = f["PartType0"]
    dpos = g["Coordinates"]
    n_gas_total = dpos.shape[0]   # in this snapshot file, for sizing SnapshotIndex's dtype at write time
    sel = np.zeros(n_gas_total, dtype=bool)
    pos_parts, r_parts = [], []
    for i0 in range(0, n_gas_total, READ_BLOCK):
        p = dpos[i0:i0 + READ_BLOCK].astype(np.float64) * units.length
        rb = np.linalg.norm(p - center, axis=1)
        m = rb < r_outer
        sel[i0:i0 + READ_BLOCK] = m
        pos_parts.append(p[m])
        r_parts.append(rb[m])
    idx = np.where(sel)[0]
    pos = np.concatenate(pos_parts).astype(np.float64)
    r = np.concatenate(r_parts)
    del pos_parts, r_parts

    def rd(name, default=None, ncols=None):
        if name in g:
            return _read_selected(g[name], sel, ncols)
        return default

    vel = rd("Velocities").astype(np.float64) * (units.velocity * np.sqrt(a))   # -> peculiar km/s
    rho = rd("Density").astype(np.float64) * units.density
    u = rd("InternalEnergy").astype(np.float64) * units.energy
    hsml = rd("SmoothingLength").astype(np.float64) * units.length
    mass = rd("Masses").astype(np.float64) * units.mass
    ids = rd("ParticleIDs")
    ne = rd("ElectronAbundance", np.full(len(u), 1.158)).astype(np.float64)
    dmet = g["Metallicity"] if "Metallicity" in g else None
    if dmet is not None and dmet.ndim == 2 and dmet.shape[1] > 1:
        met = rd("Metallicity", ncols=2)        # only total Z and He are used
        Z = met[:, 0].astype(np.float64)
        Y = met[:, 1].astype(np.float64)
    else:
        Z = np.zeros(len(u))
        Y = np.full(len(u), 0.24)
    X = np.clip(1.0 - Y - Z, 0.5, 1.0)
    mu = 1.0 / (X * (1.0 + ne) + Y / 4.0 + Z / 16.0)
    T = (GAMMA - 1.0) * u * UNIT_VEL_CMS**2 * mu * M_P / K_B
    rho_cgs = rho * UNIT_MASS_G * h**2 / (UNIT_LENGTH_CM**3 * a**3)
    nH = X * rho_cgs / M_P

    excluded = np.zeros(len(u), dtype=bool)
    sfr = rd("StarFormationRate")
    if sfr is not None:
        excluded |= sfr > 0
    dt = rd("DelayTime")
    if dt is not None:
        excluded |= dt > 0
    excluded |= nH > nh_max

    return Gas(pos=pos, vel=vel, rho=rho, u=u, hsml=hsml, mass=mass, T=T, mu=mu,
               nH=nH, ids=ids, excluded=excluded, r=r, inner=r < r_inner, a=a, h=h,
               extra={"rho_cgs": rho_cgs, "snap_index": idx, "n_gas_total": n_gas_total})


def write_outputs(prefix: str, gas: Gas, res: ShockResult, rows: list[dict],
                  center: np.ndarray, r200: float, m200: float, args, hdr: dict | None = None,
                  mean_abs_normal: np.ndarray | None = None, snapshot_path: str | None = None,
                  save_snapshot_fields: bool = True, slim: bool = False,
                  units: SnapshotUnits | None = None) -> None:
    """mean_abs_normal: dissipation-weighted mean |shock normal| per axis
    (see shock_finder.propagation_direction).

    save_snapshot_fields (--no-snapshot-fields turns this off): whether to
    write Coordinates/Density/Temperature. Those three are either snapshot
    values converted to volna's units (Coordinates, Density) or --
    Temperature -- cheaply recomputed from
    InternalEnergy/ElectronAbundance/Metallicity, so
    dropping them shrinks the file substantially without losing anything;
    ParticleIDs and SnapshotIndex are always kept to allow correct indexing
    of the snapshot at snapshot_path.

    slim (--slim): leave out the derivative fields GradLnT, GradLnRho and
    DivVelocity, and store ShockNormal and sigma_v only in the shock zone
    (NaN elsewhere). Every row is still written, in the same order. The file
    gets the attributes slim_format, slim_dropped and slim_zone_only.

    units: the snapshot's units, recorded as snapshot_unit_* attributes so
    that the omitted fields can be re-read from the snapshot and converted
    the same way. Everything in the file is in volna's units (comoving
    kpc/h, 1e10 Msun/h, km/s), whatever the snapshot used."""
    keep = gas.inner
    n_gas_total = gas.extra["n_gas_total"]
    idx_dtype = np.uint32 if n_gas_total <= np.iinfo(np.uint32).max else np.uint64
    with h5py.File(prefix + "_particles.h5", "w") as f:
        f.attrs["volna_version"] = volna_version()
        f.attrs["center"] = center
        f.attrs["r200_kpch"] = r200
        f.attrs["m200_1e10msunh"] = m200
        f.attrs["scale_factor"] = gas.a
        f.attrs["hubble_param"] = gas.h
        if snapshot_path is not None:
            f.attrs["snapshot_path"] = os.path.abspath(snapshot_path)
        if mean_abs_normal is not None and np.isfinite(mean_abs_normal).all():
            f.attrs["mean_abs_normal"] = np.asarray(mean_abs_normal, dtype=np.float64)
        units = units or SnapshotUnits()
        f.attrs.update(units.to_attrs())     # the snapshot's units; everything here is in volna's
        if hdr is not None:
            for key in ("Omega0", "OmegaLambda", "Redshift", "BoxSize"):
                if key in hdr:
                    f.attrs[key] = float(hdr[key]) * (units.length if key == "BoxSize" else 1.0)
        for kk, vv in vars(args).items():
            if vv is not None:
                f.attrs[f"arg_{kk}"] = vv

        def cds(name, data):
            # shuffle reorders bytes by significance across elements before deflate,
            # which noticeably helps gzip on both regular floats and the NaN-heavy
            # (mach, T_pre, ...) fields -- free, no schema change
            f.create_dataset(name, data=data, compression="gzip", compression_opts=4, shuffle=True)

        zone = res.zone[keep]
        if slim:
            f.attrs["slim_format"] = SLIM_FORMAT
            f.attrs["slim_dropped"] = list(SLIM_DROPPED)
            f.attrs["slim_zone_only"] = list(SLIM_ZONE_ONLY)

        def zone_only(name, a):
            if slim and name in SLIM_ZONE_ONLY:
                a = a.copy()
                a[~zone] = np.nan
            return a

        cds("ParticleIDs", gas.ids[keep])
        cds("SnapshotIndex", gas.extra["snap_index"][keep].astype(idx_dtype))
        if save_snapshot_fields:
            cds("Coordinates", gas.pos[keep].astype(np.float32))
            cds("Temperature", gas.T[keep].astype(np.float32))
            cds("Density", gas.rho[keep].astype(np.float32))
        cds("Radius", gas.r[keep].astype(np.float32))
        cds("InShockZone", res.zone[keep])
        cds("Shocked", res.shocked[keep])
        cds("OnSurface", res.surface[keep])
        cds("SurfaceID", res.surface_id[keep].astype(np.int32))
        cds("ShockNormal", zone_only("ShockNormal", res.normal[keep].astype(np.float32)))
        if not slim:
            cds("DivVelocity", res.divv[keep].astype(np.float32))
            cds("GradLnT", res.grad_lnT[keep].astype(np.float32))
            cds("GradLnRho", res.grad_lnrho[keep].astype(np.float32))
        for name in ["mach", "mach_T", "mach_rho", "mach_v", "T_pre", "T_post",
                     "rho_pre", "rho_post", "cs_pre", "vn_pre", "walk_pre", "walk_post",
                     "ediss_flux"]:
            cds(name, getattr(res, name)[keep].astype(np.float32))
        cds("v_pre", res.v_pre[keep].astype(np.float32))
        cds("sigma_v", zone_only("sigma_v", res.sigma_v[keep].astype(np.float32)))
        cds("area_kpc2", (res.area[keep] / KPC**2).astype(np.float32))
        # erg/s, ediss_flux (erg/s/cm^2) * area (cm^2): area alone can be ~1e40+ for a
        # kpc-scale cell, so this routinely exceeds float32's ~3.4e38 range -- float64
        cds("ediss_erg_s", res.ediss_flux[keep] * res.area[keep])
    with open(prefix + "_surfaces.csv", "w", newline="") as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    log(f"wrote {prefix}_particles.h5 and {prefix}_surfaces.csv")
