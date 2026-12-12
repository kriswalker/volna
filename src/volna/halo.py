import h5py
import numpy as np

from .units import SnapshotUnits
from .utils import critical_density_at_a

# Every function here takes the snapshot's `units` (default: the GADGET/GIZMO
# defaults) and works in volna's units: centres, radii and masses are comoving
# kpc/h and 1e10 Msun/h, whatever the snapshot used.


def _coords(f: h5py.File, key: str, units: SnapshotUnits | None) -> np.ndarray:
    pos = f[key][:].astype(np.float64)
    return pos * units.length if units is not None and units.length != 1.0 else pos

def find_center(f: h5py.File, start: np.ndarray | None = None,
                units: SnapshotUnits | None = None) -> np.ndarray:
    """Cluster centre: the gas particle with the deepest potential (or the
    given starting point), refined by a shrinking-sphere centroid over gas +
    dark matter."""
    pos_gas = _coords(f, "PartType0/Coordinates", units)
    if start is None:
        pot = f["PartType0/Potential"][:]
        c = pos_gas[np.argmin(pot)].astype(np.float64)
    else:
        c = np.asarray(start, dtype=np.float64)
    pos_dm = _coords(f, "PartType1/Coordinates", units)
    allpos = np.vstack([pos_gas, pos_dm])
    del pos_gas, pos_dm
    R = 500.0
    for _ in range(12):
        d = np.linalg.norm(allpos - c, axis=1)
        sel = d < R
        if sel.sum() < 100:
            break
        c = allpos[sel].mean(axis=0)
        R *= 0.7
    return c


def select_tracers(f: h5py.File, center: np.ndarray, radius: float = 300.0, n: int = 2000,
                   units: SnapshotUnits | None = None) -> np.ndarray:
    """IDs of the n most bound dark-matter particles within `radius` of the
    centre.  Dark-matter IDs persist across snapshots, so these follow one
    core through a merger where the potential minimum may flip between cores."""
    pos = _coords(f, "PartType1/Coordinates", units)
    d = np.linalg.norm(pos - center, axis=1)
    near = np.where(d < radius)[0]
    pot = f["PartType1/Potential"][:][near]
    pick = near[np.argsort(pot)[:n]]
    return f["PartType1/ParticleIDs"][:][pick]


def tracer_center(f: h5py.File, tracer_ids: np.ndarray,
                  units: SnapshotUnits | None = None) -> np.ndarray | None:
    """Median position of the tracer particles in this snapshot, or None when
    fewer than half of them are present or they have dispersed (which happens
    when a snapshot comes from a different run of the region and its
    high-resolution particle IDs are not comparable)."""
    ids = f["PartType1/ParticleIDs"][:]
    mask = np.isin(ids, tracer_ids)
    if mask.sum() < 0.5 * len(tracer_ids):
        return None
    tracer_pos = _coords(f, "PartType1/Coordinates", units)[mask]
    c = np.median(tracer_pos, axis=0)
    if np.median(np.linalg.norm(tracer_pos - c, axis=1)) > 500.0:
        return None
    return c


def find_r200(f: h5py.File, center: np.ndarray, hdr: dict, rmax: float = 20000.0,
              units: SnapshotUnits | None = None):
    """Spherical-overdensity R200c and M200c using every particle species."""
    rho_c = critical_density_at_a(hdr["Time"], hdr["Omega0"], hdr["OmegaLambda"])
    rs, ms = [], []
    for pt in range(6):
        key = f"PartType{pt}"
        if key not in f or "Coordinates" not in f[key]:
            continue
        pos = _coords(f, f"{key}/Coordinates", units)
        box = np.abs(pos - center).max(axis=1) < rmax     # cheap box pre-cut
        pos = pos[box]
        m = f[f"{key}/Masses"][:][box] if "Masses" in f[key] else np.full(box.sum(), hdr["MassTable"][pt])
        rs.append(np.linalg.norm(pos - center, axis=1))
        ms.append(m.astype(np.float64) * (units.mass if units is not None else 1.0))
    r = np.concatenate(rs)
    m = np.concatenate(ms)
    o = np.argsort(r)
    r, m = r[o], np.cumsum(m[o])
    mean_rho = m / (4.0 / 3.0 * np.pi * np.maximum(r, 1e-3) ** 3)
    above = np.where(mean_rho > 200.0 * rho_c)[0]
    if len(above) == 0:
        raise RuntimeError("could not find R200; check the centre")
    i = above[-1]
    return float(r[i]), float(m[i])