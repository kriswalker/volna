import h5py
import numpy as np

from . import ioshocks
from .ioshocks import _read_selected
from .units import SnapshotUnits
from .utils import critical_density_at_a

# Every function here takes the snapshot's `units` (default: the GADGET/GIZMO
# defaults) and works in volna's units: centres, radii and masses are comoving
# kpc/h and 1e10 Msun/h, whatever the snapshot used.
#
# Datasets are read in blocks of ioshocks.READ_BLOCK rows, and only the
# particles a function needs are kept, so memory does not grow with the size
# of the snapshot.

# shrinking-sphere centring: starting radius (ckpc/h), shrink factor per step, steps
SHRINK_R0, SHRINK_FACTOR, SHRINK_STEPS = 500.0, 0.7, 12


def _blocks(n: int):
    step = ioshocks.READ_BLOCK
    for i0 in range(0, n, step):
        yield i0, min(i0 + step, n)


def _block_coords(dset: h5py.Dataset, i0: int, i1: int, units: SnapshotUnits | None) -> np.ndarray:
    pos = dset[i0:i1].astype(np.float64)
    return pos * units.length if units is not None and units.length != 1.0 else pos


def _coords_within(f: h5py.File, key: str, center: np.ndarray, radius: float,
                   units: SnapshotUnits | None, cube: bool = False):
    """Coordinates of the particles closer than `radius` to `center` (or, with
    cube=True, inside the cube of half-side `radius`), in file order, and the
    mask over the whole dataset that selects them."""
    dset = f[key]
    n = dset.shape[0]
    mask = np.zeros(n, dtype=bool)
    parts = []
    for i0, i1 in _blocks(n):
        p = _block_coords(dset, i0, i1, units)
        d = np.abs(p - center).max(axis=1) if cube else np.linalg.norm(p - center, axis=1)
        m = d < radius
        mask[i0:i1] = m
        parts.append(p[m])
    pos = np.concatenate(parts) if parts else np.empty((0, 3))
    return pos, mask


def _deepest_gas_particle(f: h5py.File, units: SnapshotUnits | None) -> np.ndarray:
    """Position of the gas particle with the lowest potential (the first one,
    if several share it)."""
    dpot = f["PartType0/Potential"]
    best, ibest = np.inf, 0
    for i0, i1 in _blocks(dpot.shape[0]):
        pot = dpot[i0:i1]
        j = int(np.argmin(pot))
        if pot[j] < best:
            best, ibest = pot[j], i0 + j
    return _block_coords(f["PartType0/Coordinates"], ibest, ibest + 1, units)[0]


def find_center(f: h5py.File, start: np.ndarray | None = None,
                units: SnapshotUnits | None = None) -> np.ndarray:
    """Cluster centre: the gas particle with the deepest potential (or the
    given starting point), refined by a shrinking-sphere centroid over gas +
    dark matter."""
    if start is None:
        c = _deepest_gas_particle(f, units)
    else:
        c = np.asarray(start, dtype=np.float64)
    # Each step moves the centre by less than that step's radius, so every
    # sphere lies within SHRINK_R0 / (1 - SHRINK_FACTOR) of the start; only
    # the particles there are kept.
    reach = SHRINK_R0 / (1.0 - SHRINK_FACTOR) * (1.0 + 1e-9)
    pos_gas, _ = _coords_within(f, "PartType0/Coordinates", c, reach, units)
    pos_dm, _ = _coords_within(f, "PartType1/Coordinates", c, reach, units)
    allpos = np.vstack([pos_gas, pos_dm])
    del pos_gas, pos_dm
    R = SHRINK_R0
    for _ in range(SHRINK_STEPS):
        d = np.linalg.norm(allpos - c, axis=1)
        sel = d < R
        if sel.sum() < 100:
            break
        c = allpos[sel].mean(axis=0)
        R *= SHRINK_FACTOR
    return c


def select_tracers(f: h5py.File, center: np.ndarray, radius: float = 300.0, n: int = 2000,
                   units: SnapshotUnits | None = None) -> np.ndarray:
    """IDs of the n most bound dark-matter particles within `radius` of the
    centre.  Dark-matter IDs persist across snapshots, so these follow one
    core through a merger where the potential minimum may flip between cores."""
    _, near_mask = _coords_within(f, "PartType1/Coordinates", center, radius, units)
    near = np.where(near_mask)[0]
    pot = _read_selected(f["PartType1/Potential"], near_mask)
    pick = near[np.argsort(pot)[:n]]
    pick_mask = np.zeros_like(near_mask)
    pick_mask[pick] = True
    ids = _read_selected(f["PartType1/ParticleIDs"], pick_mask)   # in file order
    return ids[np.searchsorted(np.sort(pick), pick)]               # in order of potential


def tracer_center(f: h5py.File, tracer_ids: np.ndarray,
                  units: SnapshotUnits | None = None) -> np.ndarray | None:
    """Median position of the tracer particles in this snapshot, or None when
    fewer than half of them are present or they have dispersed (which happens
    when a snapshot comes from a different run of the region and its
    high-resolution particle IDs are not comparable)."""
    dids = f["PartType1/ParticleIDs"]
    mask = np.zeros(dids.shape[0], dtype=bool)
    for i0, i1 in _blocks(dids.shape[0]):
        mask[i0:i1] = np.isin(dids[i0:i1], tracer_ids)
    if mask.sum() < 0.5 * len(tracer_ids):
        return None
    tracer_pos = _read_selected(f["PartType1/Coordinates"], mask).astype(np.float64)
    if units is not None and units.length != 1.0:
        tracer_pos = tracer_pos * units.length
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
        pos, box = _coords_within(f, f"{key}/Coordinates", center, rmax, units, cube=True)  # cheap box pre-cut
        m = (_read_selected(f[f"{key}/Masses"], box) if "Masses" in f[key]
             else np.full(len(pos), hdr["MassTable"][pt]))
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