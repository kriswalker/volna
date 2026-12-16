import h5py
import numpy as np
import pytest

from volna import halo
from volna import ioshocks as io
from volna.units import SnapshotUnits
from volna.utils import critical_density_at_a

from test_units import _snapshot

UNITS = SnapshotUnits(length_cm=3.085678e24, mass_g=1.989e43, velocity_cms=1e5, source={})  # Mpc/h lengths


def _whole_array_find_center(f, start, units):
    """find_center as it was before block reading: every coordinate in memory."""
    L = units.length
    pos_gas = f["PartType0/Coordinates"][:].astype(np.float64) * L
    c = pos_gas[np.argmin(f["PartType0/Potential"][:])] if start is None else np.asarray(start, float)
    allpos = np.vstack([pos_gas, f["PartType1/Coordinates"][:].astype(np.float64) * L])
    R = 500.0
    for _ in range(12):
        sel = np.linalg.norm(allpos - c, axis=1) < R
        if sel.sum() < 100:
            break
        c = allpos[sel].mean(axis=0)
        R *= 0.7
    return c


def _all(f, units):
    c = halo.find_center(f, units=units)
    ids = halo.select_tracers(f, c, units=units)
    return (c, halo.find_center(f, start=c + 300.0, units=units), ids,
            halo.tracer_center(f, ids, units=units),
            halo.find_r200(f, c, dict(f["Header"].attrs), units=units))


@pytest.mark.parametrize("block", [997, 1 << 20])
def test_halo_matches_whole_array_reading(tmp_path, monkeypatch, block):
    p = tmp_path / "s.hdf5"
    _snapshot(p, length=1000.0, n=6000)
    monkeypatch.setattr(io, "READ_BLOCK", block)
    with h5py.File(p) as f:
        c, c_start, ids, c_tr, (r200, m200) = _all(f, UNITS)
        assert np.array_equal(c, _whole_array_find_center(f, None, UNITS))
        assert np.array_equal(c_start, _whole_array_find_center(f, c + 300.0, UNITS))

        pos1 = f["PartType1/Coordinates"][:].astype(np.float64) * UNITS.length
        near = np.where(np.linalg.norm(pos1 - c, axis=1) < 300.0)[0]
        pick = near[np.argsort(f["PartType1/Potential"][:][near])[:2000]]
        assert np.array_equal(ids, f["PartType1/ParticleIDs"][:][pick])
        assert np.array_equal(c_tr, np.median(pos1[np.isin(f["PartType1/ParticleIDs"][:], ids)], axis=0))

        hdr = dict(f["Header"].attrs)
        rs, ms = [], []
        for pt in (0, 1):
            pos = f[f"PartType{pt}/Coordinates"][:].astype(np.float64) * UNITS.length
            box = np.abs(pos - c).max(axis=1) < 20000.0
            rs.append(np.linalg.norm(pos[box] - c, axis=1))
            ms.append(f[f"PartType{pt}/Masses"][:][box].astype(np.float64) * UNITS.mass)
        r, m = np.concatenate(rs), np.concatenate(ms)
        o = np.argsort(r)
        r, m = r[o], np.cumsum(m[o])
        rho_c = critical_density_at_a(hdr["Time"], hdr["Omega0"], hdr["OmegaLambda"])
        i = np.where(m / (4 / 3 * np.pi * np.maximum(r, 1e-3) ** 3) > 200 * rho_c)[0][-1]
        assert (r200, m200) == (float(r[i]), float(m[i]))
