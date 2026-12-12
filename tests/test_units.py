"""The snapshot's units: where they are read from, explicit values, and that a
snapshot written in other units gives the same results once converted."""

import h5py
import numpy as np
import pytest

from volna import halo
from volna import ioshocks as io
from volna.units import KPC, MSUN, SnapshotUnits, comoving_integration, snapshot_units
from volna.utils import fetch_gas_fields

MPC = 1.0e3 * KPC


def _snapshot(path, length=1.0, mass=1.0, velocity=1.0, unit_attrs=None, n=4000, seed=3):
    """A small comoving snapshot: gas and dark matter in a 1000 kpc/h box with a
    dense clump at (500, 500, 500) kpc/h, written in a length unit of `length`
    kpc/h, a mass unit of `mass` x 1e10 Msun/h and a velocity unit of
    `velocity` km/s. `unit_attrs` = {group: {name: value}} adds unit attributes."""
    rng = np.random.default_rng(seed)
    pos = np.vstack([rng.uniform(0, 1000, (n, 3)), rng.normal(500, 40, (n, 3))])
    with h5py.File(path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs.update({"Time": 0.8, "HubbleParam": 0.7, "Redshift": 0.25, "Omega0": 0.3,
                          "OmegaLambda": 0.7, "MassTable": np.zeros(6)})
        for grp, attrs in (unit_attrs or {}).items():
            (f[grp] if grp in f else f.create_group(grp)).attrs.update(attrs)
        for pt in (0, 1):
            g = f.create_group(f"PartType{pt}")
            m = len(pos)
            g["Coordinates"] = (pos / length).astype(np.float32)
            g["Masses"] = np.full(m, 0.05 / mass, dtype=np.float32)
            g["ParticleIDs"] = np.arange(m, dtype=np.uint32) + pt * m
            g["Potential"] = -np.exp(-np.linalg.norm(pos - 500, axis=1) / 50).astype(np.float32)
        g = f["PartType0"]
        g["Velocities"] = (rng.normal(0, 300, (len(pos), 3)) / velocity).astype(np.float32)
        g["Density"] = (rng.uniform(1e-7, 1e-5, len(pos)) * length**3 / mass).astype(np.float32)
        g["InternalEnergy"] = (rng.uniform(1e4, 1e6, len(pos)) / velocity**2).astype(np.float32)
        g["SmoothingLength"] = (rng.uniform(5, 50, len(pos)) / length).astype(np.float32)
        g["ElectronAbundance"] = rng.uniform(1.1, 1.2, len(pos)).astype(np.float32)


GADGET4_DEFAULT = {"UnitLength_in_cm": KPC, "UnitMass_in_g": 1e10 * MSUN, "UnitVelocity_in_cm_per_s": 1e5}


def test_units_read_from_each_place(tmp_path):
    p = tmp_path / "s.hdf5"
    _snapshot(p, unit_attrs={"Header": {"UnitLength_In_CGS": MPC}})            # GIZMO spelling
    with h5py.File(p) as f:
        u = snapshot_units(f)
    assert u.length_cm == MPC and u.source["length"] == "Header/UnitLength_In_CGS"
    assert u.source["mass"] == "default" and np.isclose(u.length, 1000.0)

    _snapshot(p, unit_attrs={"Parameters": {"UnitMass_in_g": 1.989e42, "ComovingIntegrationOn": 1}})
    with h5py.File(p) as f:
        u = snapshot_units(f)
        assert comoving_integration(f) is True
    assert u.mass_g == 1.989e42 and u.source["mass"] == "Parameters/UnitMass_in_g"

    _snapshot(p)
    with h5py.File(p, "a") as f:
        f["PartType0/Velocities"].attrs["to_cgs"] = 1.0e6
        u = snapshot_units(f)
        assert comoving_integration(f) is None
    assert u.velocity_cms == 1.0e6 and u.source["velocity"] == "PartType0/Velocities.to_cgs"


def test_explicit_units_and_warnings(tmp_path):
    p = tmp_path / "s.hdf5"
    _snapshot(p, unit_attrs={"Header": {"UnitLength_in_cm": MPC}})
    msgs = []
    with h5py.File(p) as f:
        u = snapshot_units(f, length_cm=KPC, mass_g=2e43, warn=msgs.append)
    assert u.length_cm == KPC and u.mass_g == 2e43 and u.source["length"] == u.source["mass"] == "option"
    assert any("records" in m and "length" in m for m in msgs)       # option disagrees with the snapshot
    assert any("velocity unit" in m and "--unit-velocity" in m for m in msgs)   # only velocity left to default
    with h5py.File(p) as f, pytest.raises(ValueError):
        snapshot_units(f, velocity_cms=-1.0)


def test_attrs_roundtrip():
    u = SnapshotUnits(MPC, 1.989e42, 1e5, source={"length": "option", "mass": "x", "velocity": "default"})
    back = SnapshotUnits.from_attrs(u.to_attrs())
    assert (back.length_cm, back.mass_g, back.velocity_cms) == (MPC, 1.989e42, 1e5)
    assert SnapshotUnits.from_attrs({}) == SnapshotUnits()          # old particles files: defaults


@pytest.mark.parametrize("how", ["attrs", "option"])
def test_other_units_give_the_same_results(tmp_path, how):
    """The same snapshot written in kpc/h, 1e10 Msun/h, km/s and in Mpc/h,
    1e8 Msun/h, 10 km/s: centre, R200c, M200c and every gas field agree."""
    ref, other = tmp_path / "kpc.hdf5", tmp_path / "mpc.hdf5"
    _snapshot(ref, unit_attrs={"Parameters": GADGET4_DEFAULT})
    attrs = {"Header": {"UnitLength_in_cm": MPC, "UnitMass_in_g": 1e8 * MSUN, "UnitVelocity_in_cm_per_s": 1e6}}
    _snapshot(other, length=1000.0, mass=0.01, velocity=10.0, unit_attrs=attrs if how == "attrs" else None)
    out = []
    for p in (ref, other):
        with h5py.File(p) as f:
            u = (snapshot_units(f) if how == "attrs" or p == ref
                 else snapshot_units(f, length_cm=MPC, mass_g=1e8 * MSUN, velocity_cms=1e6))
            c = halo.find_center(f, units=u)
            r200, m200 = halo.find_r200(f, c, io.read_header(f), units=u)
            gas = io.load_gas(f, c, 0.8 * r200, r200, nh_max=1e30, units=u)
            ids = halo.select_tracers(f, c, units=u)
            tc = halo.tracer_center(f, ids, units=u)
        out.append((c, r200, m200, gas, ids, tc))
    (c0, r0, m0, g0, i0, t0), (c1, r1, m1, g1, i1, t1) = out
    assert np.allclose(c0, c1, rtol=1e-5) and np.allclose(t0, t1, rtol=1e-5)
    assert np.isclose(r0, r1, rtol=1e-5) and np.isclose(m0, m1, rtol=1e-5)
    assert 50 < r0 < 1000 and np.array_equal(i0, i1)
    assert np.array_equal(g0.ids, g1.ids) and len(g0.ids) > 100
    for k in ("pos", "vel", "rho", "u", "hsml", "mass", "T", "nH", "r"):
        assert np.allclose(getattr(g0, k), getattr(g1, k), rtol=1e-5), k


def test_fetch_gas_fields_converts(tmp_path):
    ref, other = tmp_path / "kpc.hdf5", tmp_path / "mpc.hdf5"
    _snapshot(ref)
    _snapshot(other, length=1000.0, mass=0.01, velocity=10.0)
    idx = np.array([5, 3, 4001, 7000])
    fields = ["Coordinates", "Temperature", "Density", "Masses"]
    a = fetch_gas_fields(str(ref), idx, fields)
    b = fetch_gas_fields(str(other), idx, fields, units=SnapshotUnits(MPC, 1e8 * MSUN, 1e6))
    for k in fields:
        assert np.allclose(a[k], b[k], rtol=1e-5), k


def test_non_cosmological_snapshot_refused(tmp_path):
    from volna.shock_finder import main
    p = tmp_path / "iso.hdf5"
    _snapshot(p, unit_attrs={"Parameters": {"ComovingIntegrationOn": 0}})
    with pytest.raises(SystemExit, match="non-cosmological"):
        main([str(p), "-o", str(tmp_path / "x"), "--no-plot"])
