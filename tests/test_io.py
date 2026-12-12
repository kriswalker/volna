import h5py
import numpy as np
import pytest

import volna.ioshocks as io
from volna.shock_finder import main


def _fake_snapshot(path, n=5003, seed=1):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        hdr = f.create_group("Header")
        hdr.attrs.update({"Time": 0.8, "HubbleParam": 0.7, "Redshift": 0.25,
                          "Omega0": 0.3, "OmegaLambda": 0.7})
        g = f.create_group("PartType0")
        g["Coordinates"] = rng.uniform(0, 1000, (n, 3)).astype(np.float32)
        g["Velocities"] = rng.normal(0, 300, (n, 3)).astype(np.float32)
        for k in ("Density", "InternalEnergy", "SmoothingLength", "Masses", "ElectronAbundance"):
            g[k] = rng.uniform(0.1, 1.0, n).astype(np.float32)
        g["StarFormationRate"] = (rng.uniform(0, 1, n) > 0.95).astype(np.float32)
        g["ParticleIDs"] = np.arange(n, dtype=np.uint32)
        g["Metallicity"] = rng.uniform(0, 0.3, (n, 11)).astype(np.float32)


def test_read_selected_matches_fancy_index(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf5"
    _fake_snapshot(p)
    with h5py.File(p) as f:
        sel = np.random.default_rng(2).uniform(size=5003) < 0.2
        sel[:1500] = False                      # some blocks with nothing selected
        for block in (1, 7, 1000, 1 << 20):
            monkeypatch.setattr(io, "READ_BLOCK", block)
            assert np.array_equal(io._read_selected(f["PartType0/Velocities"], sel),
                                  f["PartType0/Velocities"][:][sel])
            assert np.array_equal(io._read_selected(f["PartType0/Metallicity"], sel, ncols=2),
                                  f["PartType0/Metallicity"][:][sel][:, :2])
        assert io._read_selected(f["PartType0/Metallicity"], np.zeros(5003, bool), ncols=2).shape == (0, 2)


def test_load_gas_independent_of_block_size(tmp_path, monkeypatch):
    p = tmp_path / "s.hdf5"
    _fake_snapshot(p)
    c = np.array([500.0, 500.0, 500.0])
    out = []
    for block in (13, 1 << 20):
        monkeypatch.setattr(io, "READ_BLOCK", block)
        with h5py.File(p) as f:
            out.append(io.load_gas(f, c, 300.0, 345.0, nh_max=1e30))
    a, b = out
    for k in ("pos", "vel", "rho", "u", "hsml", "mass", "ids", "T", "mu", "nH", "excluded", "r", "inner"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert np.array_equal(a.extra["snap_index"], b.extra["snap_index"])
    assert len(a.pos) > 0 and (a.r < 345.0).all()


def test_r200_rejected_for_several_snapshots():
    with pytest.raises(SystemExit):
        main(["a.hdf5", "b.hdf5", "--r200", "1000"])



def test_slim_output(tmp_path):
    """--slim: same rows and values, minus the three diagnostics, with
    ShockNormal and sigma_v NaN outside the shock zone."""
    import argparse
    from volna import shock_finder as sf
    from test_shock_finder import make_planar_shock
    gas = make_planar_shock(M=3.0, n=20_000)
    gas.extra["n_gas_total"] = len(gas.pos)
    res = sf.find_shocks(gas, k=32, min_mach=1.3, min_size=20)
    args = argparse.Namespace(out="x")
    for name, slim in (("full", False), ("slim", True)):
        io.write_outputs(str(tmp_path / name), gas, res, [], np.zeros(3), 50.0, 1.0, args, slim=slim)
    with h5py.File(tmp_path / "full_particles.h5") as A, h5py.File(tmp_path / "slim_particles.h5") as B:
        assert set(A) - set(B) == set(io.SLIM_DROPPED) and set(B) <= set(A)
        assert B.attrs["slim_format"] == io.SLIM_FORMAT and "slim_format" not in A.attrs
        assert A.attrs["volna_version"] == io.volna_version() != ""
        zone = A["InShockZone"][:]
        assert zone.any() and not zone.all()
        assert zone[A["SurfaceID"][:] >= 0].all()
        for k in B:
            a, b = A[k][:], B[k][:]
            assert a.dtype == b.dtype and a.shape == b.shape, k
            if k in io.SLIM_ZONE_ONLY:
                assert np.array_equal(a[zone], b[zone], equal_nan=True), k
                assert np.isnan(b[~zone]).all(), k
            else:
                assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k


def test_default_prefix():
    from volna.utils import default_prefix
    assert default_prefix("out/snap_121_particles.h5") == "out/snap_121"
    assert default_prefix("out/mydata.h5") == "out/mydata"
    assert default_prefix("out/run_particles.h5.bak") == "out/run_particles.h5"
    assert default_prefix("out/noext") == "out/noext"
    assert default_prefix("my.dir/data") == "my.dir/data"      # a dot in a directory name is not an extension
