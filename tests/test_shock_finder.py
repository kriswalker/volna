"""Synthetic tests for shock_finder: Rankine-Hugoniot inversions and recovery
of a planar shock from a random particle distribution.  Run with pytest or
directly with python."""

import numpy as np

from volna import shock_finder as sf


def test_rh_inversions_roundtrip():
    M = np.array([1.2, 1.5, 2.0, 3.0, 5.0, 10.0])
    assert np.allclose(sf.mach_from_T_jump(sf.rh_T_ratio(M)), M, rtol=1e-10)
    assert np.allclose(sf.mach_from_rho_jump(sf.rh_rho_ratio(M)), M, rtol=1e-10)
    # velocity jump in the lab frame: (v2 - v1).n = vs (1 - 1/r_rho), vs = M c1
    c1 = 500.0
    dvn = M * c1 * (1.0 - 1.0 / sf.rh_rho_ratio(M))
    assert np.allclose(sf.mach_from_velocity_jump(dvn, np.full_like(M, c1)), M, rtol=1e-10)
    # no jump / inverted jump -> no shock
    assert sf.mach_from_T_jump(np.array([1.0, 0.5]))[1] == 0.0


def make_planar_shock(M=3.0, n=60_000, L=100.0, width=1.5, seed=1):
    """Random particles in a cube of side L with a shock at x = 0 propagating
    towards +x.  Pre-shock (x > 0): rho1, T1, v1 = 0.  Post-shock (x < 0):
    Rankine-Hugoniot state, moving in +x."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-L / 2, L / 2, size=(n, 3))
    rT, rR = sf.rh_T_ratio(M), sf.rh_rho_ratio(M)
    T1, mu = 1.0e6, 0.6
    u1 = sf.K_B * T1 / ((sf.GAMMA - 1.0) * mu * sf.M_P) / sf.UNIT_VEL_CMS**2   # (km/s)^2
    cs1 = np.sqrt(sf.GAMMA * (sf.GAMMA - 1.0) * u1)
    s = 0.5 * (1.0 - np.tanh(pos[:, 0] / width))       # 1 post-shock, 0 pre-shock
    rho1 = 1.0e-7
    rho = rho1 * (1.0 + (rR - 1.0) * s)
    u = u1 * (1.0 + (rT - 1.0) * s)
    vx = M * cs1 * (1.0 - 1.0 / rR) * s
    vel = np.column_stack([vx, np.zeros(n), np.zeros(n)])
    spacing = L / n ** (1 / 3)
    hsml = np.full(n, 2.5 * spacing) * (rho1 / rho) ** (1 / 3)
    mass = np.full(n, rho1 * L**3 / n)
    T = (sf.GAMMA - 1.0) * u * sf.UNIT_VEL_CMS**2 * mu * sf.M_P / sf.K_B
    r = np.linalg.norm(pos, axis=1)
    gas = sf.Gas(pos=pos, vel=vel, rho=rho, u=u, hsml=hsml, mass=mass, T=T,
                 mu=np.full(n, mu), nH=np.zeros(n), ids=np.arange(n),
                 excluded=np.zeros(n, bool), r=r,
                 inner=np.abs(pos).max(axis=1) < 0.4 * L, a=1.0, h=1.0,
                 extra={"rho_cgs": np.zeros(n), "snap_index": np.arange(n)})
    return gas


def test_recovers_planar_shock():
    M_in = 3.0
    gas = make_planar_shock(M=M_in)
    res = sf.find_shocks(gas, k=32, min_mach=1.3, min_size=20)
    surf = res.surface_id >= 0
    assert surf.sum() > 200
    # one dominant surface containing most surface particles
    counts = np.bincount(res.surface_id[surf])
    assert counts[0] / counts.sum() > 0.8
    # located at the shock plane, normals pointing upstream (+x)
    assert abs(np.median(gas.pos[surf, 0])) < 2.0
    assert np.median(res.normal[surf, 0]) > 0.95
    # Mach number recovered from all three jump conditions
    for name in ("mach_T", "mach_rho", "mach_v"):
        Mm = np.median(getattr(res, name)[surf])
        assert abs(Mm - M_in) / M_in < 0.15, (name, Mm)
    # no shock detected in the uniform regions
    far = np.abs(gas.pos[:, 0]) > 15
    assert (res.shocked & far).sum() == 0


if __name__ == "__main__":
    test_rh_inversions_roundtrip()
    print("RH inversions ok")
    gas = make_planar_shock(M=3.0)
    res = sf.find_shocks(gas)
    surf = res.surface_id >= 0
    print("surface particles:", surf.sum(), " surfaces:", res.surface_id.max() + 1,
          " sizes:", np.bincount(res.surface_id[surf])[:5])
    print("median x:", np.median(gas.pos[surf, 0]), " median n_x:", np.median(res.normal[surf, 0]))
    for name in ("mach_T", "mach_rho", "mach_v"):
        v = getattr(res, name)[surf]
        print(f"{name}: median {np.median(v):.3f}  p16 {np.percentile(v, 16):.3f}  p84 {np.percentile(v, 84):.3f}")
    test_recovers_planar_shock()
    print("planar shock test ok")
