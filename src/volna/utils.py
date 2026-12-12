import os
import time

import h5py
import numpy as np

from .units import GAMMA, K_B, M_P, UNIT_VEL_CMS, SnapshotUnits


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


PARTICLES_SUFFIX = "_particles.h5"


def default_prefix(particles_path: str) -> str:
    """Default output prefix for a particles file: volna-find's own prefix
    for `<prefix>_particles.h5`, otherwise the file name without its
    extension (`mydata.h5` -> `mydata`), so the outputs go next to the file
    as `mydata_poster.png` etc. Every output adds a suffix to the prefix, so
    none can replace the particles file."""
    if particles_path.endswith(PARTICLES_SUFFIX):
        return particles_path[:-len(PARTICLES_SUFFIX)]
    return os.path.splitext(particles_path)[0]


def critical_density_at_a(a: float, omega_m: float, omega_l: float) -> float:
    """Critical density at scale factor a in volna's comoving units
    (1e10 Msun/h per (kpc/h)^3)."""
    rho_c0 = 2.77536627e11  # h^2 Msun / Mpc^3  -> Msun/h per (Mpc/h)^3
    ez2 = omega_m / a**3 + omega_l + (1.0 - omega_m - omega_l) / a**2
    rho_phys = rho_c0 * ez2 / 1.0e10 / 1.0e9   # 1e10 Msun/h per (kpc/h)^3 physical
    return rho_phys * a**3                      # comoving


def fetch_gas_fields(snapshot_path: str, snap_idx: np.ndarray, fields: list[str],
                     units: SnapshotUnits | None = None) -> dict:
    """Read PartType0 `fields` from the raw snapshot for particles at
    `snap_idx` (any order -- each dataset is read in full and then
    fancy-indexed, so no sorting is needed), for when shock_finder.py's
    *_particles.h5 doesn't carry them (--no-snapshot-fields used).

    'Temperature' is not really a snapshot field; it's recomputed here from
    InternalEnergy, ElectronAbundance and Metallicity with the same
    ideal-gas formula ioshocks.py uses when building it the first time.
    Fields with a known dimension (Coordinates, Density, Masses, ...; see
    units.FIELD_DIMENSION) are converted from the snapshot's `units` -- give
    the particles file's, `SnapshotUnits.from_attrs(f.attrs)` -- to volna's;
    Velocities get the unit only, not the sqrt(a) of peculiar velocities;
    anything else is read as-is. Returns {field: array}, in snap_idx's own
    order."""
    units = units or SnapshotUnits()
    out = {}
    with h5py.File(snapshot_path, "r") as f:
        g = f["PartType0"]
        if "Temperature" in fields:
            ne = g["ElectronAbundance"][:][snap_idx].astype(np.float64)
            met = g["Metallicity"][:][snap_idx] if "Metallicity" in g else None
            Zm = met[:, 0].astype(np.float64) if met is not None else np.zeros(len(ne))
            Y = met[:, 1].astype(np.float64) if met is not None else np.full(len(ne), 0.24)
            X = np.clip(1.0 - Y - Zm, 0.5, 1.0)
            mu = 1.0 / (X * (1.0 + ne) + Y / 4.0 + Zm / 16.0)
            u = g["InternalEnergy"][:][snap_idx].astype(np.float64) * units.energy
            out["Temperature"] = (GAMMA - 1.0) * u * UNIT_VEL_CMS**2 * mu * M_P / K_B
        for name in fields:
            if name != "Temperature":
                # upcast now: GIZMO stores these as float32, and downstream physics
                # multiplies by ~1e33-1e43 constants that
                # overflow float32 -- NumPy 2's promotion rules no longer widen a
                # float32 array just because the other operand is a Python float
                out[name] = g[name][:][snap_idx].astype(np.float64) * units.factor(name)
    return out


# ------------------------------------------------------------------ plotting
def sci_tex(x: float, sig: int = 2) -> str:
    """`x` as LaTeX scientific notation, for embedding inside a $...$ block,
    e.g. sci_tex(2.46e-6) -> '2.5 \\times 10^{-6}'. 0 -> '0'."""
    if x == 0:
        return "0"
    mantissa, exp = f"{x:.{sig}e}".split("e")
    return rf"{mantissa} \times 10^{{{int(exp)}}}"


def label_circle(ax, radius: float, color: str, text: str = r"$R_{200}$", angle_deg: float = 45.0) -> None:
    """Dashed circle of the given radius at the origin, with a text label
    placed at `angle_deg` around its edge (default 45 deg, upper right)."""
    import matplotlib.pyplot as plt
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, ec=color, lw=0.8, ls="--"))
    t = np.deg2rad(angle_deg)
    ax.text(radius * np.cos(t), radius * np.sin(t), f" {text}", color=color, fontsize=10, va="bottom", ha="left")


def los_tag(ax, axis_name: str, extra: str = "", loc: str = "upper left") -> None:
    """Corner label naming the line-of-sight direction -- the axis the
    plotted plane is projected along (not one of the two plotted axes),
    e.g. los_tag(ax, "z") on an x-y plane panel draws '$\\hat{z}$'.
    `extra` (e.g. an edge-on tag) is appended after it verbatim."""
    x, y, ha, va = dict(**{
        "upper left": (0.03, 0.97, "left", "top"),
        "lower left": (0.03, 0.03, "left", "bottom"),
    })[loc]
    ax.text(x, y, rf"$\hat{{{axis_name}}}${extra}", transform=ax.transAxes, color="w", fontsize=12,
            va=va, ha=ha, bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.55))


def set_plot_style() -> None:
    """Common, slightly-larger-than-default text sizing for this pipeline's
    figures -- call once per script after matplotlib.use('Agg'), before
    building any figure. Individual small annotations (e.g. a scatter
    legend with many entries) may still set their own smaller fontsize."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 15,
    })