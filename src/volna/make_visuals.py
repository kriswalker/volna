"""
volna-visuals (volna.make_visuals) -- quick-look temperature poster of the shock surfaces found
by volna-find.

Produces
  <prefix>_poster.png   gas temperature projected along the x, y and z axes,
                         with the shock-surface particles overlaid coloured
                         by Mach number. --slab restricts each projection to
                         a slab of that thickness (comoving kpc/h) centred on
                         the cluster centre; the default is the whole loaded
                         region (--radius), i.e. a full-depth projection.
"""

from __future__ import annotations

import argparse
import json
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .units import SnapshotUnits
from .utils import default_prefix, fetch_gas_fields, sci_tex, set_plot_style, label_circle, los_tag

MACH_CMAP = "cool"   # cyan (low M) -> magenta (high M)
AXIS_NAMES = "xyz"


# ------------------------------------------------------------------ data
def load(path, radius=3.0, radius_kpc=None, snapshot=None):
    """`radius` is in units of R200c (default 3, shock_finder.py's own default);
    `radius_kpc`, if given, is an absolute comoving kpc/h and overrides it.

    Coordinates/Temperature are read from `path` if present, else
    recomputed from `snapshot` (or, if not given, the snapshot recorded in
    the file's own 'snapshot_path' attribute) -- for a file written with
    volna-find's --no-snapshot-fields."""
    with h5py.File(path, "r") as f:
        c = f.attrs["center"]; r200 = float(f.attrs["r200_kpch"])
        a, h = float(f.attrs["scale_factor"]), float(f.attrs["hubble_param"])
        have_pos, have_T = "Coordinates" in f, "Temperature" in f
        pos = f["Coordinates"][:].astype(np.float64) - c if have_pos else None
        T = f["Temperature"][:].astype(np.float64) if have_T else None
        area = f["area_kpc2"][:].astype(np.float64)
        sid = f["SurfaceID"][:]
        mach = f["mach"][:].astype(np.float64)
        ediss = f["ediss_erg_s"][:]
        snap_idx = f["SnapshotIndex"][:] if not (have_pos and have_T) else None
        snapshot_path = snapshot or f.attrs.get("snapshot_path")
        units = SnapshotUnits.from_attrs(f.attrs)

    if not have_pos or not have_T:
        missing = [n for n, have in [("Coordinates", have_pos), ("Temperature", have_T)] if not have]
        if not snapshot_path or not os.path.exists(snapshot_path):
            raise SystemExit(f"{path} doesn't carry {' and '.join(missing)} (written with "
                              f"volna-find's --no-snapshot-fields) and no snapshot is available to "
                              f"recompute {'them' if len(missing) > 1 else 'it'} from"
                              + (f" (recorded path {snapshot_path!r} doesn't exist)" if snapshot_path else "")
                              + " -- pass --snapshot explicitly")
        fetched = fetch_gas_fields(snapshot_path, snap_idx, missing, units=units)
        if not have_pos:
            pos = fetched["Coordinates"].astype(np.float64) - c
        if not have_T:
            T = fetched["Temperature"]

    r_sel = radius_kpc if radius_kpc is not None else radius * r200   # comoving kpc/h
    r = np.linalg.norm(pos, axis=1)
    inside = r < r_sel
    gas = dict(pos=pos[inside], T=T[inside])
    m = inside & (sid >= 0)
    shocks = dict(pos=pos[m], mach=mach[m], sid=sid[m], ediss=ediss[m],
                  rad=np.minimum(np.sqrt(area[m] / np.pi) * h / a, 0.05 * r200))   # comoving kpc/h
    name = os.path.basename(default_prefix(path))
    meta = dict(r200=r200, a=a, h=h, radius=r_sel, name=name, z=1.0 / a - 1.0,
                label=f"{name}   a = {a:.4f}   z = {1.0 / a - 1.0:.3f}")
    return dict(gas=gas, shocks=shocks, meta=meta)


def load_series(paths, radius=3.0, radius_kpc=None, snapshot=None):
    files = []
    for p in paths:
        if p.endswith(".json"):
            with open(p) as fh:
                files += [e["particles"] for e in json.load(fh)["frames"]]
        else:
            files.append(p)
    snaps = [load(f, radius=radius, radius_kpc=radius_kpc, snapshot=snapshot) for f in files]
    for s, f in zip(snaps, files):
        s["path"] = f
    snaps.sort(key=lambda s: s["meta"]["a"])
    return snaps


# ------------------------------------------------------------------ poster
def _temperature_projection(pos, T, L, npix, axes_idx, los, slab_half):
    """Per-pixel mean temperature projected along `los`, restricted to
    |pos[los]| < slab_half if given, else the whole loaded region."""
    sel = np.abs(pos[:, los]) < slab_half if slab_half is not None else slice(None)
    x, y = pos[sel, axes_idx[0]], pos[sel, axes_idx[1]]
    H, _, _ = np.histogram2d(x, y, bins=npix, range=[[-L, L], [-L, L]], weights=T[sel])
    C, _, _ = np.histogram2d(x, y, bins=npix, range=[[-L, L], [-L, L]])
    return np.where(C > 0, H / np.maximum(C, 1), np.nan).T


def make_poster(snap, out, npix=900, slab=None):
    """3-panel gas temperature projection (x-y, y-z, x-z planes), with the
    shock-surface particles overlaid coloured by Mach number.  `slab`, if
    given, restricts each projection to |pos_los| < slab/2 (comoving
    kpc/h); the default (None) uses the whole loaded region, i.e. a
    full-depth projection.  T and Mach each use one colour scale (and one
    colourbar) shared across all three panels, so brightness is directly
    comparable between them."""
    set_plot_style()
    gas, shocks, meta = snap["gas"], snap["shocks"], snap["meta"]
    L, r200 = meta["radius"], meta["r200"]
    slab_half = slab / 2.0 if slab is not None else None

    cols = [2, 0, 1]   # x-y, y-z, x-z
    Tmaps = [_temperature_projection(gas["pos"], gas["T"], L, npix, [i for i in range(3) if i != los], los, slab_half)
             for los in cols]
    finite = np.concatenate([m[np.isfinite(m)] for m in Tmaps])
    vmax_t = np.nanpercentile(finite, 99.5) if finite.size else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), facecolor="black", layout="compressed")
    ims, scs = [], []
    for col, los in enumerate(cols):
        axes_idx = [i for i in range(3) if i != los]
        n0, n1, nlos = AXIS_NAMES[axes_idx[0]], AXIS_NAMES[axes_idx[1]], AXIS_NAMES[los]
        ax = axes[col]
        ax.set_facecolor("black"); ax.tick_params(colors="#aaa")
        for s in ax.spines.values():
            s.set_edgecolor("#444")

        im = ax.imshow(Tmaps[col], origin="lower", extent=[-L, L, -L, L], cmap="inferno",
                       vmin=0.0, vmax=vmax_t, interpolation="bilinear")
        ims.append(im)

        ssel = np.abs(shocks["pos"][:, los]) < slab_half if slab_half is not None else slice(None)
        sc = ax.scatter(shocks["pos"][ssel, axes_idx[0]], shocks["pos"][ssel, axes_idx[1]], c=shocks["mach"][ssel],
                        cmap=MACH_CMAP, vmin=1, vmax=10, s=1, alpha=0.7, linewidths=0)
        scs.append(sc)

        label_circle(ax, r200, "lime")   # not in inferno or cool, stays visible over both
        los_tag(ax, nlos)
        ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal", adjustable="datalim"); ax.set_box_aspect(1)
        depth = rf"$|{nlos}| < {slab_half:.0f}$" if slab_half is not None else "full depth"
        ax.set_title(rf"{depth}", color="w")
        ax.set_xlabel(rf"${n0} - {n0}_c\ [\mathrm{{ckpc}}/h]$", color="#ccc")
        ax.set_ylabel(rf"${n1} - {n1}_c\ [\mathrm{{ckpc}}/h]$", color="#ccc")

    cb_t = fig.colorbar(ims[-1], ax=axes.tolist(), fraction=0.025, pad=0.02)
    cb_t.ax.tick_params(colors="#ccc"); cb_t.set_label(r"$T\ [\mathrm{K}]$", color="#ccc")
    cb_m = fig.colorbar(scs[-1], ax=axes.tolist(), fraction=0.025, pad=0.07)
    cb_m.ax.tick_params(colors="#ccc"); cb_m.set_label(r"$\mathcal{M}$", color="#ccc")

    nsurf = shocks["sid"].max() + 1 if len(shocks["sid"]) else 0
    fig.suptitle(rf"{meta['name']}, $z = {meta['z']:.3f}$   ·   {nsurf} connected shock surfaces, "
                 rf"{len(shocks['mach']):,} surface particles within ${L / 1000:.1f}\ \mathrm{{Mpc}}/h$   ·   "
                 rf"total dissipation ${sci_tex(shocks['ediss'].sum())}\ \mathrm{{erg/s}}$",
                 color="#aab")
    fig.savefig(out, dpi=150, facecolor="black")
    plt.close(fig)
    print("wrote", out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("particles", nargs="+",
                   help="*_particles.h5 file(s) or a series.json manifest (only the last snapshot is rendered)")
    p.add_argument("-o", "--out", default=None,
                   help="output prefix; writes <prefix>_poster.png (default: volna-find's prefix, i.e. the "
                        "rendered particles file without '_particles.h5', or without its extension if it "
                        "doesn't end that way)")
    p.add_argument("--radius", type=float, default=3.0,
                   help="region loaded, in units of R200c (default 3, matching shock_finder.py's own default)")
    p.add_argument("--radius-kpc", type=float, default=None,
                   help="region loaded, comoving kpc/h (overrides --radius)")
    p.add_argument("--npix", type=int, default=900, help="grid resolution per panel")
    p.add_argument("--slab", type=float, default=None,
                   help="slab thickness each projection is restricted to, comoving kpc/h, centred on the "
                        "cluster centre (default: the whole loaded region, i.e. a full-depth projection)")
    p.add_argument("--snapshot", default=None,
                   help="only needed if the particle file(s) were written with volna-find's "
                        "--no-snapshot-fields (no Coordinates/Temperature) and its recorded 'snapshot_path' "
                        "attribute doesn't resolve; single-file use only, not a series")
    args = p.parse_args(argv)
    snaps = load_series(args.particles, radius=args.radius, radius_kpc=args.radius_kpc, snapshot=args.snapshot)
    for s in snaps:
        print(f"{s['meta']['label']}: {len(s['gas']['T']):,} gas and {len(s['shocks']['mach']):,} "
              f"surface particles within {s['meta']['radius']:.0f} ckpc/h "
              f"({s['meta']['radius'] / s['meta']['r200']:.2f} R200c)")
    prefix = args.out if args.out is not None else default_prefix(snaps[-1]["path"])
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    make_poster(snaps[-1], prefix + "_poster.png", npix=args.npix, slab=args.slab)


if __name__ == "__main__":
    main()
