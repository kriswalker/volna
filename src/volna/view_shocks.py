"""
volna-view (volna.view_shocks) -- 3D viewer for the temperature field of the cluster gas
with the detected shock surfaces overlaid.

Default backend "web": writes a self-contained HTML page (three.js is loaded
from a CDN, all data is embedded) and opens it in your browser.  Temperature
is shown as movable slices through the cluster; shock-surface particles are
drawn as small discs oriented along the shock normal, coloured by Mach
number or surface id, with proper depth occlusion.  The side panel toggles
slices and surfaces, filters by Mach number, keeps only shocks near the
current slice, and lists every surface with its properties.

Backend "mpl" is a matplotlib fallback: one temperature slice plus the
surface particles within a slab around it.  Keys: x y z choose the slice
axis, up/down move it (shift = larger step), a toggles the slab filter,
s toggles surfaces, m switches colouring, r resets the view.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import os
import webbrowser
from importlib.resources import files

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .units import SnapshotUnits
from .utils import default_prefix, fetch_gas_fields


# ------------------------------------------------------------------ data
def load(path: str, snapshot: str | None = None):
    """Coordinates/Temperature are read from `path` if present, else
    recomputed from `snapshot` (or, if not given, the snapshot recorded in
    the file's own 'snapshot_path' attribute) -- for a file written with
    volna-find's --no-snapshot-fields."""
    with h5py.File(path, "r") as f:
        keys = ["Coordinates", "Temperature", "SurfaceID", "mach", "Radius",
                "ShockNormal", "area_kpc2", "cs_pre", "vn_pre", "v_pre", "sigma_v"]
        d = {k: f[k][:] for k in keys if k in f}
        d["center"] = f.attrs["center"]
        d["r200"] = float(f.attrs["r200_kpch"])
        d["a"] = float(f.attrs["scale_factor"])
        d["h"] = float(f.attrs["hubble_param"])
        d["omega_m"] = float(f.attrs.get("Omega0", 0.307115))       # Three Hundred / Planck cosmology by default
        d["omega_l"] = float(f.attrs.get("OmegaLambda", 0.692885))
        snap_idx = f["SnapshotIndex"][:] if "SnapshotIndex" in f else None
        snapshot_path = snapshot or f.attrs.get("snapshot_path")
        units = SnapshotUnits.from_attrs(f.attrs)

    missing = [k for k in ("Coordinates", "Temperature") if k not in d]
    if missing:
        if snap_idx is None or not snapshot_path or not os.path.exists(snapshot_path):
            raise SystemExit(f"{path} doesn't carry {' and '.join(missing)} (written with volna-find's "
                              f"--no-snapshot-fields) and no snapshot is available to recompute "
                              f"{'them' if len(missing) > 1 else 'it'} from"
                              + (f" (recorded path {snapshot_path!r} doesn't exist)" if snapshot_path else "")
                              + " -- pass --snapshot explicitly")
        d.update(fetch_gas_fields(snapshot_path, snap_idx, missing, units=units))

    csv_path = default_prefix(path) + "_surfaces.csv"   # volna-find writes it next to the particles file
    d["surfaces"] = []
    if os.path.exists(csv_path):
        with open(csv_path) as fh:
            d["surfaces"] = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]
    return d


def deposit_temperature(pos: np.ndarray, T: np.ndarray, half: float, n: int, k: int = 8,
                        chunk: int = 500_000):
    """log10 T sampled at the centres of an n^3 grid spanning +/- half around
    the origin, by inverse-distance weighting over the k nearest particles.
    Unlike a per-cell average this has no empty cells and no smoothing, so
    the temperature jumps at shocks survive at the grid resolution."""
    from scipy.spatial import cKDTree

    tree = cKDTree(pos)
    c = (-half + (np.arange(n) + 0.5) * (2 * half / n)).astype(np.float64)
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    logT = np.log10(T)
    out = np.empty(len(pts), np.float32)
    for s in range(0, len(pts), chunk):
        d, j = tree.query(pts[s:s + chunk], k=k, workers=-1)
        w = 1.0 / (d + 1e-3 * d[:, :1] + 1e-6)
        out[s:s + chunk] = np.einsum("ij,ij->i", w, logT[j]) / w.sum(axis=1)
    return out.reshape(n, n, n)


def deposit_shocks(pos: np.ndarray, nrm: np.ndarray, rad: np.ndarray, mach: np.ndarray,
                   sid: np.ndarray, half: float, n: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Splat oriented surface particles onto an n^3 grid.  Each particle adds
    a Gaussian that is thin along its shock normal and wide in the plane of
    the surface, so a sheet of particles becomes a continuous thin sheet in
    the grid.  Returns an (n,n,n,4) uint8 array: indicator (0-255), Mach
    number encoded as log10(M)/1.5, surface id + 1 (0 = none, 255 = id 254
    or higher), and a fade value (the `weights` entry of the strongest
    contributor, 1 unless given) that the viewer uses to fade fronts in and
    out without changing the isosurface shape."""
    cell = 2.0 * half / n
    ind = np.zeros((n, n, n), np.float32)
    mw = np.zeros((n, n, n), np.float32)
    wmax = np.zeros((n, n, n), np.float32)
    idg = np.zeros((n, n, n), np.int32)
    fadeg = np.zeros((n, n, n), np.float32)
    centers = -half + (np.arange(n) + 0.5) * cell
    if weights is None:
        weights = np.ones(len(pos))
    for p, nv, r, M, s, wt in zip(pos, nrm, rad, mach, sid, weights):
        if wt <= 0.0:
            continue
        s_perp = max(0.4 * r, 0.8 * cell)
        s_par = max(1.2 * r, 1.2 * cell)
        R = 2.2 * max(s_par, s_perp)
        lo = np.clip(np.floor((p - R + half) / cell).astype(int), 0, n - 1)
        hi = np.clip(np.ceil((p + R + half) / cell).astype(int) + 1, 0, n)
        if np.any(hi <= lo):
            continue
        X, Y, Z = np.meshgrid(centers[lo[0]:hi[0]], centers[lo[1]:hi[1]], centers[lo[2]:hi[2]], indexing="ij")
        dx, dy, dz = X - p[0], Y - p[1], Z - p[2]
        dn = dx * nv[0] + dy * nv[1] + dz * nv[2]
        d2 = dx * dx + dy * dy + dz * dz
        w = np.exp(-(dn / s_perp) ** 2 - np.maximum(d2 - dn * dn, 0.0) / s_par**2).astype(np.float32)
        blk = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        ind[blk] += w
        mw[blk] += w * M
        better = w > wmax[blk]
        wmax[blk] = np.where(better, w, wmax[blk])
        idg[blk] = np.where(better, s + 1, idg[blk])
        fadeg[blk] = np.where(better, wt, fadeg[blk])
    out = np.zeros((n, n, n, 4), np.uint8)
    out[..., 0] = np.clip(ind * 255.0, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(fadeg * 255.0, 0, 255).astype(np.uint8)
    machg = np.where(ind > 0, mw / np.maximum(ind, 1e-12), 1.0)
    out[..., 1] = np.clip(np.log10(np.maximum(machg, 1.0)) / 1.5 * 255.0, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(idg, 0, 255).astype(np.uint8)
    return out


def lookback_dt_gyr(a0: float, a1: float, h: float, om: float, ol: float) -> float:
    """Cosmic time between scale factors a0 < a1 in Gyr (flat LCDM)."""
    a = np.linspace(a0, a1, 400)
    integrand = 1.0 / (a * np.sqrt(om / a**3 + ol))
    return float(np.trapezoid(integrand, a) * 9.778 / h)


KPC_PER_KMS_GYR = 1.0227          # 1 km/s for 1 Gyr = 1.0227 kpc


def front_velocity(F: dict) -> np.ndarray:
    """Lab-frame velocity of each front (km/s): the upstream gas velocity
    (including its turbulent transverse part) plus the shock speed along
    the normal."""
    return F["vpre"] + (F["mach"] * F["cs"])[:, None] * F["nrm"]


def smooth_over_surface(F: dict, field: np.ndarray, valid: np.ndarray | None = None, k: int = 12,
                        self_weight: float = 1.0):
    """Gaussian-weighted average of a per-particle vector field over each
    particle's k nearest neighbours that belong to the same surface.  Returns
    the smoothed field and the neighbour weight sum (0 where no valid
    neighbours contribute)."""
    N = len(F["pos"])
    if N < 2:
        return field.copy(), np.zeros(N)
    tree = cKDTree(F["pos"])
    kk = min(k + 1, N)
    d, j = tree.query(F["pos"], k=kk, workers=-1)
    d, j = d[:, 1:], j[:, 1:]
    scale = 2.0 * max(np.median(d[:, 0]), 1e-4)
    w = np.exp(-(d / scale) ** 2) * (F["sid"][j] == F["sid"][:, None])
    if valid is not None:
        w = w * valid[j]
    wsum = w.sum(axis=1)
    num = np.einsum("ij,ijk->ik", w, field[j])
    if valid is None:
        return (num + self_weight * field) / (wsum + self_weight)[:, None], wsum
    return num / np.maximum(wsum, 1e-12)[:, None], wsum


def match_frames(A: dict, B: dict, dt_gyr: float, a_mid: float, h: float, r200_ref: float,
                 min_dot: float = 0.5, drift: np.ndarray | None = None):
    """Turbulence-aware pairing of the fronts of frame A with those of frame B.

    1. Predict each front's displacement over dt from its lab-frame velocity
       (upstream gas velocity, including the transverse turbulent flow, plus
       the shock speed along the normal), corrected for the drift of the
       tracked centre.
    2. Smooth the predicted displacements over neighbouring particles of the
       same surface, so one front moves coherently instead of each particle
       jittering with its own noisy speed estimate.
    3. Pair each front with a B front near the predicted position, within a
       radius that grows with the local turbulent velocity dispersion times
       dt, choosing the candidate with the lowest combined distance and
       normal-misalignment cost.
    4. Regularise the resulting displacement field over each surface: paired
       fronts are pulled towards their neighbours' motion, and unpaired fronts
       inherit it (flag 2) instead of flying off on their own prediction.

    Returns target positions in B, a flag (0 unpaired, 1 paired, 2 inherited),
    the start and end tangents of a cubic Hermite path (the predicted
    displacement at A and the partner's predicted displacement at B) and the
    partner's normal, for smooth rotation of the front."""
    N = len(A["pos"])
    conv = dt_gyr * KPC_PER_KMS_GYR * h / a_mid / r200_ref                  # km/s -> R200 over dt (signed)
    dx = front_velocity(A) * conv
    norm = np.linalg.norm(dx, axis=1)
    dx *= (np.minimum(norm, 0.9) / np.maximum(norm, 1e-12))[:, None]
    if drift is not None:
        dx = dx + drift
    dx_s, _ = smooth_over_surface(A, dx)
    pred = A["pos"] + dx_s
    tgt = pred.copy()
    flag = np.zeros(N, dtype=np.uint8)
    m0 = dx_s.astype(np.float32)
    m1 = dx_s.astype(np.float32).copy()
    nrmT = A["nrm"].astype(np.float32).copy()
    if len(B["pos"]) == 0 or N == 0:
        return tgt.astype(np.float32), flag, m0, m1, nrmT

    # turbulence-aware search radius (R200): base + 1.5 sigma_v dt + a quarter of the predicted step
    sig_disp = A["sig"] * abs(conv)
    r_match = np.clip(0.05 + 1.5 * sig_disp + 0.25 * np.linalg.norm(dx_s, axis=1), 0.05, 0.6)
    tree = cKDTree(B["pos"])
    kq = min(12, len(B["pos"]))
    d, j = tree.query(pred, k=kq, workers=-1)
    d, j = np.atleast_2d(d.T).T, np.atleast_2d(j.T).T
    dots = np.einsum("ik,ijk->ij", A["nrm"], B["nrm"][j])
    cost = (d / r_match[:, None]) ** 2 + (1.0 - dots) / (1.0 - min_dot)
    ok = (dots > min_dot) & (d < r_match[:, None])
    cost = np.where(ok, cost, np.inf)
    best = np.argmin(cost, axis=1)
    has = np.isfinite(cost[np.arange(N), best])
    partner = np.full(N, -1)
    partner[has] = j[has, best[has]]
    flag[has] = 1
    disp = np.where(has[:, None], B["pos"][np.maximum(partner, 0)] - A["pos"], dx_s)

    # regularise the displacement field over each surface
    valid = has.astype(np.float64)
    disp_s, wsum = smooth_over_surface(A, disp, valid=valid)
    coherent = wsum > 0.5
    disp_final = dx_s.copy()
    paired = has & coherent
    disp_final[paired] = 0.5 * disp[paired] + 0.5 * disp_s[paired]
    disp_final[has & ~coherent] = disp[has & ~coherent]
    inherit = ~has & coherent
    disp_final[inherit] = disp_s[inherit]
    flag[inherit] = 2
    tgt = A["pos"] + disp_final

    # Hermite tangents: predicted displacement at A, partner's predicted displacement at B
    vB = front_velocity(B) * conv
    m1 = np.where(has[:, None], vB[np.maximum(partner, 0)], dx_s)
    cap = 1.5 * np.linalg.norm(disp_final, axis=1) + 0.05
    for m in (m0, m1):
        mn = np.linalg.norm(m, axis=1)
        m *= (np.minimum(mn, cap) / np.maximum(mn, 1e-12))[:, None].astype(m.dtype)
    nrmT = np.where(has[:, None], B["nrm"][np.maximum(partner, 0)], A["nrm"]).astype(np.float32)
    return tgt.astype(np.float32), flag, m0.astype(np.float32), m1.astype(np.float32), nrmT


def colormap_lut(name: str, n: int = 256) -> list:
    import matplotlib
    cm = matplotlib.colormaps[name]
    return [[int(round(255 * v)) for v in cm(i / (n - 1))[:3]] for i in range(n)]


# ------------------------------------------------------------------ web backend
def load_series(paths: list[str], snapshot: str | None = None) -> list[dict]:
    """Load one or more *_particles.h5 files (or a series.json manifest written
    by shock_finder.py in batch mode) and return them sorted by scale factor.
    `snapshot` (single-file use only -- see load()) overrides every file's
    own recorded snapshot for the --no-snapshot-fields fallback."""
    files = []
    for p in paths:
        if p.endswith(".json"):
            with open(p) as fh:
                files += [e["particles"] for e in json.load(fh)["frames"]]
        else:
            files.append(p)
    datas = [load(f, snapshot=snapshot) for f in files]
    for d, f in zip(datas, files):
        d["path"] = f
    datas.sort(key=lambda d: d["a"])
    return datas


def prepare_frame(data, half, radius, grid_n, r200_ref, max_points):
    """Grids, surface particles and the surfaces table for one snapshot, all
    in units of the reference R200 and relative to this snapshot's centre."""
    center = np.asarray(data["center"], dtype=np.float64)
    pos = data["Coordinates"].astype(np.float64) - center
    T = data["Temperature"].astype(np.float64)
    grid = deposit_temperature(pos, T, half, grid_n)

    sid = data["SurfaceID"]
    m = (sid >= 0) & np.all(np.abs(pos) < half, axis=1)
    if radius:
        m &= np.linalg.norm(pos, axis=1) < radius
    idx = np.where(m)[0]
    if len(idx) > max_points:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_points, replace=False))
    rad = np.sqrt(data["area_kpc2"][idx] / np.pi) * data["h"] / data["a"]      # comoving kpc/h
    rad = np.minimum(rad, 0.06 * r200_ref)
    shk = deposit_shocks(pos[idx], data["ShockNormal"][idx].astype(np.float64), rad,
                         data["mach"][idx].astype(np.float64), sid[idx], half, grid_n)

    surfaces = []
    for row in data["surfaces"]:
        surfaces.append({
            "n": int(row["n_particles"]), "area": row["area_kpc2"], "mmed": row["mach_median_area"],
            "mmax": row["mach_max"], "tpre": row["T_pre_median_K"], "ediss": row["ediss_erg_s"],
            "r": row["r_centroid_kpch"] / r200_ref, "radial": row["radial_orientation"],
            "ext": row["extent_kpch"] / r200_ref,
            "cx": (row["cx"] - center[0]) / r200_ref, "cy": (row["cy"] - center[1]) / r200_ref,
            "cz": (row["cz"] - center[2]) / r200_ref,
        })
    nsurf = int(sid.max()) + 1 if len(idx) else 0
    z = 1.0 / data["a"] - 1.0
    label = f"{os.path.basename(default_prefix(data['path']))}   a = {data['a']:.4f}   z = {z:.3f}"
    cs = data["cs_pre"][idx].astype(np.float64) if "cs_pre" in data else np.zeros(len(idx))
    vn = data["vn_pre"][idx].astype(np.float64) if "vn_pre" in data else np.zeros(len(idx))
    nrm = data["ShockNormal"][idx].astype(np.float64)
    if "v_pre" in data:
        vpre = np.nan_to_num(data["v_pre"][idx].astype(np.float64))
    else:
        vpre = np.nan_to_num(vn)[:, None] * nrm                  # only the normal component is known
    sig = np.nan_to_num(data["sigma_v"][idx].astype(np.float64)) if "sigma_v" in data else np.zeros(len(idx))
    return dict(grid=grid, shk=shk, pos=(pos[idx] / r200_ref).astype(np.float64), nrm=nrm,
                mach=data["mach"][idx].astype(np.float64), sid=sid[idx], rad=rad / r200_ref, nsurf=nsurf,
                cs=np.nan_to_num(cs), vn=np.nan_to_num(vn), vpre=vpre, sig=sig, a=data["a"],
                surfaces=surfaces, label=label, r200=data["r200"] / r200_ref, n_particles=len(idx))


def write_web_viewer(datas, out_html: str, grid_n: int = 128, half: float | None = None,
                     radius: float | None = None, n_show: int = 30, max_points: int = 150_000,
                     title: str = "", gz: bool = True, worker_n: int = 96) -> str:
    """Write the self-contained WebGL page for one or more snapshots (a time
    series).  Lengths are in units of the first snapshot's R200c; positions
    are relative to each snapshot's own centre so the cluster stays put.
    radius (ckpc/h) restricts everything to a sphere; half (ckpc/h) sets the
    half box size (default 3 R200, or radius).  For a series, fronts are
    matched between consecutive snapshots so they move smoothly; the page
    deposits the intermediate shock grids itself (worker_n^3) as time
    advances."""
    r200 = datas[0]["r200"]
    h = datas[0]["h"]
    half = half if half else (radius if radius else 3.0 * r200)

    frames = []
    for k, d in enumerate(datas):
        print(f"[{k + 1}/{len(datas)}] {os.path.basename(d['path'])}: temperature grid {grid_n}^3 and shock grid ...", flush=True)
        frames.append(prepare_frame(d, half, radius, grid_n, r200, max_points))
    # one temperature colour range for the whole series
    allT = np.concatenate([f["grid"].ravel() for f in frames])
    tmin, tmax = np.nanpercentile(allT, [1, 99.9])
    del allT

    # match fronts between consecutive snapshots (forward and backward); the page
    # deposits intermediate shock grids itself from the interpolated positions
    for k in range(len(frames) - 1):
        A, B = frames[k], frames[k + 1]
        dt = lookback_dt_gyr(A["a"], B["a"], h, datas[0]["omega_m"], datas[0]["omega_l"])
        a_mid = 0.5 * (A["a"] + B["a"])
        dc = (np.asarray(datas[k + 1]["center"]) - np.asarray(datas[k]["center"])) / r200   # centre drift
        A["tgtF"], A["mF"], A["m0F"], A["m1F"], A["nrmF"] = match_frames(A, B, dt, a_mid, h, r200, drift=-dc)
        B["tgtB"], B["mB"], B["m0B"], B["m1B"], B["nrmB"] = match_frames(B, A, -dt, a_mid, h, r200, drift=dc)
        pf, inf_ = (A["mF"] == 1).mean() * 100, (A["mF"] == 2).mean() * 100
        pb, inb = (B["mB"] == 1).mean() * 100, (B["mB"] == 2).mean() * 100
        print(f"  {A['label'].split()[0]} -> {B['label'].split()[0]}: dt = {dt * 1000:.0f} Myr, forward "
              f"{pf:.0f}% paired + {inf_:.0f}% inherit, backward {pb:.0f}% paired + {inb:.0f}% inherit, "
              f"median sigma_v = {np.median(A['sig']):.0f} km/s", flush=True)
    for f in frames:
        for key in ("tgtF", "tgtB"):
            if key not in f:
                f[key] = f["pos"].astype(np.float32)
        for key in ("m0F", "m1F", "m0B", "m1B"):
            if key not in f:
                f[key] = np.zeros((len(f["pos"]), 3), dtype=np.float32)
        for key in ("nrmF", "nrmB"):
            if key not in f:
                f[key] = f["nrm"].astype(np.float32)
        for key in ("mF", "mB"):
            if key not in f:
                f[key] = np.zeros(len(f["pos"]), dtype=np.uint8)

    def enc(arr, dtype):
        raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
        if gz:
            raw = gzip.compress(raw, compresslevel=6)
        return base64.b64encode(raw).decode()

    payload_frames = []
    for f in frames:
        g8 = np.clip((f["grid"] - tmin) / (tmax - tmin) * 255, 0, 255).astype(np.uint8)
        payload_frames.append({
            "label": f["label"], "r200": f["r200"], "nsurf": f["nsurf"], "surfaces": f["surfaces"],
            # 3D textures want x as the fastest index: store as [z][y][x]
            "grid": enc(g8.transpose(2, 1, 0), np.uint8), "shk": enc(f["shk"].transpose(2, 1, 0, 3), np.uint8),
            "pos": enc(f["pos"], np.float32), "nrm": enc(f["nrm"], np.float32),
            "mach": enc(f["mach"], np.float32), "sid": enc(f["sid"], np.int32), "rad": enc(f["rad"], np.float32),
            "tgtF": enc(f["tgtF"], np.float32), "tgtB": enc(f["tgtB"], np.float32),
            "m0F": enc(f["m0F"], np.float32), "m1F": enc(f["m1F"], np.float32), "nrmF": enc(f["nrmF"], np.float32),
            "m0B": enc(f["m0B"], np.float32), "m1B": enc(f["m1B"], np.float32), "nrmB": enc(f["nrmB"], np.float32),
            "mF": enc(f["mF"], np.uint8), "mB": enc(f["mB"], np.uint8),
        })
    nsurf_max = max(1, max(f["nsurf"] for f in frames))
    payload = {
        "n": grid_n, "half": half / r200, "radius": (radius / r200) if radius else 0.0,
        "tmin": float(tmin), "tmax": float(tmax), "gz": gz, "frames": payload_frames, "workerN": worker_n,
        "lutT": colormap_lut("inferno"), "lutM": colormap_lut("cool"),
        "lutID": [[int(255 * v) for v in c[:3]] for c in __import__("matplotlib").colormaps["tab20"].colors],
    }
    html = files(__package__).joinpath("viewer_template.html").read_text(encoding="utf-8")
    html = (html.replace("__DATA__", json.dumps(payload))
                .replace("__TITLE__", title or os.path.basename(out_html).replace(".html", ""))
                .replace("__R200__", f"{r200:.0f}")
                .replace("__REGION__", f"r &lt; {radius:.0f} ckpc/h ({radius / r200:.2f} R200)" if radius
                         else f"box &plusmn;{half / r200:.1f} R200")
                .replace("__NFRAMES__", str(len(frames)))
                .replace("__NSURF__", str(nsurf_max))
                .replace("__NSHOW__", str(min(n_show, nsurf_max)))
                .replace("__TMIN__", f"{tmin:.1f}")
                .replace("__TMAX__", f"{tmax:.1f}"))
    with open(out_html, "w") as fh:
        fh.write(html)
    print(f"wrote {out_html} ({os.path.getsize(out_html) / 1e6:.1f} MB, {len(frames)} snapshot(s), "
          f"{sum(f['n_particles'] for f in frames):,} surface particles)")
    return out_html


# ------------------------------------------------------------------ matplotlib backend
class MplViewer:
    def __init__(self, data, grid_n=160, half=None, radius=None, color="mach", n_surfaces=30,
                 min_mach=1.0, max_points=60000, point_size=4.0, interactive=True):
        import matplotlib
        if not interactive:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import colors as mcolors

        self.plt, self.mcolors = plt, mcolors
        self.center = np.asarray(data["center"], dtype=np.float64)
        self.r200 = data["r200"]
        self.radius = radius
        self.half = half if half else (radius if radius else 3.0 * self.r200)
        self.n = grid_n
        self.pos = data["Coordinates"].astype(np.float64) - self.center
        self.sid = data["SurfaceID"]
        self.mach = data["mach"]
        self.color_mode = color
        self.n_surfaces = n_surfaces
        self.min_mach = min_mach
        self.max_points = max_points
        self.point_size = point_size
        self.cmap_T = plt.get_cmap("inferno")

        print(f"depositing temperature on a {grid_n}^3 grid ...", flush=True)
        self.grid = deposit_temperature(self.pos, data["Temperature"].astype(np.float64), self.half, grid_n)
        lo, hi = np.nanpercentile(self.grid, [1, 99.9])
        self.T_norm = mcolors.Normalize(vmin=lo, vmax=hi)
        edges = np.linspace(-self.half, self.half, grid_n + 1)
        self.cc = 0.5 * (edges[1:] + edges[:-1])

        self.axis = 2
        self.index = grid_n // 2
        self.slab = True
        self.slab_thickness = 0.15 * self.r200
        self.surfaces_on = True
        self.slice_artist = None
        self.surface_artist = None
        self.cbar = None

        self.fig = plt.figure(figsize=(11, 9))
        self.ax = self.fig.add_subplot(111, projection="3d", computed_zorder=False)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        import matplotlib.cm as cm
        self.fig.colorbar(cm.ScalarMappable(norm=self.T_norm, cmap=self.cmap_T), ax=self.ax,
                          shrink=0.55, pad=0.02, label="log10 T [K]")
        self.reset_view()
        self.redraw()

    def slice_plane(self):
        a, i, cc = self.axis, self.index, self.cc
        A, B = np.meshgrid(cc, cc, indexing="ij")
        P = np.full_like(A, cc[i])
        vals = [self.grid[i, :, :], self.grid[:, i, :], self.grid[:, :, i]][a]
        X, Y, Z = [(P, A, B), (A, P, B), (A, B, P)][a]
        rgba = self.cmap_T(self.T_norm(vals))
        if self.radius:
            rgba[..., 3] = np.where(np.sqrt(X**2 + Y**2 + Z**2) < self.radius, 1.0, 0.0)
        return X, Y, Z, rgba

    def redraw(self):
        for art in (self.slice_artist, self.surface_artist):
            if art is not None:
                art.remove()
        if self.cbar is not None:
            self.cbar.remove()
            self.cbar = None
        X, Y, Z, rgba = self.slice_plane()
        self.slice_artist = self.ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1,
                                                 shade=False, linewidth=0, antialiased=False)
        self.surface_artist = None
        if self.surfaces_on:
            m = (self.sid >= 0) & (self.sid < self.n_surfaces) & (self.mach >= self.min_mach)
            m &= np.all(np.abs(self.pos) < self.half, axis=1)
            if self.radius:
                m &= np.linalg.norm(self.pos, axis=1) < self.radius
            if self.slab:
                m &= np.abs(self.pos[:, self.axis] - self.cc[self.index]) < self.slab_thickness
            idx = np.where(m)[0]
            if len(idx) > self.max_points:
                idx = np.random.default_rng(0).choice(idx, self.max_points, replace=False)
            if len(idx):
                p = self.pos[idx]
                if self.color_mode == "mach":
                    c, cmap = self.mach[idx], "cool"
                    norm = self.mcolors.LogNorm(vmin=1.0, vmax=30.0)
                    label = "Mach number"
                else:
                    c, cmap, norm, label = self.sid[idx] % 20, "tab20", None, "surface id (mod 20)"
                self.surface_artist = self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, cmap=cmap, norm=norm,
                                                      s=self.point_size, linewidths=0, depthshade=False,
                                                      zorder=10, edgecolors="none")
                self.cbar = self.fig.colorbar(self.surface_artist, ax=self.ax, shrink=0.55, pad=0.08, label=label)
        x = self.cc[self.index] / self.r200
        self.ax.set_title(f"T slice {'xyz'[self.axis]} = {x:+.2f} R200   surfaces "
                          f"{'within +/- %.2f R200 of the slice' % (self.slab_thickness / self.r200) if self.slab else '(all)'}"
                          f"   colour = {self.color_mode}", fontsize=10)
        self.fig.canvas.draw_idle()

    def reset_view(self):
        h = self.half
        self.ax.set_xlim(-h, h); self.ax.set_ylim(-h, h); self.ax.set_zlim(-h, h)
        self.ax.set_box_aspect((1, 1, 1))
        self.ax.set_xlabel("x - xc [ckpc/h]"); self.ax.set_ylabel("y - yc [ckpc/h]"); self.ax.set_zlabel("z - zc [ckpc/h]")
        self.ax.view_init(elev=30, azim=-60)

    def on_key(self, ev):
        k = ev.key
        if k in ("x", "y", "z"):
            self.axis = "xyz".index(k)
        elif k in ("up", "down", "shift+up", "shift+down"):
            step = 8 if "shift" in k else 2
            self.index = int(np.clip(self.index + (step if k.endswith("up") else -step), 0, self.n - 1))
        elif k == "a":
            self.slab = not self.slab
        elif k == "s":
            self.surfaces_on = not self.surfaces_on
        elif k == "m":
            self.color_mode = "id" if self.color_mode == "mach" else "mach"
        elif k == "r":
            self.reset_view()
        else:
            return
        self.redraw()


# ------------------------------------------------------------------ CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("particles", nargs="+",
                   help="one or more *_particles.h5 files written by volna-find, or a series.json manifest; "
                        "several files become an animated time series (sorted by scale factor)")
    p.add_argument("--backend", choices=["web", "mpl"], default="web")
    p.add_argument("-o", "--out", default=None,
                   help="output prefix; the web backend writes <prefix>_viewer.html and --screenshot without a "
                        "path writes <prefix>_view_mpl.png. Default: volna-find's prefix, i.e. the particles "
                        "file without '_particles.h5', or without its extension if it doesn't end that way; "
                        "<dir>/series for a time series. A value ending in .html is used as the page's full path")
    p.add_argument("--no-open", action="store_true", help="do not open the browser (web backend)")
    p.add_argument("--no-gzip", action="store_true", help="embed raw instead of gzip-compressed data (larger file)")
    p.add_argument("--worker-grid", type=int, default=96,
                   help="series: resolution of the shock grids the page deposits while animating (default 96)")
    p.add_argument("--grid", type=int, default=None, help="temperature grid cells per axis (default 128 web, 160 mpl)")
    p.add_argument("--half-size", type=float, default=None, help="half box size shown, ckpc/h (default 3 R200)")
    p.add_argument("--radius", type=float, default=None,
                   help="restrict everything to a sphere this many R200c around the centre")
    p.add_argument("--radius-kpc", type=float, default=None,
                   help="restrict everything to a sphere this many comoving kpc/h around the centre "
                        "(overrides --radius)")
    p.add_argument("--surfaces", type=int, default=30, help="number of largest surfaces shown initially")
    p.add_argument("--max-points", type=int, default=150000)
    p.add_argument("--color", choices=["mach", "id"], default="mach", help="(mpl) initial colouring")
    p.add_argument("--min-mach", type=float, default=1.0, help="(mpl) minimum Mach shown")
    p.add_argument("--screenshot", nargs="?", const="", default=None, metavar="PNG",
                   help="(mpl) render off-screen to this PNG (default <prefix>_view_mpl.png when given without a path)")
    p.add_argument("--snapshot", default=None,
                   help="only needed if the particle file was written with volna-find's "
                        "--no-snapshot-fields (no Coordinates/Temperature) and its recorded 'snapshot_path' "
                        "attribute doesn't resolve; single-file use only, not a series")
    args = p.parse_args(argv)
    if args.screenshot and args.screenshot.endswith((".h5", ".hdf5", ".json")):
        # --screenshot takes an optional path, so `--screenshot x_particles.h5 ...` would swallow an input file
        p.error(f"--screenshot {args.screenshot}: that looks like an input file, not an image; put --screenshot "
                f"after the particles files or give it a .png path")

    datas = load_series(args.particles, snapshot=args.snapshot)
    r200 = datas[0]["r200"]
    radius = args.radius_kpc if args.radius_kpc is not None else (args.radius * r200 if args.radius is not None else None)
    first = datas[0]["path"]
    if args.out is not None:
        prefix = args.out
    elif len(datas) == 1 or args.backend == "mpl":      # mpl only ever shows the first snapshot
        prefix = default_prefix(first)
    else:
        prefix = os.path.join(os.path.dirname(first), "series")
    if args.backend == "web":
        # an -o ending in .html is taken as the page's full path, as before -o became a prefix
        out = prefix if prefix.endswith(".html") else prefix + "_viewer.html"
        title = (os.path.basename(default_prefix(first)) if len(datas) == 1
                 else f"{os.path.basename(os.path.dirname(first)) or 'series'} ({len(datas)} snapshots)")
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        write_web_viewer(datas, out, grid_n=args.grid or (160 if len(datas) == 1 else 128),
                         half=args.half_size, radius=radius, n_show=args.surfaces,
                         max_points=args.max_points, title=title, gz=not args.no_gzip,
                         worker_n=max(32, args.worker_grid))
        if not args.no_open:
            webbrowser.open("file://" + os.path.abspath(out))
    else:
        data = datas[0]
        v = MplViewer(data, grid_n=args.grid or 160, half=args.half_size, radius=radius,
                      color=args.color, n_surfaces=args.surfaces, min_mach=args.min_mach,
                      max_points=min(args.max_points, 60000), interactive=args.screenshot is None)
        if args.screenshot is not None:
            shot = args.screenshot or prefix + "_view_mpl.png"
            os.makedirs(os.path.dirname(shot) or ".", exist_ok=True)
            v.fig.savefig(shot, dpi=130)
            print("wrote", shot)
        else:
            v.plt.show()


if __name__ == "__main__":
    main()
