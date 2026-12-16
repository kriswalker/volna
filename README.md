# volna

volna is a Python package for the identification, characterization, and visualization of
connected shock surfaces in the intracluster medium of simulated galaxy clusters.

The code is designed to post-process existing simulation outputs and currently accepts GADGET/GIZMO-style HDF5 snapshots.

## Installation

Python 3.10 or newer. Clone the repository and install it:

```bash
git clone https://github.com/kriswalker/volna.git
cd volna
pip install .            # or: pip install -e .  for a development install
```

Dependencies: numpy ≥ 2.0, scipy ≥ 1.13, h5py ≥ 3.10, and matplotlib ≥ 3.8.

For speed, also install [Numba](https://numba.pydata.org) (≥ 0.60), which the
`fast` extra does: `pip install ".[fast]"`. volna then compiles the gradient
and velocity-dispersion steps, which makes them about 15 times faster on one
core and runs them on several cores. The compiled code is cached, so the
compilation (about 1 s) happens only on the first run. Without Numba, volna
uses NumPy versions that give the same results to rounding. Set
`VOLNA_NO_NUMBA=1` to use them even when Numba is installed.

volna uses the CPUs the process is allowed to run on (under SLURM, the ones
the job was given), not every core of the node. Set `VOLNA_WORKERS` to
choose the number of threads yourself.

## Quick start

volna can be run as an executable from the command line like so:

```bash
volna-find /path/to/snap_121.hdf5 -o output/snap_121      # find shocks
volna-visuals output/snap_121_particles.h5                # temperature poster
volna-view output/snap_121_particles.h5                   # 3D in-browser viewer
```

A full list of options for each command can be displayed by running them bare with `--help`.

Each command can also be run as a module, e.g. `python -m volna.shock_finder`, or inside a Python script by importing `volna`:

```python
import h5py
import volna

with h5py.File("snap_121.hdf5") as f:
    hdr = volna.read_header(f)
    centre = volna.find_center(f)
    r200, m200 = volna.find_r200(f, centre, hdr)
    gas = volna.load_gas(f, centre, r_inner=3 * r200, r_outer=3.45 * r200, nh_max=0.1)

res = volna.find_shocks(gas)                  # a volna.ShockResult
rows = volna.surface_table(gas, res, centre, r200)
```

## What the finder does

The algorithm is Lagrangian: it works on the particles directly. It follows
the grid-based finders of Ryu et al. (2003) and Skillman et al. (2008), and
the Voronoi-mesh finder of Schaal & Springel (2015).

1. **Region.** The cluster centre is the gas particle with the deepest
   potential, refined with a shrinking sphere over gas and dark matter.
   R200c is measured from all particle species. Gas within 3 R200c (default)
   is analysed, plus a margin so that particles near the boundary still have
   full neighbour stencils. Alternatively, the centre and R200c can be supplied
   by the user.
2. **Gradients.** ln ρ, ln T and the peculiar velocity are fitted with a
   kernel-weighted linear least-squares fit over the 32 nearest neighbours.
   This "renormalised" gradient is exact for linear fields on a disordered
   particle set, which the plain SPH gradient is not.
3. **Shock zone.** A particle is a candidate when all of the following hold:
   - ∇·v < 0 (compression);
   - ∇T·∇ρ > 0, which rejects cold fronts and contact discontinuities;
   - ∇T·∇S > 0, i.e. entropy rises with T across the shock;
   - the compression exceeds 5% of the sound speed per kernel radius;
   - the temperature changes by more than 2% per kernel radius.

   The last two remove quiescent gas whose tiny gradients pass the sign tests
   by chance. Star-forming, wind, and ISM-density particles are never
   candidates.
4. **Jump conditions.** The shock normal is −∇T/|∇T|, pointing upstream.
   From each candidate the code walks along +n and −n in steps of half a
   kernel radius until it leaves the shock zone, and samples the pre- and
   post-shock state there. Three independent Mach numbers follow from the
   temperature, density and normal-velocity jumps through the
   Rankine–Hugoniot relations. By default a particle must have M_T ≥ 1.3 and
   M_v ≥ 1.15. Requiring two independent estimates to agree removes
   noise-driven "shocks" in the hot core.
5. **Thinning.** The zone is several particles thick. Only particles whose
   velocity divergence is the most negative among zone neighbours along the
   normal (stencil test) and along the whole pre/post walk (ray test) are
   kept as surface particles.
6. **Connected surfaces.** Two surface particles are linked if they are
   closer than 0.6 kernel radii. Each particle is also linked to its 2
   nearest surface particles within one kernel radius, which closes the gaps
   that thinning leaves in a sheet one particle thick. A link is kept only
   when the two normals agree to within 60° and the two Mach numbers are
   within a factor of 3. The connected components of this graph are the
   shock surfaces. Components with fewer than 20 particles are dropped, and
   the rest are numbered by size.

Every threshold is a command-line option. The linking rules affect the answer
most. With a linking radius of 0.75 kernel radii, or with nearest-neighbour
links to 6 particles, the whole shock network of a cluster percolates into
one component. With a radius of 0.5 and no nearest-neighbour links, a
synthetic planar sheet fragments into a dozen pieces. The defaults keep the
synthetic sheet in one piece and split a cluster into separate inner and
outer fronts.

## Outputs of `volna-find`

**`<prefix>_particles.h5`** has one entry per gas particle in the analysis
region: particle IDs, snapshot index, coordinates, temperature, density,
radius, the zone/shocked/surface flags, the surface ID (−1 = none), shock
normal, ∇·v, gradients, the three Mach numbers, pre- and post-shock T and ρ,
upstream sound speed and velocity, local velocity dispersion, walk lengths,
dissipated energy flux (erg s⁻¹ cm⁻²), area (kpc²) and dissipated energy per
particle (erg s⁻¹).

- Positions are comoving kpc/h and densities 10¹⁰ M☉/h per (kpc/h)³,
  whatever units the snapshot used (see *Units and assumptions*). Every
  dataset is gzip-compressed.
- The file attributes record the centre, R200c, M200c, cosmology, the path
  of the source snapshot, the snapshot's units (`snapshot_unit_length_cm`,
  `snapshot_unit_mass_g`, `snapshot_unit_velocity_cms` and where each came
  from, `snapshot_unit_source`), the volna version that wrote the file
  (`volna_version`) and every command-line argument.
- When surfaces were found, the `mean_abs_normal` attribute gives the
  dissipation-weighted mean of |n| per axis over all surface particles. This
  is not the mean normal vector, which cancels for a pair of opposite fronts.
  The axis with the smallest value is the best line of sight for seeing the
  fronts edge-on.

`--no-snapshot-fields` leaves `Coordinates`, `Density` and `Temperature` out
of the file to save on disk space. These are raw snapshot values, with `Temperature`
(if not supplied by the snapshot) able to be cheaply recomputed from `InternalEnergy`, `ElectronAbundance` and `Metallicity`. `ParticleIDs` and `SnapshotIndex` are
always kept. `volna-visuals` and `volna-view` recompute any missing field with
`volna.utils.fetch_gas_fields()`. They read the snapshot given with
`--snapshot` or, if that option is not given, the one at the path in the
file's `snapshot_path` attribute. Use `--snapshot` if the snapshot has moved.

`--slim` further saves on disk space by leaving out the finder diagnostics `GradLnT`,
`GradLnRho` and `DivVelocity`, and stores `ShockNormal` and `sigma_v` only in the
shock zone (`InShockZone`), NaN elsewhere. Such files carry the attributes `slim_format`, `slim_dropped` and `slim_zone_only`.

**`<prefix>_surfaces.csv`** has one row per surface with:

- particle count and area;
- area-weighted median, mean and maximum Mach number;
- median pre- and post-shock temperature;
- total dissipated energy (erg s⁻¹): the thermal energy generated beyond
  adiabatic compression;
- centroid, and its radial distance in kpc/h and in units of R200;
- mean normal and its radial orientation (+1 = moving outward);
- the whole-analysis `mean_abs_normal` vector, repeated in every row as
  `mean_abs_nx/ny/nz`.

**`<prefix>_overview.png`** is a quick-look figure. Along each of the three
axes it shows a temperature slab with the surface particles and a projection
of the largest surfaces. It also shows the area-weighted Mach distribution.
`--no-plot` skips it.

## Time series

Give `volna-find` several snapshots and `-o` becomes a directory:

```bash
volna-find /path/to/snap_12*.hdf5 -o output/series
```

- Each snapshot gets its own particle file, surface table and overview
  figure.
- `output/series/series.json` lists them in time order, with the centre,
  R200c and M200c of each.
- One core is followed through the whole series. The earliest snapshot is
  centred on its potential minimum, and its 2000 most-bound dark-matter
  particles are remembered. In every later snapshot the shrinking sphere
  starts from the median position of those same particles. This matters in
  a merger, where the potential minimum can jump between the two cores from
  one snapshot to the next.
- `--no-track` centres each snapshot independently instead.

## Rendered poster: `volna-visuals`

```bash
volna-visuals output/snap_121_particles.h5
```

Writes `output/snap_121_poster.png`: the gas temperature projected along the x, y and z
axes, with the shock-surface particles overlaid and coloured by Mach number.

- `--radius` sets the region, in units of R200c (default 3, the region
  `volna-find` analyses by default).
- `--radius-kpc` sets the region in comoving kpc/h instead.
- `--npix` sets the pixels per panel (default 900).
- `--slab` restricts each projection to a slab of that thickness (comoving
  kpc/h) centred on the cluster. The default projects through the full depth.
- `-o PREFIX` writes `PREFIX_poster.png` instead.

Given a `series.json`, it renders the last snapshot in the series.

## Interactive viewer: `volna-view`

```bash
volna-view output/snap_121_particles.h5 --radius 2
```

Writes `output/snap_121_viewer.html` and opens it in the browser. `-o PREFIX`
writes `PREFIX_viewer.html` instead; a value ending in `.html` is used as the
page's full path.

- `--radius` (in R200c), `--radius-kpc` and `--half-size` (ckpc/h) set the
  region shown.
- The page contains all of its data. It loads only three.js from cdnjs, so
  it needs a network connection the first time it is opened and can be
  shared as a single file. With the default 160³ grid it is about 22 MB;
  `--grid 128` halves that.
- Volume rendering and shock sheets need WebGL2. Without it the page falls
  back to slices and discs.

**Gas.** The colour is log₁₀ T. The temperature is sampled at grid-cell
centres by inverse-distance weighting over the 8 nearest particles, so jumps
at shocks survive at grid resolution.

- **volume** (the default) ray-marches the grid. Its controls:
  - **contours** draws nested iso-temperature shells, so a shock appears as
    shells bunching together;
  - **edges** adds opacity where the gradient is steep;
  - **shading** lights the shells by their gradient.
- **slices** shows movable x, y and z planes through the centre.
- **both** overlays the slices on the volume.

**Shock surfaces** can be drawn in four ways:

- **sheets** (the default): smooth, lit, ray-marched isosurfaces;
- **discs**: one disc per particle, oriented along its normal;
- **arrows**: one arrow per particle along its direction of motion, longer
  for higher Mach number;
- **points**.

They can be coloured by Mach number or by surface ID. They can be filtered by
minimum Mach number, by the number of largest surfaces shown, per surface,
or to only those near the current slice. A table lists every surface;
clicking a row flies the camera there.

**Controls.** Drag to rotate, scroll to zoom, and right-drag or shift-drag to
pan. The keys are:

- `r`: reset the view;
- `v`: cycle the gas rendering;
- `1`, `2`, `3`: toggle the slices;
- `s`: cycle the sheet style;
- `x`, `y`, `z`: look down an axis.

**Series.** Give it a `series.json`, or several particle files, and the page
gets play, step and smooth-interpolation controls (`space` plays and pauses;
`,` and `.` step back and forward). Fronts in consecutive snapshots are
paired by a turbulence-aware matcher. It predicts each front's displacement
from the upstream gas velocity plus M·c_s along the normal, smooths the
prediction over the surface, and searches within a radius set by the local
velocity dispersion. Paired fronts then move along cubic Hermite paths
between snapshots, and unpaired ones fade in and out.

**Matplotlib fallback.** `--backend mpl` shows one temperature slice and the
surface particles in a slab around it. `--screenshot` renders it off-screen
to `<prefix>_view_mpl.png`, or to the path given after it.

## Units and assumptions

- volna works in comoving kpc/h, 10¹⁰ M☉/h and km/s (the GADGET/GIZMO
  defaults). It converts snapshot data to these as it reads them, and
  everything it writes is in these units.
- `volna-find` takes the snapshot's own units from, in order:
  1. `--unit-length CM`, `--unit-mass G` and `--unit-velocity CM_PER_S`,
     which have the same meaning as GADGET's `UnitLength_in_cm` (cm/h),
     `UnitMass_in_g` (g/h) and `UnitVelocity_in_cm_per_s` (cm/s);
  2. attributes in the snapshot's `Header`, `Parameters` or `Units` group,
     spelled `UnitLength_in_cm` etc. (GADGET-4, AREPO, EAGLE) or
     `UnitLength_In_CGS` etc. (GIZMO), in any letter case;
  3. the `to_cgs` attribute of `PartType0/Coordinates`, `Masses` or
     `Velocities` (GADGET-4, AREPO);
  4. the defaults, 3.085678e21 cm/h, 1.989e43 g/h and 1e5 cm/s, with a
     warning, since nothing in the file confirms them.

  Each unit is looked up separately. A given value that disagrees with the
  snapshot's is used, with a warning. The units and their sources are
  printed at the start of each run. For example, for a snapshot in Mpc/h
  that doesn't record it:

  ```bash
  volna-find snap_121.hdf5 -o output/snap_121 --unit-length 3.085678e24
  ```

- `--center` is in the snapshot's length unit; `--r200` and `--radius-kpc`
  are in comoving kpc/h.
- `volna-visuals` and `volna-view` read the units from the particles file,
  for re-reading fields from the snapshot (`--no-snapshot-fields`). Files
  written before volna recorded them are taken to be in the defaults.
- The snapshot must be from a comoving cosmological run: velocities are
  multiplied by √a, and a snapshot that records `ComovingIntegrationOn = 0`
  is refused. Lengths and masses are per h, as in GADGET.
- γ = 5/3.
- The mean molecular weight is computed from `ElectronAbundance` and, when
  present, `Metallicity`.
- Gas particles that are star forming, wind-delayed or denser than `--nh-max`
  (default 0.1 cm⁻³) are excluded.
- Areas and energies in the outputs are physical cgs (areas are also given
  in kpc²).

## Tests

The tests need pytest, which the `test` extra installs. From this directory:

```bash
pip install -e ".[test]"
pytest
```

The tests check the Rankine–Hugoniot inversions and recover a synthetic
planar Mach 3 shock from a random particle set. They require one surface at
the correct position and normal, M = 3.0 from all three jump conditions, and
no false detections. `tests/test_units.py` checks where the units are read
from, and that a snapshot written in Mpc/h, 10⁸ M☉/h and 10 km/s gives the
same centre, R200c and gas fields as the same snapshot in the defaults.
`tests/test_derivative.py` checks that the Numba and NumPy gradients agree
(skipped without Numba), and `tests/test_halo.py` that the centre, tracers
and R200c don't depend on how the snapshot is read in blocks.

## References

- Ryu D., Kang H., Hallman E., Jones T. W., 2003, ApJ, 593, 599
- Skillman S. W., O'Shea B. W., Hallman E. J., Burns J. O., Norman M. L., 2008, ApJ, 689, 1063
- Schaal K., Springel V., 2015, MNRAS, 446, 3992

## License

MIT; see `LICENSE`.
