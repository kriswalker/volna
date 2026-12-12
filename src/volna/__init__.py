"""volna -- find connected shock surfaces in the intracluster medium of
GADGET/GIZMO-style HDF5 snapshots.

Command-line tools (installed with the package):

    volna-find      find shock surfaces in one snapshot or a time series
    volna-visuals   three-axis temperature poster with the surfaces overlaid
    volna-view      interactive 3D (WebGL) or matplotlib viewer

The library API re-exported here is the part that is useful from Python;
the plotting modules (``volna.make_visuals``, ``volna.view_shocks``) are not
imported by default because ``make_visuals`` switches matplotlib to the Agg
backend on import.
"""

from importlib.metadata import PackageNotFoundError, version

from .dclasses import Gas, ShockResult
from .halo import find_center, find_r200, select_tracers, tracer_center
from .ioshocks import load_gas, read_header, write_outputs
from .units import SnapshotUnits, snapshot_units
from .shock_finder import (
    find_shocks,
    mach_from_rho_jump,
    mach_from_T_jump,
    mach_from_velocity_jump,
    propagation_direction,
    rh_rho_ratio,
    rh_T_ratio,
    surface_table,
)

try:
    __version__ = version("volna")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "Gas",
    "ShockResult",
    "find_center",
    "find_r200",
    "select_tracers",
    "tracer_center",
    "load_gas",
    "read_header",
    "write_outputs",
    "find_shocks",
    "surface_table",
    "propagation_direction",
    "mach_from_T_jump",
    "mach_from_rho_jump",
    "mach_from_velocity_jump",
    "rh_T_ratio",
    "rh_rho_ratio",
    "SnapshotUnits",
    "snapshot_units",
    "__version__",
]
