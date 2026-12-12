"""Physical constants and the snapshot's system of units.

volna works internally in one fixed set of units -- comoving kpc/h,
1e10 Msun/h and km/s, the GADGET/GIZMO defaults -- and converts snapshot data
to them as it reads (`ioshocks.load_gas`, `halo`, `utils.fetch_gas_fields`).
Everything volna writes (positions, R200c, the *_kpch and *_1e10msunh
attributes, the surface table) is therefore in these units whatever the
snapshot used.

`snapshot_units` finds the snapshot's own units: explicit values (volna-find's
--unit-* options) win, then the snapshot's attributes, then the defaults (with
a warning, as nothing in the file confirms them). As in GADGET's parameter
file, the length and mass units are per h (cm/h, g/h) and the velocity unit is
plain cm/s.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import h5py
import numpy as np

GAMMA = 5.0 / 3.0

# physical constants (cgs)
K_B = 1.380649e-16
M_P = 1.67262192e-24
MSUN = 1.98847e33
KPC = 3.0856776e21
KM = 1.0e5
G_CGS = 6.6743e-8

# volna's working units (= the GADGET/GIZMO defaults): snapshot data are converted to these on reading
UNIT_LENGTH_CM = KPC               # per h, comoving
UNIT_MASS_G = 1.0e10 * MSUN        # per h
UNIT_VEL_CMS = KM

# Attribute names a snapshot may record its units under: GADGET-4 / AREPO / EAGLE
# (`UnitLength_in_cm`, ...) and GIZMO (`UnitLength_In_CGS`, ...). Matched case-insensitively.
UNIT_ATTRS = {
    "length": ("UnitLength_in_cm", "UnitLength_In_CGS"),
    "mass": ("UnitMass_in_g", "UnitMass_In_CGS"),
    "velocity": ("UnitVelocity_in_cm_per_s", "UnitVelocity_In_CGS"),
}
UNIT_GROUPS = ("Header", "Parameters", "Units")     # searched in this order
# GADGET-4 / AREPO also give each dataset a `to_cgs` factor; used if no group attribute has the unit
UNIT_DATASETS = {"length": "PartType0/Coordinates", "mass": "PartType0/Masses",
                 "velocity": "PartType0/Velocities"}

# what each snapshot field's code unit is made of, for converting it to volna's units
FIELD_DIMENSION = {"Coordinates": "length", "SmoothingLength": "length", "Masses": "mass",
                   "Velocities": "velocity", "Density": "density", "InternalEnergy": "energy"}


@dataclass(frozen=True)
class SnapshotUnits:
    """A snapshot's code units in cgs (length and mass per h), and where each
    value came from ('option', 'Header/UnitLength_in_cm', ..., or 'default')."""
    length_cm: float = UNIT_LENGTH_CM
    mass_g: float = UNIT_MASS_G
    velocity_cms: float = UNIT_VEL_CMS
    source: dict = field(default_factory=lambda: {"length": "default", "mass": "default",
                                                  "velocity": "default"}, compare=False)

    # factors that take a snapshot value to volna's working units
    @property
    def length(self) -> float:
        return self.length_cm / UNIT_LENGTH_CM

    @property
    def mass(self) -> float:
        return self.mass_g / UNIT_MASS_G

    @property
    def velocity(self) -> float:
        return self.velocity_cms / UNIT_VEL_CMS

    @property
    def density(self) -> float:
        return self.mass / self.length**3

    @property
    def energy(self) -> float:          # specific internal energy, (velocity unit)^2
        return self.velocity**2

    def factor(self, field_name: str) -> float:
        """Conversion factor for a snapshot field (1 for dimensionless or unknown fields)."""
        dim = FIELD_DIMENSION.get(field_name)
        return getattr(self, dim) if dim else 1.0

    @property
    def is_identity(self) -> bool:
        return all(np.isclose(v, 1.0, rtol=1e-6, atol=0) for v in (self.length, self.mass, self.velocity))

    def describe(self) -> str:
        """e.g. 'length 3.086e+21 cm/h (Header/UnitLength_in_cm), mass ... '."""
        return ", ".join(f"{name} {val:.4g} {unit} ({self.source[name]})" for name, val, unit in
                         (("length", self.length_cm, "cm/h"), ("mass", self.mass_g, "g/h"),
                          ("velocity", self.velocity_cms, "cm/s")))

    def to_attrs(self) -> dict:
        """Attributes recording these units in a volna output file."""
        return {"snapshot_unit_length_cm": self.length_cm, "snapshot_unit_mass_g": self.mass_g,
                "snapshot_unit_velocity_cms": self.velocity_cms,
                "snapshot_unit_source": [f"{k}: {self.source[k]}" for k in ("length", "mass", "velocity")]}

    @classmethod
    def from_attrs(cls, attrs) -> "SnapshotUnits":
        """Units recorded in a volna output file by `to_attrs`; files written
        before volna recorded them assumed the defaults."""
        if "snapshot_unit_length_cm" not in attrs:
            return cls()
        return cls(float(attrs["snapshot_unit_length_cm"]), float(attrs["snapshot_unit_mass_g"]),
                   float(attrs["snapshot_unit_velocity_cms"]),
                   source={k: "particles file" for k in ("length", "mass", "velocity")})


def _find_attr(attrs, names) -> tuple[str, float] | None:
    lower = {k.lower(): k for k in attrs.keys()}
    for n in names:
        k = lower.get(n.lower())
        if k is not None:
            v = np.asarray(attrs[k]).ravel()
            if v.size == 1 and np.isfinite(v[0]) and v[0] > 0:
                return k, float(v[0])
    return None


def _from_snapshot(f: h5py.File, quantity: str) -> tuple[float, str] | None:
    """The snapshot's own value for one unit, and where it was found."""
    for g in UNIT_GROUPS:
        if g in f:
            hit = _find_attr(f[g].attrs, UNIT_ATTRS[quantity])
            if hit is not None:
                return hit[1], f"{g}/{hit[0]}"
    ds = UNIT_DATASETS[quantity]
    if ds in f:
        hit = _find_attr(f[ds].attrs, ("to_cgs",))
        if hit is not None:
            return hit[1], f"{ds}.to_cgs"
    return None


def comoving_integration(f: h5py.File) -> bool | None:
    """The snapshot's ComovingIntegrationOn flag, or None if it doesn't record it."""
    for g in ("Parameters", "Header"):
        if g in f:
            for k in f[g].attrs.keys():
                if k.lower() == "comovingintegrationon":
                    return bool(np.asarray(f[g].attrs[k]).ravel()[0])
    return None


def snapshot_units(f: h5py.File, length_cm: float | None = None, mass_g: float | None = None,
                   velocity_cms: float | None = None, warn=None) -> SnapshotUnits:
    """The snapshot's units. Each explicitly given value is used as is (with
    a warning through `warn` if the snapshot records a different one);
    otherwise the snapshot's attribute is used; otherwise the GADGET/GIZMO
    default, with a warning that the snapshot doesn't confirm it."""
    given = {"length": length_cm, "mass": mass_g, "velocity": velocity_cms}
    defaults = {"length": UNIT_LENGTH_CM, "mass": UNIT_MASS_G, "velocity": UNIT_VEL_CMS}
    values, source = {}, {}
    for q in ("length", "mass", "velocity"):
        found = _from_snapshot(f, q)
        if given[q] is not None:
            if given[q] <= 0:
                raise ValueError(f"the {q} unit must be positive, got {given[q]}")
            values[q], source[q] = float(given[q]), "option"
            if found is not None and not np.isclose(found[0], given[q], rtol=1e-3) and warn:
                warn(f"warning: using the given {q} unit {given[q]:.4g}, but the snapshot records "
                     f"{found[0]:.4g} ({found[1]})")
        elif found is not None:
            values[q], source[q] = found
        else:
            values[q], source[q] = defaults[q], "default"
    missing = [q for q in source if source[q] == "default"]
    if missing and warn:
        opts = " ".join(f"--unit-{q}" for q in missing)
        what = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " or " + missing[-1]
        warn(f"warning: the snapshot doesn't record its {what} unit; assuming the GADGET/GIZMO "
             f"default{'s' if len(missing) > 1 else ''} (1 kpc/h, 1e10 Msun/h, 1 km/s). If that's wrong, "
             f"give {opts}")
    return SnapshotUnits(values["length"], values["mass"], values["velocity"], source=source)
