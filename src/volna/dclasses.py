from dataclasses import dataclass, field
import numpy as np

@dataclass
class Gas:
    """Gas particle fields inside the padded selection region."""
    pos: np.ndarray            # (N,3) comoving kpc/h
    vel: np.ndarray            # (N,3) peculiar km/s
    rho: np.ndarray            # code units
    u: np.ndarray              # (km/s)^2
    hsml: np.ndarray           # kernel support radius, comoving kpc/h
    mass: np.ndarray           # code units
    T: np.ndarray              # K
    mu: np.ndarray             # mean molecular weight
    nH: np.ndarray             # cm^-3 (physical)
    ids: np.ndarray
    excluded: np.ndarray       # bool, not eligible as shock particles
    r: np.ndarray              # distance from centre, comoving kpc/h
    inner: np.ndarray          # bool, inside the analysis radius (not margin)
    a: float
    h: float
    extra: dict = field(default_factory=dict)


@dataclass
class ShockResult:
    zone: np.ndarray           # bool: passes gradient criteria (before Mach cut)
    shocked: np.ndarray        # bool: zone and M >= M_min
    surface: np.ndarray        # bool: thinned surface particles
    surface_id: np.ndarray     # int: component id (-1 if none)
    normal: np.ndarray         # (N,3), points upstream
    divv: np.ndarray
    grad_lnT: np.ndarray
    grad_lnrho: np.ndarray
    mach_T: np.ndarray
    mach_rho: np.ndarray
    mach_v: np.ndarray
    mach: np.ndarray           # the Mach number actually used
    T_pre: np.ndarray
    T_post: np.ndarray
    rho_pre: np.ndarray
    rho_post: np.ndarray
    cs_pre: np.ndarray         # km/s
    vn_pre: np.ndarray         # upstream gas velocity along the normal, km/s (peculiar)
    v_pre: np.ndarray          # (N,3) upstream gas velocity, km/s (peculiar)
    sigma_v: np.ndarray        # local velocity dispersion of the gas in the stencil, km/s
    walk_pre: np.ndarray       # walk distance (kernel radii)
    walk_post: np.ndarray
    ediss_flux: np.ndarray     # erg/s/cm^2 dissipated per unit area
    area: np.ndarray           # cm^2 per particle