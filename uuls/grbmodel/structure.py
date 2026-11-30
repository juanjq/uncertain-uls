r"""Angular structure of the jet: kinetic energy per solid angle and initial Lorentz factor vs theta.

Every structure returns (eps(theta)/eps_c, Gamma_0(theta)) for angles theta from the jet axis.

Gaussian, Nava/Ronchini convention (default, study 2 owner decision 2026-11-25):

    eps(theta)     = eps_c exp(-theta^2 / (2 theta_c^2))
    Gamma_0(theta) = (Gamma_c - 1) exp(-theta^2 / (2 theta_c^2)) + 1

(Nava 2020 Eqs. 2-3; Ronchini et al. 2022). theta_c is the standard deviation of the energy profile.

Gaussian, Abe convention (`convention="abe"`, what the old code gwuls.grb_phenomenological used):

    eps(theta)     = eps_c exp(-theta^2 / theta_c,Abe^2)                 (Abe+26 Eq. 1 as extracted)
    Gamma_0(theta) = (Gamma_c - 1) exp(-theta^2 / (2 theta_c,Abe^2)) + 1 (Abe+26 Eq. 2)

The energy profiles coincide for theta_c,Abe = sqrt(2) theta_c. The Lorentz-factor profiles do not
then coincide: with the same number in both formulas, Gamma_0(theta) is identical and only the
energy profile differs (the Nava energy profile is wider by sqrt(2)); with theta_c,Abe = sqrt(2)
theta_c, the energy profiles agree and the Abe Gamma_0 profile is wider by sqrt(2). So the two
conventions are different jets, not a relabelling. Population priors on theta_c (Fong+15, median
14.1 deg) are used unchanged in either convention.

theta_max (Abe Sec. 3.1) is where Gamma_0(theta_max) = 5, capped at 90 deg; elements beyond it are
left out of the off-axis integral. For the Gaussian it is theta_c sqrt(2 ln((Gamma_c-1)/4)) in both
conventions (Gamma_0 is the same function of theta_c in both).

Top hat: eps = eps_c, Gamma_0 = Gamma_c for theta <= theta_c; nothing outside (theta_max = theta_c).

Power law (not in the recipe; illustrative, indices must be chosen by the user):

    eps(theta)     = eps_c [1 + (theta/theta_c)^2]^(-a/2)
    Gamma_0(theta) = (Gamma_c - 1) [1 + (theta/theta_c)^2]^(-b/2) + 1
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GAMMA0_FLOOR = 5.0
KINDS = ("gaussian", "tophat", "powerlaw")
CONVENTIONS = ("nava", "abe")


def gaussian(theta_deg, theta_c_deg, gamma_c, convention: str = "nava"):
    """(eps/eps_c, Gamma_0) of the Gaussian jet. `convention="abe"` is bit for bit the old
    `jet_structure` (old `ph:268-294`)."""
    if convention not in CONVENTIONS:
        raise ValueError(f"convention must be one of {CONVENTIONS}, got {convention!r}")
    theta = np.radians(np.asarray(theta_deg, dtype=float))
    theta_c = np.radians(np.asarray(theta_c_deg, dtype=float))
    if convention == "abe":
        eps = np.exp(-(theta ** 2) / (theta_c ** 2))
    else:
        eps = np.exp(-(theta ** 2) / (2.0 * theta_c ** 2))
    gamma0 = (np.asarray(gamma_c, dtype=float) - 1.0) * np.exp(-(theta ** 2) / (2.0 * theta_c ** 2)) + 1.0
    return eps, gamma0


def tophat(theta_deg, theta_c_deg, gamma_c):
    inside = np.asarray(theta_deg, dtype=float) <= np.asarray(theta_c_deg, dtype=float)
    eps = np.where(inside, 1.0, 0.0)
    gamma0 = np.where(inside, np.asarray(gamma_c, dtype=float), 1.0)
    return eps, gamma0


def powerlaw(theta_deg, theta_c_deg, gamma_c, a: float, b: float):
    x2 = (np.asarray(theta_deg, dtype=float) / np.asarray(theta_c_deg, dtype=float)) ** 2
    eps = (1.0 + x2) ** (-0.5 * a)
    gamma0 = (np.asarray(gamma_c, dtype=float) - 1.0) * (1.0 + x2) ** (-0.5 * b) + 1.0
    return eps, gamma0


def theta_max_deg(theta_c_deg, gamma_c, kind: str = "gaussian", floor: float = GAMMA0_FLOOR,
                  b: float | None = None):
    """theta_max = min(90 deg, angle where Gamma_0 = floor); 0 if Gamma_c <= floor (old `ph:300-310`)."""
    theta_c_deg = np.asarray(theta_c_deg, dtype=float)
    gamma_c = np.asarray(gamma_c, dtype=float)
    if kind == "tophat":
        return np.where(gamma_c > floor, np.minimum(90.0, theta_c_deg), 0.0)
    ratio = (floor - 1.0) / (gamma_c - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "gaussian":
            th = theta_c_deg * np.sqrt(-2.0 * np.log(ratio))
        elif kind == "powerlaw":
            th = theta_c_deg * np.sqrt(ratio ** (-2.0 / b) - 1.0)
        else:
            raise ValueError(f"unknown structure {kind!r}")
    th = np.where(gamma_c > floor, th, 0.0)
    return np.minimum(90.0, np.nan_to_num(th, nan=90.0))


@dataclass(frozen=True)
class Structure:
    """A jet structure. kind: gaussian | tophat | powerlaw; convention (gaussian only): nava | abe;
    a, b: power-law indices; floor: Gamma_0 at theta_max."""
    kind: str = "gaussian"
    convention: str = "nava"
    a: float | None = None
    b: float | None = None
    floor: float = GAMMA0_FLOOR

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"structure kind must be one of {KINDS}, got {self.kind!r}")
        if self.kind == "gaussian" and self.convention not in CONVENTIONS:
            raise ValueError(f"convention must be one of {CONVENTIONS}")
        if self.kind == "powerlaw" and (self.a is None or self.b is None):
            raise ValueError("powerlaw structure needs explicit indices a and b")

    def __call__(self, theta_deg, theta_c_deg, gamma_c):
        """(eps/eps_c, Gamma_0) at theta_deg."""
        if self.kind == "gaussian":
            return gaussian(theta_deg, theta_c_deg, gamma_c, self.convention)
        if self.kind == "tophat":
            return tophat(theta_deg, theta_c_deg, gamma_c)
        return powerlaw(theta_deg, theta_c_deg, gamma_c, self.a, self.b)

    def theta_max_deg(self, theta_c_deg, gamma_c):
        return theta_max_deg(theta_c_deg, gamma_c, self.kind, self.floor, self.b)

    def describe(self) -> dict:
        d = {"kind": self.kind, "floor": self.floor}
        if self.kind == "gaussian":
            d["convention"] = self.convention
        if self.kind == "powerlaw":
            d.update(a=self.a, b=self.b)
        return d


GAUSSIAN_NAVA = Structure("gaussian", "nava")
GAUSSIAN_ABE = Structure("gaussian", "abe")   # the old code
