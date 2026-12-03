"""The phenomenological TeV afterglow recipe of Nava (2020) and Abe et al. (2026): parameters,
population priors, and the deterministic chain from them to the on-axis anchor and time scale.

Ported from gwuls.grb_phenomenological (lines 89-175, 185-261, 313-339, 525-575), physics unchanged.
Every constant is cited in `SOURCES` / `PARAMETERS`.

The chain (all vectorised, numpy broadcasting):

    E_peak ~ broken power law (Ghirlanda+16 Eq. 13; Abe+26 Eq. 3)
    E_gamma_iso = 1e51 erg 10^0.036 (E_peak / 670 keV)^1.1            Amati, no scatter (Abe Eq. 4)
    E_k_iso     = E_gamma_iso (1 - eta_gamma) / eta_gamma
    L_X_11h     = 8.5e43 erg/s (E_gamma_iso / 1e51 erg)^0.83 10^dlogLX  Berger 2014 (Abe Eq. 5)
    L_TeV_11h   = L_X_11h 10^log10_R                                  0.3-1 TeV (Abe Sec. 3.2)
    R_dec       = (17 E_k_iso / (16 pi m_p c^2 n Gamma_c^2))^(1/3)    (Abe Eq. 6)
    t_dec_core  = R_dec / (2 c Gamma_c^2)                             (prefactor assumed, as in the old code)

Conventions settled for study 2 (docs/design/study2.md Sec. 8):

* 11 h anchor. L_X_11h and L_TeV_11h are read at rest-frame time t' = 11 h. Neither Nava (2020) nor
  Abe et al. (2026) mention z when they build the on-axis light curve, and the old repo
  (docs/emission_model.md Sec. 8, `T_ANCHOR_S`) made the same reading; the model is stored in the
  rest frame. Reading it in the observer frame instead would move the anchor to t' = 11 h/(1+z),
  i.e. multiply the amplitude by (1+z)^|beta2| (1.46 at z = 0.3 for beta2 = -1.45; 1.06 at z = 0.04).
  `anchor_time_h` is a setting, so either reading can be run.
* t_dec uses the isotropic-equivalent kinetic energy of the core, E_k_iso (not the collimated
  energy): before spreading, each part of the jet decelerates like a spherical blast wave of its
  own isotropic energy. The old code was inconsistent (`sample_events` used the collimated one,
  `JetParams` the isotropic one); the isotropic one is ported (agreed with the owner).
* The Gaussian width convention lives in `structure.py` (Nava/Ronchini form by default).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import constants as const

from .. import priors as P

SOURCES = {
    "nava2020": 'L. Nava, "TeV counterparts of BNS mergers" (internal note, Jan 2020)',
    "abe2026": "Abe et al. 2026, ApJ 1004, 46 (CTAO Consortium)",
    "ghirlanda2016": "Ghirlanda et al. 2016, A&A 594, A84 (Eqs. 13, 15, model a mode values)",
    "berger2014": "Berger 2014, ARA&A 52, 43 (L_X,11h - E_iso relation)",
    "fong2015": "Fong et al. 2015, ApJ 815, 102 (theta_core distribution)",
    "ghirlanda2019": "Ghirlanda et al. 2019, Science 363, 968 (GRB 170817A Gamma_core)",
    "lamb_kobayashi2017": "Lamb & Kobayashi 2017, MNRAS 472, 4953 (off-axis element integral, Abe Sec. 3.4)",
    "blandford_mckee1976": "Blandford & McKee 1976, Phys. Fluids 19, 1130 (Gamma ~ t^-3/8, Abe Eq. 7)",
    "ronchini2022": "Ronchini et al. 2022, A&A 665, A97 (Gaussian structure exp(-theta^2/2theta_c^2))",
}

# --- constants (old `ph:110-175`) --------------------------------------------------------------
EPEAK_BREAK_KEV, EPEAK_INDEX_LO, EPEAK_INDEX_HI = 1400.0, -0.8, -2.6
EPEAK_MIN_KEV, EPEAK_MAX_KEV = 0.1, 1.0e5
AMATI_NORM, AMATI_SLOPE, AMATI_EPEAK_REF_KEV = 0.036, 1.1, 670.0
EISO_BREAK_ERG, EISO_INDEX_LO, EISO_INDEX_HI = 2.1e51, -0.728, -2.366
LOG10_THETA_CORE_DEG_MEAN, LOG10_THETA_CORE_DEG_STD = 1.15, 0.2
LOG10_GAMMA_CORE_MEAN, LOG10_GAMMA_CORE_STD = 2.3, 0.2
ETA_GAMMA = 0.2
N_ISM_CM3 = 0.1
BETA1_MEAN, BETA1_STD = 2.0, 0.05
BETA2_MEAN, BETA2_STD = -1.45, 0.48
LX11H_NORM, LX11H_SLOPE, LX11H_SCATTER_DEX = 8.5e43, 0.83, 0.5
LTEV_LX_RATIO_LOG10_SCATTER = 0.3
PHOTON_INDEX_MEAN, PHOTON_INDEX_STD = 2.2, 0.1
GAMMA0_FLOOR = 5.0                       # theta_max where Gamma_0 = 5 (Abe Sec. 3.1)
T_ANCHOR_S = 11.0 * 3600.0               # rest frame (see module docstring)
ANCHOR_BAND_TEV = (0.3, 1.0)             # Abe Sec. 3.2-3.3

_M_P_G = const.m_p.cgs.value
_C_CMS = const.c.cgs.value


# --- deterministic relations -------------------------------------------------------------------

def amati_egiso_erg(epeak_keV):
    """E_gamma_iso [erg] = 1e51 10^0.036 (E_peak/670 keV)^1.1 (Amati; Abe Eq. 4, Ghirlanda+16 Eq. 15)."""
    log10_e51 = AMATI_NORM + AMATI_SLOPE * np.log10(np.asarray(epeak_keV) / AMATI_EPEAK_REF_KEV)
    return (10.0 ** log10_e51) * 1.0e51


def amati_epeak_keV(egiso_erg):
    """Inverse of `amati_egiso_erg`."""
    return AMATI_EPEAK_REF_KEV * 10.0 ** ((np.log10(np.asarray(egiso_erg) / 1e51) - AMATI_NORM) / AMATI_SLOPE)


def _log_dinv_amati(egiso_erg):
    """log d E_peak / d E_gamma_iso."""
    e = np.asarray(egiso_erg, dtype=float)
    return np.log(amati_epeak_keV(e) / (AMATI_SLOPE * e))


def deceleration_time_s(ek_erg, gamma0, n_cm3=N_ISM_CM3):
    """t_dec [s, rest frame] = R_dec / (2 c Gamma_0^2), R_dec of Abe Eq. 6 (old `ph:313-322`)."""
    ek_erg = np.asarray(ek_erg, dtype=float)
    gamma0 = np.asarray(gamma0, dtype=float)
    r_dec_cm = (17.0 * ek_erg / (16.0 * np.pi * _M_P_G * _C_CMS ** 2 * n_cm3 * gamma0 ** 2)) ** (1.0 / 3.0)
    return r_dec_cm / (2.0 * _C_CMS * gamma0 ** 2)


def x_ray_luminosity_11h(e_gamma_iso_erg, dlogLX=0.0):
    """L_X,11h [erg/s] = Berger (2014) mean relation x 10^dlogLX (old `ph:325-331` with the scatter given)."""
    e51 = np.asarray(e_gamma_iso_erg, dtype=float) / 1.0e51
    return 10.0 ** (np.log10(LX11H_NORM) + LX11H_SLOPE * np.log10(e51) + np.asarray(dlogLX, dtype=float))


def tev_luminosity_11h(lx_11h_erg_s, log10_R=0.0):
    """L_TeV,11h [erg/s, 0.3-1 TeV] = L_X,11h 10^log10_R (old `ph:334-339` with the scatter given)."""
    return np.asarray(lx_11h_erg_s, dtype=float) * 10.0 ** np.asarray(log10_R, dtype=float)


# --- parameter table -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Parameter:
    name: str
    symbol: str
    unit: str
    kind: str            # amplitude | time | shape | spectrum | population_only | derived
    population: str      # human-readable population prior
    benchmark: float | None
    source: str
    atlas_range: tuple | None = None   # (lo, hi) covered by the atlas, None if not an atlas axis


PARAMETERS = {p.name: p for p in [
    Parameter("E_peak", "E_peak", "keV", "population_only",
              "broken PL, break 1.4 MeV, -0.8/-2.6, [0.1, 1e5] keV", None,
              "Ghirlanda+16 Eq. 13, Abe+26 Eq. 3"),
    Parameter("E_gamma_iso", "E_gamma,iso", "erg", "amplitude+time",
              "Amati of E_peak, no scatter; median 2.0e50", 2.0e50,
              "Abe+26 Eq. 4, Ghirlanda+16 Eq. 15"),
    Parameter("eta_gamma", "eta_gamma", "", "time", "fixed 0.2", ETA_GAMMA, "Nava Sec. 5.1, Abe Sec. 3.1"),
    Parameter("n_ism", "n", "cm-3", "time", "fixed 0.1", N_ISM_CM3, "Abe Sec. 3.2"),
    Parameter("theta_c", "theta_c", "deg", "shape", "lognormal, median 14.1, 0.2 dex",
              10.0 ** LOG10_THETA_CORE_DEG_MEAN, "Fong+15 via Nava Sec. 5.1 / Abe Sec. 3.1", (2.0, 40.0)),
    Parameter("Gamma_c", "Gamma_c", "", "shape", "lognormal, median 200, 0.2 dex",
              10.0 ** LOG10_GAMMA_CORE_MEAN, "Nava Sec. 5.2 / Abe Sec. 3.1", (10 ** 1.7, 10 ** 2.9)),
    Parameter("beta1", "beta_1", "", "shape", "normal 2.0 +- 0.05", BETA1_MEAN, "Nava Sec. 4 / Abe Sec. 3.3"),
    Parameter("beta2", "beta_2", "", "shape", "normal -1.45 +- 0.48", BETA2_MEAN,
              "Nava Sec. 4 / Abe Sec. 3.3 (22 short GRBs)", (-3.0, -0.5)),
    Parameter("p", "p", "", "spectrum", "normal 2.2 +- 0.1", PHOTON_INDEX_MEAN, "Abe Sec. 3.2"),
    Parameter("dlogLX", "delta_X", "dex", "amplitude", "normal 0 +- 0.5", 0.0, "Berger 2014, Abe Eq. 5"),
    Parameter("log10_R", "log R", "dex", "amplitude", "normal 0 +- 0.3", 0.0, "Nava Sec. 4 / Abe Sec. 3.2"),
    Parameter("L_TeV_11h", "L_TeV,11h", "erg s-1", "amplitude",
              "derived from E_gamma_iso, dlogLX, log10_R", None, "Abe Sec. 3.2 (0.3-1 TeV, t' = 11 h)"),
]}

# Central values of every marginal (old `ph:566-575`). E_gamma_iso is the median of the Amati
# route, which moves with EPEAK_MIN_KEV.
BENCHMARK = {
    "E_gamma_iso": 2.0e50, "eta_gamma": ETA_GAMMA, "n_ism": N_ISM_CM3,
    "theta_c": 10.0 ** LOG10_THETA_CORE_DEG_MEAN, "Gamma_c": 10.0 ** LOG10_GAMMA_CORE_MEAN,
    "beta1": BETA1_MEAN, "beta2": BETA2_MEAN, "p": PHOTON_INDEX_MEAN, "dlogLX": 0.0, "log10_R": 0.0,
}


def population_prior(name: str, via: str | None = None) -> P.Prior:
    """The recipe's own population prior of parameter `name` (a `priors.Population`).

    via: only for E_gamma_iso: None / "epeak" (Amati of the E_peak law, default) or "direct"
    (Nava 2020 Eq. 1's broken power law in E_gamma_iso, the already-propagated form).
    """
    src = {k: PARAMETERS[k].source for k in PARAMETERS}
    if name == "E_peak":
        base = P.BrokenPowerLaw(EPEAK_BREAK_KEV, EPEAK_INDEX_LO, EPEAK_INDEX_HI, EPEAK_MIN_KEV,
                                EPEAK_MAX_KEV, unit="keV", source=src[name])
        return P.Population(name, base, unit="keV", source=src[name])
    if name == "E_gamma_iso":
        if via in (None, "epeak"):
            base = population_prior("E_peak").base
            return P.Population(name, base, forward=amati_egiso_erg, inverse=amati_epeak_keV,
                                log_dinverse=_log_dinv_amati, via="epeak", unit="erg", source=src[name])
        if via == "direct":
            lo, hi = float(amati_egiso_erg(EPEAK_MIN_KEV)), float(amati_egiso_erg(EPEAK_MAX_KEV))
            base = P.BrokenPowerLaw(EISO_BREAK_ERG, EISO_INDEX_LO, EISO_INDEX_HI, lo, hi, unit="erg",
                                    source="Nava 2020 Eq. 1")
            return P.Population(name, base, via="direct", unit="erg", source="Nava 2020 Eq. 1")
        raise ValueError(f"E_gamma_iso: via must be 'epeak' or 'direct', got {via!r}")
    if via is not None:
        raise ValueError(f"'via' is only defined for E_gamma_iso, not {name}")
    table = {
        "theta_c": P.LogNormal(10.0 ** LOG10_THETA_CORE_DEG_MEAN, LOG10_THETA_CORE_DEG_STD, unit="deg"),
        "Gamma_c": P.LogNormal(10.0 ** LOG10_GAMMA_CORE_MEAN, LOG10_GAMMA_CORE_STD),
        "beta1": P.Normal(BETA1_MEAN, BETA1_STD),
        "beta2": P.Normal(BETA2_MEAN, BETA2_STD),
        "p": P.Normal(PHOTON_INDEX_MEAN, PHOTON_INDEX_STD),
        "dlogLX": P.Normal(0.0, LX11H_SCATTER_DEX, unit="dex"),
        "log10_R": P.Normal(0.0, LTEV_LX_RATIO_LOG10_SCATTER, unit="dex"),
        "eta_gamma": P.Fixed(ETA_GAMMA),
        "n_ism": P.Fixed(N_ISM_CM3, unit="cm-3"),
    }
    if name not in table:
        raise ValueError(f"no population prior for {name!r}; known: {sorted(table) + ['E_peak', 'E_gamma_iso']}")
    base = table[name]
    base.source = src[name]
    return P.Population(name, base, unit=base.unit, source=src[name])


def derive(point: dict, structure=None) -> dict:
    """Derived quantities of the recipe at `point` (dict of floats or broadcastable arrays).

    Uses BENCHMARK for every missing input. If `point` holds "L_TeV_11h" it is used as given (the
    Berger chain is cut, dlogLX / log10_R ignored). Returns a new dict with the inputs plus
        E_k_iso [erg], L_X_11h [erg/s], L_TeV_11h [erg/s], t_dec_core_s [s, rest frame],
        theta_max_deg [deg] (where Gamma_0 = 5 for `structure`, default Gaussian).
    """
    from . import structure as S

    q = {**BENCHMARK, **point}
    out = dict(q)
    E = np.asarray(q["E_gamma_iso"], dtype=float)
    eta = np.asarray(q["eta_gamma"], dtype=float)
    out["E_k_iso"] = E * (1.0 - eta) / eta
    if "L_TeV_11h" in point:
        out["L_X_11h"] = np.nan * E
        out["L_TeV_11h"] = np.asarray(point["L_TeV_11h"], dtype=float)
    else:
        out["L_X_11h"] = x_ray_luminosity_11h(E, q["dlogLX"])
        out["L_TeV_11h"] = tev_luminosity_11h(out["L_X_11h"], q["log10_R"])
    out["t_dec_core_s"] = deceleration_time_s(out["E_k_iso"], q["Gamma_c"], q["n_ism"])
    st = structure or S.Structure()
    out["theta_max_deg"] = st.theta_max_deg(q["theta_c"], q["Gamma_c"])
    return out


def benchmark_L_TeV_11h(E_gamma_iso=BENCHMARK["E_gamma_iso"]) -> float:
    """L_TeV,11h of the mean relations (no scatter), the old `JetParams.l_tev_11h_erg_s`."""
    return float(LX11H_NORM * (E_gamma_iso / 1.0e51) ** LX11H_SLOPE)
