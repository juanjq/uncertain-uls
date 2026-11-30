"""Off-axis light curve of a structured jet: the equal-arrival-time element integral.

Abe et al. 2026 Sec. 3.4, after Lamb & Kobayashi (2017). Ported from gwuls.grb_phenomenological
(`ph:629-756`, `offaxis_luminosity`); with `structure=GAUSSIAN_ABE` it is bit for bit the old code.

Each jet element at angle theta from the axis carries the recipe's on-axis light curve for its own
energy and Lorentz factor (structure.py): L ~ eps (t_dec/11 h)^beta2 (t/t_dec)^beta1 before its
own t_dec and eps (t/11 h)^beta2 after, with t_dec = t_dec(E_k_iso eps, Gamma_0(theta), n)
(recipe.deceleration_time_s) and Gamma = Gamma_0 (t/t_dec)^(-3/8) after it (Blandford-McKee, floored
at 1). For an observer at angle alpha from the element, a = delta(alpha)/delta(0):

* luminosity at fixed photon energy times a^(2+p) (a power law dN/dE ~ E^-p keeps its shape),
* observer time dt_obs = dt_on / a, integrated as Gamma, and so a, evolve,
* weight dOmega / (solid angle a uniform shell beams into), so a uniform shell reproduces its
  on-axis luminosity for any observer.

The sum at equal observer time is the light curve. Units: the core element's own on-axis
luminosity at t' = 11 h (an arbitrary constant, removed by `anchored_light_curve`). All times are
rest-frame seconds since the merger.

Time-scale factorisation (exact for the continuous integral): E_k_iso and n enter only through
t_dec ~ (E_k_iso/n)^(1/3) f(theta). Multiplying (E_k_iso/n) by s^3 gives
relative_light_curve(t; s) = s^beta2 relative_light_curve(t/s; 1), so the anchored ratio
rel(theta_v, t)/rel(0, t_a) at s equals the one at s = 1 evaluated at (t/s, t_a/s).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import recipe
from .structure import GAUSSIAN_NAVA, Structure

N_ALPHA = 240
N_PSI = 128
ALPHA_MIN_RAD = 1e-5
T_ON_S = np.geomspace(1e-4, 1e9, 13 * 24 + 1)     # element on-axis time grid, 24 per decade
_CHUNK = 2048


@dataclass(frozen=True)
class JetShape:
    """Inputs of the element integral for one jet (no amplitude: that is L_TeV_11h).

    theta_c_deg, Gamma_c, beta1, beta2, p (photon index), ek_iso_erg (E_k_iso of the core, erg),
    n_cm3 (ISM density). Only ek_iso_erg / n_cm3 matters (through t_dec)."""
    theta_c_deg: float
    Gamma_c: float
    beta1: float = recipe.BETA1_MEAN
    beta2: float = recipe.BETA2_MEAN
    p: float = recipe.PHOTON_INDEX_MEAN
    ek_iso_erg: float = recipe.BENCHMARK["E_gamma_iso"] * (1 - recipe.ETA_GAMMA) / recipe.ETA_GAMMA
    n_cm3: float = recipe.N_ISM_CM3

    @classmethod
    def from_point(cls, point: dict) -> "JetShape":
        """From a recipe point (missing entries from recipe.BENCHMARK)."""
        q = recipe.derive(point)
        return cls(float(q["theta_c"]), float(q["Gamma_c"]), float(q["beta1"]), float(q["beta2"]),
                   float(q["p"]), float(q["E_k_iso"]), float(q["n_ism"]))

    @property
    def t_dec_core_s(self) -> float:
        return float(recipe.deceleration_time_s(self.ek_iso_erg, self.Gamma_c, self.n_cm3))

    def describe(self) -> dict:
        return asdict(self)


def _one_minus_beta(gamma):
    gamma = np.asarray(gamma, dtype=float)
    beta = np.sqrt(1.0 - 1.0 / gamma ** 2)
    return 1.0 / (gamma ** 2 * (1.0 + beta)), beta


def _doppler_ratio(one_minus_beta, beta, alpha):
    return one_minus_beta / (one_minus_beta + beta * 2.0 * np.sin(0.5 * alpha) ** 2)


def _alpha_grid(n_alpha):
    """Cell centres and ring solid angles of the log-spaced alpha grid (rings sum to 4 pi)."""
    edges = np.concatenate([[0.0], np.geomspace(ALPHA_MIN_RAD, np.pi, n_alpha)])
    lo, hi = edges[:-1], edges[1:]
    centre = np.sqrt(np.maximum(lo, 0.5 * hi[0]) * hi)
    ring = 4.0 * np.pi * np.sin(0.5 * (lo + hi)) * np.sin(0.5 * (hi - lo))
    return centre, ring


def _beaming_table(alpha, ring, q):
    """(Gamma grid, sum over the alpha grid of a^q dOmega)."""
    gam = np.geomspace(1.0, 1.0e5, 600)
    omb, beta = _one_minus_beta(gam)
    a = _doppler_ratio(omb[:, None], beta[:, None], alpha[None, :])
    return gam, np.sum(a ** q * ring[None, :], axis=1)


def _interp_rows(x, y, x_new):
    """Row-wise linear interpolation of y(x) at shared x_new, extrapolating each row's edge segment."""
    n_rows, n = x.shape
    span = float(max(x.max(), x_new.max()) - min(x.min(), x_new.min())) + 1.0
    offset = span * np.arange(n_rows)[:, None]
    j = np.searchsorted((x + offset).ravel(), (x_new[None, :] + offset).ravel())
    j = np.clip(j.reshape(n_rows, -1) - n * np.arange(n_rows)[:, None], 1, n - 1)
    x0, x1 = np.take_along_axis(x, j - 1, 1), np.take_along_axis(x, j, 1)
    y0, y1 = np.take_along_axis(y, j - 1, 1), np.take_along_axis(y, j, 1)
    return y0 + (y1 - y0) * (x_new[None, :] - x0) / (x1 - x0)


def relative_light_curve(shape: JetShape, theta_v_deg: float, t_rest_s, structure: Structure = GAUSSIAN_NAVA,
                         n_alpha: int = N_ALPHA, n_psi: int = N_PSI, t_on_s=T_ON_S,
                         cut_offset_deg: float = 0.0) -> np.ndarray:
    """Band luminosity seen at theta_v_deg at rest-frame times t_rest_s ((n_t,) s), in units of the
    core element's on-axis luminosity at t' = 11 h. Returns (n_t,).

    structure: jet structure (default Gaussian, Nava convention). cut_offset_deg: elements with
    theta > theta_max + cut_offset_deg are left out (0 = the recipe, Abe Sec. 3.1).
    """
    q = 2.0 + shape.p
    time_s = np.atleast_1d(np.asarray(t_rest_s, dtype=float))
    theta_v = np.radians(float(theta_v_deg))
    if theta_v == 0.0:
        n_psi = 1   # every element at a given alpha has theta = alpha

    alpha, ring = _alpha_grid(n_alpha)
    psi = (np.arange(n_psi) + 0.5) * np.pi / n_psi
    gam_tab, beam_tab = _beaming_table(alpha, ring, q)

    cos_theta = (np.cos(alpha)[:, None] * np.cos(theta_v)
                 + np.sin(alpha)[:, None] * np.sin(theta_v) * np.cos(psi)[None, :])
    theta_el_deg = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    alpha_el = np.broadcast_to(alpha[:, None], theta_el_deg.shape)
    d_omega = np.broadcast_to(ring[:, None] / n_psi, theta_el_deg.shape)

    keep = theta_el_deg <= structure.theta_max_deg(shape.theta_c_deg, shape.Gamma_c) + cut_offset_deg
    theta_el_deg, alpha_el, d_omega = theta_el_deg[keep], alpha_el[keep], d_omega[keep]
    eps_frac, gamma0 = structure(theta_el_deg, shape.theta_c_deg, shape.Gamma_c)
    pos = eps_frac > 0
    theta_el_deg, alpha_el, d_omega = theta_el_deg[pos], alpha_el[pos], d_omega[pos]
    eps_frac, gamma0 = eps_frac[pos], gamma0[pos]
    t_dec = recipe.deceleration_time_s(shape.ek_iso_erg * eps_frac, gamma0, shape.n_cm3)

    log_t_out = np.log(time_s)
    log_t_on = np.log(t_on_s)
    dt_on = np.diff(t_on_s)
    log_gam_tab, log_beam_tab = np.log(gam_tab), np.log(beam_tab)
    total = np.zeros(time_s.size)
    for s in range(0, theta_el_deg.size, _CHUNK):   # in log space: no pow() per cell
        sl = slice(s, s + _CHUNK)
        log_x = log_t_on[None, :] - np.log(t_dec[sl, None])
        decay = log_x >= 0.0
        log_h = (np.log(eps_frac[sl, None]) + shape.beta2 * np.log(t_dec[sl, None] / recipe.T_ANCHOR_S)
                 + np.where(decay, shape.beta2, shape.beta1) * log_x)
        gamma = np.maximum(1.0, gamma0[sl, None] * np.exp(np.where(decay, -0.375 * log_x, 0.0)))
        omb, beta = _one_minus_beta(gamma)
        log_a = np.log(omb) - np.log(omb + beta * 2.0 * np.sin(0.5 * alpha_el[sl, None]) ** 2)
        log_lum = (log_h + q * log_a + np.log(d_omega[sl, None])
                   - np.interp(np.log(gamma), log_gam_tab, log_beam_tab))

        inv_a = np.exp(-log_a)
        t_obs = np.empty_like(inv_a)
        t_obs[:, 0] = t_on_s[0] * inv_a[:, 0]
        t_obs[:, 1:] = t_obs[:, :1] + np.cumsum(0.5 * (inv_a[:, 1:] + inv_a[:, :-1]) * dt_on, axis=1)

        total += np.sum(np.exp(_interp_rows(np.log(t_obs), log_lum, log_t_out)), axis=0)
    return total


def anchored_light_curve(shape: JetShape, theta_v_deg: float, t_rest_s, structure: Structure = GAUSSIAN_NAVA,
                         anchor_time_s: float = recipe.T_ANCHOR_S, **kw) -> np.ndarray:
    """rel(theta_v, t') / rel(0, anchor_time_s): the band luminosity in units of the on-axis
    anchor L_TeV_11h (for anchor_time_s = 11 h). Multiply by L_TeV_11h for erg/s. (n_t,)."""
    anchor = relative_light_curve(shape, 0.0, np.array([anchor_time_s]), structure, **kw)[0]
    return relative_light_curve(shape, theta_v_deg, t_rest_s, structure, **kw) / anchor


def band_integral_GeV(p: float, band_GeV=(300.0, 1000.0), e_ref_GeV: float = 1.0) -> float:
    """int_band E (E/E_ref)^-p dE [GeV^2]: converts a band luminosity to dN/dE at E_ref (old `ph:784-787`)."""
    e_lo, e_hi = band_GeV
    if np.isclose(p, 2.0):
        return e_ref_GeV ** 2 * np.log(e_hi / e_lo)
    return e_ref_GeV ** p * (e_hi ** (2.0 - p) - e_lo ** (2.0 - p)) / (2.0 - p)
