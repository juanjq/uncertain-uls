"""From the rest-frame model to what the telescope sees: EBL, GTI time sampling, per-run spectra.

Ported from gwuls.grb_model (`gm:128-151`, EBL) and gwuls.simulate (`sim:1550-1568`, GTI samples;
`sim:1577-1631`, per-run spectra in "anchor" mode). Physics unchanged:

    F(E, t) = (1+z)^2 / (4 pi d_L^2) L((1+z) E, t/(1+z)) exp(-tau(E, z))     [cm-2 s-1 TeV-1]
    L(E', t'; theta_v) = L_TeV_11h  ratio(theta_v, t')  (E'/1 GeV)^-p / int_band E (E/1 GeV)^-p dE

with ratio = LightCurveModel.anchor_ratio (band luminosity over the on-axis anchor at t_a), the
band 0.3-1 TeV (rest frame), and F averaged over each run's GTIs (trapezoid, n_per_interval samples
per interval). The old code went through a tabulated GRBModel (161 times, log-log interpolation);
here the light curve is evaluated at the sample times directly, which differs at the 1e-3 level.
"""
from __future__ import annotations

from functools import lru_cache

import astropy.units as u
import numpy as np

from .. import paths
from . import recipe
from .offaxis import band_integral_GeV

EBL_FILES = {
    "franceschini17": "ebl_franceschini_2017.fits.gz",
    "franceschini": "ebl_franceschini.fits.gz",
    "dominguez": "ebl_dominguez11.fits.gz",
    "finke": "frd_abs.fits.gz",
    "saldana-lopez21": "ebl_saldana-lopez_2021.fits.gz",
}
_CM_PER_MPC = u.Mpc.to(u.cm)
_ERG_PER_GEV = u.GeV.to(u.erg)


def ebl_transmission(energy_obs_TeV, z, reference: str = "franceschini17") -> np.ndarray:
    """exp(-tau(E, z)) from the gammapy table in paths.EBL. Scalar z -> (n_E,); array -> (n_z, n_E).
    Same evaluation as the old `grb_model.ebl_transmission` (NaN -> 0, clipped to [0, 1])."""
    from gammapy.modeling.models import EBLAbsorptionNormSpectralModel

    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    model = EBLAbsorptionNormSpectralModel.read(str(paths.EBL / EBL_FILES[reference]),
                                                redshift=float(z_arr[0]))
    energy = np.atleast_1d(np.asarray(energy_obs_TeV, dtype=float)) * u.TeV
    out = np.empty((z_arr.size, energy.size))
    for k, z_k in enumerate(z_arr):
        model.redshift.value = float(z_k)
        out[k] = model(energy).to_value(u.dimensionless_unscaled)
    out = np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)
    return out[0] if np.ndim(z) == 0 else out


class EBLTable:
    """Transmission on a fixed (z, E) table, interpolated linearly in z at the table energies.

    EBLTable(energy_obs_TeV, reference="franceschini17", z_max=2.0, n_z=401). Calling it with z
    ((n,)) returns (n, n_E). Exact at the z nodes; between nodes the error is < 1e-3 in
    transmission for the default 0.005 step."""

    def __init__(self, energy_obs_TeV, reference: str = "franceschini17", z_max: float = 2.0, n_z: int = 401):
        self.energy_TeV = np.asarray(energy_obs_TeV, dtype=float)
        self.reference = reference
        self.z = np.linspace(0.0, z_max, n_z)
        self.table = _ebl_table(tuple(self.energy_TeV), reference, z_max, n_z)

    def __call__(self, z) -> np.ndarray:
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if np.any(z > self.z[-1]) or np.any(z < 0):
            raise ValueError(f"z outside the EBL table [0, {self.z[-1]}]")
        i = np.clip(np.searchsorted(self.z, z) - 1, 0, self.z.size - 2)
        w = (z - self.z[i]) / (self.z[i + 1] - self.z[i])
        return self.table[i] * (1 - w)[:, None] + self.table[i + 1] * w[:, None]

    def describe(self) -> dict:
        return {"reference": self.reference, "z_max": float(self.z[-1]), "n_z": int(self.z.size)}


@lru_cache(maxsize=8)
def _ebl_table(energy, reference, z_max, n_z):
    return ebl_transmission(np.array(energy), np.linspace(0.0, z_max, n_z), reference)


def gti_time_samples(run_gti_s, n_per_interval: int = 16):
    """Sample times covering every run's GTIs (observer frame, s since the merger) and trapezoid weights.

    run_gti_s: list over runs of (n_intervals, 2) arrays. Returns (t (n_s,), w_run (n_runs, n_s)
    each row averaging over one run, w_all (n_s,) averaging over all runs, durations (n_runs,) s).
    """
    times, owner, weights = [], [], []
    for j, intervals in enumerate(run_gti_s):
        for t1, t2 in np.atleast_2d(np.asarray(intervals, dtype=float)):
            if not (0.0 < t1 < t2):
                raise ValueError(f"run {j}: GTI [{t1:g}, {t2:g}] s is not strictly after the merger")
            t = np.linspace(t1, t2, n_per_interval)
            w = np.full(n_per_interval, (t2 - t1) / (n_per_interval - 1))
            w[[0, -1]] *= 0.5
            times.append(t); weights.append(w); owner.append(np.full(n_per_interval, j))
    t, w, owner = np.concatenate(times), np.concatenate(weights), np.concatenate(owner)
    w_run = np.zeros((len(run_gti_s), t.size))
    w_run[owner, np.arange(t.size)] = w
    durations = w_run.sum(axis=1)
    return t, w_run / durations[:, None], w / w.sum(), durations


def run_spectra(model, jets: dict, theta_v_deg, d_Mpc, z, run_gti_s, energy_obs_TeV,
                L_TeV_11h=1.0, ebl=None, band_TeV=recipe.ANCHOR_BAND_TEV, n_per_interval: int = 16,
                e_ref_GeV: float = 1.0):
    """dN/dE [cm-2 s-1 TeV-1] per realisation and run, averaged over each run's GTIs.

    model: a LightCurveModel (atlas.Direct / atlas.Atlas). jets: recipe point with (n,) arrays or
    scalars (theta_c, Gamma_c, beta2, p, ... as recipe.derive takes). theta_v_deg, d_Mpc, z: (n,).
    run_gti_s: list over runs of (n_int, 2) s since the merger. energy_obs_TeV: (n_E,).
    L_TeV_11h: on-axis 0.3-1 TeV luminosity at the anchor, erg/s, scalar or (n,) (1 gives spectra
    per unit L_TeV_11h, as the old "anchor" mode). ebl: None (no absorption), an EBLTable, or a
    reference name. Returns (spectra (n, n_runs, n_E), info dict with ratio (n, n_runs) = GTI mean
    of anchor_ratio per run, and ebl (n, n_E)).
    """
    theta_v = np.atleast_1d(np.asarray(theta_v_deg, dtype=float))
    n = theta_v.size
    d = np.broadcast_to(np.asarray(d_Mpc, dtype=float), (n,))
    z = np.broadcast_to(np.asarray(z, dtype=float), (n,))
    e_obs_GeV = np.asarray(energy_obs_TeV, dtype=float) * 1e3
    L = np.broadcast_to(np.asarray(L_TeV_11h, dtype=float), (n,))
    p = np.broadcast_to(np.asarray(recipe.derive(jets)["p"], dtype=float), (n,))

    t_obs, w_run, _, _ = gti_time_samples(run_gti_s, n_per_interval)
    t_rest = t_obs[None, :] / (1.0 + z[:, None])                       # (n, n_s)
    ratio = model.anchor_ratio(theta_v, t_rest, jets)                  # (n, n_s)

    if ebl is None:
        trans = np.ones((n, e_obs_GeV.size))
    elif isinstance(ebl, str):
        trans = np.atleast_2d(ebl_transmission(energy_obs_TeV, z, ebl))
    else:
        trans = ebl(z)

    band_GeV = (band_TeV[0] * 1e3, band_TeV[1] * 1e3)
    bi = np.array([band_integral_GeV(pi, band_GeV, e_ref_GeV) for pi in p])
    n_ref = L[:, None] * ratio / (bi[:, None] * _ERG_PER_GEV)         # ph/(s GeV) at E_ref, (n, n_s)
    n_ref_run = n_ref @ w_run.T                                        # (n, n_runs)
    shape = ((1.0 + z)[:, None] * e_obs_GeV[None, :] / e_ref_GeV) ** (-p[:, None])   # (n, n_E)
    cm2 = 4.0 * np.pi * (d * _CM_PER_MPC) ** 2
    spectra = ((1.0 + z) ** 2 / cm2)[:, None, None] * n_ref_run[:, :, None] * shape[:, None, :] \
        * trans[:, None, :] * 1e3
    return spectra, {"ratio_run": ratio @ w_run.T, "ebl": trans}
