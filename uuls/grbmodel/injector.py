"""GRB afterglow injector of study 2: one grid point psi, nuisances from their priors, the event
(Omega, d_L, theta_v) jointly from one GW posterior sample (docs/design/study2.md Secs. 0, 4).

    inj = GRBInjector(model, point, priors, pe, run_gti_s, obs_ids, energy_TeV,
                      strength_param=None)
    inj(rng, strength) -> realisations.Injection(coord, RunSpectra (n_runs, n_E), params)

One realisation with generator `rng` (realisations.run_fields passes default_rng([seed, i])):
    sky, nuis = rng.spawn(2)
    k ~ uniform over the rows of `pe` (sky)            -> ra, dec, d_L, theta_v of sample k
    for name in sorted(priors): x_name = prior.sample(nuis, 1)
    jets = {**point, **nuisances}; z = spectra.redshift_from_distance(d_L)
Strength (design Sec. 0.5): with strength_param = "L_TeV_11h" the strength is L_TeV,11h [erg/s]
(the Berger chain is cut); otherwise it multiplies the model's own L_TeV,11h (1 = the model,
0 = background only). Spectra: observer.run_spectra (GTI-averaged per run, EBL, anchor mode),
rows in `obs_ids` order, so multi-field runs pick their rows (realisations.RunSpectra.obs_ids).

Fast path (uuls.scan, method "fast"): `draws(n, seed)` gives the same draws as realisations
0..n-1 of the full MC with base seed `seed`, vectorised afterwards; the per-run spectra factorise
exactly as
    spectra[i, j, :] = L_TeV_11h[i] * ratio_run[i, j] * unit[i, :],
with ratio_run the GTI mean of model.anchor_ratio in run j and unit the spectrum per unit
L_TeV_11h for a flat light curve (observer.run_spectra with ratio = 1). `unit` depends only on
(d, z, p, EBL), so the scan computes the expected counts per run once and only ratio_run and
L_TeV_11h change from one grid point to the next.

The caller conditions on the observed region by passing the subset of PE samples inside it
(uuls.scan); a sample whose position lies outside every field geometry gives background only
(realisations.field_contains).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from .. import realisations, spectra
from . import observer, recipe

PE_COLUMNS = ("ra", "dec", "luminosity_distance", "theta_v")


class _Flat:
    """LightCurveModel with anchor_ratio = 1 (the unit spectrum of the factorisation)."""

    def anchor_ratio(self, theta_v_deg, t_rest_s, jets):
        n = np.atleast_1d(theta_v_deg).size
        t = np.asarray(t_rest_s)
        return np.ones((n, t.shape[-1]))

    def describe(self):
        return {"model": "flat"}


def _sha1(*arrays) -> str:
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(np.asarray(a, dtype=float)).tobytes())
    return h.hexdigest()


def _scalar(v):
    return float(np.asarray(v, dtype=float).ravel()[0])


@dataclass(eq=False)
class GRBInjector:
    """See the module docstring.

    model: LightCurveModel (atlas.Atlas, atlas.Direct, apparent.Apparent). point: dict of scalars,
    the grid values and the fixed parameters (recipe names). priors: dict name -> priors.Prior,
    the nuisances. pe: table or dict with ra, dec (deg), luminosity_distance (Mpc), theta_v (deg).
    run_gti_s: list over runs of (n_int, 2) s since t0, in `obs_ids` order. energy_TeV: (n_E,)
    observer-frame grid of the tabulated spectra. strength_param: "L_TeV_11h" or None.
    ebl: reference name or None. band_TeV: anchor band. n_per_interval: GTI samples per interval.
    """
    model: object
    point: dict
    priors: dict
    pe: object = field(repr=False)
    run_gti_s: list = field(repr=False)
    obs_ids: list
    energy_TeV: np.ndarray = field(repr=False)
    strength_param: str | None = None
    ebl: str | None = "franceschini17"
    band_TeV: tuple = recipe.ANCHOR_BAND_TEV
    n_per_interval: int = 16

    def __post_init__(self):
        if self.strength_param not in (None, "L_TeV_11h"):
            raise ValueError(f"strength_param must be None or 'L_TeV_11h', got {self.strength_param!r}")
        clash = set(self.point) & set(self.priors)
        if clash:
            raise ValueError(f"parameters both fixed/grid and prior: {sorted(clash)}")
        self._pe = {c: np.asarray(self.pe[c], dtype=float) for c in PE_COLUMNS}
        if self._pe["ra"].size == 0:
            raise ValueError("no PE sample given (empty region?)")
        self.energy_TeV = np.asarray(self.energy_TeV, dtype=float)
        self.obs_ids = [int(o) for o in self.obs_ids]
        if len(self.obs_ids) != len(self.run_gti_s):
            raise ValueError("obs_ids and run_gti_s differ in length")
        self.point = {k: float(v) for k, v in self.point.items()}
        self._names = sorted(self.priors)
        self._ebl = None if self.ebl is None else observer.EBLTable(self.energy_TeV, self.ebl)

    # --- draws -----------------------------------------------------------------------------
    def draw(self, rng) -> dict:
        """One draw: sky rng and nuisance rng from rng.spawn(2). -> dict pe_index and each prior."""
        sky, nuis = rng.spawn(2)
        out = {"pe_index": int(sky.integers(self._pe["ra"].size))}
        for name in self._names:
            out[name] = _scalar(self.priors[name].sample(nuis, 1))
        return out

    def draws(self, n: int, seed: int, first_index: int = 0) -> dict:
        """The draws of realisations first_index .. first_index + n - 1 with base seed `seed`
        (rng default_rng([seed, i]), as realisations.run_fields), as arrays, plus the event
        columns. -> dict of (n,) arrays: pe_index, nuisances, ra, dec, distance, theta_v, z."""
        rows = [self.draw(np.random.default_rng([int(seed), int(i)]))
                for i in range(first_index, first_index + int(n))]
        out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        return self._event(out)

    def _event(self, d: dict) -> dict:
        k = np.asarray(d["pe_index"], dtype=int)
        d = dict(d)
        d.update(ra=self._pe["ra"][k], dec=self._pe["dec"][k], distance=self._pe["luminosity_distance"][k],
                 theta_v=self._pe["theta_v"][k])
        d["z"] = np.atleast_1d(spectra.redshift_from_distance(d["distance"]))
        return d

    # --- model pieces ----------------------------------------------------------------------
    def jets(self, d: dict, strength=1.0) -> dict:
        """Recipe point of the draws d (arrays) at `strength`, with L_TeV_11h [erg/s] set."""
        jets = {**self.point, **{k: np.asarray(d[k], dtype=float) for k in self._names}}
        if self.strength_param == "L_TeV_11h":
            jets["L_TeV_11h"] = np.broadcast_to(np.asarray(strength, dtype=float),
                                                np.shape(d["theta_v"])).copy()
        else:
            L = np.asarray(recipe.derive(jets)["L_TeV_11h"], dtype=float) * float(strength)
            jets["L_TeV_11h"] = np.broadcast_to(L, np.shape(d["theta_v"])).copy()
        return jets

    def ratio_run(self, d: dict, jets: dict | None = None) -> np.ndarray:
        """GTI mean of model.anchor_ratio per run (rest-frame times t/(1+z)). -> (n, n_runs)."""
        jets = self.jets(d) if jets is None else jets
        t_obs, w_run, _, _ = observer.gti_time_samples(self.run_gti_s, self.n_per_interval)
        z = np.asarray(d["z"], dtype=float)
        t_rest = t_obs[None, :] / (1.0 + z[:, None])
        return self.model.anchor_ratio(np.asarray(d["theta_v"], float), t_rest, jets) @ w_run.T

    def unit_spectra(self, d: dict, jets: dict | None = None) -> np.ndarray:
        """dN/dE per unit L_TeV_11h and unit ratio [cm-2 s-1 TeV-1 / (erg/s)]. -> (n, n_E)."""
        jets = self.jets(d) if jets is None else jets
        spec, _ = observer.run_spectra(_Flat(), jets, d["theta_v"], d["distance"], d["z"],
                                       [self.run_gti_s[0]], self.energy_TeV, L_TeV_11h=1.0,
                                       ebl=self._ebl, band_TeV=self.band_TeV,
                                       n_per_interval=self.n_per_interval)
        return spec[:, 0, :]

    def spectra(self, d: dict, strength=1.0) -> np.ndarray:
        """Per-run spectra of the draws d through observer.run_spectra (the reference path).
        -> (n, n_runs, n_E) cm-2 s-1 TeV-1."""
        jets = self.jets(d, strength)
        spec, _ = observer.run_spectra(self.model, jets, d["theta_v"], d["distance"], d["z"],
                                       self.run_gti_s, self.energy_TeV, L_TeV_11h=jets["L_TeV_11h"],
                                       ebl=self._ebl, band_TeV=self.band_TeV,
                                       n_per_interval=self.n_per_interval)
        return spec

    # --- the injector protocol ---------------------------------------------------------------
    def __call__(self, rng, strength) -> realisations.Injection:
        d = self._event({k: np.atleast_1d(v) for k, v in self.draw(rng).items()})
        jets = self.jets(d, strength)
        values = self.spectra(d, strength)[0] if strength != 0 else np.zeros((len(self.obs_ids), self.energy_TeV.size))
        coord = SkyCoord(ra=float(d["ra"][0]) * u.deg, dec=float(d["dec"][0]) * u.deg, frame="icrs")
        params = {k: _scalar(d[k]) for k in ("ra", "dec", "distance", "theta_v", "z")}
        params["pe_index"] = int(d["pe_index"][0])
        params.update({k: _scalar(d[k]) for k in self._names})
        params["L_TeV_11h"] = _scalar(jets["L_TeV_11h"])
        return realisations.Injection(coord, realisations.RunSpectra(self.energy_TeV, values, self.obs_ids),
                                      params)

    def describe(self) -> dict:
        return {"kind": "grb", "model": self.model.describe(), "point": dict(sorted(self.point.items())),
                "priors": {k: self.priors[k].describe() for k in self._names},
                "pe": _sha1(*(self._pe[c] for c in PE_COLUMNS)),
                "run_gti_s": [np.asarray(g, float).tolist() for g in self.run_gti_s],
                "obs_ids": self.obs_ids, "energy_TeV": _sha1(self.energy_TeV),
                "strength_param": self.strength_param, "ebl": self.ebl, "band_TeV": list(self.band_TeV),
                "n_per_interval": self.n_per_interval, "version": 1}
