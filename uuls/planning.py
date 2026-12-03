"""Planning response and the constraining-power weight W of study 4 (docs/design/study4.md Secs. 2 and 3).

    tpl = templates()                                            # exposure and background of a 20-min run per zenith node
    ev = planning_events(sky, pe, n=50000, seed=0)               # (Omega, d, theta_v) drawn from the GW map in its 95% region
    wm = weight_map(skymap, cfg, cands, slots, zen, lam_star)    # a `tiling.Gain`: W_j(c) per candidate and slot
    sched = tiling.greedy(wm.copy(), cands, slots, zen, settings, strict=True)

What the scheduler needs. Before any data exist it needs, for every candidate tile c and slot j, the expected
constraining power of observing there,

    W_j(c) = sum_{events e within 2.5 deg of c} w_e  Delta P_e(c, j),
    Delta P = (P_det - P_bkg) / (1 - P_bkg)      averaged over theta_c, the nuisances and L ~ pi(L)

with w_e = P_support / N the GW probability each of the N events stands for. `weight_map` computes it from

 1. events (`planning_events`): sky position and distance from the 3D map inside its 95% region (the same recipe as
    `scan.skymap_events`: pixel ~ probability, uniform inside the pixel, distance from the pixel's ansatz, theta_v from a PE
    sample of the same distance bin), and per event one draw of theta_c and of every nuisance from the config's priors
    (common random numbers: the same for every slot, candidate and strategy);
 2. the light curve ratio_j(e) of the afterglow in slot j (atlas; this is the time dependence tilepy cannot see);
 3. unit counts u1(e; z, r): expected counts per erg/s and unit ratio, from the event's unit spectrum (distance, redshift,
    EBL, p) and the exposure of the templates at zenith node z and offset r from the tile centre;
 4. the planning response: the detection probability of one source whose counts s = L ratio u1 fall on the bins around it,

        1 - Delta P = exp( alpha * sum_patch [ ln(1 - Q_k(mu + s kappa_b)) - ln(1 - Q_k(mu)) ] ),   Q_k(m) = P(Poisson(m) >= k),

    which is `response.p_det` for one field with the patch bins sharing mu and k (k_b from the background mu(z, r), the event's
    2 ln p_b and the planning Lambda*; kappa_b the energy-averaged correlated PSF kernel around the source) and
    P_bkg cancelling in Delta P. The prior average over L (log-uniform: a 1D correlation of Delta P with the L weights on a log
    grid) is done once per (k, mu) in a table (`PlanningResponse.G`), which is also what makes the L average cheap.

Templates (`templates`). One background-only simulst run of 20 min per (zenith, azimuth) node, reduced with the same
chain as the data (`simdata.simulate`, `reduce.from_dl3`, `response.build_field`), so exposure x dE x edisp fraction, the
correlated background mu and the correlated PSF kernels are the response's own arrays; only their azimuthal and
azimuth-sector averages are taken here. Design Sec. 3 proposes simulst `simulate_maps` for this; the DL3 route was taken
instead (docs/design/study4.md, implementation note 3).

State and approximations (all validated in studies/4_tiling/2_planning_response.ipynb; the comparison between strategies
never uses this module's numbers, only `uuls.response` on simulated data):
  - a source is placed at the centre of a bin (no bilinear split over four bins);
  - mu and k are the same for every patch bin (the background and the GW map vary slowly over 0.3 deg);
  - two tiles seeing the same event (partly overlapping discs) combine as independent fields at fixed L,
    1 - P(L) = (1 - P_1(L))(1 - P_2(L)), and the L average is taken afterwards (`WeightModel.surv`): the source has
    one luminosity in both tiles, so averaging per tile first overcounts overlaps (docs/design/study4.md, note 13);
    stacking inside one field (revisits, S4) adds counts and background before the lookup;
  - the planning interpolates the templates in zenith, azimuth (between the two nearest sectors) and offset
    (docs/design/study4.md, note 14; the sector spread is reported by `Templates.az_spread`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import astropy.coordinates as co
import astropy.units as u
import numpy as np
from astropy.time import Time
from scipy import sparse
from scipy.special import gammainc, gammaincc

from . import cache, paths
from . import pointings as pt

VERSION = 1
ZENITH_NODES = np.arange(0.0, 56.0, 5.0)
AZ_SECTORS = (0.0, 90.0, 180.0, 270.0)
R_EDGES = np.arange(0.0, 2.61, 0.1)
RUN_S = 1200.0                      # duration of the template runs; weights and mu scale linearly with the slot length
BINSZ = 0.08                        # deg, the analysis bin
MU_GRID = np.geomspace(0.02, 80.0, 70)
Y_STEP = 0.05                       # ln units of the counts grid
Y_GRID = np.arange(-14.0, 52.0, Y_STEP)      # ln(s) of the source counts around the bin
K_MAX = 90


# --------------------------------------------------------------------------------------------
# templates

@dataclass(eq=False)
class Templates:
    """Radial profiles of a 20-min run at zenith nodes (azimuth-averaged).

    zenith: (n_z,) deg; r: (n_r,) deg, centres of the offset bins of width 0.1 deg (R_EDGES); e_true_edges: (n_Et + 1,) TeV;
    weight: (n_z, n_Et, n_r) cm2 s TeV for RUN_S seconds (exposure x dEt x fraction of the edisp inside the safe reco range);
    mu: (n_z, n_r) correlated background counts (top-hat 0.1 deg, energy-summed) per bin; kappa: (9, 9) energy-averaged
    correlated PSF kernel of a source at a bin centre; az_spread: dict of the relative spread over azimuth sectors
    (max - min) / mean of `weight.sum(E)` and `mu` per (zenith, r); meta: production, nsb, reduce settings."""
    zenith: np.ndarray
    r: np.ndarray
    e_true_edges: np.ndarray
    weight: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    az_spread: dict
    meta: dict
    weight_az: np.ndarray = None           # (n_z, n_az, n_Et, n_r): the same per azimuth sector (the planning interpolates between them)
    mu_az: np.ndarray = None               # (n_z, n_az, n_r)
    az: np.ndarray = None                  # (n_az,) sector azimuths, deg (north through east)

    def scaled(self, duration_s: float) -> "Templates":
        f = float(duration_s) / RUN_S
        return Templates(self.zenith, self.r, self.e_true_edges, self.weight * f, self.mu * f, self.kappa,
                         self.az_spread, {**self.meta, "duration_s": float(duration_s)},
                         None if self.weight_az is None else self.weight_az * f, None if self.mu_az is None else self.mu_az * f, self.az)


def _node_pointing(z, az, loc, t_mid):
    c = co.SkyCoord(alt=(90.0 - z) * u.deg, az=az * u.deg, frame=co.AltAz(obstime=t_mid, location=loc)).icrs
    return c


def _build_node(production, nsb, z, az, reduce_settings) -> dict:
    """One node: simulate a background-only 20-min run whose middle is at zenith z, azimuth az; reduce; FieldResponse; profiles."""
    from . import fields as fl, reduce, response, simdata

    loc = co.EarthLocation(lat=pt.LST1_SITE["lat"] * u.deg, lon=pt.LST1_SITE["lon"] * u.deg,
                           height=pt.LST1_SITE["height"] * u.m)
    t_mid = Time("2026-08-10T23:00:00", scale="utc")
    c = _node_pointing(z, az, loc, t_mid)
    t_start = t_mid - 0.5 * RUN_S * u.s
    t0 = t_start - 1 * u.h
    tab = pt.make([c.ra.deg], [c.dec.deg], t_start, RUN_S, "on", t0=t0)
    dl3 = simdata.simulate(tab, nsb=nsb, seed=0, production=production, verbose=False)
    geom = fl.field_geom(tab, 2.5, BINSZ)
    red = reduce.from_dl3(dl3, geom, t0, reduce_settings, verbose=False)
    img = geom.to_image()
    n = img.data_shape
    gw = SimpleNamespace(prob=np.full(n, 1.0 / np.prod(n)), mask=np.ones(n, bool), geom=img)
    fr = response.build_field("node", red, gw, 0.0)
    cen = img.get_coord().skycoord.separation(geom.center_skydir).deg
    ring = np.clip(np.digitize(cen, R_EDGES) - 1, 0, len(R_EDGES) - 1)
    w = fr.weight[0].astype(float)
    nr = len(R_EDGES) - 1
    wprof = np.zeros((w.shape[0], nr))
    mprof = np.zeros(nr)
    for k in range(nr):
        m = ring == k
        if m.any():
            wprof[:, k] = w[:, m].mean(axis=1)
            mprof[k] = fr.mu[m].mean()
    cy, cx = np.unravel_index(np.argmin(cen), n)
    ker = fr.kernels[fr.node[cy, cx]].astype(float)       # (n_Et, 9, 9)
    edges = red.stacked.exposure.geom.axes["energy_true"].edges.to_value(u.TeV)
    return {"weight": wprof, "mu": mprof, "kernel": ker, "edges": edges, "pointing": (c.ra.deg, c.dec.deg)}


def templates(production: str = "2025_2p5", nsb: float = 0.14, zenith=ZENITH_NODES, az=AZ_SECTORS,
              reduce_settings: dict | None = None, root=None, verbose: bool = True) -> Templates:
    """Exposure and background profiles of a 20-min run at zenith nodes (cached, "planning_templates"; one entry per node
    "planning_node"). In: simulst production, NSB, zenith nodes (deg), azimuth sectors (deg; averaged), reduce settings
    (default: background "model", the other defaults). Out: Templates."""
    rs = {"background": "model", **(reduce_settings or {})}
    params = {"version": VERSION, "production": production, "nsb": float(nsb), "zenith": [float(z) for z in zenith],
              "az": [float(a) for a in az], "reduce": rs, "aggregate": 2}

    def compute():
        nodes = {}
        for z in zenith:
            for a in az:
                t = time.time()
                nodes[(float(z), float(a))] = cache.cached(
                    "planning_node", {"version": VERSION, "production": production, "nsb": float(nsb), "z": float(z),
                                      "az": float(a), "reduce": rs},
                    lambda z=z, a=a: _build_node(production, nsb, z, a, rs), root=root, verbose=False)
                if verbose:
                    print(f"[planning] node z={z:.0f} az={a:.0f}: {time.time() - t:.0f} s", flush=True)
        zs = [float(z) for z in zenith]
        W = np.stack([np.mean([nodes[(z, float(a))]["weight"] for a in az], axis=0) for z in zs])
        M = np.stack([np.mean([nodes[(z, float(a))]["mu"] for a in az], axis=0) for z in zs])
        tot = np.stack([[nodes[(z, float(a))]["weight"].sum(axis=0) for a in az] for z in zs])       # (n_z, n_az, n_r)
        mus = np.stack([[nodes[(z, float(a))]["mu"] for a in az] for z in zs])
        spread = {"weight": (tot.max(1) - tot.min(1)) / np.maximum(tot.mean(1), 1e-30),
                  "mu": (mus.max(1) - mus.min(1)) / np.maximum(mus.mean(1), 1e-30)}
        ref = nodes[(float(zenith[len(zenith) // 2]), float(az[0]))]
        e = ref["edges"]
        ec = np.sqrt(e[1:] * e[:-1])
        i1 = 10
        uE = ec ** -2.2 * ref["weight"][:, i1]
        kappa = (ref["kernel"] * uE[:, None, None]).sum(0) / uE.sum()
        W_az = np.stack([[nodes[(z, float(a))]["weight"] for a in az] for z in zs])
        return Templates(np.array(zs), 0.5 * (R_EDGES[1:] + R_EDGES[:-1]), e, W, M, kappa, spread,
                         {"production": production, "nsb": nsb, "reduce": rs, "duration_s": RUN_S, "version": VERSION},
                         W_az, mus, np.array([float(a) for a in az]))

    return cache.cached("planning_templates", params, compute, root=root, verbose=verbose)


# --------------------------------------------------------------------------------------------
# the planning response: Delta P(k, mu, s) and its average over L

def log_uniform_weights(prior, ln_edges) -> np.ndarray:
    """Prior mass of the cells of a grid in ln L: `prior.cdf` differences at the cell edges (a uuls.priors.Prior of L in
    erg/s). In: prior, ln_edges (m + 1,). Out: (m,) weights summing to 1."""
    cdf = np.asarray(prior.cdf(np.exp(ln_edges)), float)
    w = np.diff(cdf)
    return w / w.sum()


def _corners(tpl, z, az, r):
    """Indices and weights to interpolate a table over (zenith node, azimuth sector, offset ring) at zenith z, azimuth az, offset r
    (arrays): linear in zenith and offset, circular linear between the two nearest azimuth sectors."""
    nz, nr, naz = tpl.zenith.size, tpl.r.size, tpl.az.size
    zf = np.interp(np.clip(z, 0.0, tpl.zenith[-1]), tpl.zenith, np.arange(nz))
    zi0 = np.minimum(zf.astype(int), nz - 2)
    rf_ = np.interp(np.clip(r, tpl.r[0], tpl.r[-1]), tpl.r, np.arange(nr))
    ri0 = np.minimum(rf_.astype(int), nr - 2)
    af = (np.asarray(az, float) % 360.0) / (360.0 / naz)
    a0 = np.floor(af).astype(int) % naz
    return zi0, zf - zi0, a0, (a0 + 1) % naz, af - np.floor(af), ri0, rf_ - ri0


def _gather(tab, c, ev=None):
    """tab[ev, z, az, r] (or tab[z, az, r] if ev is None) interpolated at the corners c of `_corners`."""
    zi0, zfr, a0, a1, afr, ri0, rfr = c
    out = 0.0
    for dz, wz in ((0, 1 - zfr), (1, zfr)):
        for ai, wa in ((a0, 1 - afr), (a1, afr)):
            for dr, wr in ((0, 1 - rfr), (1, rfr)):
                v = tab[zi0 + dz, ai, ri0 + dr] if ev is None else tab[ev, zi0 + dz, ai, ri0 + dr]
                out = out + wz * wa * wr * v
    return out


class PlanningResponse:
    """Detection probability of one source in the planning approximation (module docstring), with lookups.

    kappa: (P, P) correlated kernel of the source bin; alpha: effective looks per bin (response.ALPHA_SIGNAL = 0.5).
    delta(k, mu, ln_s) -> Delta P = 1 - exp(alpha H_k(mu; s)): H = sum over the patch of ln[(1 - Q_k(mu + s kappa_b)) / (1 - Q_k(mu))].
    G(k, mu, x) with L-weights (`set_L_weights`): sum_m pi_m Delta P(k, mu, x + ln L_m), x = ln(unit counts per erg/s)."""

    def __init__(self, kappa, alpha=0.5, mu_grid=MU_GRID, y_grid=Y_GRID):
        self.alpha = float(alpha)
        k = np.asarray(kappa, float).ravel()
        keep = k > 1e-3 * k.max()
        self.kappa = k[keep]
        self.mu_grid, self.y_grid = np.asarray(mu_grid), np.asarray(y_grid)
        self._delta: dict[int, np.ndarray] = {}
        self._G: dict[int, np.ndarray] = {}
        self._wL = None

    # --- Delta P table, per k
    def delta_table(self, k: int) -> np.ndarray:
        """(n_mu, n_y) Delta P at count threshold k. k <= 0: 0 (a bin that always passes carries no information)."""
        k = int(k)
        if k not in self._delta:
            if k <= 0:
                tab = np.zeros((self.mu_grid.size, self.y_grid.size))
            else:
                s = np.exp(self.y_grid)[:, None] * self.kappa[None, :]                    # (n_y, n_b)
                tab = np.empty((self.mu_grid.size, self.y_grid.size))
                for i, mu in enumerate(self.mu_grid):
                    with np.errstate(divide="ignore"):
                        h = (np.log(gammaincc(k, mu + s)) - np.log(gammaincc(k, mu))).sum(axis=1)
                    tab[i] = -np.expm1(self.alpha * h)
                tab = np.nan_to_num(tab, nan=1.0)
            self._delta[k] = tab.astype(np.float32)
        return self._delta[k]

    def delta(self, k, mu, ln_s) -> np.ndarray:
        """Delta P for arrays (broadcast): count threshold k (int), background mu, ln of the source counts."""
        k, mu, y = np.broadcast_arrays(np.asarray(k, int), np.asarray(mu, float), np.asarray(ln_s, float))
        out = np.zeros(k.shape, np.float32)
        for kk in np.unique(k):
            sel = k == kk
            tab = self.delta_table(int(kk))
            out[sel] = _bilinear(tab, self.mu_grid, self.y_grid, mu[sel], y[sel], log_mu=True)
        return out

    # --- average over L
    def set_L_weights(self, ln_L0: float, weights: np.ndarray) -> None:
        """L weights on a grid ln L_m = ln_L0 + m Y_STEP (weights sum to 1). Resets the G tables."""
        self._wL = (float(ln_L0), np.asarray(weights, float))
        self._G = {}

    def G_table(self, k: int) -> np.ndarray:
        """(n_mu, n_x) average of Delta P over the L weights, n_x = n_y + M (M = number of L cells): x_i = x0 + i Y_STEP.
        Delta P is 0 below the y grid and constant (its last value) above it."""
        k = int(k)
        if self._wL is None:
            raise ValueError("set_L_weights first")
        if k not in self._G:
            d = self.delta_table(k)
            m = self._wL[1].size
            pad = np.concatenate([np.zeros((d.shape[0], m), np.float32), d, np.repeat(d[:, -1:], m, axis=1)], axis=1)
            n_x = d.shape[1] + m
            out = np.zeros((d.shape[0], n_x), np.float32)
            for j, w in enumerate(self._wL[1]):
                if w > 0:
                    out += w * pad[:, j:j + n_x]
            self._G[k] = out
        return self._G[k]

    @property
    def x0(self) -> float:
        """ln(counts per erg/s) of the first column of the G tables."""
        return float(self.y_grid[0] - self._wL[1].size * Y_STEP - self._wL[0])

    @property
    def x_grid(self) -> np.ndarray:
        return self.x0 + Y_STEP * np.arange(self.y_grid.size + self._wL[1].size)

    def G(self, k, mu, x) -> np.ndarray:
        """L-averaged Delta P for arrays k, mu, x = ln(counts per erg/s). Below the grid 0, above it the last value."""
        k, mu, x = np.broadcast_arrays(np.asarray(k, int), np.asarray(mu, float), np.asarray(x, float))
        out = np.zeros(k.shape, np.float32)
        xg = self.x_grid
        for kk in np.unique(k):
            sel = k == kk
            out[sel] = _bilinear(self.G_table(int(kk)), self.mu_grid, xg, mu[sel], x[sel], log_mu=True)
        return out


def _bilinear(tab, mu_grid, y_grid, mu, y, log_mu=True):
    """tab (n_mu, n_y) at (mu, y): linear in ln mu and in y; clamped at the edges (the grid's last row/column)."""
    a = np.log(np.clip(mu, mu_grid[0], mu_grid[-1])) if log_mu else mu
    ag = np.log(mu_grid) if log_mu else mu_grid
    fi = np.interp(a, ag, np.arange(ag.size))
    i0 = np.minimum(fi.astype(int), ag.size - 2)
    fa = fi - i0
    y = np.asarray(y, float)
    y = np.where(np.isfinite(y), y, y_grid[0] - 1.0)      # no or non-finite counts: below the grid, Delta P = 0
    fj = (y - y_grid[0]) / (y_grid[1] - y_grid[0])
    below = fj < 0
    fj = np.clip(fj, 0, y_grid.size - 1)
    j0 = np.minimum(fj.astype(int), y_grid.size - 2)
    fb = fj - j0
    v = ((1 - fa) * (1 - fb) * tab[i0, j0] + fa * (1 - fb) * tab[i0 + 1, j0]
         + (1 - fa) * fb * tab[i0, j0 + 1] + fa * fb * tab[i0 + 1, j0 + 1])
    return np.where(below, 0.0, v).astype(np.float32)


# --------------------------------------------------------------------------------------------
# events and their model draws

def planning_events(sky, pe, n: int = 50000, seed: int = 0, credible: float = 0.95) -> dict:
    """Events for the weight: (Omega, d) from the GW map inside its `credible` region (pixel ~ probability, uniform inside the
    pixel, distance from the pixel's DISTMU/DISTSIGMA/DISTNORM ansatz floored at 1 Mpc), theta_v from a PE sample of the same
    distance bin (N_DISTANCE_BINS equal-count bins, as `scan.skymap_events`, but over the whole credible region instead of the
    observed one).
    In: sky (gwmap.HealpixSkymap), pe (dict of arrays: luminosity_distance, theta_v), n, seed, credible.
    Out: dict ra, dec, luminosity_distance, theta_v, pix ((n,) each), p_bin (probability of the 0.08 deg bin at the event),
    w (float: probability each event stands for, P_support / n), p_support."""
    from ligo.skymap.distance import conditional_ppf

    from . import fields as fl, gwmap as gwm
    from .scan import N_DISTANCE_BINS

    sup = (gwm.credible_levels(sky) <= credible) & np.isfinite(sky.distmu) & (sky.distnorm > 0)
    rng = np.random.default_rng([int(seed), 17])
    d = fl.sample_healpix(sky, int(n), rng, support=sup)
    pix = d["pix"]
    dist = np.maximum(conditional_ppf(rng.uniform(size=pix.size), sky.distmu[pix], sky.distsigma[pix],
                                      sky.distnorm[pix]), 1.0)
    pd, tv = np.asarray(pe["luminosity_distance"]), np.asarray(pe["theta_v"])
    edges = np.quantile(pd, np.linspace(0, 1, N_DISTANCE_BINS + 1))
    kb = np.clip(np.searchsorted(edges, dist) - 1, 0, N_DISTANCE_BINS - 1)
    kp = np.clip(np.searchsorted(edges, pd) - 1, 0, N_DISTANCE_BINS - 1)
    theta = np.empty(pix.size)
    for b in range(N_DISTANCE_BINS):
        sel, pool = np.flatnonzero(kb == b), tv[kp == b]
        theta[sel] = pool[rng.integers(pool.size, size=sel.size)]
    p_bin = sky.density[pix] * np.deg2rad(BINSZ) ** 2
    p_sup = float(sky.prob[sup].sum())
    return {"ra": d["ra"], "dec": d["dec"], "luminosity_distance": dist, "theta_v": theta, "pix": pix,
            "p_bin": p_bin, "w": p_sup / int(n), "p_support": p_sup}


def event_draws(cfg, events: dict, seed: int, extra_priors: dict | None = None) -> tuple:
    """One draw of every nuisance per event from the priors of a scan config, plus `extra_priors` (name -> uuls.priors.Prior:
    theta_c, and E_gamma_iso for the population weight, which the config has as scan axes). Priors are drawn in sorted name order from one generator
    (default_rng([seed, 99])). In: cfg (scan.Config), events (planning_events), seed, theta_c_prior.
    Out: (draws dict for GRBInjector._event: pe_index, every prior name, theta_c, ra, dec, distance, theta_v, z; point dict
    of the scalars)."""
    n = events["ra"].size
    rng = np.random.default_rng([int(seed), 99])
    pri = {**cfg.priors, **(extra_priors or {})}
    d = {"pe_index": np.arange(n)}
    for name in sorted(pri):
        d[name] = np.asarray(pri[name].sample(rng, n), float)
    return d, pri


# --------------------------------------------------------------------------------------------
# the weight model (a tiling.Gain)

@dataclass(eq=False)
class WeightModel:
    """Score of (candidate, slot) = expected constraining power gained, with the state of the tiles committed so far
    (`uuls.tiling` Gain protocol). Pairs (candidate, event within the exposure radius) are stored sorted by candidate;
    V[j, pair] = Delta P of the event if observed by that candidate at slot j (L-averaged for the headline weight).

    value(slot, idx): sum over the pairs of c of w (1 - P_prev(e)) V[slot, pair]: the increase of sum_e w P_e,
        P_prev from the fields committed so far (independent fields, module docstring).
    commit(slot, c): add the tile; a tile within `link_deg` of an earlier one stacks on that field (revisit).
    total(cands, slots, tiles): sum_e w P_e of a whole set, from scratch (for refine).
    map(slot, nside): W_j(Omega) per reduced pixel of the candidates: sum over the events in the pixel of w Delta P(r = 0).
    """
    cands: object
    slots: object
    zen_mid: np.ndarray                    # (n_cand, n_slot)
    cand_ptr: np.ndarray                   # (n_cand + 1,) CSR pointer into the pair arrays
    pair_event: np.ndarray                 # (n_pairs,) int32
    pair_r: np.ndarray                     # (n_pairs,) float32 deg
    V: np.ndarray                          # (n_slot, n_pairs) float32 (may be a memmap)
    w: float
    n_events: int
    p_support: float
    event_ra: np.ndarray = field(repr=False)
    event_dec: np.ndarray = field(repr=False)
    event_pix: np.ndarray = field(repr=False)
    T0: np.ndarray = field(repr=False)     # (n_slot, n_events, n_z) Delta P at r = 0 per zenith node (for maps)
    stack: object = field(repr=False, default=None)    # callable (cand, slot, ev, r, s_acc, mu_acc) -> s, mu, G, dP(L) for revisits and overlaps
    w_max: float = 0.0                     # sum_e w max_(z, j) Delta P(r = 0): the largest possible C (scale for min_gain)
    link_deg: float = 1.0
    meta: dict = field(default_factory=dict)
    lnL: np.ndarray = None                 # coarse ln L grid (L_average weights): the state keeps Delta P(L) of every event on it
    # state
    p_prev: np.ndarray = None
    fields_: list = field(default_factory=list)
    surv: np.ndarray = None                # (n_events, n_L) float32: prod over tiles (1 - Delta P_t(L)); None without an L grid
    touched: np.ndarray = None             # (n_events,) bool: seen by a committed tile

    def __post_init__(self):
        if self.p_prev is None:
            self.p_prev = np.zeros(self.n_events)
        if self.touched is None:
            self.touched = np.zeros(self.n_events, bool)
        if self.surv is None and self._use_L():
            self.surv = np.ones((self.n_events, self.lnL.size), np.float32)
        self._xyz = self.cands.xyz()

    def _use_L(self) -> bool:
        return self.lnL is not None and self.stack is not None

    def copy(self) -> "WeightModel":
        g = object.__new__(WeightModel)
        g.__dict__.update(self.__dict__)
        g.p_prev = self.p_prev.copy()
        g.touched = self.touched.copy()
        g.surv = None if self.surv is None else self.surv.copy()
        g.fields_ = [{k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in f.items()} for f in self.fields_]
        return g

    def reset(self) -> "WeightModel":
        g = self.copy()
        g.p_prev = np.zeros(self.n_events)
        g.touched = np.zeros(self.n_events, bool)
        g.surv = None if self.surv is None else np.ones_like(self.surv)
        g.fields_ = []
        return g

    # --- protocol
    def _centres_near(self, idx, deg):
        if not self.fields_:
            return np.zeros(len(idx), bool)
        cen = np.array([f["xyz"] for f in self.fields_])
        return (self._xyz[idx] @ cen.T).max(axis=1) > np.cos(np.deg2rad(deg))

    def eligible(self, idx) -> np.ndarray:
        """No revisits: the centre may not lie inside the FOV disc of a committed tile (tilepy's rule, centre pixel covered)."""
        if not self.fields_:
            return np.ones(len(idx), bool)
        fov = float(self.meta.get("FOV", 2.0))
        return ~self._centres_near(idx, fov)

    def slot_ok(self, slot, vis, time=None) -> bool:
        return bool(vis.any())

    def _pairs(self, c):
        a, b = self.cand_ptr[c], self.cand_ptr[c + 1]
        return self.pair_event[a:b], self.pair_r[a:b], a, b

    def _field_of(self, cand):
        cen = np.array([f["xyz"] for f in self.fields_])
        return int(np.argmax(cen @ self._xyz[cand]))

    def value(self, slot: int, idx) -> np.ndarray:
        """Increase of sum_e w P_e if candidates `idx` are observed in `slot` now. Events no tile has seen: w V (the L average
        of Delta P). Events already seen, with an L grid: w mean_L[Delta P_c(L) prod_t (1 - Delta P_t(L))], the exact combination
        for one source (the same L in every tile; averaging each tile's Delta P over L first would overcount overlaps).
        A candidate within `link_deg` of a committed tile stacks on its field (`_stack_value`). Without an L grid (population weight,
        L fixed per event) 1 - P = prod (1 - Delta P_t) is exact and `p_prev` is used."""
        idx = np.asarray(idx)
        fresh = (~self.touched[self.pair_event]) if self._use_L() else (1.0 - self.p_prev[self.pair_event])
        contrib = self.w * fresh * self.V[slot]
        seg = np.add.reduceat(np.append(contrib, 0.0), self.cand_ptr[:-1]) if len(contrib) else np.zeros(len(self.cands))
        seg = np.where(np.diff(self.cand_ptr) == 0, 0.0, seg)
        out = seg[idx].astype(float)
        near = set(np.flatnonzero(self._centres_near(idx, self.link_deg)).tolist()) if (self.fields_ and self.stack is not None) else set()
        if self._use_L() and self.touched.any():
            tcount = np.add.reduceat(np.append(self.touched[self.pair_event].astype(np.int32), 0), self.cand_ptr[:-1])
            tcount = np.where(np.diff(self.cand_ptr) == 0, 0, tcount)
            for i in np.flatnonzero(tcount[idx] > 0):
                if i in near:
                    continue
                ev, r, a, b = self._pairs(int(idx[i]))
                m = self.touched[ev]
                dp = self.stack(int(idx[i]), slot, ev[m], r[m], np.zeros(m.sum()), np.zeros(m.sum(), np.float32))[3]
                out[i] += self.w * float(np.sum(dp * self.surv[ev[m]]) / self.lnL.size)
        for i in near:
            out[i] = self._stack_value(int(idx[i]), slot)
        return out

    def _single(self, cand, slot, ev, r):
        """stack() of one tile alone, memoised on (cand, slot) (shared by the copies of the model: refine evaluates the same tiles often)."""
        cache_ = self.__dict__.setdefault("_single_cache", {})
        key = (int(cand), int(slot))
        if key not in cache_:
            cache_[key] = self.stack(cand, slot, ev, r, np.zeros(ev.size), np.zeros(ev.size, np.float32))
        return cache_[key]

    def _dense(self, f, key, dtype=np.float64, nL=0):
        a = np.zeros((self.n_events, nL) if nL else self.n_events, dtype)
        a[f["ev"]] = f[key]
        return a

    def _stack_value(self, c, slot) -> float:
        ev, r, a, b = self._pairs(c)
        f = self.fields_[self._field_of(c)]
        s_acc, mu_acc, g_old = self._dense(f, "s")[ev], self._dense(f, "mu", np.float32)[ev], self._dense(f, "G")[ev]
        s_new, mu_new, g_new, dp_new = self.stack(c, slot, ev, r, s_acc, mu_acc)
        if self._use_L():
            dp_old = self._dense(f, "dpL", np.float32, self.lnL.size)[ev]
            gain = np.sum(self.surv[ev] * (dp_new - dp_old) / np.maximum(1.0 - dp_old, 1e-9)) / self.lnL.size
            return float(self.w * gain)
        gain = (1.0 - self.p_prev[ev]) * (g_new - g_old) / np.maximum(1.0 - g_old, 1e-9)
        return float(self.w * gain.sum())

    def commit(self, slot: int, cand: int, revisit: bool = False) -> None:
        """Add a tile: a candidate within `link_deg` of a committed tile joins its field (counts and background add), otherwise a new
        field. Updates the survival 1 - Delta P(L) of its events (L grid) or `p_prev` (population)."""
        cand = int(cand)
        ev, r, a, b = self._pairs(cand)
        near = bool(self._centres_near(np.array([cand]), self.link_deg)[0]) if self.fields_ else False
        L = self._use_L()
        if near and self.stack is not None:
            f = self.fields_[self._field_of(cand)]
            s_acc, mu_acc, g_old = self._dense(f, "s")[ev], self._dense(f, "mu", np.float32)[ev], self._dense(f, "G")[ev]
            s_new, mu_new, g_new, dp_new = self.stack(cand, slot, ev, r, s_acc, mu_acc)
            if L:
                dp_old = self._dense(f, "dpL", np.float32, self.lnL.size)[ev]
                self.surv[ev] *= ((1.0 - dp_new) / np.maximum(1.0 - dp_old, 1e-9)).astype(np.float32)
                self.p_prev[ev] = 1.0 - self.surv[ev].mean(axis=1)
            else:
                self.p_prev[ev] = 1.0 - (1.0 - self.p_prev[ev]) * (1.0 - g_new) / np.maximum(1.0 - g_old, 1e-9)
            self.touched[ev] = True
            union = np.union1d(f["ev"], ev)
            for key, dt, nl in (("s", np.float64, 0), ("mu", np.float32, 0), ("G", np.float64, 0)) + ((("dpL", np.float32, self.lnL.size),) if L else ()):
                dense = self._dense(f, key, dt, nl)
                dense[ev] = {"s": s_new, "mu": mu_new, "G": g_new, "dpL": dp_new}[key]
                f[key] = dense[union]
            f["ev"] = union
            return
        s_new, mu_new, g_new, dp_new = (self._single(cand, slot, ev, r) if self.stack is not None else (None, None, None, None))
        g = np.asarray(self.V[slot, a:b], float)
        if L:
            self.surv[ev] *= (1.0 - dp_new).astype(np.float32)
            self.p_prev[ev] = 1.0 - self.surv[ev].mean(axis=1)
        else:
            self.p_prev[ev] = 1.0 - (1.0 - self.p_prev[ev]) * (1.0 - g)
        self.touched[ev] = True
        f = {"xyz": self._xyz[cand], "ev": ev.copy(), "s": s_new if s_new is not None else np.zeros(ev.size),
             "mu": mu_new if mu_new is not None else np.zeros(ev.size, np.float32), "G": g}
        if L:
            f["dpL"] = dp_new.astype(np.float32)
        self.fields_.append(f)

    def total(self, cands, slots_, tiles) -> float:
        g = self.reset()
        for c, j in sorted(tiles, key=lambda t: t[1]):
            g.commit(j, c)
        return float(g.w * g.p_prev.sum())

    # --- maps
    def event_value_r0(self, slot: int, zen_pix, az_pix) -> np.ndarray:
        """Delta P of each event for a tile centred on it at the given zenith and azimuth (n_events,): T0 interpolated in both."""
        zn, an = self.meta["zenith_nodes"], self.meta["az_nodes"]
        fi = np.interp(np.asarray(zen_pix, float), zn, np.arange(zn.size))
        i0 = np.minimum(fi.astype(int), zn.size - 2)
        f = fi - i0
        af = (np.asarray(az_pix, float) % 360.0) / (360.0 / an.size)
        a0 = np.floor(af).astype(int) % an.size
        a1, fa = (a0 + 1) % an.size, af - np.floor(af)
        t = self.T0[slot]
        ar = np.arange(t.shape[0])
        return ((1 - f) * (1 - fa) * t[ar, i0, a0] + f * (1 - fa) * t[ar, i0 + 1, a0]
                + (1 - f) * fa * t[ar, i0, a1] + f * fa * t[ar, i0 + 1, a1])

    def map(self, slot: int, nside: int | None = None) -> np.ndarray:
        """W_j(Omega) on the candidates' reduced-nside pixels (npix,) with the events' own zenith at slot mid (design Sec. 2.1)."""
        import healpy as hp
        c = co.SkyCoord(self.event_ra * u.deg, self.event_dec * u.deg)
        t = self.slots.mid[slot]
        aa = c.transform_to(co.AltAz(obstime=t, location=self.cands.location))
        zen = 90.0 - aa.alt.deg
        v = self.event_value_r0(slot, np.clip(zen, 0, self.meta["zenith_nodes"][-1]), aa.az.deg)
        v = np.where(zen < float(self.meta["max_zenith"]), v, 0.0)
        ns = self.cands.nside if nside is None else int(nside)
        pix = hp.ang2pix(ns, np.deg2rad(90 - self.event_dec), np.deg2rad(self.event_ra), nest=self.cands.nested)
        return np.bincount(pix, weights=self.w * v, minlength=hp.nside2npix(ns))

    def p_gw_map(self, nside: int | None = None) -> np.ndarray:
        import healpy as hp
        ns = self.cands.nside if nside is None else int(nside)
        pix = hp.ang2pix(ns, np.deg2rad(90 - self.event_dec), np.deg2rad(self.event_ra), nest=self.cands.nested)
        return np.bincount(pix, weights=np.full(pix.size, self.w), minlength=hp.nside2npix(ns))


def _count_threshold_table(mu_nodes, two_ln_p, lam_star):
    from .response import count_thresholds
    mu = np.broadcast_to(mu_nodes[None, :], (two_ln_p.size, mu_nodes.size))
    lp = np.broadcast_to(two_ln_p[:, None], mu.shape)
    return count_thresholds(mu, lp, np.ones(mu.shape, bool), lam_star)


class _TruncatedPrior:
    """A prior restricted to [lo, hi] by rejection (the population theta_c must stay inside the atlas nodes): `sample(rng, n)` and
    `describe()` only, which is all the injector and `event_draws` use."""

    def __init__(self, base, lo, hi):
        self.base, self.lo, self.hi = base, float(lo), float(hi)
        self.unit, self.source = base.unit, base.source

    def sample(self, rng, n):
        out = np.empty(0)
        while out.size < n:
            x = np.asarray(self.base.sample(rng, max(2 * (n - out.size), 16)), float)
            out = np.concatenate([out, x[(x >= self.lo) & (x <= self.hi)]])
        return out[:n]

    def describe(self):
        return {"dist": "truncated", "base": self.base.describe(), "min": self.lo, "max": self.hi}


def event_inputs(skymap_path, bcfg, kind: str, slots_, tpl: Templates, n_ev: int, seed: int, ctx_pe=None, sky=None, runs=None):
    """Events, their draws and the injector of a weight map (shared with the validation notebook).
    In: skymap path, bayes config, kind, slots (their GTIs are the injector's runs unless `runs`: (gti list, obs_ids)), templates (for the
    true-energy grid), n_ev, seed, PE dict (default: the config's case PE), sky (default: read).
    Out: (events dict, draws dict (pe_index, nuisances, theta_c, ra, dec, distance, theta_v, z), GRBInjector, observer-frame energy grid)."""
    from . import gwmap as gwm, gwpe, priors as P, scan
    from .grbmodel.injector import GRBInjector

    scfg = bcfg.scan
    sky = sky or gwm.read_healpix(skymap_path)
    pe = ctx_pe
    if pe is None:
        t = gwpe.load_samples(scfg_case_pe(scfg))
        pe = {c: np.asarray(t[c], float) for c in ("ra", "dec", "luminosity_distance", "theta_v")}
    ev = planning_events(sky, pe, n_ev, seed)
    if kind == "population":
        extra = {"theta_c": _TruncatedPrior(P.from_spec({"dist": "population", "unit": "deg"}, "theta_c"), 2.04387620717,
                                            38.7464899504),
                 "E_gamma_iso": P.from_spec({"dist": "population", "unit": "erg"}, "E_gamma_iso")}
    else:
        extra = {"theta_c": bcfg.priors["theta_c"]}
    dr, pri = event_draws(scfg, ev, seed, extra)
    if runs is None:
        t0, duration = slots_.t0, slots_.duration_s
        gti = [np.array([[(t - t0).to_value(u.s), (t - t0).to_value(u.s) + duration]]) for t in slots_.t_start]
        runs = (gti, list(range(len(gti))))
    e = tpl.e_true_edges
    n_e_grid = max(int(np.ceil(np.log10(e[-1] / e[0]) * float(scfg.settings["energy_per_decade"]))) + 1, 8)
    egrid = np.geomspace(e[0] * 0.999, e[-1] * 1.001, n_e_grid)
    inj = GRBInjector(scan.light_curve_model(scfg), {**scfg.fixed}, pri,
                      {k: ev[k] for k in ("ra", "dec", "luminosity_distance", "theta_v")}, runs[0], runs[1], egrid,
                      strength_param=("L_TeV_11h" if kind == "L_average" else None), ebl=scfg.settings["ebl"],
                      band_TeV=tuple(scfg.settings["anchor_band_TeV"]), n_per_interval=int(scfg.settings["n_per_interval"]))
    return ev, dr, inj, egrid


def weight_map(skymap_path, cfg_planning: dict, cands, slots_, zen: dict, lam_star: float, settings: dict,
               tpl: Templates | None = None, ctx_pe=None, sky=None, verbose: bool = True, root=None) -> WeightModel:
    """The weight model of an event (cached per skymap, config, slots, candidates, Lambda* rounded to 0.05; the pair
    values V are written as an .npy next to the cache entry).

    In: skymap_path; cfg_planning: dict with `scan` (the study-2/3 config name or dict for `scan.load`, headline `ltev_thetac`
    of studies/3_bayesian/configs), `kind` ("L_average": log-uniform prior on L_TeV_11h, or "population": the recipe's
    population for every parameter, no L average), `priors` (L and theta_c: the bayes config's priors, by default read from it),
    `n_events`, `seed`, `alpha`, `L_prior` ({min, max} replacing the edges of the log-uniform L prior: the edge table); cands, slots_, zen (tiling); lam_star (planning Lambda*); settings (tilepy settings);
    tpl (Templates; default `templates()`); ctx_pe (dict of PE arrays; default `gwpe.load_samples(case.pe)` of the
    scan config's case); sky (HealpixSkymap; default read from the skymap).
    Out: WeightModel."""
    from . import scan, bayes
    from .response import tabulated_spectra, ALPHA_SIGNAL

    t_all = time.time()
    cfg_p = dict(cfg_planning)
    kind = cfg_p.get("kind", "L_average")
    if kind not in ("L_average", "population"):
        raise ValueError("planning kind must be 'L_average' or 'population'")
    bcfg = bayes.load(cfg_p["scan"])
    scfg = bcfg.scan
    n_ev, seed, alpha = int(cfg_p.get("n_events", 50000)), int(cfg_p.get("seed", 4000000)), float(cfg_p.get("alpha", ALPHA_SIGNAL))
    lam_r = round(float(lam_star) / 0.05) * 0.05
    duration = slots_.duration_s
    params = {"version": VERSION, "azimuth": 3, "skymap": Path(skymap_path), "planning": {k: cfg_p[k] for k in sorted(cfg_p)},
              "slots": [slots_.t_start.isot.tolist(), slots_.duration_s, slots_.t0.isot],
              "cands": {"nside": cands.nside, "pix": cands.pix, "credible": cands.credible},
              "lam": lam_r, "alpha": alpha, "n": n_ev, "seed": seed,
              "production": cfg_p.get("production", "2025_2p5"), "nsb": float(cfg_p.get("nsb", 0.14)),
              "max_zenith": float(settings["maxZenith"]), "FOV": float(settings["FOV"]),
              "model": scan.describe(scfg)}
    folder = cache.cache_dir("planning_weight", params, root)
    vfile = folder / "V.npy"
    if cache.is_done(folder) and (folder / "state.pkl").exists():
        import pickle
        if verbose:
            print(f"[cache] planning_weight/{folder.name}: loaded")
        st = pickle.loads((folder / "state.pkl").read_bytes())
        st["V"] = np.load(vfile, mmap_mode="r")
        tpl = (tpl or templates(production=params["production"], nsb=params["nsb"], root=root)).scaled(duration)
        sd = np.load(folder / "stack.npz")
        resp = _make_resp(tpl, alpha, kind, bcfg, cfg_p.get("L_prior"))
        lnL = _coarse_lnL(bcfg, kind, cfg_p.get("L_prior"))
        sctx = {"ratio": sd["ratio"], "u1": sd["u1"], "kt_two_ln_p": sd["two_ln_p"], "tpl": tpl, "resp": resp,
                "kind": kind, "zc": sd["zc"], "azc": sd["azc"], "lam": lam_r, "lnL": lnL}
        st["stack"] = _make_stack(sctx)
        st["lnL"] = lnL
        return WeightModel(cands=cands, slots=slots_, **st)

    tpl = (tpl or templates(production=params["production"], nsb=params["nsb"], root=root)).scaled(duration)
    ev, dr, inj, egrid = event_inputs(skymap_path, bcfg, kind, slots_, tpl, n_ev, seed, ctx_pe=ctx_pe, sky=sky)
    d = inj._event(dr)
    t = time.time()
    jets = inj.jets(d, 1.0)
    ratio = inj.ratio_run(d, jets)                                   # (n, n_slot)
    unit = inj.unit_spectra(d, jets)                                 # (n, n_E) per erg/s
    Lev = np.nan_to_num(np.asarray(jets["L_TeV_11h"], float), nan=0.0, posinf=0.0) if kind == "population" else np.ones(n_ev)
    if verbose:
        print(f"[planning] light curves and spectra: {time.time() - t:.0f} s", flush=True)
    e = tpl.e_true_edges
    fake = SimpleNamespace(energy_true_edges=e)
    fbin = tabulated_spectra(fake, egrid, unit)                       # (n, n_Et)
    nz, nr, naz = tpl.zenith.size, tpl.r.size, tpl.az.size
    W = tpl.weight_az.transpose(2, 0, 1, 3).reshape(e.size - 1, nz * naz * nr)    # (n_Et, nz naz nr)
    # counts per (erg/s): ~1e-44 and below, outside float32 (subnormal precision loss, flush to zero): float64 throughout
    u1 = (fbin @ W).reshape(n_ev, nz, naz, nr) * Lev[:, None, None, None]

    resp = _make_resp(tpl, alpha, kind, bcfg, cfg_p.get("L_prior"))
    two_ln_p = 2.0 * np.log(np.clip(ev["p_bin"], 1e-20, None))
    mu_nodes = np.maximum(tpl.mu_az.reshape(-1), 1e-3)                  # (nz naz nr); mu = 0 beyond the exposure
    t = time.time()
    kt = np.empty((n_ev, nz, naz, nr), np.int16)
    for i0 in range(0, n_ev, 4000):
        sl_ = slice(i0, i0 + 4000)
        kt[sl_] = np.minimum(_count_threshold_table(mu_nodes, two_ln_p[sl_], lam_r), K_MAX).reshape(-1, nz, naz, nr)
    if verbose:
        print(f"[planning] thresholds: {time.time() - t:.0f} s; k range {kt.min()}..{kt.max()}", flush=True)

    # pairs candidate - event within the exposure radius
    from scipy.spatial import cKDTree
    evc = co.SkyCoord(ev["ra"] * u.deg, ev["dec"] * u.deg)
    exyz = evc.cartesian.xyz.value.T
    cxyz = cands.xyz()
    tree = cKDTree(exyz)
    rmax = float(R_EDGES[-1])
    chord = 2 * np.sin(np.deg2rad(rmax) / 2)
    lists = tree.query_ball_point(cxyz, chord)
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.int64)
    pair_event = np.concatenate([np.asarray(x, np.int32) for x in lists]) if ptr[-1] else np.zeros(0, np.int32)
    cand_of = np.repeat(np.arange(len(cands)), np.diff(ptr))
    dots = np.einsum("ij,ij->i", cxyz[cand_of], exyz[pair_event])
    pair_r = np.rad2deg(np.arccos(np.clip(dots, -1, 1))).astype(np.float32)
    if verbose:
        print(f"[planning] {pair_event.size} pairs, {np.diff(ptr).mean():.0f} events per candidate", flush=True)

    # V per slot
    n_slot = len(slots_)
    V = np.zeros((n_slot, pair_event.size), np.float32)        # in memory; written once at the end (a memmap read back right after
                                                                # writing on NFS returned zeros in a batch job)
    T0 = np.zeros((n_slot, n_ev, nz, naz), np.float32)
    zc = np.clip(zen["mid"], 0, tpl.zenith[-1])
    azc = zen["az_mid"]
    sat_r = pair_r >= rmax
    w_best = np.zeros(n_ev)
    mu_tab = tpl.mu_az
    for j in range(n_slot):
        t = time.time()
        Tj = np.zeros((n_ev, nz, naz, nr), np.float32)
        lr = np.log(np.maximum(ratio[:, j], 1e-300))
        for i0 in range(0, n_ev, 5000):
            sl_ = slice(i0, i0 + 5000)
            x = lr[sl_, None, None, None] + np.log(np.maximum(u1[sl_], 1e-300))
            mu_b = np.broadcast_to(mu_tab[None], x.shape)
            tj = resp.G(kt[sl_], mu_b, x) if kind == "L_average" else resp.delta(kt[sl_], mu_b, x)
            Tj[sl_] = np.where(u1[sl_] > 0, tj, 0.0)
        T0[j] = Tj[..., 0]
        w_best = np.maximum(w_best, Tj[..., 0].reshape(n_ev, -1).max(axis=1))
        c = _corners(tpl, zc[cand_of, j], azc[cand_of, j], pair_r)
        vals = _gather(Tj, c, pair_event)
        vals[sat_r] = 0.0
        V[j] = np.asarray(vals, np.float32)
        if verbose:
            print(f"[planning] slot {j + 1}/{n_slot}: {time.time() - t:.1f} s", flush=True)
    np.save(vfile, V)

    state = {"zen_mid": zen["mid"], "cand_ptr": ptr, "pair_event": pair_event, "pair_r": pair_r, "w": ev["w"], "n_events": n_ev,
             "p_support": ev["p_support"], "event_ra": ev["ra"], "event_dec": ev["dec"], "event_pix": ev["pix"], "T0": T0,
             "stack": None, "w_max": float(ev["w"] * w_best.sum()), "link_deg": 1.0,
             "meta": {"FOV": float(settings["FOV"]), "max_zenith": float(settings["maxZenith"]), "zenith_nodes": tpl.zenith,
                      "kind": kind, "lam_star": lam_r, "alpha": alpha, "n_events": n_ev, "az_nodes": tpl.az}}
    # stacking function (revisits): recompute counts on the fly
    lnL = _coarse_lnL(bcfg, kind, cfg_p.get("L_prior"))
    stack_ctx = {"ratio": ratio, "u1": u1, "kt_two_ln_p": two_ln_p, "tpl": tpl, "resp": resp, "kind": kind,
                 "zc": zc, "azc": azc, "lam": lam_r, "lnL": lnL}
    state["stack"] = _make_stack(stack_ctx)
    state["lnL"] = lnL
    np.savez(folder / "stack.npz", ratio=ratio, u1=u1, two_ln_p=two_ln_p, zc=zc, azc=azc)
    import pickle
    keep = {k: v for k, v in state.items() if k != "stack"}
    (folder / "state.pkl").write_bytes(pickle.dumps(keep))
    cache.mark_done(folder)
    if verbose:
        print(f"[planning] weight map built in {time.time() - t_all:.0f} s", flush=True)
    st = dict(state)
    st["V"] = V
    return WeightModel(cands=cands, slots=slots_, **st)


def _L_prior(bcfg, over: dict | None):
    """The log-uniform prior on L_TeV_11h of the bayes config, or its edges replaced by `over` = {"min": .., "max": ..} (edge table)."""
    from . import priors as P

    if not over:
        return bcfg.priors["L_TeV_11h"]
    return P.from_spec({"dist": "loguniform", "min": float(over["min"]), "max": float(over["max"]),
                        "source": "planning L_prior override (edge table, design Decision 3)"}, "L_TeV_11h")


N_L_COARSE = 48


def _coarse_lnL(bcfg, kind: str, over: dict | None = None):
    """ln L at the middle of N_L_COARSE equal cells (equal prior mass: log-uniform) of the L prior, the grid on which the weight model
    follows Delta P(L) of an event that several tiles see (kind "L_average"); None for the population weight."""
    if kind != "L_average":
        return None
    Lp = _L_prior(bcfg, over)
    lo, hi = np.log(Lp.lo), np.log(Lp.hi)
    return lo + (np.arange(N_L_COARSE) + 0.5) * (hi - lo) / N_L_COARSE


def _make_resp(tpl, alpha, kind, bcfg, over: dict | None = None) -> PlanningResponse:
    """PlanningResponse with the L weights of the bayes config's log-uniform prior on L_TeV_11h (kind "L_average"; `over`
    replaces its edges)."""
    resp = PlanningResponse(tpl.kappa, alpha)
    if kind == "L_average":
        Lp = _L_prior(bcfg, over)
        lo, hi = np.log(Lp.lo), np.log(Lp.hi)
        m = int(np.ceil((hi - lo) / Y_STEP))
        edges = lo + Y_STEP * np.arange(m + 1)
        edges[-1] = hi
        resp.set_L_weights(lo + 0.5 * Y_STEP, log_uniform_weights(Lp, edges))
    return resp


def scfg_case_pe(scfg) -> str:
    from . import cases
    return cases.load_case(scfg.case).pe


def _make_stack(ctx):
    """Per-tile pieces for overlaps and revisits (counts add, background adds, k from the sum):
    returns stack(c, slot, ev, r, s_acc, mu_acc) -> (s_new, mu_new, G, dP_L) with s the counts per erg/s (or the counts of the draw's own
    luminosity for the population weight), G the L-averaged Delta P at the sum (or Delta P itself), dP_L (n, n_L) Delta P at the
    ln L grid ctx["lnL"] (None without it)."""
    from .response import count_thresholds
    tpl, resp = ctx["tpl"], ctx["resp"]
    lnL = ctx.get("lnL")

    def stack(c, slot, ev, r, s_acc, mu_acc):
        cn = _corners(tpl, np.full(ev.size, ctx["zc"][c, slot]), np.full(ev.size, ctx["azc"][c, slot]), r)
        u = _gather(ctx["u1"], cn, ev)
        mu = _gather(tpl.mu_az, cn)
        inside = r < R_EDGES[-1]
        s_new = s_acc + np.where(inside, ctx["ratio"][ev, slot] * u, 0.0)
        mu_new = mu_acc + np.where(inside, mu, 0.0)
        mu_use = np.maximum(mu_new, 1e-3)
        k = np.minimum(count_thresholds(mu_use, ctx["kt_two_ln_p"][ev], np.ones(ev.size, bool), ctx["lam"]), K_MAX)
        x = np.log(np.maximum(s_new, 1e-300))
        live = (inside | (s_acc > 0))
        if ctx["kind"] == "L_average":
            g = resp.G(k, mu_use, x)
            dp = None
            if lnL is not None:
                dp = resp.delta(k[:, None], mu_use[:, None], x[:, None] + lnL[None, :]).astype(np.float32)
                dp = np.where(live[:, None], dp, 0.0)
        else:
            g, dp = resp.delta(k, mu_use, x), None
        return s_new, mu_new.astype(np.float32), np.where(live, g, 0.0).astype(float), dp

    return stack


# --------------------------------------------------------------------------------------------
# validation against uuls.response

def _compare(skymap_path, cfg_planning: dict, wm: WeightModel, ctx, tiles, lam_star: float, tpl: Templates | None = None,
             n_per_tile: int = 150, n_L: int = 25, seed: int = 11, r_max: float = 2.4) -> dict:
    """Planning against the real response on the tiles of a schedule whose data exist (design Sec. 3 validation).

    For each tile (candidate c, slot j) of `tiles`, `n_per_tile` of the events the weight map pairs with c (offset < r_max)
    are scored twice: by the planning value V[j, pair] stored in `wm` (L-averaged Delta P), and by `uuls.response`
    (`expected_counts` and `p_det` of the case's own fields, the same draws of theta_c and the nuisances, the real light
    curve of the run) at `n_L` luminosities log-uniform in the prior range, averaged with the same weights. Also returns Delta P
    at a few fixed luminosities. In: skymap path, planning config, WeightModel, scan.Context of the data (tile k of `tiles` is run k),
    tiles ((cand, slot) list in run order), planning Lambda*, templates, sizes, seed, r_max (deg).
    Out: dict event (global index), tile (index), r (deg), plan (L-averaged), real (L-averaged), fixed_L (list of L), plan_fixed
    (n_L_fixed, n), real_fixed, w, w_tile_plan, w_tile_real ((n_tiles,) sum of w x value over the sampled events x the tile's
    pair count / sample size)."""
    from . import bayes, response as R, scan

    kind = cfg_planning.get("kind", "L_average")
    bcfg = bayes.load(cfg_planning["scan"])
    scfg = bcfg.scan
    n_ev, seed_ev = int(cfg_planning.get("n_events", 50000)), int(cfg_planning.get("seed", 4000000))
    tpl = (tpl or templates()).scaled(wm.slots.duration_s)
    ev, dr, _, egrid = event_inputs(skymap_path, bcfg, kind, wm.slots, tpl, n_ev, seed_ev)
    from .grbmodel.injector import GRBInjector
    pri = {k: v for k, v in event_draws(scfg, ev, seed_ev, {"theta_c": bcfg.priors["theta_c"]})[1].items()}
    resp = R.with_target(ctx.resp, round(float(lam_star) / 0.05) * 0.05, ctx.lambda_bkg)
    Lp = bcfg.priors["L_TeV_11h"]
    lo, hi = np.log(Lp.lo), np.log(Lp.hi)
    ln_L = lo + (np.arange(n_L) + 0.5) * (hi - lo) / n_L
    rng = np.random.default_rng(seed)
    rows = {"event": [], "tile": [], "r": [], "plan": [], "real": []}
    plan_fixed, real_fixed = [], []
    fixed_L = [1e44, 1e46, 1e48, 1e50]
    names = [k for k in dr if k != "pe_index"]
    for t, (c, j) in enumerate(tiles):
        a, b = wm.cand_ptr[c], wm.cand_ptr[c + 1]
        ev_idx = wm.pair_event[a:b]
        r = wm.pair_r[a:b]
        ok = np.flatnonzero(r < r_max)
        pick = rng.choice(ok, size=min(n_per_tile, ok.size), replace=False)
        e_idx = ev_idx[pick].astype(int)
        sub = {k: ev[k][e_idx] for k in ("ra", "dec", "luminosity_distance", "theta_v")}
        inj = GRBInjector(scan.light_curve_model(scfg), {**scfg.fixed}, pri, sub, ctx.run_gti_s, ctx.obs_ids, egrid,
                          strength_param="L_TeV_11h", ebl=scfg.settings["ebl"], band_TeV=tuple(scfg.settings["anchor_band_TeV"]),
                          n_per_interval=int(scfg.settings["n_per_interval"]))
        d = inj._event({"pe_index": np.arange(e_idx.size), **{k: dr[k][e_idx] for k in names if k in pri}})
        coords = co.SkyCoord(sub["ra"] * u.deg, sub["dec"] * u.deg)
        dps = []
        for lnL in list(ln_L) + [np.log(x) for x in fixed_L]:
            spec = inj.spectra(d, float(np.exp(lnL)))
            sig = R.expected_counts(resp, coords, R.tabulated_spectra(resp, egrid, spec))
            p = R.p_det(resp, sig)
            dps.append((p - resp.p_bkg) / (1.0 - resp.p_bkg))
        dps = np.array(dps)
        wts = np.full(n_L, 1.0 / n_L)
        rows["event"].append(e_idx); rows["tile"].append(np.full(e_idx.size, t)); rows["r"].append(r[pick])
        rows["plan"].append(np.asarray(wm.V[j, a:b][pick], float)); rows["real"].append(wts @ dps[:n_L])
        real_fixed.append(dps[n_L:])
        # fixed-L planning: recompute through the tables is not stored; keep the L-average only
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["real_fixed"] = np.concatenate(real_fixed, axis=1)
    out["fixed_L"] = np.array(fixed_L)
    out["w"] = wm.w
    out["w_tile_plan"] = np.array([out["plan"][out["tile"] == t].mean() for t in range(len(tiles))])
    out["w_tile_real"] = np.array([out["real"][out["tile"] == t].mean() for t in range(len(tiles))])
    return out


def compare_with_response(skymap_path, cfg_planning: dict, wm: WeightModel, ctx, tiles, lam_star: float, tpl: Templates | None = None,
                          n_per_tile: int = 100, n_L: int = 17, seed: int = 11, r_max: float = 2.4, root=None) -> dict:
    """Cached ("planning_validation") `_compare`: planning against the real response on the tiles of a schedule whose data exist.
    See `_compare` for the definition of the output; the key is the planning config, the tiles, Lambda*, the sizes, the seed, the
    weight map's metadata and the fingerprint of the data (ctx.key())."""
    params = {"version": VERSION, "skymap": Path(skymap_path), "planning": {k: cfg_planning[k] for k in sorted(cfg_planning)},
              "tiles": [[int(c), int(j)] for c, j in tiles], "lam": float(lam_star), "n_per_tile": int(n_per_tile),
              "n_L": int(n_L), "seed": int(seed), "r_max": float(r_max), "ctx": ctx.key(), "wm": {k: v for k, v in wm.meta.items()
                                                                                                    if k != "zenith_nodes"}}
    return cache.cached("planning_validation", params,
                        lambda: _compare(skymap_path, cfg_planning, wm, ctx, tiles, lam_star, tpl, n_per_tile, n_L, seed, r_max), root=root)
