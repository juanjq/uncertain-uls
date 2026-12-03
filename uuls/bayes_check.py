"""Checks of study 3 that need the full Monte Carlo or a second sampler (docs/design/study3.md Sec. 9, items 7, 8, 10).

    truths = sbc_truths(bcfg, lik, n=300, seed=1)               # psi from the prior, theta_c on its nodes
    y = run_outcomes(bcfg, ctx, truths)                         # full MC: is Lambda > Lambda* ?  (cached)
    sb = sbc_ranks(bcfg, lik, truths, y)                        # rank of each truth in its posterior, HPD membership
    rank_uniformity(sb["u"][:, 0])                              # chi2 and KS against uniform
    rec = injection_recovery(bcfg, ctx, lik, fixed_truths, n_exp=200)
    ch = emcee_tophat(bcfg, ctx, n_steps=...)                   # apparent top-hat, theta_v sampled (Ronchini)

Simulation-based calibration (SBC). The binary datum is y = [Lambda > Lambda*] with the same Lambda* as study 2 (the
power-constrained median here). The generative model is: psi from its prior (the strength axis continuous, the other axes
on their grid nodes with their cell prior mass), the event and the nuisances from their priors (the injector draws them
per realisation), then y from the full Monte Carlo (`realisations.run_fields`: Poisson counts in every field, Lambda over
the fields). The posterior given y is pi x P_det (y = 1) or pi x (1 - P_det) (y = 0), with P_det the fast-response map
of the likelihood. If the posterior code and the fast response are right, the posterior CDF of the true value of each
parameter is uniform (Talts et al. 2018). On a discrete axis the rank is randomised inside the cell. Exact for the likelihood
options A and B; the quadrature of the strength axis (the likelihood is constant inside a cell) and the fast-response
approximations (alpha rule, neighbour leakage) are what the ranks test. Decisions: the ranks of the strength axis and
of theta_c are tested separately, as is the membership of the truth in each HPD region of `mc.cl`; the number of
truths is small (hundreds), so only gross departures are visible (chi2 with 10 bins, KS).

Injection recovery. Fixed truths above and below the frequentist limit, `n_exp` full-MC experiments each; each
experiment gives y and a posterior; the coverage is the fraction of experiments whose HPD region of each level
contains the truth cell. For a binary datum the expected coverage is not the nominal level (a credible region is not a
confidence set); it is reported as it is, with the analytic value from the fast map for the same truth (P(y = 1)
[truth in HPD(y = 1)] + P(y = 0) [truth in HPD(y = 0)]).
"""
from __future__ import annotations

import numpy as np

from . import bayes, realisations, scan


def _split_axes(bcfg):
    """(solve axis name, [other axis names]). The checks need a strength axis (solve_for)."""
    cfg = bcfg.scan
    if cfg.solve_for is None:
        raise ValueError("the full-MC checks need a config with solve_for (a continuous strength axis)")
    return cfg.solve_for, [a.name for a in cfg.grid_axes]


def _point_of(cfg, idx):
    return {a.name: float(a.values[i]) for a, i in zip(cfg.grid_axes, idx)}


def sbc_truths(bcfg, lik: dict, n: int, seed: int = 0, priors: dict | None = None) -> dict:
    """n truths from the prior: the strength axis continuous (prior.sample), every other axis a grid node drawn with its
    cell prior mass. -> dict strength (n,), index (n, n_other) int (node indices in cfg.grid_axes order),
    points (list of dicts), axes (names)."""
    priors = priors or bcfg.priors
    cfg = bcfg.scan
    solve, others = _split_axes(bcfg)
    rng = np.random.default_rng([int(seed), 91])
    x = priors[solve].sample(rng, n)
    idx = np.empty((n, len(others)), int)
    for k, a in enumerate(cfg.grid_axes):
        w = bayes.axis_weights(a.values, a.spacing, priors[a.name])
        idx[:, k] = rng.choice(a.values.size, size=n, p=w / w.sum())
    return {"strength": x, "index": idx, "axes": [solve] + others,
            "points": [_point_of(cfg, row) for row in idx]}


def run_outcomes(bcfg, ctx, truths: dict, seed: int | None = None, n_jobs: int = 1, verbose: bool = False) -> np.ndarray:
    """Full-MC outcome y = [Lambda > Lambda*] of every truth (one realisation each, drawing the event and the nuisances
    from the injector's priors). Truths at the same grid point share one run_fields call (cached "realisations_fields");
    the realisation indices are unique over the whole set, so no two truths share a draw. -> (n,) bool."""
    cfg = bcfg.scan
    seed = int(cfg.mc["seed"] + 5_000_000) if seed is None else int(seed)
    n = len(truths["strength"])
    y = np.zeros(n, bool)
    keys = [tuple(r) for r in truths["index"]]
    for g, key in enumerate(dict.fromkeys(keys)):
        sel = np.flatnonzero([k == key for k in keys])
        inj = scan.injector_for(cfg, ctx, _point_of(cfg, key))
        mc = realisations.run_fields(ctx.fields, inj, np.asarray(truths["strength"])[sel], seed, n_jobs=n_jobs,
                                     first_index=int(sel[0]) * 7 + 1_000_000 * g, verbose=verbose)
        y[sel] = np.asarray(mc["lambda"]) > ctx.target
    return y


def posterior_given_outcome(bcfg, lik: dict, outcome: bool, priors: dict | None = None) -> dict:
    """Posterior given the binary datum: likelihood 1 - L = P_det for "exceeded" (options A, B), L for "not exceeded".
    -> bayes.posterior dict."""
    if lik["option"] not in ("A", "B"):
        raise ValueError("the binary-datum posterior is exact for options A and B")
    L = np.asarray(lik["L"], float)
    return bayes.posterior({**lik, "L": (1.0 - L) if outcome else L}, priors or bcfg.priors, bcfg.coords)


def _truth_cells(post, truths, i):
    """Cell index of truth i on every axis of the posterior (the strength axis is placed by its edges)."""
    cells = []
    for a, name in enumerate(post["axes"]):
        if name == truths["axes"][0]:
            e = post["edges"][a]
            cells.append(int(np.clip(np.searchsorted(e, truths["strength"][i]) - 1, 0, e.size - 2)))
        else:
            cells.append(int(truths["index"][i][truths["axes"][1:].index(name)]))
    return tuple(cells)


def _pit(post, axis, truths, i, rng):
    """Posterior CDF of the truth on `axis`: continuous for the strength axis, randomised in the cell otherwise."""
    m = bayes.marginal(post, axis)
    a = post["axes"].index(axis)
    if axis == truths["axes"][0]:
        c = np.log10(truths["strength"][i]) if m["coord"] == "log" else truths["strength"][i]
        return float(np.interp(c, m["coord_edges"], m["cdf"]))
    j = _truth_cells(post, truths, i)[a]
    return float(m["cdf"][j] + rng.uniform() * m["mass"][j])


def sbc_ranks(bcfg, lik: dict, truths: dict, outcomes, seed: int = 0, priors: dict | None = None) -> dict:
    """Rank (posterior CDF value u in [0, 1]) of each truth on every axis, and whether its cell lies in each HPD region.
    -> dict u (n, n_axes) in post axis order, axes, in_hpd {level: (n,) bool}, outcomes."""
    posts = {bool(o): posterior_given_outcome(bcfg, lik, bool(o), priors) for o in (False, True)}
    regions = {o: bayes.hpd(p, bcfg.scan.cl) for o, p in posts.items()}
    rng = np.random.default_rng([int(seed), 92])
    n = len(truths["strength"])
    axes = posts[False]["axes"]
    u = np.empty((n, len(axes)))
    inh = {lv: np.zeros(n, bool) for lv in regions[False]}
    for i in range(n):
        o = bool(outcomes[i])
        for a, name in enumerate(axes):
            u[i, a] = _pit(posts[o], name, truths, i, rng)
        cell = _truth_cells(posts[o], truths, i)
        for lv in inh:
            inh[lv][i] = bool(regions[o][lv]["mask"][cell])
    return {"u": u, "axes": axes, "in_hpd": inh, "outcomes": np.asarray(outcomes, bool)}


def rank_uniformity(u, n_bins: int = 10) -> dict:
    """Uniformity of rank values u in [0, 1]: counts in n_bins, chi2 and its p-value, and the KS p-value."""
    from scipy import stats

    u = np.asarray(u, float)
    c = np.histogram(u, bins=np.linspace(0, 1, n_bins + 1))[0]
    exp = u.size / n_bins
    chi2 = float(np.sum((c - exp) ** 2 / exp))
    return {"counts": c, "chi2": chi2, "p_chi2": float(stats.chi2.sf(chi2, n_bins - 1)),
            "p_ks": float(stats.kstest(u, "uniform").pvalue), "n": int(u.size)}


def injection_recovery(bcfg, ctx, lik: dict, truths: list, n_exp: int = 200, seed: int | None = None, n_jobs: int = 1,
                       priors: dict | None = None) -> list:
    """Coverage of the HPD regions for fixed truths. truths: list of dicts {"strength": x, "point": {axis: value}} (the point
    on grid nodes). -> list of dicts per truth: strength, point, p_det_mc (fraction exceeded), p_det_fast (the map at the
    truth cell), coverage {level: fraction of the n_exp experiments whose HPD contains the truth}, coverage_fast {level:
    analytic from p_det_fast}, n_exp."""
    cfg = bcfg.scan
    seed = int(cfg.mc["seed"] + 6_000_000) if seed is None else int(seed)
    posts = {o: posterior_given_outcome(bcfg, lik, o, priors) for o in (False, True)}
    regions = {o: bayes.hpd(p, bcfg.scan.cl) for o, p in posts.items()}
    out = []
    for t, tr in enumerate(truths):
        key = tuple(int(np.argmin(np.abs(a.values - tr["point"][a.name]))) for a in cfg.grid_axes)
        inj = scan.injector_for(cfg, ctx, _point_of(cfg, key))
        mc = realisations.run_fields(ctx.fields, inj, np.full(int(n_exp), float(tr["strength"])), seed + 100_003 * t,
                                     n_jobs=n_jobs)
        y = np.asarray(mc["lambda"]) > ctx.target
        t_one = {"strength": np.array([tr["strength"]]), "index": np.array([key]),
                 "axes": [cfg.solve_for] + [a.name for a in cfg.grid_axes]}
        cell = {o: _truth_cells(posts[o], t_one, 0) for o in (False, True)}
        cov, covf = {}, {}
        p_fast = 1.0 - float(lik["L"][cell[False]])
        for lv in regions[False]:
            inside = {o: bool(regions[o][lv]["mask"][cell[o]]) for o in (False, True)}
            cov[lv] = float(np.mean([inside[bool(v)] for v in y]))
            covf[lv] = float(p_fast * inside[True] + (1 - p_fast) * inside[False])
        out.append({"strength": float(tr["strength"]), "point": tr["point"], "p_det_mc": float(y.mean()),
                    "p_det_fast": p_fast, "coverage": cov, "coverage_fast": covf, "n_exp": int(n_exp)})
    return out


# --- emcee cross-check: apparent top-hat, theta_v a sampled parameter -----------------------------------------

def tophat_table(bcfg, ctx) -> dict:
    """The per-draw likelihood of the apparent top-hat jet on the strength axis with every draw inside the jet
    (theta_c = 90 deg: l = 1 for all theta_v <= 90): q_i(L) = 1 - P_det,i. For theta_v > theta_c the signal is zero and
    q_i = 1 - P_bkg exactly, so the likelihood at any theta_c follows (emcee_tophat). -> dict L (n_L,), q (n_L, n) float32,
    theta_v (n,), floor (1 - P_bkg), prior edges are the caller's."""
    raw = dict(bcfg.scan.raw)
    raw.pop("bayes", None)
    scan_raw = dict(raw.get("scan") or {})
    scan_raw.pop("theta_c", None)
    fixed = dict(raw.get("fixed") or {})
    fixed["theta_c"] = 90.0
    raw = {**raw, "scan": scan_raw, "fixed": fixed}
    cfg90 = bayes.load({**raw, "bayes": {"likelihood": "A", "priors": {
        bcfg.scan.solve_for: bcfg.raw["priors"][bcfg.scan.solve_for]}}}, name=bcfg.name + "_in_jet")
    lik = bayes.likelihood(cfg90, ctx)
    return {"L": np.asarray(lik["values"][0], float), "q": lik["q"].astype(np.float32),
            "theta_v": np.asarray(lik["draws"]["theta_v"], float), "floor": float(lik["L0"])}


def emcee_tophat(bcfg, ctx, n_steps: int = 20000, n_walkers: int = 32, burn: int = 2000, window_deg: float = 2.0,
                 seed: int = 0, table: dict | None = None) -> dict:
    """emcee over (log10 L, theta_c, theta_v) for the apparent top-hat jet, theta_v sampled with the prior p_GW(theta_v)
    as in Ronchini et al. 2024 (their Eq. 24).

    The unnormalised posterior density is pi(L) pi(theta_c) x (1 / (2 w n)) sum over the draws with |theta_v,i - theta_v| < w of
    c_i l_i, with l_i(L, theta_c) = q_i(L) for theta_v,i <= theta_c and 1 - P_bkg beyond, q_i interpolated linearly in log L
    between the grid nodes: pi(theta_v) = (number of draws in the window) / (2 w n) times P(non-detection | L, theta_c,
    theta_v) = the mean of l over them. Integrated over theta_v this is exactly the grid's mean over the draws (the window w =
    window_deg is a kernel, so near theta_v ~ 0 and 90 the density is edge-corrected by the window count). Priors: those
    of bcfg for L and theta_c (uniform or log-uniform, support-limited), theta_v in [0, 90].

    -> dict chain (n_kept, 3) in (log10 L, theta_c, theta_v), acceptance, tau (autocorrelation time or None), table."""
    import emcee

    tb = tophat_table(bcfg, ctx) if table is None else table
    cfg = bcfg.scan
    solve = cfg.solve_for
    pl, pt = bcfg.priors[solve], bcfg.priors["theta_c"]
    logL = np.log10(tb["L"])
    order = np.argsort(tb["theta_v"])
    tv = tb["theta_v"][order]
    w = float(window_deg)
    c_edge = 2.0 * w / (np.minimum(tv + w, 90.0) - np.maximum(tv - w, 0.0))   # window length inside [0, 90]
    q = tb["q"][:, order]
    n = tv.size
    floor = tb["floor"]
    lo_l, hi_l = np.log10(pl.support[0]), np.log10(pl.support[1])
    lo_t, hi_t = pt.support
    ln_pl = lambda lg: float(pl.logpdf(10.0 ** lg)) + lg * np.log(10.0)      # density in log10 L (up to a constant)

    def lnp(theta):
        lg, tc, tvv = theta
        if not (lo_l <= lg <= hi_l and lo_t <= tc <= hi_t and 0.0 <= tvv <= 90.0):
            return -np.inf
        a, b = np.searchsorted(tv, [tvv - w, tvv + w])
        if b <= a:
            return -np.inf
        k = int(np.clip(np.searchsorted(logL, lg) - 1, 0, logL.size - 2))
        f = (lg - logL[k]) / (logL[k + 1] - logL[k])
        qi = (1 - f) * q[k, a:b] + f * q[k + 1, a:b]
        li = np.where(tv[a:b] <= tc, qi, floor)
        dens = float(np.dot(c_edge[a:b], li)) / (2.0 * w * n)
        if dens <= 0:
            return -np.inf
        return float(np.log(dens)) + ln_pl(lg) + float(pt.logpdf(tc))

    rng = np.random.default_rng(seed)
    p0 = np.column_stack([rng.uniform(lo_l, hi_l, n_walkers), rng.uniform(lo_t, hi_t, n_walkers),
                          rng.uniform(2.0, 60.0, n_walkers)])
    sampler = emcee.EnsembleSampler(n_walkers, 3, lnp)
    sampler.run_mcmc(p0, int(n_steps), progress=False)
    try:
        tau = sampler.get_autocorr_time(tol=0)
    except Exception:    # noqa: BLE001
        tau = None
    chain = sampler.get_chain(discard=int(burn), flat=True)
    return {"chain": chain, "acceptance": float(np.mean(sampler.acceptance_fraction)), "tau": tau,
            "n_walkers": n_walkers, "n_steps": int(n_steps), "burn": int(burn), "window_deg": w}


def injection_truths(bcfg, lik: dict, theta_c_values, factors=(1.0 / 3.0, 3.0), level: float | None = None) -> list:
    """Fixed truths for `injection_recovery`: at each requested value of the first non-strength axis (the nearest grid node)
    the strength `factor` times the fast-map limit, where P_det reaches `level` (default mc.headline_cl; columns whose
    ceiling is below it are skipped). Factors below 1 are below the frequentist line (allowed), above 1 above it (excluded); truths outside the prior support of the strength axis are skipped.
    -> list of {"strength", "point", "factor", "limit"}."""
    cfg = bcfg.scan
    solve, others = _split_axes(bcfg)
    if len(others) != 1:
        raise ValueError("injection_truths is defined for one extra axis")
    level = float(cfg.headline_cl if level is None else level)
    ks = cfg.axes.index(cfg.solve_axis)
    x = np.asarray(cfg.solve_axis.values, float)
    out = []
    for v in theta_c_values:
        a = cfg.grid_axes[0]
        j = int(np.argmin(np.abs(a.values - v)))
        P = 1.0 - np.take(np.asarray(lik["L"], float), j, axis=1 - ks)
        if P.max() < level:
            continue
        i = int(np.argmax(P >= level))
        lim = float(np.exp(np.interp(level, [P[i - 1], P[i]], np.log([x[i - 1], x[i]])))) if i > 0 else float(x[0])
        lo_p, hi_p = bcfg.priors[solve].support
        for f in factors:
            if not lo_p <= lim * f <= hi_p:      # a truth outside the prior support cannot be in any HPD region
                continue
            out.append({"strength": lim * f, "point": {a.name: float(a.values[j])}, "factor": float(f), "limit": lim})
    return out
