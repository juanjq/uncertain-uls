"""Study 3: the Bayesian posterior of the model parameters given the LST-1 non-detection
(docs/study3_design.md; the decisions below are the owner's, 2026-11-26, and are documented here, in the
notebooks of studies/3_bayesian and in docs/interfaces.md).

    bcfg = load("ltev_thetac")                      # study-2 config + `bayes:` section (ConfigError lists every problem)
    ctx = scan.context(bcfg.scan)                   # data, fields, Lambda*, fast response, PE (study 2, cached)
    lik = likelihood(bcfg, ctx)                     # L(psi) on the grid, per-draw likelihood kept
    post = posterior(lik, bcfg.priors, bcfg.coords)
    reg = hpd(post, bcfg.scan.cl)                   # 50 / 90 / 95% regions (levels from mc.cl, headline mc.headline_cl)
    m = marginal(post, "L_TeV_11h"); quantiles(m, [0.5, 0.9])

Model. psi = the scan axes (at most 3), eta = the nuisances, e = (Omega, d_L, theta_v) the event, D = the data.
posterior(psi | D) ~ pi(psi) x E_{eta ~ pi, e ~ p_GW(. | e in R)}[ L(D | psi, eta, e) ]. The draws are the study-2
draws (same config, seed and Lambda*, common random numbers at every grid point), so the Monte Carlo
average of the per-draw likelihood is the object study 2 computes. Option A (the headline), per draw:
l_i(psi) = 1 - P_det,i(psi) = P(Lambda < Lambda* | psi, eta_i, e_i), with Lambda* = ulfit.target_lambda.

Decisions (each is the design's section of the same number; 12.n = the owner's open decision n):
  - Likelihood (12.1, 12.2). A is the headline: the same surface as study 2, so the change of statement is
    isolated. A_prime (Lambda* = Lambda_obs, no power constraint) is computed from the same draws and kept
    next to it (`L_unc`). B is a pre-set global threshold (3 or 5 sigma); C is main.tex `like` (Ronchini, a step
    at the per-bin 95% count limit), D is main.tex `like2` (Poisson likelihood ratio at the source bin). C and D use
    the source bin only (response.source_bin: the patch bin with the largest signal), never a product over the
    correlated patch, and treat mu_b as known (simulated cases only, 12.9). E (a density of Lambda_obs) is not
    implemented: it is noisy and adds nothing (design Sec. 3).
  - Sampler (12.3). Deterministic grid over psi, Monte Carlo draws with common random numbers for eta and e,
    reweighting of the draws for the nuisance and theta_v posteriors (draw_weights). emcee only as a cross-check
    (bayes_check.emcee_tophat).
  - Region (12.6). Conditional on the observed region, quoted with `region_prob` (never multiplied). The
    full-sky mixture L_mix = P_R L + 1 - P_R (sources outside have no data, likelihood 1) and P(e in R | D) are
    derived numbers (mixture, region_posterior). P_R is the GW-map probability of the region for
    sky_distance "skymap" (sim_gw170817's PE sky is fixed), the PE fraction is `pe_in_region_frac`.
  - Priors (12.4, 12.5). Loguniform in L_TeV_11h with both edges quoted (default [1e40, 1e52] erg/s) and in E_gamma_iso
    ([1e47, 1e53] erg); theta_c uniform over the atlas range actually used (see the config; 3-30 deg with the
    slim atlas, because the dense nodes beyond it are not built); log-uniform and population variants. A uniform
    prior in L is available as a variant but is not used for the headline: the ceiling c(theta_c) = P_det(L -> inf)
    is below 1 for narrow jets, so 1 - P_det does not vanish at large L and the upper edge would set the limit.
    Nuisances: exactly the study-2 priors, so 1 - P_det is identical.
  - Cell volumes (design 5.2). The grid is a set of nodes; node k represents the cell between the mid-points to its
    neighbours (geometric mid-points on a log axis, arithmetic on a linear one; the end cells are extended by
    half a step). The prior mass of a cell is the difference of the prior CDF at its edges, clipped to the prior
    support (`axis_weights`), which is pi(psi) Delta psi to first order and exact for any prior; Delta x is
    proportional to x on a log axis. Priors are independent across the parameters of interest. A cell outside
    the prior support has weight 0. Posterior mass of a cell: L w / sum(L w).
  - Credible regions (12.8). Level 0.9 (mc.headline_cl) as in study 2 and Ronchini. The highest posterior
    density region is taken in the coordinates of `coords` (default: log10 for log axes, linear otherwise; the
    config fixes and quotes them, because an HPD region is not invariant under a change of variables), density =
    mass / volume of the cell (the part of it inside the prior support) in those coordinates. 1D marginals: equal-tailed quantiles with the CDF linear in the
    axis coordinate inside a cell.
  - Normalised likelihood. K = L / L0 with L0 the likelihood of a source with no signal (1 - P_bkg for A), the
    posterior to prior ratio. With P_bkg = 0.5 the frequentist 90% line P_det = 0.9 is K = 0.2 exactly.
  - Detection outcome (12.10). A case with a significant Lambda_obs would need L ~ P_det ("detected"). Not
    implemented: `bayes.outcome` accepts only "not_detected" and a config asking for anything else is refused; no
    notebook is designed around it.

Caching. One entry per grid point ("bayes_point", method fast, key = the study-2 config + context + option),
holding the mean likelihood, its Monte Carlo error, the per-theta_v-bin means and the per-draw likelihood (float16:
relative precision 5e-4 per draw, used only for the weights of the draws and the bootstrap; every likelihood
quoted is the float64 mean). The entries of the "scan_point" cache that `scan.run_grid` would write are written
as well, so study 2 and study 3 share them and `likelihood_from_scan` reads them back bit for bit.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import cache, paths, priors as P, response as R, scan

STUDY = "3_bayesian"
VERSION = 1
OPTIONS = ("A", "A_prime", "B", "C", "D")
BAYES_KEYS = ("likelihood", "threshold", "priors", "variants", "coords", "outcome", "unconstrained")
UL_CL = 0.95            # option C: the per-bin count limit of Ronchini / main.tex
KEEP_DRAWS = True


class ConfigError(scan.ConfigError):
    """Every problem of a study-3 config, one per line (same type as scan.ConfigError)."""


# --- config ---------------------------------------------------------------------------------------

@dataclass(eq=False)
class BayesConfig:
    """A validated study-3 config: the study-2 config `scan` plus the `bayes:` section."""
    scan: object                    # scan.Config
    name: str
    case: str
    option: str
    threshold: dict | None
    priors: dict                    # axis name -> priors.Prior (the default prior set)
    variants: dict                  # variant name -> {axis name -> Prior} (full set: default overridden)
    coords: dict                    # axis name -> "log" | "lin"
    unconstrained: bool = False     # option A also computes A_prime (Lambda* = Lambda_obs) from the same draws: doubles the cost
    path: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def axes(self) -> list:
        return [a.name for a in self.scan.axes]

    def prior_set(self, variant: str | None = None) -> dict:
        """The default priors, or those of a variant."""
        return dict(self.priors) if variant is None else dict(self.variants[variant])


def load(source, name: str | None = None, case: str | None = None) -> BayesConfig:
    """Read and validate a study-3 config (path, name in studies/3_bayesian/configs, or dict).
    The `bayes:` section is removed and the rest goes through scan.load (so every study-2 check applies).
    case: run the same config on another case. Raises ConfigError listing every problem. -> BayesConfig."""
    path = None
    if isinstance(source, dict):
        raw = dict(source)
    else:
        p = Path(source)
        if not p.suffix:
            p = paths.REPO / "studies" / STUDY / "configs" / f"{p}.yaml"
        path = str(p)
        raw = yaml.safe_load(p.read_text()) or {}
        name = name or p.stem
    name = name or raw.get("name", "config")
    braw = raw.pop("bayes", None)
    problems = []
    if not isinstance(braw, dict):
        problems.append("a `bayes:` section is required")
        braw = {}
    cfg = None
    try:
        cfg = scan.load(raw, name=name, case=case)
    except scan.ConfigError as e:
        problems += e.problems
    for k in braw:
        if k not in BAYES_KEYS:
            problems.append(f"bayes.{k}: unknown{scan._suggest(k, BAYES_KEYS)}")
    option = braw.get("likelihood", "A")
    if option not in OPTIONS:
        problems.append(f"bayes.likelihood must be one of {OPTIONS}, got {option!r}")
    threshold = braw.get("threshold")
    if option == "B" and not (isinstance(threshold, dict) and set(threshold) in ({"sigma"}, {"lambda"})):
        problems.append("bayes.threshold: option B needs {sigma: x} or {lambda: x}")
    if braw.get("outcome", "not_detected") != "not_detected":
        problems.append("bayes.outcome: only 'not_detected' is supported (design 12.10)")
    if cfg is not None and cfg.mc["method"] != "fast":
        problems.append("mc.method must be fast (the posterior uses the per-draw likelihood)")
    names = [a.name for a in cfg.axes] if cfg is not None else []
    pri, variants, coords = {}, {}, {}
    if cfg is not None:
        pspec = braw.get("priors") or {}
        for a in names:
            if a not in pspec:
                problems.append(f"bayes.priors.{a}: a prior is needed for every scan axis")
                continue
            pri[a] = _prior(pspec[a], a, f"bayes.priors.{a}", problems)
        for a in pspec:
            if a not in names:
                problems.append(f"bayes.priors.{a}: not a scan axis {names}")
        for vname, vspec in (braw.get("variants") or {}).items():
            full = dict(pri)
            for a, spec in (vspec or {}).items():
                if a not in names:
                    problems.append(f"bayes.variants.{vname}.{a}: not a scan axis {names}")
                    continue
                pr = _prior(spec, a, f"bayes.variants.{vname}.{a}", problems)
                if pr is not None:
                    full[a] = pr
            variants[vname] = full
        cspec = braw.get("coords") or {}
        for ax in cfg.axes:
            c = cspec.get(ax.name, "log" if ax.spacing == "log" else "lin")
            if c not in ("log", "lin"):
                problems.append(f"bayes.coords.{ax.name} must be 'log' or 'lin'")
            if c == "log" and np.any(ax.values <= 0):
                problems.append(f"bayes.coords.{ax.name}: log coordinate needs positive values")
            coords[ax.name] = c
        for a in cspec:
            if a not in names:
                problems.append(f"bayes.coords.{a}: not a scan axis {names}")
    if problems:
        raise ConfigError(problems, path)
    return BayesConfig(scan=cfg, name=name, case=cfg.case, option=option, threshold=threshold,
                       priors=pri, variants=variants, coords=coords,
                       unconstrained=bool(braw.get("unconstrained", False)), path=path, raw=braw)


def _prior(spec, axis, where, problems):
    try:
        if isinstance(spec, dict) and spec.get("dist") != "population" and not spec.get("source"):
            problems.append(f"{where}: every prior needs source:")
        return P.from_spec(spec, name=axis)
    except (ValueError, TypeError) as e:
        problems.append(f"{where}: {e}")
        return None


def describe(bcfg: BayesConfig, option: str | None = None) -> dict:
    """Plain dict of what determines the likelihood (cache key): the study-2 config, the option and its
    threshold. The priors are not part of it (reweighting only)."""
    option = option or bcfg.option
    return {"version": VERSION, "scan": scan.describe(bcfg.scan), "option": option,
            "threshold": bcfg.threshold if option == "B" else None,
            "unconstrained": bool(bcfg.unconstrained) if option == "A" else None}


# --- thresholds (option B) ---------------------------------------------------------------------------

def threshold_for_sigma(ctx, sigma: float, min_exceed: int = 10):
    """Lambda_thr of a global one-sided significance `sigma` (p = norm.sf(sigma)) and its background
    probability. The empirical quantile of the background-only Lambda when at least `min_exceed` realisations lie above
    it; otherwise (beyond the reach of the sample) the analytic tail of response.background_tail, solved by bisection.
    -> (lambda_thr, p_bkg, source "empirical" | "analytic")."""
    from scipy.stats import norm

    p = float(norm.sf(sigma))
    lam = np.asarray(ctx.lambda_bkg, float)
    lam = lam[np.isfinite(lam)]
    if lam.size * p >= min_exceed:
        thr = float(np.quantile(lam, 1.0 - p))
        return thr, float(np.mean(lam > thr)), "empirical"
    lo, hi = float(ctx.target), float(ctx.target) + 80.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if R.background_tail(ctx.resp, mid) > p:
            lo = mid
        else:
            hi = mid
    thr = 0.5 * (lo + hi)
    return thr, R.background_tail(ctx.resp, thr), "analytic"


def _option_b_response(bcfg, ctx):
    key = ("resp_B", json.dumps(bcfg.threshold, sort_keys=True))
    if key not in ctx._models:
        t = bcfg.threshold
        if "sigma" in t:
            thr, pb, src = threshold_for_sigma(ctx, float(t["sigma"]))
        else:
            thr = float(t["lambda"])
            lam = np.asarray(ctx.lambda_bkg, float)
            if np.sum(lam > thr) >= 10:
                pb, src = float(np.mean(lam > thr)), "empirical"
            else:
                pb, src = R.background_tail(ctx.resp, thr), "analytic"
        ctx._models[key] = (R.with_target(ctx.resp, thr, ctx.lambda_bkg, p_bkg=pb), thr, pb, src)
    return ctx._models[key]


def _n_obs(ctx):
    if "n_obs" not in ctx._models:
        ctx._models["n_obs"] = R.observed_correlated_counts(ctx.resp, ctx.fields)
    return ctx._models["n_obs"]


# --- the likelihood on the grid --------------------------------------------------------------------------

def _bin_mean(edges, x, y):
    k = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    n = np.bincount(k, minlength=len(edges) - 1)
    s = np.bincount(k, weights=y, minlength=len(edges) - 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _per_draw(bcfg, ctx, option, sig, strengths, draws):
    """Per-draw likelihood l (n_x, n) of `option` at the strengths, and extras {name: (n_x, n)}."""
    extras = {}
    if option in ("A", "A_prime"):
        thr = "constrained" if option == "A" else "unconstrained"
        p = scan.fast_p_draws(scan.response_for(ctx, thr), sig, strengths)
        extras["p"] = {thr: p}
        extras["p_main"] = p
        if option == "A" and bcfg.unconstrained and scan.is_power_constrained(ctx):
            extras["p"]["unconstrained"] = scan.fast_p_draws(scan.response_for(ctx, "unconstrained"), sig, strengths)
            extras["l_unc"] = 1.0 - extras["p"]["unconstrained"]
        return 1.0 - p, extras
    if option == "B":
        resp, _, _, _ = _option_b_response(bcfg, ctx)
        p = scan.fast_p_draws(resp, sig, strengths)
        extras["p_main"] = p
        return 1.0 - p, extras
    n_obs = _n_obs(ctx)
    if option == "C":
        return np.array([R.bin_below_ul(ctx.resp, sig.scaled(float(x)), n_obs, UL_CL) for x in strengths]), extras
    return np.array([np.exp(R.bin_log_ratio(ctx.resp, sig.scaled(float(x)), n_obs)) for x in strengths]), extras


def _floor(bcfg, ctx, option):
    """L0: the likelihood of a source that gives no signal."""
    if option == "A":
        return float(1.0 - scan._frac_above(ctx.lambda_bkg, ctx.target))
    if option == "A_prime":
        return float(1.0 - scan._frac_above(ctx.lambda_bkg, ctx.lambda_obs))
    if option == "B":
        return float(1.0 - _option_b_response(bcfg, ctx)[2])
    return 1.0


def _point_entry(bcfg, ctx, option, sig, strengths, draws, point):
    t0 = time.time()
    ell, extras = _per_draw(bcfg, ctx, option, sig, strengths, draws)
    # the scan_point entries run_grid would write (study 2 reads them back)
    for thr, p in extras.get("p", {}).items():
        scan.store_fast_point(bcfg.scan, ctx, point, strengths, thr, p, draws)
    edges = np.asarray(bcfg.scan.settings["theta_v_edges"], float)
    n = ell.shape[1]
    # options built on P_det: L = 1 - mean(p), so that L = 1 - P of run_grid exactly (bit for bit)
    mean = 1.0 - extras["p_main"].mean(axis=1) if "p_main" in extras else ell.mean(axis=1)
    out = {"L": mean, "err": ell.std(axis=1) / np.sqrt(n), "n": n,
           "L_theta_v": np.array([_bin_mean(edges, draws["theta_v"], row) for row in ell])
           if "theta_v" in draws else None,
           "q": ell.astype(np.float16) if KEEP_DRAWS else None, "seconds": time.time() - t0}
    if "l_unc" in extras:
        lu = extras["l_unc"]
        out["L_unc"], out["err_unc"] = 1.0 - extras["p"]["unconstrained"].mean(axis=1), lu.std(axis=1) / np.sqrt(n)
        if "theta_v" in draws:
            out["L_theta_v_unc"] = np.array([_bin_mean(edges, draws["theta_v"], row) for row in lu])
    return out


def _ctx_key(ctx):
    """ctx.key() (fingerprints of the data: slow) once per context."""
    if "ctx_key" not in ctx._models:
        ctx._models["ctx_key"] = ctx.key()
    return ctx._models["ctx_key"]


def _point_key(bcfg, ctx, option, point, strengths):
    return {"kind": "bayes_point", "describe": describe(bcfg, option), "context": _ctx_key(ctx),
            "point": point, "strengths": np.asarray(strengths, float), "keep_draws": KEEP_DRAWS}


def _draws_key(bcfg, ctx):
    return {"kind": "bayes_draws", "version": VERSION, "scan": scan.describe(bcfg.scan), "context": _ctx_key(ctx)}


def _get_draws(bcfg, ctx):
    """The common random numbers of the config (cached "bayes_draws"): theta_v, distance, nuisances, ..."""
    def compute():
        inj = scan.injector_for(bcfg.scan, ctx, scan.points(bcfg.scan)[0])
        if hasattr(inj, "draws"):
            return {k: np.asarray(v) for k, v in inj.draws(int(bcfg.scan.mc["n_per_point"]),
                                                           int(bcfg.scan.mc["seed"])).items()}
        return {}
    return cache.cached("bayes_draws", _draws_key(bcfg, ctx), compute, verbose=False)


def likelihood(bcfg: BayesConfig, ctx, option: str | None = None, points_sel=None, verbose: bool = False,
               with_draws: bool = True) -> dict:
    """L(psi) on the grid of the scan axes, fast method, one cached entry per grid point.

    option: default bcfg.option (A, A_prime, B, C, D; the definitions are in the module docstring).
    points_sel: indices into scan.points(cfg) to compute (None: all); the others are read from the cache
    or are NaN (`done` marks them). with_draws=False leaves out `q` (a large array for fine grids). -> dict:
      axes, values, units, spacing: the scan axes (cfg.axes order); L, err: grid shape (L = mean over the draws of
      the per-draw likelihood, err its Monte Carlo error); L_theta_v: grid + (n_bins,) and theta_v_edges; L0 (no-signal
      likelihood); L_unc, err_unc (option A with a power-constrained Lambda*: option A_prime from the same draws);
      option, threshold (B), unconstrained (flag), target, lambda_obs, p_bkg, power_constrained, region_prob, pe_in_region_frac, statement,
      done (grid bool), n_draws, draws (dict of (n,) arrays), q (grid + (n,) float16 per-draw likelihood), timing_s."""
    option = option or bcfg.option
    if option not in OPTIONS:
        raise ValueError(f"option must be one of {OPTIONS}")
    cfg = bcfg.scan
    if ctx.resp is None:
        raise ValueError("the fast method needs ctx.resp")
    t0 = time.time()
    pts = scan.points(cfg)
    strengths = cfg.solve_axis.values if cfg.solve_axis is not None else np.array([1.0])
    sel = set(scan._select(pts, points_sel).tolist())
    entries = [None] * len(pts)
    missing = []
    for i, pt in enumerate(pts):
        folder = Path(paths.CACHE) / "bayes_point" / cache.key(_point_key(bcfg, ctx, option, pt, strengths))
        if cache.is_done(folder):
            entries[i] = cache.cached("bayes_point", _point_key(bcfg, ctx, option, pt, strengths), None, verbose=False)
        elif i in sel:
            missing.append(i)
    draws = None
    if missing:
        for i, pt, st, draws, sig in scan.iter_fast_signals(cfg, ctx, missing):
            key = _point_key(bcfg, ctx, option, pt, st)
            entries[i] = cache.cached("bayes_point", key,
                                      lambda: _point_entry(bcfg, ctx, option, sig, st, draws, pt), verbose=False)
            if verbose:
                print(f"point {i + 1}/{len(pts)} {pt}: {entries[i]['seconds']:.0f} s", flush=True)
        cache.cached("bayes_draws", _draws_key(bcfg, ctx), lambda: {k: np.asarray(v) for k, v in draws.items()},
                     verbose=False)
    if draws is None:
        draws = _get_draws(bcfg, ctx)
    return _assemble(bcfg, ctx, option, pts, entries, strengths, draws, time.time() - t0, with_draws)


def _assemble(bcfg, ctx, option, pts, entries, strengths, draws, dt, with_draws=True):
    cfg = bcfg.scan
    gshape = tuple(a.values.size for a in cfg.grid_axes)
    ns = len(strengths)
    nb = len(cfg.settings["theta_v_edges"]) - 1
    n = int(cfg.mc["n_per_point"])
    order = [a.name for a in cfg.grid_axes] + ([cfg.solve_for] if cfg.solve_for else [])
    perm = [order.index(a.name) for a in cfg.axes]

    def grid(key, extra=(), dtype=float, fill=np.nan, kind="mean"):
        arr = np.full((len(pts), ns) + extra, fill, dtype)
        for i, e in enumerate(entries):
            if e is not None and e.get(key) is not None:
                arr[i] = np.asarray(e[key]).reshape((ns,) + extra)
        a = arr.reshape(gshape + (ns,) + extra)
        if cfg.solve_for is None:
            return a.reshape(gshape + extra)
        return np.transpose(a, perm + list(range(len(perm), a.ndim)))

    out = {"axes": [a.name for a in cfg.axes], "values": [a.values for a in cfg.axes],
           "units": [a.unit for a in cfg.axes], "spacing": [a.spacing for a in cfg.axes],
           "option": option, "threshold": bcfg.threshold if option == "B" else None,
           "unconstrained": bool(bcfg.unconstrained), "config": bcfg.name, "case": ctx.case, "cl": cfg.cl, "headline_cl": cfg.headline_cl,
           "target": ctx.target, "lambda_obs": ctx.lambda_obs, "power_constrained": scan.is_power_constrained(ctx),
           "p_bkg": scan._frac_above(ctx.lambda_bkg, ctx.target), "region_prob": ctx.region_prob,
           "pe_in_region_frac": ctx.pe_in_region_frac, "n_draws": n, "timing_s": dt,
           "L0": _floor(bcfg, ctx, option)}
    out["L"], out["err"] = grid("L"), grid("err")
    out["L_theta_v"] = grid("L_theta_v", (nb,))
    out["theta_v_edges"] = np.asarray(cfg.settings["theta_v_edges"], float)
    if option == "A" and out["power_constrained"]:
        out["L_unc"], out["err_unc"] = grid("L_unc"), grid("err_unc")
        out["L_theta_v_unc"] = grid("L_theta_v_unc", (nb,))
        out["L0_unc"] = _floor(bcfg, ctx, "A_prime")
    out["done"] = ~np.isnan(out["L"])
    out["draws"] = draws
    out["q"] = grid("q", (n,), np.float16, np.nan) if with_draws and KEEP_DRAWS and all(
        e is None or e.get("q") is not None for e in entries) else None
    out["statement"] = statement(out)
    return out


def statement(lik: dict) -> str:
    """The sentence every result carries: conditional on the region, with its GW probability, and the likelihood."""
    desc = {"A": "1 - P_det with the power-constrained Lambda* = max(Lambda_obs, background median)",
            "A_prime": "1 - P_det with Lambda* = Lambda_obs",
            "B": f"1 - P_det at a pre-set global threshold {lik.get('threshold')}",
            "C": "step at the per-bin 95% count limit (main.tex `like`, Ronchini)",
            "D": "Poisson likelihood ratio at the source bin (main.tex `like2`)"}[lik["option"]]
    return (f"posterior assuming the source was in the observed region; GW probability of that region "
            f"{lik['region_prob']:.3f} (reported separately, not multiplied); likelihood: {desc}")


def likelihood_from_scan(bcfg: BayesConfig, ctx, option: str = "A") -> dict:
    """The same dict (without the per-draw part) from scan.run_grid and its "scan_point" cache, option A or
    A_prime. Equal bit for bit to `likelihood` at the same points (tests/test_bayes.py::test_identity). Computes the
    points that are missing, without per-draw output."""
    if option not in ("A", "A_prime"):
        raise ValueError("only options A and A_prime come from the study-2 grid")
    res = scan.run_grid(bcfg.scan, ctx, method="fast")
    key = "P" if option == "A" else "P_unc"
    out = {"axes": res["axes"], "values": res["values"], "units": res["units"],
           "spacing": [a.spacing for a in bcfg.scan.axes], "option": option, "threshold": None,
           "config": bcfg.name, "case": ctx.case, "cl": res["cl"], "headline_cl": res["headline_cl"],
           "target": ctx.target if option == "A" else ctx.lambda_obs, "lambda_obs": ctx.lambda_obs,
           "power_constrained": res["power_constrained"], "region_prob": ctx.region_prob,
           "pe_in_region_frac": ctx.pe_in_region_frac,
           "p_bkg": res["p_bkg"] if option == "A" else res["p_bkg_unc"], "n_draws": int(bcfg.scan.mc["n_per_point"]),
           "L": 1.0 - res[key], "err": res["err" if option == "A" else "err_unc"],
           "L_theta_v": 1.0 - res["P_theta_v" if option == "A" else "P_theta_v_unc"],
           "theta_v_edges": res["theta_v_edges"], "done": res["done"], "q": None, "draws": None}
    out["L0"] = 1.0 - out["p_bkg"]
    out["statement"] = statement(out)
    return out


# --- cells, priors, posterior --------------------------------------------------------------------------

def axis_edges(values, spacing: str = "lin") -> np.ndarray:
    """Cell edges (n + 1,) of the nodes `values`: mid-points between neighbours, geometric on a log axis
    ("log"; also "values" when all positive and the steps are equal in log) and arithmetic otherwise; the two
    end cells extend half a step beyond the end nodes. A single node has no extent: ValueError."""
    v = np.asarray(values, float)
    if v.size < 2:
        raise ValueError("an axis needs at least two nodes")
    log = spacing == "log" or (spacing == "values" and np.all(v > 0)
                               and np.allclose(np.diff(np.log(v)), np.diff(np.log(v))[0], rtol=1e-3))
    x = np.log(v) if log else v
    mid = 0.5 * (x[1:] + x[:-1])
    e = np.concatenate([[x[0] - (mid[0] - x[0])], mid, [x[-1] + (x[-1] - mid[-1])]])
    return np.exp(e) if log else e


def axis_weights(values, spacing, prior) -> np.ndarray:
    """Prior mass of each cell of an axis: prior.cdf at the cell edges, differenced (the support of the prior
    clips the cells; a cell outside has 0). Sums to the prior mass covered by the grid (1 if it covers the support).
    -> (n,)."""
    e = axis_edges(values, spacing)
    return np.diff(np.asarray(prior.cdf(e), float))


def cell_weights(axes, priors) -> np.ndarray:
    """pi x Delta of every grid cell (design Sec. 5.2): the outer product of `axis_weights`.
    axes: list of (name, values, spacing); priors: name -> Prior. -> grid array."""
    w = np.ones(())
    for name, values, spacing in axes:
        w = np.multiply.outer(w, axis_weights(values, spacing, priors[name]))
    return w


def _axes_of(lik):
    return list(zip(lik["axes"], lik["values"], lik["spacing"]))


def posterior(lik: dict, priors: dict, coords: dict | None = None, truncate: bool = False) -> dict:
    """Grid posterior of `lik` under `priors` (name -> Prior for every axis).

    coords: axis -> "log" | "lin", the coordinates in which volume and density are measured (default log for log axes).
    The grid must cover each prior's support unless truncate=True, which renormalises the prior on the grid
    (the edge tests of notebook 5 use it for priors wider than the grid). -> dict: axes, values, spacing, coords,
    edges (list of (n + 1,)), prior_mass (cells, sums to 1), mass (posterior, sums to 1), volume, density
    (mass / volume), evidence (sum w L / sum w), L0, floor_ratio (evidence / L0), option, region_prob."""
    coords = dict(coords or {})
    axes = _axes_of(lik)
    w, edges, coord_edges = np.ones(()), [], []
    for name, values, spacing in axes:
        e = axis_edges(values, spacing)
        edges.append(e)
        pr = priors[name]
        lo, hi = pr.support
        if (lo < e[0] * (1 - 1e-9) - 1e-12 or hi > e[-1] * (1 + 1e-9) + 1e-12) and not truncate:
            raise ValueError(f"prior of {name} has support [{lo:.4g}, {hi:.4g}] beyond the grid cells "
                             f"[{e[0]:.4g}, {e[-1]:.4g}]; widen the grid or pass truncate=True")
        wa = np.diff(np.asarray(pr.cdf(e), float))
        if truncate:
            wa = wa / wa.sum()
        w = np.multiply.outer(w, wa)
        c = coords.setdefault(name, "log" if spacing == "log" else "lin")
        ec = np.clip(e, lo, hi)          # the cell volume is the part of the cell inside the prior support
        coord_edges.append(np.log10(ec) if c == "log" else ec)
    w = w / w.sum()
    L = np.asarray(lik["L"], float)
    ok = np.isfinite(L)
    if not ok.all():
        raise ValueError("the likelihood grid has points not computed (`done` is False somewhere)")
    z = float(np.sum(w * L))
    vol = np.ones(())
    for ce in coord_edges:
        vol = np.multiply.outer(vol, np.diff(ce))
    mass = w * L / z
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.where(vol > 0, mass / vol, 0.0)
    return {"axes": [a[0] for a in axes], "values": [np.asarray(a[1], float) for a in axes],
            "spacing": [a[2] for a in axes], "coords": coords, "edges": edges, "coord_edges": coord_edges,
            "prior_mass": w, "mass": mass, "volume": vol, "density": dens, "evidence": z,
            "L0": lik.get("L0"), "option": lik.get("option"), "region_prob": lik.get("region_prob"),
            "priors": {k: priors[k].describe() for k in lik["axes"]}}


def project(post: dict, keep) -> dict:
    """Marginal posterior over the axes `keep` (names, in their original order): the mass and the prior mass summed over
    the other axes, volume and density in the kept coordinates. A posterior dict with fewer axes (map2d, hpd, marginal
    work on it). The evidence is that of the full grid."""
    keep = [a for a in post["axes"] if a in set(keep)]
    idx = [post["axes"].index(a) for a in keep]
    other = tuple(i for i in range(len(post["axes"])) if i not in idx)
    mass, pm = post["mass"].sum(axis=other), post["prior_mass"].sum(axis=other)
    vol = np.ones(())
    for i in idx:
        vol = np.multiply.outer(vol, np.diff(post["coord_edges"][i]))
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.where(vol > 0, mass / vol, 0.0)
    pick = lambda key: [post[key][i] for i in idx]
    return {**post, "axes": keep, "values": pick("values"), "spacing": pick("spacing"), "edges": pick("edges"),
            "coord_edges": pick("coord_edges"), "coords": {a: post["coords"][a] for a in keep}, "mass": mass,
            "prior_mass": pm, "volume": vol, "density": dens,
            "priors": {a: post["priors"][a] for a in keep}}


def hpd(post: dict, levels) -> dict:
    """Highest posterior density cells of the grid posterior, in post["coords"]: the cells of largest density
    until their mass reaches each level. -> {level: dict mask (grid bool), density_threshold, mass (reached),
    volume (in the coordinates), n_cells}."""
    d, m, v = post["density"].ravel(), post["mass"].ravel(), post["volume"].ravel()
    order = np.argsort(-d, kind="stable")
    cum = np.cumsum(m[order])
    out = {}
    for lv in np.atleast_1d(levels):
        n = int(np.searchsorted(cum, float(lv) - 1e-12)) + 1
        n = min(n, d.size)
        mask = np.zeros(d.size, bool)
        mask[order[:n]] = True
        out[float(lv)] = {"mask": mask.reshape(post["mass"].shape), "density_threshold": float(d[order[n - 1]]),
                          "mass": float(cum[n - 1]), "volume": float(v[mask].sum()), "n_cells": n}
    return out


def _axis_index(post, axis):
    return post["axes"].index(axis)


def _per_width(m, ce):
    w = np.diff(ce)
    return np.divide(m, w, out=np.zeros_like(m, dtype=float), where=w > 0)


def _marg_from(post, axis, mass):
    k = _axis_index(post, axis)
    other = tuple(i for i in range(mass.ndim) if i != k)
    m = mass.sum(axis=other) if other else mass
    tot = m.sum()
    m = m / tot if tot > 0 else m
    ce = post["coord_edges"][k]
    return {"axis": axis, "x": post["values"][k], "edges": post["edges"][k], "coord_edges": ce,
            "coord": post["coords"][axis], "mass": m, "density": _per_width(m, ce),
            "cdf": np.concatenate([[0.0], np.cumsum(m)])}


def marginal(post: dict, axis: str) -> dict:
    """1D marginal posterior of `axis`: x (nodes), edges, mass per cell (sums to 1), density per unit coordinate,
    cdf at the edges. -> dict."""
    return _marg_from(post, axis, post["mass"])


def marginal_prior(post: dict, axis: str) -> dict:
    """The same for the prior (post["prior_mass"])."""
    return _marg_from(post, axis, post["prior_mass"])


def conditional(post: dict, axis: str, fixed: dict) -> dict:
    """Posterior of `axis` with the other axes fixed at grid indices `fixed` (name -> index): a column of the grid.
    Same keys as `marginal`."""
    sl = tuple(slice(None) if a == axis else int(fixed[a]) for a in post["axes"])
    mass = post["mass"][sl]
    k = _axis_index(post, axis)
    tot = mass.sum()
    mm = mass / tot if tot > 0 else mass
    ce = post["coord_edges"][k]
    return {"axis": axis, "x": post["values"][k], "edges": post["edges"][k], "coord_edges": ce,
            "coord": post["coords"][axis], "mass": mm, "density": _per_width(mm, ce),
            "cdf": np.concatenate([[0.0], np.cumsum(mm)])}


def quantiles(marg: dict, q) -> np.ndarray:
    """Inverse CDF of a marginal at q (0..1), linear in the axis coordinate inside a cell. -> array."""
    ce = np.asarray(marg["coord_edges"], float)
    c = np.interp(np.atleast_1d(np.asarray(q, float)), marg["cdf"], ce)
    return 10.0 ** c if marg["coord"] == "log" else c


def credible_upper(marg: dict, level: float) -> float:
    """Upper limit: the `level` quantile of the marginal."""
    return float(quantiles(marg, [level])[0])


def credible_interval(marg: dict, level: float) -> tuple:
    """Equal-tailed interval (lo, hi) of the marginal at `level`."""
    return tuple(float(v) for v in quantiles(marg, [(1 - level) / 2, (1 + level) / 2]))


def normalised_likelihood(lik: dict) -> np.ndarray:
    """K = L / L0, the ratio of posterior to prior (1 for a source with no signal; the frequentist 90% line is
    K = 1 - 0.9 over (1 - P_bkg) under option A). -> grid."""
    return np.asarray(lik["L"], float) / float(lik["L0"])


# --- draws: nuisance and theta_v posteriors ----------------------------------------------------------------

def draw_weights(lik: dict, prior_mass) -> np.ndarray:
    """Posterior weight of each draw: W_i = sum over cells of prior_mass x q (the per-draw likelihood), normalised
    to sum 1. The prior of the draws is uniform (W = 1/n for q = 1: the PE distribution). Needs lik["q"]. -> (n,)."""
    q = lik.get("q")
    if q is None:
        raise ValueError("the likelihood has no per-draw part (use bayes.likelihood, not likelihood_from_scan)")
    n = q.shape[-1]
    qf = q.reshape(-1, n)
    w = np.asarray(prior_mass, float).reshape(-1)
    out = np.zeros(n)
    for a in range(0, w.size, 256):
        out += w[a:a + 256] @ qf[a:a + 256].astype(np.float64)
    return out / out.sum()


def weighted_quantiles(x, w, q) -> np.ndarray:
    """Quantiles of x with weights w (interpolated at the cumulative weight mid-points). -> array."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(np.atleast_1d(q), c, x[o])


def weighted_hist(x, w, bins) -> tuple:
    """Weighted histogram normalised to unit area: (density, edges)."""
    h, e = np.histogram(np.asarray(x, float), bins=bins, weights=np.asarray(w, float), density=True)
    return h, e


def bootstrap_quantiles(lik: dict, priors: dict, axis: str, q, n_boot: int = 200, seed: int = 0,
                        coords: dict | None = None) -> np.ndarray:
    """Monte Carlo error of the posterior quantiles of the marginal of `axis`: the draws are resampled with
    replacement (multinomial counts), L is recomputed from the per-draw likelihood and the quantiles from the new
    posterior. Needs lik["q"]. -> (n_boot, len(q))."""
    qa = lik["q"]
    n = qa.shape[-1]
    qf = qa.reshape(-1, n).astype(np.float32)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, np.size(q)))
    for b in range(n_boot):
        c = rng.multinomial(n, np.full(n, 1.0 / n)).astype(np.float32)
        Lb = (qf @ c / n).reshape(lik["L"].shape)
        post = posterior({**lik, "L": Lb.astype(float)}, priors, coords)
        out[b] = quantiles(marginal(post, axis), q)
    return out


# --- region, mixture, predictive ---------------------------------------------------------------------------

def mixture(L, region_prob: float):
    """Likelihood of a source drawn from the full sky map: P_R L + (1 - P_R) (a source outside the region has no
    data, likelihood 1). Exact; a derived statement, not the headline (design Sec. 4)."""
    return float(region_prob) * np.asarray(L, float) + (1.0 - float(region_prob))


def region_posterior(lik: dict, priors: dict, coords: dict | None = None) -> float:
    """P(e in R | D) = P_R int pi L / int pi L_mix, with the prior of `priors`. Equals P_R when L = 1."""
    w = posterior(lik, priors, coords)["prior_mass"]
    pr = float(lik["region_prob"])
    L = np.asarray(lik["L"], float)
    return float(pr * np.sum(w * L) / np.sum(w * mixture(L, pr)))


def prior_predictive(lik: dict, priors: dict, coords: dict | None = None) -> float:
    """Prior predictive detection probability sum_k w_k P_det,k with P_det = 1 - L (options A, A_prime, B), the
    quantity study 4 maximises. Conditional on the region."""
    if lik["option"] not in ("A", "A_prime", "B"):
        raise ValueError("P_det is defined for the options A, A_prime and B only")
    w = posterior(lik, priors, coords)["prior_mass"]
    return float(np.sum(w * (1.0 - np.asarray(lik["L"], float))))


def prior_edge_table(lik: dict, priors: dict, axis: str, lows, highs, level: float | None = None,
                     coords: dict | None = None):
    """The upper `level` quantile (default mc.headline_cl) of the marginal of `axis` for every combination of
    prior edges (a loguniform or uniform prior of `axis` with min = low, max = high; the other priors unchanged).
    The grid must cover the edges. -> astropy Table (low, high, quantile, hpd-free)."""
    from astropy.table import Table

    level = float(lik["headline_cl"] if level is None else level)
    base = priors[axis].describe()
    rows = []
    for lo in lows:
        for hi in highs:
            spec = {**{k: v for k, v in base.items() if k in ("dist", "min", "max", "source", "unit")},
                    "min": float(lo), "max": float(hi)}
            pr = {**priors, axis: P.from_spec(spec, name=axis)}
            m = marginal(posterior(lik, pr, coords), axis)
            rows.append((float(lo), float(hi), credible_upper(m, level)))
    return Table(rows=rows, names=("low", "high", f"q{level:g}"))


def summary(lik: dict, post: dict, levels=None) -> dict:
    """Plain summary of a posterior (what notebooks save as posterior_<prior>.json): the HPD regions (mask, mass reached,
    volume in the coordinates, density threshold), the 1D marginals (x, mass, density) with the median, the equal-tailed
    interval and the upper quantile at every level, the prior mass of each marginal, the evidence, the ratio of
    the evidence to L0, P(e in R | D) and the prior predictive detection probability (options A, A_prime, B), with the
    statement. levels: default lik["cl"]. -> dict."""
    levels = [float(v) for v in (lik.get("cl") if levels is None else levels)]
    out = {"statement": lik.get("statement"), "option": lik["option"], "region_prob": lik["region_prob"], "axes": post["axes"],
           "values": post["values"], "coords": post["coords"], "evidence": post["evidence"], "L0": lik["L0"],
           "priors": post["priors"], "mass": post["mass"], "density": post["density"], "prior_mass": post["prior_mass"],
           "hpd": hpd(post, levels), "marginals": {}}
    for a in post["axes"]:
        m = marginal(post, a)
        out["marginals"][a] = {"x": m["x"], "mass": m["mass"], "density": m["density"], "median": credible_upper(m, 0.5),
                               "upper": {lv: credible_upper(m, lv) for lv in levels},
                               "interval": {lv: credible_interval(m, lv) for lv in levels},
                               "prior_mass": marginal_prior(post, a)["mass"]}
    pri = {a: None for a in post["axes"]}
    try:
        out["p_in_region"] = float(lik["region_prob"]) * float(np.sum(post["prior_mass"] * np.asarray(lik["L"], float))
                                                               / np.sum(post["prior_mass"] * mixture(lik["L"], lik["region_prob"])))
    except (KeyError, TypeError):
        out["p_in_region"] = None
    if lik["option"] in ("A", "A_prime", "B"):
        out["prior_predictive_detection"] = float(np.sum(post["prior_mass"] * (1.0 - np.asarray(lik["L"], float))))
    return out


# --- results -------------------------------------------------------------------------------------------------

_SKIP = ("q", "draws", "coord_edges")


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items() if k not in _SKIP}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def result_dir(bcfg: BayesConfig, case: str | None = None) -> Path:
    return Path(paths.RESULTS) / STUDY / (case or bcfg.case) / bcfg.name


def save_result(result: dict, bcfg: BayesConfig, kind: str, case: str | None = None) -> Path:
    """Write `result` as outputs/results/3_bayesian/<case>/<config>/<kind>.json (arrays as lists, NaN as null;
    the per-draw arrays are not saved). -> path."""
    folder = result_dir(bcfg, case)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{kind}.json"
    p.write_text(json.dumps(_plain(result), indent=1))
    return p
