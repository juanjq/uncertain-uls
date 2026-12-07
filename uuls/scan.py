"""Study 2 scans: a model, a grid of parameter points, and per point the probability P(Lambda > Lambda*)
P_det(psi) = P(Lambda > Lambda* | psi) of a source in the observed region (docs/design/study2.md
Secs. 0, 2, 4).

    cfg = load("studies/2_model_ul/configs/baseline.yaml")   # ConfigError lists every problem
    print(resolved_table(cfg))                                 # every parameter, role, value, unit, source
    ctx = context(cfg)                                          # data, fields, Lambda*, fast response, PE
    res = run_grid(cfg, ctx, method="fast")                     # P_det on the grid
    res = run_solve(cfg, ctx, method="fast")                    # solve_for: UL per column at each CL
    ex = exclusion(res)                                         # excluded / robust / uncertain
    lines = contours(res, 0.9)

Conditional statement (owner decision 2026-11-25, item 6). The event (Omega, d, theta_v) is drawn
jointly from the GW posterior samples whose position lies in the observed region: a bin of a
field's ROI (lambda_stat.roi: GW 95% mask and observed, the same region Lambda is maximised over).
Sources outside are dropped, so every result is "P_det assuming the source was in the observed
region", reported together with `region_prob`, the GW probability of that region
(flux_ul.roi_gw_prob). The two numbers are never multiplied. For the power law with
sky_distance "skymap" the same region is the support of the map draw.

Strength (design Sec. 0.5): with `solve_for` the strength is the solved parameter (L_TeV_11h,
L0 or phi0); otherwise a dimensionless amplitude multiplier fixed to 1.

Methods. "full": realisations.run_fields per point (cached), P = fraction of Lambda > Lambda*,
Clopper-Pearson intervals; for `solve_for` columns ulfit.adaptive_fit. "fast": uuls.response at
the same draws as the full MC (GRBInjector.draws, same seed): the expected counts are computed
once per run for unit spectra and combined per point with the light-curve weights
L_TeV_11h x ratio_run (exact, GRBInjector docstring), P = mean of response.p_det over the draws.
Common random numbers: the same seed, so the same draws, at every grid point.

Threshold (power constraint, as study 1). Lambda* = ulfit.target_lambda: Lambda_obs, or the
background median when Lambda_obs is below it (an under-fluctuation). With the median, half of
the background-only realisations exceed Lambda*, so P_det >= P_bkg = 0.5 at every point (the
floor) and a 90% exclusion means P(Lambda > Lambda* | psi) >= 0.9 with that Lambda*. This is the
"constrained" result and the one quoted. The fast method also returns the "unconstrained" one,
Lambda* = Lambda_obs (floor P(Lambda_bkg > Lambda_obs) > 0.5, stronger exclusions), from the same
draws: only the count thresholds change (response.with_target), so it costs one p_det per point.
Keys *_unc in the results; identical to the constrained ones when Lambda_obs >= the median.

Quoted limits of solve_for scans (rule of `limit_method`). The fast curve is the reference. Its
slope S = dP/dlog10 x at the headline limit decides the full-MC check: S >= mc.steep_slope
(default 0.3 per dex, a probit of width <= ~0.5 dex) -> "probit": run_solve(method="full")
(ulfit.adaptive_fit) is a valid independent limit; S < mc.steep_slope -> "spot": the probit
model (one error function between floor and ceiling) does not follow the broad curve and the
adaptive fit stops at the bracket, so the check is `spot_check`: mc.n_spot full-MC realisations
at the fast limit, fraction above Lambda* against the CL (closure pull). A flat curve also means a
P_det error dP moves the limit by dP / S dex; spot_check reports that shift.

Seeds: mc.seed is the base seed of every point (grid) and of every column (solve: batches seed
mc.seed, design seed mc.seed; spot checks mc.seed + SPOT_SEED_OFFSET). CL levels from mc.cl,
headline mc.headline_cl (default 0.9); no CL is hard-coded.

Outputs: outputs/results/2_model_ul/<case>/<config>/{grid,solve}_<method>.json (save_result).
Cluster: scripts/run_scan.py (--points i:j, per-point cache entries "scan_point").
"""
from __future__ import annotations

import difflib
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
import numpy as np
import yaml

from . import cache, paths, priors as P, realisations, ulfit
from .grbmodel import recipe

STUDY = "2_model_ul"
VERSION = 1
MODELS = ("grb_afterglow", "grb_apparent", "pwl", "pwl_flux")
STRUCTURES = ("gaussian", "tophat", "powerlaw")
OTHERS = ("population", "benchmark")
METHODS = ("fast", "full")
SECTIONS = ("description", "model", "structure", "case", "others", "scan", "solve_for", "priors",
            "fixed", "settings", "mc")
SETTINGS = {"anchor_time_h": 11.0, "anchor_band_TeV": [0.3, 1.0], "ebl": "franceschini17",
            "sky_distance": "pe", "outside_geometry": "drop", "light_curve": "atlas",
            "atlas_spec": "slim_p", "structure_a": None, "structure_b": None, "band_TeV": [0.6, 20.0],
            "n_per_interval": 16, "energy_per_decade": 8, "theta_v_edges": [0, 10, 20, 30, 40, 50, 60, 90]}
MC = {"method": "fast", "n_per_point": 20000, "n_full": 1000, "seed": 2000000,
      "cl": [0.5, 0.9, 0.95], "headline_cl": 0.9, "n_scout": 300, "n_refine": 500,
      "max_sims": 3000, "precision": 0.03, "n_grid_fast": 61, "n_spot": 200, "steep_slope": 0.3}
_MC_NOT_IN_KEY = ("method", "cl", "headline_cl", "n_spot", "steep_slope")   # n_spot enters the spot key
THRESHOLDS = ("constrained", "unconstrained")
SPOT_SEED_OFFSET = 40_000_000        # clear of the fit batches (mc.seed + i) and the notebook-5 closure (+3e7)

# Parameters of each model: name -> (unit, kind). kind "amplitude" can be solved for.
_GRB = {n: (p.unit, p.kind) for n, p in recipe.PARAMETERS.items() if n != "E_peak"}
_MODEL_PARAMS = {
    "grb_afterglow": _GRB,
    "grb_apparent": {"L_TeV_11h": ("erg s-1", "amplitude"), "theta_c": ("deg", "shape"),
                     "beta2": ("", "shape"), "p": ("", "spectrum"), "s": ("", "shape")},
    "pwl": {"L0": ("erg s-1", "amplitude"), "index": ("", "spectrum")},
    "pwl_flux": {"phi0": ("cm-2 s-1 TeV-1", "amplitude"), "index": ("", "spectrum")},
}
_SOLVABLE = {"grb_afterglow": ("L_TeV_11h",), "grb_apparent": ("L_TeV_11h",), "pwl": ("L0",),
             "pwl_flux": ("phi0",)}
_BENCH = {**recipe.BENCHMARK, "s": 4.0, "index": 2.0}
_NO_POPULATION = ("s", "index", "L0", "phi0", "L_TeV_11h")
_ATLAS_AXES = ("theta_c", "Gamma_c", "beta2", "p")


class ConfigError(ValueError):
    """Every problem of a scan config, one per line."""

    def __init__(self, problems, path=None):
        self.problems = list(problems)
        head = f"{len(self.problems)} problem(s) in {path or 'scan config'}:"
        super().__init__("\n  - ".join([head] + self.problems))


@dataclass
class Axis:
    name: str
    values: np.ndarray          # in the recipe unit
    unit: str                   # recipe unit
    spacing: str                # log | lin | values
    spec: dict


@dataclass
class Config:
    """A validated scan config (see the module docstring and docs/design/study2.md Sec. 2)."""
    name: str
    model: str
    structure: str
    case: str
    others: str
    axes: list
    solve_for: str | None
    priors: dict                # name -> priors.Prior (nuisances, including filled by `others`)
    fixed: dict                 # name -> float (including filled by `others`)
    settings: dict
    mc: dict
    roles: dict                 # name -> role (scan, solve_for, prior, fixed, population, benchmark, derived)
    sources: dict               # name -> source string
    path: str | None = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def grid_axes(self) -> list:
        """Axes that are not solved for (one point per combination)."""
        return [a for a in self.axes if a.name != self.solve_for]

    @property
    def solve_axis(self):
        return next((a for a in self.axes if a.name == self.solve_for), None)

    @property
    def cl(self) -> list:
        return [float(c) for c in np.atleast_1d(self.mc["cl"])]

    @property
    def headline_cl(self) -> float:
        return float(self.mc["headline_cl"])


# --- loading and validation ---------------------------------------------------------------------

def _suggest(name, known) -> str:
    m = difflib.get_close_matches(str(name), list(known), n=1)
    return f" (did you mean {m[0]!r}?)" if m else ""


def _convert(values, unit_from, unit_to):
    if (unit_from or "") == (unit_to or ""):
        return np.asarray(values, float)
    return (np.asarray(values, float) * u.Unit(unit_from or "")).to_value(u.Unit(unit_to or ""))


def _axis(name, spec, unit, problems) -> Axis | None:
    if not isinstance(spec, dict):
        problems.append(f"scan.{name}: expected a mapping with log/lin/values")
        return None
    kinds = [k for k in ("log", "lin", "values") if k in spec]
    bad = set(spec) - {"log", "lin", "values", "n", "unit"}
    if bad:
        problems.append(f"scan.{name}: unknown keys {sorted(bad)}")
    if len(kinds) != 1:
        problems.append(f"scan.{name}: give exactly one of log, lin, values")
        return None
    kind = kinds[0]
    try:
        given_unit = spec.get("unit", unit)
        if kind == "values":
            vals = np.asarray(spec["values"], float)
        else:
            lo, hi = (float(v) for v in spec[kind])
            n = spec.get("n")
            if n is None:
                vals = np.array([lo, hi])   # solve_for range
            else:
                n = int(n)
                if n < 2:
                    problems.append(f"scan.{name}: n must be >= 2")
                    return None
                if kind == "log":
                    if lo <= 0:
                        problems.append(f"scan.{name}: log grid needs values > 0")
                        return None
                    vals = np.geomspace(lo, hi, n)
                else:
                    vals = np.linspace(lo, hi, n)
        vals = _convert(vals, given_unit, unit)
    except (u.UnitsError, ValueError, TypeError, KeyError) as e:
        problems.append(f"scan.{name}: {e}")
        return None
    if vals.size < 1 or np.any(np.diff(vals) <= 0):
        problems.append(f"scan.{name}: values must be strictly increasing")
    if kind == "log" and np.any(vals <= 0):
        problems.append(f"scan.{name}: log grid needs values > 0")
    vals = np.array([float(f"{v:.12g}") for v in vals])   # same floats on every host (cache keys)
    return Axis(name, vals, unit, kind, dict(spec))


def _atlas_ranges(spec_name) -> dict:
    from .grbmodel import atlas

    spec = atlas.SPECS.get(spec_name)
    if spec is None:
        return {}
    out = {}
    for name in _ATLAS_AXES:
        nodes = getattr(spec, name, None)
        if isinstance(nodes, (tuple, list)) and len(nodes) > 1:
            pad = float(getattr(atlas, "P_EXTRAPOLATE", 0.0)) if name == "p" else 0.0
            out[name] = (float(min(nodes)) - pad, float(max(nodes)) + pad)
    return out


def load(source, name: str | None = None, case: str | None = None) -> Config:
    """Read and validate a scan config (path, config name in studies/2_model_ul/configs, or dict).
    case: run the same config on another case (overrides the config's `case`).

    Raises ConfigError listing every problem. -> Config."""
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
    problems = []
    for k in raw:
        if k not in SECTIONS and k != "name":
            problems.append(f"unknown section {k!r}{_suggest(k, SECTIONS)}")

    model = raw.get("model")
    if model not in MODELS:
        problems.append(f"model must be one of {MODELS}, got {model!r}")
        raise ConfigError(problems, path)
    known = _MODEL_PARAMS[model]
    structure = raw.get("structure", "gaussian")
    if model.startswith("grb") and structure not in STRUCTURES:
        problems.append(f"structure must be one of {STRUCTURES}, got {structure!r}")
    case = case or raw.get("case")
    if not case or not (paths.CONFIGS / "cases" / f"{case}.yaml").exists():
        if not (isinstance(case, str) and case.startswith("toy")):
            problems.append(f"case {case!r} not found in configs/cases/")
    others = raw.get("others")
    if others not in OTHERS:
        problems.append(f"others is required and must be one of {OTHERS} (got {others!r})")

    settings = dict(SETTINGS)
    for k, v in (raw.get("settings") or {}).items():
        if k not in SETTINGS:
            problems.append(f"settings.{k}: unknown{_suggest(k, SETTINGS)}")
        settings[k] = v
    mc = dict(MC)
    for k, v in (raw.get("mc") or {}).items():
        if k not in MC:
            problems.append(f"mc.{k}: unknown{_suggest(k, MC)}")
        mc[k] = v
    if mc["method"] not in METHODS:
        problems.append(f"mc.method must be one of {METHODS}")
    cls = np.atleast_1d(np.asarray(mc["cl"], float))
    if np.any((cls <= 0) | (cls >= 1)):
        problems.append("mc.cl values must be in (0, 1)")
    if not 0 < float(mc["headline_cl"]) < 1:
        problems.append("mc.headline_cl must be in (0, 1)")
    if float(mc["headline_cl"]) not in [float(c) for c in cls]:
        mc["cl"] = sorted(set([float(c) for c in cls] + [float(mc["headline_cl"])]))
    if settings["sky_distance"] not in ("pe", "skymap"):
        problems.append("settings.sky_distance must be 'pe' or 'skymap'")
    if settings["outside_geometry"] not in ("drop", "background"):
        problems.append("settings.outside_geometry must be 'drop' or 'background'")
    if settings["light_curve"] not in ("atlas", "direct"):
        problems.append("settings.light_curve must be 'atlas' or 'direct'")
    if model == "grb_afterglow" and settings["light_curve"] == "atlas" and structure != "gaussian":
        problems.append(f"structure {structure!r} has no atlas; use settings.light_curve: direct")
    if model == "grb_afterglow" and structure == "powerlaw" and (settings["structure_a"] is None
                                                                 or settings["structure_b"] is None):
        problems.append("structure powerlaw needs settings.structure_a and structure_b")

    # sections and parameter names
    scan_raw = raw.get("scan") or {}
    pri_raw = raw.get("priors") or {}
    fix_raw = raw.get("fixed") or {}
    seen = {}
    for sec, d in (("scan", scan_raw), ("priors", pri_raw), ("fixed", fix_raw)):
        for k in d:
            if k not in known:
                problems.append(f"{sec}.{k}: unknown parameter for model {model}{_suggest(k, known)}")
            if k in seen:
                problems.append(f"{k}: in both {seen[k]} and {sec}")
            seen[k] = sec
    if not 1 <= len(scan_raw) <= 3:
        problems.append(f"scan needs 1 to 3 axes, got {len(scan_raw)}")

    axes = [a for a in (_axis(k, v, known[k][0], problems) for k, v in scan_raw.items() if k in known) if a]
    solve_for = raw.get("solve_for")
    if solve_for is not None:
        if solve_for not in scan_raw:
            problems.append(f"solve_for {solve_for!r} must be a scan axis")
        elif solve_for not in _SOLVABLE[model]:
            problems.append(f"solve_for {solve_for!r} is not an amplitude of {model} ({_SOLVABLE[model]})")
        elif "n" in scan_raw[solve_for] and "values" not in scan_raw[solve_for]:
            pass   # n given: the fast curve uses that grid; the full fit uses only the range
        ax = next((a for a in axes if a.name == solve_for), None)
        if ax is not None and ax.spacing != "log":
            problems.append(f"solve_for axis {solve_for} must be log-spaced")
    if model in ("pwl", "pwl_flux") and solve_for is None:
        problems.append(f"model {model} needs solve_for ({_SOLVABLE[model][0]})")
    if model == "grb_apparent" and "L_TeV_11h" not in seen:
        problems.append("grb_apparent needs L_TeV_11h in scan (solve_for) or fixed")

    # derived-parameter rule
    cut = "L_TeV_11h" in seen
    if model == "grb_afterglow" and cut:
        for k in ("dlogLX", "log10_R"):
            if k in seen:
                problems.append(f"{k}: refused, L_TeV_11h is given so the Berger chain is cut")

    pri, fixed, roles, sources = {}, {}, {}, {}
    for k, v in pri_raw.items():
        if k not in known:
            continue
        if not isinstance(v, (dict, int, float)):
            problems.append(f"priors.{k}: expected a mapping")
            continue
        if isinstance(v, dict) and v.get("dist") != "population" and not v.get("source"):
            problems.append(f"priors.{k}: every non-population prior needs source:")
        try:
            pri[k] = P.from_spec(v, name=k)
            roles[k] = "prior"
            sources[k] = getattr(pri[k], "source", "") or (v.get("source", "") if isinstance(v, dict) else "")
            pu = getattr(pri[k], "unit", "") or (v.get("unit", "") if isinstance(v, dict) else "")
            if isinstance(v, dict) and v.get("unit") and v["unit"] != known[k][0]:
                _convert(1.0, v["unit"], known[k][0])
                if u.Unit(v["unit"]) != u.Unit(known[k][0] or ""):
                    problems.append(f"priors.{k}: give the prior in {known[k][0]!r} (got {pu!r})")
        except (ValueError, TypeError, u.UnitsError) as e:
            problems.append(f"priors.{k}: {e}")
    for k, v in fix_raw.items():
        if k not in known:
            continue
        try:
            val = v if isinstance(v, (int, float)) else v["value"]
            unit = known[k][0] if isinstance(v, (int, float)) else v.get("unit", known[k][0])
            fixed[k] = float(_convert(val, unit, known[k][0]))
            roles[k] = "fixed"
            sources[k] = "" if isinstance(v, (int, float)) else v.get("source", "")
        except (KeyError, TypeError, ValueError, u.UnitsError) as e:
            problems.append(f"fixed.{k}: {e}")
    for a in axes:
        roles[a.name] = "solve_for" if a.name == solve_for else "scan"
        sources[a.name] = ""

    # others: unlisted inputs
    for k in known:
        if k in seen:
            continue
        if model == "grb_afterglow" and k == "L_TeV_11h":
            roles[k] = "derived"
            sources[k] = recipe.PARAMETERS[k].source
            continue
        if model == "grb_afterglow" and cut and k in ("dlogLX", "log10_R"):
            roles[k] = "cut"
            continue
        if model == "grb_apparent" and k == "s" and structure != "powerlaw":
            continue
        if others == "population" and k not in _NO_POPULATION:
            try:
                pri[k] = recipe.population_prior(k)
                roles[k] = "population"
                sources[k] = pri[k].source
            except ValueError as e:
                problems.append(f"{k}: {e}")
        elif k in _BENCH:
            fixed[k] = float(_BENCH[k])
            roles[k] = "benchmark"
            sources[k] = recipe.PARAMETERS[k].source if k in recipe.PARAMETERS else "Ronchini+24 / study 2 default"
        else:
            problems.append(f"{k}: not listed and has no {others} value; put it in scan, priors or fixed")
    # Fixed priors are fixed values (no draw)
    for k in list(pri):
        prior = pri[k]
        base = getattr(prior, "base", prior)
        if isinstance(base, P.Fixed):
            fixed[k] = float(base.value)
            del pri[k]

    # atlas ranges
    if model == "grb_afterglow" and settings["light_curve"] == "atlas":
        ranges = _atlas_ranges(settings["atlas_spec"])
        if not ranges:
            problems.append(f"settings.atlas_spec {settings['atlas_spec']!r} unknown")
        for k, (lo, hi) in ranges.items():
            tol = 1e-6 * max(abs(lo), abs(hi))
            vals = []
            if k in fixed:
                vals = [fixed[k]]
            ax = next((a for a in axes if a.name == k), None)
            if ax is not None:
                vals = [ax.values.min(), ax.values.max()]
            if k in pri:
                vals = list(pri[k].support)
            if any(not (lo - tol <= v <= hi + tol) for v in vals):
                problems.append(f"{k}: {roles.get(k)} range [{min(vals):.4g}, {max(vals):.4g}] leaves the "
                                f"atlas {settings['atlas_spec']} range [{lo:.4g}, {hi:.4g}] (truncate the prior)")
        if fixed.get("beta1", recipe.BETA1_MEAN) != recipe.BETA1_MEAN or "beta1" in pri:
            problems.append("beta1: the atlas has beta1 = 2.0 only")
    if problems:
        raise ConfigError(problems, path)
    return Config(name=name, model=model, structure=structure, case=case, others=others, axes=axes,
                  solve_for=solve_for, priors=pri, fixed=fixed, settings=settings, mc=mc,
                  roles=roles, sources=sources, path=path, raw=raw)


def resolved_table(cfg: Config):
    """Every parameter of the model with role, value / prior / grid, unit and source. -> Table."""
    from astropy.table import Table

    rows = []
    known = _MODEL_PARAMS[cfg.model]
    for k in known:
        role = cfg.roles.get(k)
        if role is None:
            continue
        ax = next((a for a in cfg.axes if a.name == k), None)
        if ax is not None:
            v = (f"{ax.spacing} {ax.values[0]:.4g} .. {ax.values[-1]:.4g}"
                 + (f", n = {ax.values.size}" if role == "scan" else " (solved)"))
        elif k in cfg.priors:
            d = cfg.priors[k].describe()
            v = ", ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in d.items()
                          if a not in ("unit", "source", "base"))
        elif k in cfg.fixed:
            v = f"{cfg.fixed[k]:.4g}"
        elif role == "derived":
            v = "8.5e43 (E/1e51)^0.83 10^(dlogLX + log10_R)"
        else:
            v = "-"
        rows.append((k, role, v, known[k][0], cfg.sources.get(k, "")))
    return Table(rows=rows, names=("name", "role", "value", "unit", "source"))


def describe(cfg: Config) -> dict:
    """Plain dict of the resolved config (cache key and result header), without mc.method."""
    return {"version": VERSION, "name": cfg.name, "model": cfg.model, "structure": cfg.structure,
            "case": cfg.case, "axes": {a.name: a.values for a in cfg.axes}, "solve_for": cfg.solve_for,
            "priors": {k: cfg.priors[k].describe() for k in sorted(cfg.priors)},
            "fixed": dict(sorted(cfg.fixed.items())), "settings": cfg.settings,
            "mc": {k: v for k, v in cfg.mc.items() if k not in _MC_NOT_IN_KEY}}


def points(cfg: Config) -> list[dict]:
    """Grid points over the non-solved axes, C order (last axis fastest). -> list of dicts."""
    ax = cfg.grid_axes
    if not ax:
        return [{}]
    mesh = np.meshgrid(*[a.values for a in ax], indexing="ij")
    return [{a.name: float(m.ravel()[i]) for a, m in zip(ax, mesh)} for i in range(mesh[0].size)]


# --- context: data, fields, response, PE ------------------------------------------------------

@dataclass(eq=False)
class Context:
    """What every point of a case needs. fields: list (.reduced, .gwmap, [.name]); lambda_obs,
    lambda_bkg: observed and background-only Lambda; target: Lambda*; resp: response.Response or
    None (full only); sky: HealpixSkymap or None; pe: dict of arrays (ra, dec, luminosity_distance,
    theta_v) or None; in_region: (n_pe,) bool; region_prob: GW probability of the observed
    region; obs_ids, run_gti_s: every run (resp.obs_ids order when resp is given)."""
    case: str
    fields: list
    lambda_obs: float
    lambda_bkg: np.ndarray
    resp: object = None
    sky: object = None
    pe: dict | None = None
    in_region: np.ndarray | None = None
    region_prob: float = float("nan")
    obs_ids: list = field(default_factory=list)
    run_gti_s: list = field(default_factory=list)
    target: float = float("nan")
    _models: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.target = float(ulfit.target_lambda(self.lambda_obs, self.lambda_bkg)[0])
        if not self.obs_ids:
            ids, gtis = [], []
            for f in self.fields:
                fid = list(getattr(f.reduced, "obs_ids", None) or range(len(f.reduced.run_gti_s)))
                ids += [int(o) for o in fid]
                gtis += list(f.reduced.run_gti_s)
            by = dict(zip(ids, gtis))
            order = [int(o) for o in self.resp.obs_ids] if self.resp is not None else ids
            self.obs_ids, self.run_gti_s = order, [by[o] for o in order]
        if self.pe is not None and self.in_region is None:
            self.in_region = region_mask(self.fields, self.pe["ra"], self.pe["dec"])
        if not np.isfinite(self.region_prob):
            self.region_prob = _region_prob(self.fields, self.sky)

    @property
    def pe_in_region_frac(self) -> float:
        return float(np.mean(self.in_region)) if self.in_region is not None else float("nan")

    def key(self) -> dict:
        """Fingerprints of the data, the background sample and the PE subset (cache key)."""
        f = [{"stacked": realisations.dataset_fingerprint(x.reduced.stacked),
              "gwmap": realisations.gwmap_fingerprint(x.gwmap)} for x in self.fields]
        pe = None
        if self.pe is not None:
            h = hashlib.sha1()
            for c in ("ra", "dec", "luminosity_distance", "theta_v"):
                h.update(np.ascontiguousarray(np.asarray(self.pe[c], float)).tobytes())
            h.update(np.ascontiguousarray(self.in_region).tobytes())
            pe = h.hexdigest()
        sky = None
        if self.sky is not None:
            sky = hashlib.sha1(np.ascontiguousarray(np.asarray(self.sky.prob, float)).tobytes()).hexdigest()
        return {"case": self.case, "fields": f, "sky": sky, "lambda_obs": float(self.lambda_obs),
                "lambda_bkg": np.asarray(self.lambda_bkg, float), "pe": pe,
                "resp": None if self.resp is None else self.resp.settings.get("key"),
                "alpha": None if self.resp is None else [self.resp.max_rule, float(self.resp.alpha)],
                "obs_ids": self.obs_ids}


def lambda_star(ctx: Context, threshold: str = "constrained") -> float:
    """Lambda* of a threshold: "constrained" ctx.target (ulfit.target_lambda, the background
    median when Lambda_obs is below it), "unconstrained" Lambda_obs. -> float."""
    if threshold not in THRESHOLDS:
        raise ValueError(f"threshold must be one of {THRESHOLDS}")
    return float(ctx.target if threshold == "constrained" else ctx.lambda_obs)


def is_power_constrained(ctx: Context) -> bool:
    """True when the constrained Lambda* differs from Lambda_obs (Lambda_obs below the median)."""
    return lambda_star(ctx, "constrained") != lambda_star(ctx, "unconstrained")


def response_for(ctx: Context, threshold: str = "constrained"):
    """ctx.resp at the Lambda* of `threshold` (response.with_target, memoised on the context)."""
    from . import response as R

    if threshold == "constrained" or not is_power_constrained(ctx):
        return ctx.resp
    key = ("resp", threshold)
    if key not in ctx._models:
        ctx._models[key] = R.with_target(ctx.resp, lambda_star(ctx, threshold), ctx.lambda_bkg)
    return ctx._models[key]


def region_mask(fields, ra_deg, dec_deg) -> np.ndarray:
    """True where (ra, dec) falls in a bin of some field's ROI (lambda_stat.roi, "observed"). -> (n,) bool."""
    from astropy.coordinates import SkyCoord
    from . import lambda_stat

    c = SkyCoord(np.asarray(ra_deg, float) * u.deg, np.asarray(dec_deg, float) * u.deg, frame="icrs")
    out = np.zeros(c.shape, bool)
    for f in fields:
        g = f.gwmap.geom.to_image() if hasattr(f.gwmap, "geom") else f.reduced.geom.to_image()
        roi = lambda_stat.roi(f.gwmap.mask, f.reduced.stacked, "observed")
        sel = (c.separation(g.center_skydir).deg < 90) & g.contains(c)
        if sel.any():
            ix, iy = (np.asarray(v, int) for v in g.coord_to_idx(c[sel]))
            out[np.flatnonzero(sel)] |= roi[iy, ix]
    return out


def _region_prob(fields, sky) -> float:
    from . import flux_ul

    return float(flux_ul.roi_gw_prob(fields, sky))


def _build_context(case_name) -> Context:
    from . import gwpe, response

    prep = response.prepare_case(case_name)
    case = prep["prep"]["case"]
    pe = None
    if case.pe:
        t = gwpe.load_samples(case.pe)
        pe = {c: np.asarray(t[c], float) for c in ("ra", "dec", "luminosity_distance", "theta_v")}
    return Context(case=case.name, fields=prep["fields"], lambda_obs=float(prep["lambda_obs"]),
                   lambda_bkg=np.asarray(prep["lambda_bkg"], float), resp=prep["resp"],
                   sky=prep["prep"]["sky"], pe=pe)


def context(cfg: Config, verbose: bool = False, use_cache: bool = True) -> Context:
    """Context of cfg.case: response.prepare_case (study-1 fields, Lambda_obs, background, fast
    response; all cached) and the standardized PE samples of the case, with skymap_events for
    mc.seed precomputed.

    The whole context is one cache entry ("scan_context") keyed on the case YAML, the skymap and
    PE files and the module versions only, so cluster workers load the very same arrays: keys built
    from floats (energy edges, WCS) can differ in the last bits between CPUs and would otherwise
    make every worker rebuild the data and store its points under other keys."""
    from . import gwpe, response

    if not use_cache:
        return _build_context(cfg.case)
    case_yaml = paths.CONFIGS / "cases" / f"{cfg.case}.yaml"
    raw = yaml.safe_load(case_yaml.read_text())
    gw = raw.get("gw", {})
    params = {"version": VERSION, "case": case_yaml, "skymap": paths.GW_SKYMAPS / gw.get("skymap", ""),
              "pe": None if not gw.get("pe") else gwpe._resolve(gw["pe"]),
              "seed": int(cfg.mc["seed"]), "versions": [realisations.VERSION, response.VERSION]}

    def compute():
        ctx = _build_context(cfg.case)
        if ctx.pe is not None and ctx.sky is not None:
            skymap_events(ctx, seed=int(cfg.mc["seed"]))
        return ctx

    return cache.cached("scan_context", params, compute, verbose=verbose)


# --- injectors ------------------------------------------------------------------------------------

def light_curve_model(cfg: Config, ctx: Context | None = None):
    """The LightCurveModel of cfg (Atlas, Direct or Apparent), memoised on the context."""
    from .grbmodel import apparent, atlas, structure as S

    s = cfg.settings
    t_a = float(s["anchor_time_h"]) * 3600.0
    key = (cfg.model, cfg.structure, s["light_curve"], s["atlas_spec"], t_a, s["structure_a"], s["structure_b"])
    memo = ctx._models if ctx is not None else {}
    if key not in memo:
        if cfg.model == "grb_apparent":
            memo[key] = apparent.Apparent(cfg.structure, anchor_time_s=t_a)
        elif s["light_curve"] == "atlas":
            memo[key] = atlas.Atlas.load(atlas.SPECS[s["atlas_spec"]], anchor_time_s=t_a)
        else:
            st = S.Structure(cfg.structure, a=s["structure_a"], b=s["structure_b"])
            memo[key] = atlas.Direct(st, anchor_time_s=t_a)
    return memo[key]


N_SKY_EVENTS = 50000
N_DISTANCE_BINS = 20


def skymap_events(ctx: Context, n: int = N_SKY_EVENTS, seed: int = 0) -> dict:
    """Events for sky_distance "skymap": (Omega, d) from the HEALPix map inside the observed
    region (flux_ul.roi_pixels, pixels with distance information; uniform inside the pixel; d from
    the pixel's ansatz, ligo.skymap conditional_ppf, floored at 1 Mpc), theta_v from a PE sample
    drawn uniformly in the same PE-distance bin (N_DISTANCE_BINS equal-count bins; the
    distance-inclination correlation is kept, the sky-inclination one is not). Needed when the PE
    sky position is fixed (GWTC-1 GW170817: NGC 4993). -> dict ra, dec, luminosity_distance,
    theta_v ((n,) each), memoised on the context."""
    from ligo.skymap.distance import conditional_ppf
    from . import fields as fl, flux_ul

    key = ("sky_events", int(n), int(seed))
    if key in ctx._models:
        return ctx._models[key]
    sky = ctx.sky
    sup = flux_ul.roi_pixels(sky, ctx.fields) & np.isfinite(sky.distmu) & (sky.distnorm > 0)
    rng = np.random.default_rng([int(seed), 17])
    d = fl.sample_healpix(sky, int(n), rng, support=sup)
    pix = d["pix"]
    dist = np.maximum(conditional_ppf(rng.uniform(size=pix.size), sky.distmu[pix], sky.distsigma[pix],
                                      sky.distnorm[pix]), 1.0)
    pd, tv = np.asarray(ctx.pe["luminosity_distance"]), np.asarray(ctx.pe["theta_v"])
    edges = np.quantile(pd, np.linspace(0, 1, N_DISTANCE_BINS + 1))
    kb = np.clip(np.searchsorted(edges, dist) - 1, 0, N_DISTANCE_BINS - 1)
    kp = np.clip(np.searchsorted(edges, pd) - 1, 0, N_DISTANCE_BINS - 1)
    theta = np.empty(pix.size)
    for b in range(N_DISTANCE_BINS):
        sel, pool = np.flatnonzero(kb == b), tv[kp == b]
        theta[sel] = pool[rng.integers(pool.size, size=sel.size)]
    out = {"ra": d["ra"], "dec": d["dec"], "luminosity_distance": dist, "theta_v": theta}
    ctx._models[key] = out
    return out


def pe_subset(cfg: Config, ctx: Context) -> dict:
    """Events the GRB injector draws from. sky_distance "pe": the PE samples inside the observed
    region ("drop"), or all of them ("background": outside sources give background only);
    "skymap": skymap_events (inside the region by construction)."""
    if cfg.settings["sky_distance"] == "skymap":
        return skymap_events(ctx, seed=int(cfg.mc["seed"]))
    keep = ctx.in_region if cfg.settings["outside_geometry"] == "drop" else np.ones_like(ctx.in_region)
    return {k: np.asarray(v)[keep] for k, v in ctx.pe.items()}


def _energy_grid(cfg, ctx) -> np.ndarray:
    ds = ctx.fields[0].reduced.stacked
    e = ds.exposure.geom.axes["energy_true"].edges.to_value(u.TeV)
    n = int(np.ceil(np.log10(e[-1] / e[0]) * float(cfg.settings["energy_per_decade"]))) + 1
    return np.geomspace(e[0] * 0.999, e[-1] * 1.001, max(n, 8))


def roi_support(ctx: Context) -> np.ndarray:
    """ROI of the single field (bool (ny, nx)): the support of the skymap-route power law."""
    from . import lambda_stat

    f = ctx.fields[0]
    return lambda_stat.roi(f.gwmap.mask, f.reduced.stacked, "observed")


def injector_for(cfg: Config, ctx: Context, point: dict):
    """The injector of one grid point (a dict of the non-solved axes).

    grb_*: grbmodel.injector.GRBInjector on the PE subset; pwl: realisations.PWLInjector3D
    (sky_distance skymap on the ROI support of the single field, or pe on the region subset);
    pwl_flux: flux_ul.make_injector (study 1)."""
    s = cfg.settings
    if cfg.model.startswith("grb"):
        from .grbmodel.injector import GRBInjector

        pt = {**cfg.fixed, **point}
        return GRBInjector(light_curve_model(cfg, ctx), pt, cfg.priors, pe_subset(cfg, ctx),
                           ctx.run_gti_s, ctx.obs_ids, _energy_grid(cfg, ctx),
                           strength_param=cfg.solve_for, ebl=s["ebl"], band_TeV=tuple(s["anchor_band_TeV"]),
                           n_per_interval=int(s["n_per_interval"]))
    index = float({**cfg.fixed, **point}.get("index", 2.0))
    if cfg.model == "pwl":
        if len(ctx.fields) != 1:
            raise ValueError("pwl through the scan needs a single field (use pwl_flux for tiling)")
        f = ctx.fields[0]
        if s["sky_distance"] == "pe":
            return realisations.PWLInjector3D(f.gwmap, band_TeV=tuple(s["band_TeV"]), index=index,
                                              sky_distance="pe", pe=pe_subset(cfg, ctx))
        sup = roi_support(ctx) if s["outside_geometry"] == "drop" else None
        return realisations.PWLInjector3D(f.gwmap, band_TeV=tuple(s["band_TeV"]), index=index, support=sup)
    from . import flux_ul

    return flux_ul.make_injector(ctx.fields, ctx.sky, index=index)


# --- fast method --------------------------------------------------------------------------------

class _FastBasis:
    """Expected counts of the draws for unit spectra, one Signal per basis component.

    GRB: one component per run (spectrum unit[i] in run j only); PWL: one component (the unit
    strength spectrum in every run). weights(inj, point) -> (n, n_comp) make the point's signal
    sum_c w_c Signal_c (times the strength)."""

    def __init__(self, cfg, ctx, inj, n, seed):
        from astropy.coordinates import SkyCoord
        from . import response as R

        self.cfg, self.ctx = cfg, ctx
        resp = ctx.resp
        if cfg.model.startswith("grb"):
            self.d = inj.draws(n, seed)
            coord = SkyCoord(self.d["ra"] * u.deg, self.d["dec"] * u.deg, frame="icrs")
            self.coord = coord
            self._unit = {}
        else:
            if cfg.model == "pwl":
                rows = [inj(np.random.default_rng([int(seed), i]), 1.0) for i in range(int(n))]
                amp = np.array([r.params["amplitude"] for r in rows])
                coord = SkyCoord([r.coord for r in rows])
                self.d = {"distance": np.array([r.params["distance"] for r in rows])}
            else:
                coord = R.sample_positions(inj, int(n), seed)
                amp = np.ones(coord.size)
                self.d = {}
            self.coord = coord
            spec = R.pwl_spectra(resp, amp, getattr(inj, "index", 2.0), getattr(inj, "e_ref_TeV", 1.0))
            self.signals = [R.expected_counts(resp, coord, spec)]

    def run_signals(self, inj, jets):
        """Per-run Signals for the unit spectra at this p (cached per p value)."""
        from . import response as R

        p = np.asarray(jets.get("p", recipe.BENCHMARK["p"]), float)
        key = hashlib.sha1(np.ascontiguousarray(np.broadcast_to(p, self.d["theta_v"].shape)).tobytes()).hexdigest()
        if key not in self._unit:
            resp = self.ctx.resp
            unit = inj.unit_spectra(self.d, jets)                          # (n, n_E)
            u_et = R.tabulated_spectra(resp, inj.energy_TeV, unit)        # (n, n_Et)
            sigs = []
            for j in range(resp.n_runs):
                spec = np.zeros((u_et.shape[0], resp.n_runs, u_et.shape[1]))
                spec[:, j, :] = u_et
                sigs.append(R.expected_counts(resp, self.coord, spec))
            self._unit[key] = sigs
        return self._unit[key]

    def signal(self, inj, strength=1.0):
        """Signal of the draws at the injector's point, for strength 1 (multiplier or L = 1)."""
        from . import response as R

        if not self.cfg.model.startswith("grb"):
            return self.signals[0]
        jets = inj.jets(self.d, 1.0)
        sigs = self.run_signals(inj, jets)
        w = np.asarray(jets["L_TeV_11h"], float)[:, None] * inj.ratio_run(self.d, jets)   # (n, n_runs)
        counts = [sum(w[:, j, None, None] * sigs[j].counts[f] for j in range(len(sigs)))
                  for f in range(len(sigs[0].counts))]
        return R.Signal(counts, sigs[0].iy0, sigs[0].ix0, sigs[0].inside)


def _theta_v_bins(cfg, theta_v, y):
    edges = np.asarray(cfg.settings["theta_v_edges"], float)
    k = np.clip(np.digitize(theta_v, edges) - 1, 0, edges.size - 2)
    n = np.bincount(k, minlength=edges.size - 1)
    s = np.bincount(k, weights=y, minlength=edges.size - 1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def fast_p_draws(resp, sig, strengths) -> np.ndarray:
    """P_det of every draw at every strength: response.p_det of `sig` (Signal at strength 1)
    scaled by each strength. -> (n_x, n). What `run_grid` averages (study 3 also keeps it)."""
    from . import response as R

    return np.array([R.p_det(resp, sig.scaled(float(x))) for x in strengths])


def _reduce_fast_point(cfg, draws, p):
    """The scan_point result of one grid point from its per-draw P_det p (n_x, n); draws: dict with theta_v."""
    out = {"P": p.mean(axis=1), "err": p.std(axis=1) / np.sqrt(p.shape[1]), "n": p.shape[1]}
    if "theta_v" in draws:
        tv = [_theta_v_bins(cfg, draws["theta_v"], row) for row in p]
        out["P_theta_v"] = np.array([t[0] for t in tv])
        out["n_theta_v"] = tv[0][1]
    return out


def _fast_point(cfg, resp, basis, sig, strengths):
    """P_det of one grid point from its Signal `sig` (strength 1) with response `resp`."""
    return _reduce_fast_point(cfg, basis.d, fast_p_draws(resp, sig, strengths))


def _fast_solve(cfg, resp, sig, lo, hi):
    """Fast solve of one column from its Signal `sig` (strength 1) with response `resp`."""
    from . import response as R

    x = np.geomspace(lo, hi, int(cfg.mc["n_grid_fast"]))
    curve = np.array([R.p_det(resp, sig.scaled(float(v))).mean() for v in x])
    ceiling = float(R.p_det(resp, sig.scaled(hi * 1e6)).mean())

    def f(sg):
        return lambda v: float(R.p_det(resp, sg.scaled(v)).mean())

    ul = {c: _root_log(f(sig), np.log10(lo), np.log10(hi), c) for c in cfg.cl}
    n = sig.counts[0].shape[0]
    qs = []
    for q in np.array_split(np.arange(n), 4):
        sq = R.Signal([cc[q] for cc in sig.counts], [o[q] for o in sig.iy0],
                      [o[q] for o in sig.ix0], [m[q] for m in sig.inside])
        qs.append(_root_log(f(sq), np.log10(lo) - 1, np.log10(hi) + 1, cfg.headline_cl, 1e-3))
    return {"ul": ul, "curve_x": x, "curve_P": curve, "ceiling": ceiling,
            "err_dex": float(np.nanstd(np.log10(qs)) / 2) if np.all(np.isfinite(qs)) else np.nan}


def _root_log(f, a, b, level, tol=1e-4):
    if f(10 ** a) >= level or f(10 ** b) < level:
        return np.nan
    while b - a > tol:
        m = 0.5 * (a + b)
        a, b = (m, b) if f(10 ** m) < level else (a, m)
    return 10 ** (0.5 * (a + b))


# --- full method --------------------------------------------------------------------------------

def clopper_pearson(k, n, conf=0.95):
    """Two-sided Clopper-Pearson interval of k successes in n. -> (lo, hi) arrays."""
    from scipy.stats import beta

    k, n = np.asarray(k, float), np.asarray(n, float)
    a = (1 - conf) / 2
    lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.0)
    return lo, hi


def _full_point(cfg, ctx, inj, strengths, n_jobs, verbose):
    n = int(cfg.mc["n_full"])
    x = np.repeat(np.asarray(strengths, float), n)
    mc = realisations.run_fields(ctx.fields, inj, x, int(cfg.mc["seed"]), n_jobs=n_jobs, verbose=verbose)
    y = (np.asarray(mc["lambda"]) > ctx.target).reshape(len(strengths), n)
    out = {"P": y.mean(axis=1), "n": n, "k": y.sum(axis=1)}
    lo, hi = clopper_pearson(out["k"], n)
    out.update(err=np.sqrt(np.maximum(out["P"] * (1 - out["P"]), 1.0 / n) / n), lo=lo, hi=hi)
    if "theta_v" in mc:
        tv = [_theta_v_bins(cfg, np.asarray(mc["theta_v"]).reshape(len(strengths), n)[i], row)
              for i, row in enumerate(y.astype(float))]
        out["P_theta_v"] = np.array([t[0] for t in tv])
        out["n_theta_v"] = np.array([t[1] for t in tv])
    return out


# --- grid and solve -----------------------------------------------------------------------------

def _select(pts, sel):
    idx = np.arange(len(pts))
    if sel is None:
        return idx
    if isinstance(sel, slice):
        return idx[sel]
    if isinstance(sel, str):
        a, b = (int(v) if v else None for v in sel.split(":"))
        return idx[slice(a, b)]
    return np.asarray(sel, int)


def _point_key(cfg, ctx, kind, method, point, threshold="constrained"):
    """Cache key of one point. The constrained key has no threshold item, so it equals the key
    written before thresholds existed; the unconstrained one adds threshold and its Lambda*."""
    out = _point_key_constrained(cfg, ctx, kind, method, point)
    if threshold != "constrained":
        out["threshold"] = {"name": threshold, "lambda_star": lambda_star(ctx, threshold)}
    return out


def _lookup(params):
    """The cached scan_point result of `params`, or None (never computes)."""
    folder = Path(paths.CACHE) / "scan_point" / cache.key(params)
    return cache.cached("scan_point", params, None, verbose=False) if cache.is_done(folder) else None


def _thresholds(ctx, method):
    """Thresholds computed by a run: both for fast when Lambda_obs is below the median."""
    return list(THRESHOLDS) if method == "fast" and is_power_constrained(ctx) else ["constrained"]


def _point_key_constrained(cfg, ctx, kind, method, point):
    key = ctx.key()
    d = describe(cfg)
    if method == "full":          # the fast response and its size do not enter the full MC
        key.pop("resp"), key.pop("alpha")
        d["mc"] = {k: v for k, v in d["mc"].items() if k not in ("n_per_point", "n_grid_fast")}
    else:
        d["mc"] = {k: v for k, v in d["mc"].items() if k not in ("n_full", "n_scout", "n_refine",
                                                                 "max_sims", "precision")}
    return {"version": VERSION, "kind": kind, "method": method, "config": d, "context": key,
            "point": point, "cl": cfg.cl if kind == "solve" and method == "fast" else
            (cfg.headline_cl if kind == "solve" else None)}


def _frac_above(lam, t) -> float:
    lam = np.asarray(lam, float)
    lam = lam[np.isfinite(lam)]
    return float(np.mean(lam > t))


def _header(cfg, ctx, method):
    return {"config": cfg.name, "case": ctx.case, "model": cfg.model, "structure": cfg.structure,
            "method": method, "solve_for": cfg.solve_for, "cl": cfg.cl, "headline_cl": cfg.headline_cl,
            "region_prob": ctx.region_prob, "pe_in_region_frac": ctx.pe_in_region_frac,
            "target": ctx.target, "lambda_obs": ctx.lambda_obs,
            "power_constrained": is_power_constrained(ctx),
            "p_bkg": _frac_above(ctx.lambda_bkg, ctx.target),
            "p_bkg_unc": _frac_above(ctx.lambda_bkg, ctx.lambda_obs),
            "statement": (f"P_det assuming the source was in the observed region; GW probability of "
                          f"that region {ctx.region_prob:.3f} (reported separately, not multiplied)"),
            "threshold_statement": (
                "power-constrained Lambda* = background median (Lambda_obs below it): P_det >= "
                f"{_frac_above(ctx.lambda_bkg, ctx.target):.2f} at every point; *_unc keys "
                "use Lambda* = Lambda_obs" if is_power_constrained(ctx) else
                "Lambda* = Lambda_obs (at or above the background median; no power constraint)"),
            "table": [list(map(str, r)) for r in resolved_table(cfg)],
            "settings": cfg.settings, "mc": cfg.mc}


def run_grid(cfg: Config, ctx: Context, method: str | None = None, points_sel=None, n_jobs: int = 1,
             verbose: bool = False) -> dict:
    """P_det on the grid (all scan axes; a solved axis is a strength axis here).

    method: "fast" | "full" (default cfg.mc.method). points_sel: None, slice, "i:j" or indices
    into points(cfg) to compute (None: all); the others are read from the cache if there, else NaN.
    Every point and threshold is one cache entry ("scan_point"). -> dict: header (config, case,
    cl, region_prob, statement, threshold_statement, power_constrained, p_bkg, p_bkg_unc, ...),
    axes, values, units, P / err (grid shape, constrained Lambda*), n, lo / hi (full:
    Clopper-Pearson 95%), P_theta_v (grid shape + (n_bins,)), theta_v_edges, done (grid bool),
    timing_s; fast also P_unc / err_unc / P_theta_v_unc (Lambda* = Lambda_obs; equal to P when
    not power constrained) and done_unc."""
    method = method or cfg.mc["method"]
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "fast" and ctx.resp is None:
        raise ValueError("method 'fast' needs ctx.resp")
    t0 = time.time()
    pts = points(cfg)
    todo = set(_select(pts, points_sel).tolist())
    strengths = cfg.solve_axis.values if cfg.solve_axis is not None else np.array([1.0])
    thr = _thresholds(ctx, method)
    basis = None
    rows = {t: [] for t in thr}
    for i, pt in enumerate(pts):
        keys = {}
        for t in thr:
            keys[t] = _point_key(cfg, ctx, "grid", method, pt, t)
            keys[t]["strengths"] = strengths
        found = {t: _lookup(keys[t]) for t in thr}
        missing = [t for t in thr if found[t] is None]
        if missing and i in todo:
            inj = injector_for(cfg, ctx, pt)
            if method == "fast":
                if basis is None:
                    basis = _FastBasis(cfg, ctx, inj, int(cfg.mc["n_per_point"]), int(cfg.mc["seed"]))
                sig = basis.signal(inj)
                for t in missing:
                    found[t] = cache.cached("scan_point", keys[t],
                                            lambda t=t: _fast_point(cfg, response_for(ctx, t), basis, sig,
                                                                    strengths), verbose=verbose)
            else:
                found["constrained"] = cache.cached(
                    "scan_point", keys["constrained"],
                    lambda: _full_point(cfg, ctx, inj, strengths, n_jobs, verbose), verbose=verbose)
        for t in thr:
            rows[t].append(found[t])
    out = _assemble(cfg, ctx, method, pts, rows["constrained"], strengths, time.time() - t0)
    if method == "fast":
        unc = (_assemble(cfg, ctx, method, pts, rows["unconstrained"], strengths, 0.0)
               if "unconstrained" in rows else out)
        for k in ("P", "err", "P_theta_v", "done"):
            out[f"{k}_unc"] = unc[k]
    return out


def iter_fast_signals(cfg: Config, ctx: Context, points_sel=None, verbose: bool = False):
    """Generator over grid points for the fast method, for consumers that need more than the mean of
    P_det (study 3: the per-draw likelihood). Yields (i, point, strengths, draws, sig): the index into
    points(cfg), the point, the strengths (the solved axis or [1.0]), the draws (the common random
    numbers of the config: dict of (n,) arrays, theta_v, distance, nuisances, ...; the same object at
    every point) and the Signal of the draws at strength 1. The basis (expected counts for unit
    spectra) is built once, as in run_grid. No cache entry is read or written."""
    if ctx.resp is None:
        raise ValueError("the fast method needs ctx.resp")
    pts = points(cfg)
    strengths = cfg.solve_axis.values if cfg.solve_axis is not None else np.array([1.0])
    basis = None
    for i in _select(pts, points_sel):
        inj = injector_for(cfg, ctx, pts[i])
        if basis is None:
            basis = _FastBasis(cfg, ctx, inj, int(cfg.mc["n_per_point"]), int(cfg.mc["seed"]))
        yield int(i), pts[i], strengths, basis.d, basis.signal(inj)


def store_fast_point(cfg: Config, ctx: Context, point: dict, strengths, threshold: str, p, draws: dict) -> dict:
    """The "scan_point" entry `run_grid` writes for this point and threshold, made from the per-draw
    P_det p (n_x, n) computed by the caller with the response of that threshold (response_for); written
    if absent (so a later run_grid reads it, bit for bit what it would have computed). -> the entry (dict)."""
    key = _point_key(cfg, ctx, "grid", "fast", point, threshold)
    key["strengths"] = np.asarray(strengths, float)
    return cache.cached("scan_point", key, lambda: _reduce_fast_point(cfg, draws, np.asarray(p)), verbose=False)


def _assemble(cfg, ctx, method, pts, rows, strengths, dt):
    gshape = tuple(a.values.size for a in cfg.grid_axes)
    ns = len(strengths)
    nb = len(cfg.settings["theta_v_edges"]) - 1

    def grid(key, default=np.nan, extra=()):
        arr = np.full((len(pts), ns) + extra, default, float)
        for i, r in enumerate(rows):
            if r is not None and key in r:
                arr[i] = np.asarray(r[key], float).reshape((ns,) + extra) if np.ndim(r[key]) else r[key]
        return arr

    P, err = grid("P"), grid("err")
    out = {**_header(cfg, ctx, method), "axes": [a.name for a in cfg.axes],
           "values": [a.values for a in cfg.axes], "units": [a.unit for a in cfg.axes],
           "theta_v_edges": np.asarray(cfg.settings["theta_v_edges"], float), "timing_s": dt}
    order = [a.name for a in cfg.grid_axes] + ([cfg.solve_for] if cfg.solve_for else [])
    perm = [order.index(a.name) for a in cfg.axes]

    def shaped(arr, extra=()):
        a = arr.reshape(gshape + (ns,) + extra)
        if cfg.solve_for is None:
            return a.reshape(gshape + extra)
        return np.transpose(a, perm + list(range(len(perm), a.ndim)))

    out["P"], out["err"] = shaped(P), shaped(err)
    out["n"] = np.array([r["n"] if r is not None else 0 for r in rows]).reshape(gshape) if gshape else \
        np.array(rows[0]["n"] if rows[0] else 0)
    if method == "full":
        out["lo"], out["hi"] = shaped(grid("lo")), shaped(grid("hi"))
    out["P_theta_v"] = shaped(grid("P_theta_v", extra=(nb,)), (nb,))
    out["done"] = np.array([r is not None for r in rows]).reshape(gshape) if gshape else np.array(rows[0] is not None)
    return out


def run_solve(cfg: Config, ctx: Context, method: str | None = None, points_sel=None, n_jobs: int = 1,
              verbose: bool = False) -> dict:
    """The solved parameter at P_det = CL per column (point of the other axes).

    fast: P(x) = mean p_det(x s1) over the draws, on the solve axis (n_grid_fast log points over
    its range) and bisection in log10 x (1e-4 dex) for every CL in cfg.cl; ceiling = P at
    1e6 x_hi; computed for the constrained and (when power constrained) the unconstrained
    Lambda*. full: ulfit.adaptive_fit at cfg.headline_cl on cached run_fields batches
    (seed mc.seed, design seed mc.seed, budgets mc.n_scout / n_refine / max_sims / precision);
    valid only for steep curves (`limit_method`), else use `spot_check`.
    -> dict: header, axes (grid axes), values, solve_for, ul {cl: (grid)}, ceiling, done, and for
    full ul_lo_1sigma / ul_hi_1sigma, ceiling_err, n_sims, converged, fit (ULResult.to_dict per
    point); for fast curve_x, curve_P (grid + (n_x,)), err_dex (position-sampling, 4 quarters),
    slope (dP/dlog10 x at the headline limit, `limit_slope`), and the same with Lambda* =
    Lambda_obs: ul_unc, curve_P_unc, ceiling_unc, err_dex_unc, slope_unc, done_unc."""
    if cfg.solve_for is None:
        raise ValueError("run_solve needs solve_for in the config")
    method = method or cfg.mc["method"]
    t0 = time.time()
    pts = points(cfg)
    todo = set(_select(pts, points_sel).tolist())
    ax = cfg.solve_axis
    lo, hi = float(ax.values[0]), float(ax.values[-1])
    thr = _thresholds(ctx, method)
    basis = None
    rows = {t: [] for t in thr}
    for i, pt in enumerate(pts):
        keys = {t: _point_key(cfg, ctx, "solve", method, pt, t) for t in thr}
        found = {t: _lookup(keys[t]) for t in thr}
        missing = [t for t in thr if found[t] is None]
        if missing and i in todo:
            inj = injector_for(cfg, ctx, pt)
            if method == "fast":
                if basis is None:
                    basis = _FastBasis(cfg, ctx, inj, int(cfg.mc["n_per_point"]), int(cfg.mc["seed"]))
                sig = basis.signal(inj)
                for t in missing:
                    found[t] = cache.cached("scan_point", keys[t],
                                            lambda t=t: _fast_solve(cfg, response_for(ctx, t), sig, lo, hi),
                                            verbose=verbose)
            else:
                found["constrained"] = cache.cached("scan_point", keys["constrained"],
                                                    lambda: _full_solve(cfg, ctx, inj, lo, hi, n_jobs, verbose),
                                                    verbose=verbose)
        for t in thr:
            rows[t].append(found[t])

    gshape = tuple(a.values.size for a in cfg.grid_axes) or (1,)    # no grid axis: one column
    out = {**_header(cfg, ctx, method), "axes": [a.name for a in cfg.grid_axes],
           "values": [a.values for a in cfg.grid_axes], "units": [a.unit for a in cfg.grid_axes],
           "solve_values": ax.values, "solve_unit": ax.unit, "timing_s": time.time() - t0}
    cls = cfg.cl if method == "fast" else [cfg.headline_cl]
    for t in thr:
        sfx = "" if t == "constrained" else "_unc"
        rs = rows[t]
        out["ul" + sfx] = {c: np.array([np.nan if r is None else r["ul"].get(c, np.nan) for r in rs]
                                       ).reshape(gshape) for c in cls}
        out["ceiling" + sfx] = np.array([np.nan if r is None else r["ceiling"] for r in rs]).reshape(gshape)
        out["done" + sfx] = np.array([r is not None for r in rs]).reshape(gshape)
        if method == "fast":
            nx = int(cfg.mc["n_grid_fast"])
            out["curve_x"] = np.geomspace(lo, hi, nx)
            out["curve_P" + sfx] = np.array([np.full(nx, np.nan) if r is None else r["curve_P"] for r in rs]
                                            ).reshape(gshape + (nx,))
            out["err_dex" + sfx] = np.array([np.nan if r is None else r["err_dex"] for r in rs]).reshape(gshape)
            out["slope" + sfx] = limit_slope(out["curve_x"], out["curve_P" + sfx],
                                             out["ul" + sfx][cfg.headline_cl])
    if method == "fast" and "unconstrained" not in thr:
        for k in ("ul", "ceiling", "done", "curve_P", "err_dex", "slope"):
            out[k + "_unc"] = out[k]
    if method == "full":
        rs = rows["constrained"]
        for k in ("ul_lo_1sigma", "ul_hi_1sigma", "ceiling_err", "n_sims", "converged"):
            out[k] = np.array([np.nan if r is None else r[k] for r in rs], float).reshape(gshape)
        out["fit"] = [None if r is None else r["fit"] for r in rs]
    return out


def _full_solve(cfg, ctx, inj, lo, hi, n_jobs, verbose):
    batch = realisations.batch_function_fields(ctx.fields, inj, int(cfg.mc["seed"]), n_jobs=n_jobs,
                                               verbose=False)
    res = ulfit.adaptive_fit(batch, lo, hi, ctx.lambda_obs, ctx.lambda_bkg, cl=cfg.headline_cl,
                             n_scout=int(cfg.mc["n_scout"]), n_refine=int(cfg.mc["n_refine"]),
                             max_sims=int(cfg.mc["max_sims"]), precision=float(cfg.mc["precision"]),
                             design_seed=int(cfg.mc["seed"]), label=cfg.solve_for, verbose=verbose)
    return {"ul": {cfg.headline_cl: float(res.x_ul)}, "ul_lo_1sigma": float(res.x_ul_lo_1sigma),
            "ul_hi_1sigma": float(res.x_ul_hi_1sigma), "ceiling": float(res.ceiling),
            "ceiling_err": float(res.ceiling_err), "converged": bool(res.converged),
            "n_sims": int(res.n_sim_total), "fit": res.to_dict()}


# --- limit method and full-MC spot checks --------------------------------------------------------

def limit_slope(curve_x, curve_P, ul) -> np.ndarray:
    """dP/dlog10 x of fast curves at their limits (np.gradient on the curve grid, interpolated in
    log10 x). curve_x: (n_x,); curve_P: (..., n_x); ul: (...) (NaN where no limit).
    -> (...) per dex, NaN where ul is NaN."""
    lx = np.log10(np.asarray(curve_x, float))
    P = np.asarray(curve_P, float)
    ul = np.asarray(ul, float)
    out = np.full(ul.shape, np.nan)
    for idx in np.ndindex(ul.shape):
        if np.isfinite(ul[idx]) and np.all(np.isfinite(P[idx])):
            out[idx] = float(np.interp(np.log10(ul[idx]), lx, np.gradient(P[idx], lx)))
    return out


def limit_method(result: dict, steep_slope: float | None = None) -> np.ndarray:
    """Which full-MC check a fast solve result supports, per column: "probit" where the slope at
    the headline limit is >= steep_slope (default result mc.steep_slope; ulfit.adaptive_fit
    resolves the transition), "spot" where it is flatter (spot_check at the fast limit), "none"
    where there is no limit. -> (grid) array of str."""
    s = float(result["mc"]["steep_slope"] if steep_slope is None else steep_slope)
    slope = np.asarray(result["slope"], float)
    return np.where(~np.isfinite(slope), "none", np.where(slope >= s, "probit", "spot"))


def spot_strength(x) -> float:
    """The fast limit rounded to 3 significant digits (stable cache key; <= 0.002 dex)."""
    return float(f"{float(x):.3g}")


def spot_check(cfg: Config, ctx: Context, fast: dict, points_sel=None, n: int | None = None,
               n_jobs: int = 1, verbose: bool = False) -> dict:
    """Full-MC check of the fast headline limit, per column: n (default mc.n_spot) realisations
    (realisations.run_fields, base seed mc.seed + SPOT_SEED_OFFSET) at x = spot_strength(fast
    ul), one cache entry per column ("scan_point", kind "spot").

    fast: run_solve(method="fast") of the same cfg and ctx. points_sel: columns to compute
    (default: every column with a limit); others are read from the cache, else NaN.
    -> dict x, frac (fraction with Lambda > constrained Lambda*), err (binomial,
    sqrt(max(f(1-f), 1/n)/n)), pull = (frac - cl) / err, slope (fast, per dex), shift_dex =
    (cl - frac) / slope (how far the limit would move if the full curve sat at frac; > 0: up),
    frac_unc (fraction with Lambda > Lambda_obs), P_unc_fast (fast unconstrained P at x,
    interpolated on the fast curve), n, done, cl (grid shape each, cl scalar)."""
    if cfg.solve_for is None:
        raise ValueError("spot_check needs solve_for in the config")
    cl = cfg.headline_cl
    n = int(cfg.mc["n_spot"] if n is None else n)
    pts = points(cfg)
    gshape = tuple(a.values.size for a in cfg.grid_axes) or (1,)
    ul = np.asarray(fast["ul"][cl], float).ravel()
    has = np.flatnonzero(np.isfinite(ul))
    todo = set(has.tolist() if points_sel is None else _select(pts, points_sel).tolist())
    seed = int(cfg.mc["seed"]) + SPOT_SEED_OFFSET
    rows = []
    for i, pt in enumerate(pts):
        if not np.isfinite(ul[i]):
            rows.append(None)
            continue
        x = spot_strength(ul[i])
        params = _point_key(cfg, ctx, "spot", "full", pt)
        params.update(strength=x, n_spot=n, seed=seed)
        row = _lookup(params)
        if row is None and i in todo:
            inj = injector_for(cfg, ctx, pt)

            def compute():
                mc = realisations.run_fields(ctx.fields, inj, np.full(n, x), seed, n_jobs=n_jobs,
                                             verbose=verbose)
                lam = np.asarray(mc["lambda"], float)
                return {"x": x, "n": int(np.isfinite(lam).sum()),
                        "k": int(np.sum(lam > lambda_star(ctx, "constrained"))),
                        "k_unc": int(np.sum(lam > lambda_star(ctx, "unconstrained")))}

            row = cache.cached("scan_point", params, compute, verbose=verbose)
        rows.append(row)

    def arr(f):
        return np.array([np.nan if r is None else f(r) for r in rows], float).reshape(gshape)

    nn = arr(lambda r: r["n"])
    frac = arr(lambda r: r["k"] / r["n"])
    frac_unc = arr(lambda r: r["k_unc"] / r["n"])
    err = np.sqrt(np.maximum(frac * (1 - frac), 1.0 / nn) / nn)
    slope = np.asarray(fast["slope"], float).reshape(gshape)
    xs = arr(lambda r: r["x"])
    lx = np.log10(np.asarray(fast["curve_x"], float))
    cu = np.asarray(fast["curve_P_unc"], float).reshape(gshape + (lx.size,))
    p_unc = np.full(gshape, np.nan)
    for idx in np.ndindex(gshape):
        if np.isfinite(xs[idx]):
            p_unc[idx] = float(np.interp(np.log10(xs[idx]), lx, cu[idx]))
    return {"cl": cl, "x": xs, "n": nn, "frac": frac, "err": err, "pull": (frac - cl) / err,
            "slope": slope, "shift_dex": (cl - frac) / slope, "frac_unc": frac_unc,
            "P_unc_fast": p_unc, "done": np.isfinite(frac), "seed": seed}


# --- exclusion, contours, results ----------------------------------------------------------------

def exclusion(result: dict, cl: float | None = None, threshold: str = "constrained") -> dict:
    """Classify grid points at `cl` (default the headline CL).

    threshold: "constrained" (the quoted result, Lambda* of ulfit.target_lambda) or
    "unconstrained" (Lambda* = Lambda_obs; fast results only, keys *_unc).
    Grid result: excluded = P >= cl; interval lo..hi (full: Clopper-Pearson 95%; fast: P +- 2 err);
    robust = lo >= cl, uncertain = lo < cl <= hi, allowed = hi < cl. Solve result: the limit
    ul[cl] per column (excluded above it); robust / uncertain need the full fit (1 sigma band).
    -> dict excluded, robust, uncertain, allowed (bool, grid shape) or ul, lo, hi; cl, region_prob,
    threshold."""
    if threshold not in THRESHOLDS:
        raise ValueError(f"threshold must be one of {THRESHOLDS}")
    sfx = "" if threshold == "constrained" else "_unc"
    cl = float(result["headline_cl"] if cl is None else cl)
    base = {"cl": cl, "region_prob": result["region_prob"], "statement": result["statement"],
            "threshold": threshold}
    if "P" in result:
        if "P" + sfx not in result:
            raise KeyError(f"no {threshold} result (fast method only)")
        P = np.asarray(result["P" + sfx])
        if "lo" in result and not sfx:
            lo, hi = np.asarray(result["lo"]), np.asarray(result["hi"])
        else:
            lo, hi = P - 2 * np.asarray(result["err" + sfx]), P + 2 * np.asarray(result["err" + sfx])
        return {**base, "excluded": P >= cl, "robust": lo >= cl, "uncertain": (lo < cl) & (hi >= cl),
                "allowed": hi < cl, "lo": lo, "hi": hi}
    if "ul" + sfx not in result:
        raise KeyError(f"no {threshold} result (fast method only)")
    ul = result["ul" + sfx].get(cl)
    if ul is None:
        raise KeyError(f"no limit at cl={cl}; available {list(result['ul' + sfx])}")
    return {**base, "ul": ul, "lo": None if sfx else result.get("ul_lo_1sigma"),
            "hi": None if sfx else result.get("ul_hi_1sigma"), "ceiling": result["ceiling" + sfx]}


def contours(result: dict, level: float | None = None, key: str = "P") -> list[np.ndarray]:
    """Iso-lines of a 2D grid result at `level` (default the headline CL), in axis values
    (interpolated in log10 for log axes). key: "P" (constrained) or "P_unc" (Lambda* =
    Lambda_obs). Solve result with one grid axis: the limit curve [(x_k, ul_k)] (ul or ul_unc).
    -> list of (m, 2) arrays."""
    import contourpy

    level = float(result["headline_cl"] if level is None else level)
    if "P" not in result:
        x = np.asarray(result["values"][0])
        y = np.asarray(result["ul" if key == "P" else key.replace("P", "ul")][level])
        ok = np.isfinite(y)
        return [np.column_stack([x[ok], y[ok]])]
    if len(result["axes"]) != 2:
        raise ValueError("contours need a 2D grid")
    xv, yv = (np.asarray(v, float) for v in result["values"])
    lx, ly = _is_log(xv), _is_log(yv)
    X = np.log10(xv) if lx else xv
    Y = np.log10(yv) if ly else yv
    Z = np.asarray(result[key], float).T       # (ny, nx) with x = axis 0
    gen = contourpy.contour_generator(X, Y, np.ma.masked_invalid(Z))
    out = []
    for line in gen.lines(level):
        line = np.asarray(line, float)
        if lx:
            line[:, 0] = 10 ** line[:, 0]
        if ly:
            line[:, 1] = 10 ** line[:, 1]
        out.append(line)
    return out


def _is_log(v):
    v = np.asarray(v, float)
    if v.size < 3 or np.any(v <= 0):
        return False
    d = np.diff(np.log10(v))
    return bool(np.allclose(d, d[0], rtol=1e-6))


def result_dir(cfg: Config, case: str | None = None) -> Path:
    return paths.RESULTS / STUDY / (case or cfg.case) / cfg.name


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_result(result: dict, cfg: Config, kind: str) -> Path:
    """Write outputs/results/2_model_ul/<case>/<config>/<kind>_<method>.json. -> path."""
    folder = result_dir(cfg, result.get("case"))
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{kind}_{result['method']}.json"
    p.write_text(json.dumps(_plain(result), indent=1))
    return p
