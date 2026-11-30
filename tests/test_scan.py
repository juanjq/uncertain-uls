import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import toy  # noqa: E402

from uuls import lambda_stat, paths, realisations as R, scan, ulfit  # noqa: E402

CONFIGS = sorted((paths.REPO / "studies" / "2_model_ul" / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_shipped_configs_load(path):
    cfg = scan.load(path)
    assert cfg.headline_cl in cfg.cl
    assert len(scan.resolved_table(cfg)) > 0
    assert len(scan.points(cfg)) >= 1


def test_config_errors_listed_together():
    bad = {"model": "grb_afterglow", "case": "sim_wobble", "bogus": 1,
           "scan": {"L_TeV_11h": {"log": [1e40, 1e48], "unit": "erg/s"}, "theta_cc": {"log": [3, 30], "n": 4}},
           "solve_for": "E_gamma_iso",
           "priors": {"dlogLX": {"dist": "population"},
                      "beta2": {"dist": "normal", "mean": -1.45, "sigma": 0.48},
                      "Gamma_c": {"dist": "lognormal", "median": 200, "sigma_dex": 0.2, "source": "x"}},
           "fixed": {"beta2": -1.0}}
    with pytest.raises(scan.ConfigError) as e:
        scan.load(bad)
    msg = str(e.value)
    for text in ("unknown section 'bogus'", "others is required", "did you mean 'theta_c'",
                 "solve_for 'E_gamma_iso' must be a scan axis", "dlogLX: refused",
                 "priors.beta2: every non-population prior needs source", "beta2: in both priors and fixed",
                 "Gamma_c: prior range"):
        assert text in msg, text
    assert len(e.value.problems) >= 8


def test_config_units_and_grid():
    cfg = scan.load({"model": "grb_afterglow", "case": "sim_wobble", "others": "benchmark",
                     "scan": {"E_gamma_iso": {"log": [1e-3, 1e1], "n": 5, "unit": "1e52 erg"},
                              "theta_c": {"values": [3, 30]}}})
    assert np.allclose(cfg.axes[0].values, np.geomspace(1e49, 1e53, 5))
    pts = scan.points(cfg)
    assert len(pts) == 10 and pts[1] == {"E_gamma_iso": 1e49, "theta_c": 30.0}
    assert cfg.roles["L_TeV_11h"] == "derived" and cfg.roles["dlogLX"] == "benchmark"
    with pytest.raises(scan.ConfigError, match="strictly increasing"):
        scan.load({"model": "pwl", "case": "sim_wobble", "others": "benchmark", "solve_for": "L0",
                   "scan": {"L0": {"values": [3, 1]}}})


@pytest.fixture(scope="module")
def toy_ctx():
    reduced = toy.toy_reduced()
    gw = toy.toy_gwmap(reduced.geom)
    f = SimpleNamespace(name="toy", reduced=reduced, gwmap=gw)
    inj0 = R.PWLInjector2D(gw, reduced=reduced)
    bkg = R.run_fields([f], inj0, np.zeros(40), seed=5, use_cache=False)["lambda"]
    obs = R.observed_lambda(reduced, gw)["lambda"]
    return scan.Context(case="toy", fields=[f], lambda_obs=float(obs), lambda_bkg=bkg)


def test_pwl_through_scan_equals_direct(toy_ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CACHE", tmp_path)
    budget = {"n_scout": 40, "n_refine": 40, "max_sims": 120, "precision": 0.5}
    cfg = scan.load({"model": "pwl", "case": "toy", "others": "benchmark", "solve_for": "L0",
                     "scan": {"L0": {"log": [1e42, 1e47]}}, "fixed": {"index": 2.0},
                     "settings": {"sky_distance": "skymap"},
                     "mc": {"method": "full", "seed": 11, **budget}})
    res = scan.run_solve(cfg, toy_ctx, method="full")
    ctx = toy_ctx
    f = ctx.fields[0]
    roi = lambda_stat.roi(f.gwmap.mask, f.reduced.stacked, "observed")
    inj = R.PWLInjector3D(f.gwmap, band_TeV=(0.6, 20.0), index=2.0, support=roi)
    batch = R.batch_function_fields([f], inj, 11, use_cache=False)
    ref = ulfit.adaptive_fit(batch, 1e42, 1e47, ctx.lambda_obs, ctx.lambda_bkg, cl=0.9, design_seed=11,
                             verbose=False, **budget)
    assert res["ul"][0.9].shape == (1,)
    assert res["ul"][0.9][0] == pytest.approx(ref.x_ul, rel=1e-12)
    assert res["region_prob"] == pytest.approx(float(np.sum(f.gwmap.prob[roi])))
    ex = scan.exclusion(res)
    assert ex["cl"] == 0.9 and "observed region" in ex["statement"]


def test_limit_slope_and_method():
    from scipy.stats import norm

    x = np.logspace(40, 50, 101)
    steep = 0.5 + 0.5 * norm.cdf((np.log10(x) - 45) / 0.2)
    flat = 0.5 + 0.5 * norm.cdf((np.log10(x) - 45) / 3.0)
    ul = np.array([10 ** (45 + 0.2 * norm.ppf(0.8)), 10 ** (45 + 3.0 * norm.ppf(0.8)), np.nan])
    s = scan.limit_slope(x, np.stack([steep, flat, flat]), ul)
    expect = 0.5 * norm.pdf(norm.ppf(0.8)) / np.array([0.2, 3.0])
    assert np.allclose(s[:2], expect, rtol=0.05) and np.isnan(s[2])
    m = scan.limit_method({"slope": s, "mc": {"steep_slope": 0.3}})
    assert m.tolist() == ["probit", "spot", "none"]
    assert scan.spot_strength(1.23456e45) == 1.23e45


@pytest.fixture(scope="module")
def toy_ctx_constrained():
    """Toy context with Lambda_obs below every background value: Lambda* = background median."""
    from uuls import response

    reduced = toy.toy_reduced()
    gw = toy.toy_gwmap(reduced.geom)
    f = SimpleNamespace(name="toy", reduced=reduced, gwmap=gw)
    inj0 = R.PWLInjector2D(gw, reduced=reduced)
    bkg = R.run_fields([f], inj0, np.zeros(60), seed=5, use_cache=False)["lambda"]
    obs = float(np.quantile(bkg, 0.25))
    resp = response.build([f], lambda_obs=obs, lambda_bkg=bkg, use_cache=False)
    return scan.Context(case="toy", fields=[f], lambda_obs=obs, lambda_bkg=bkg, resp=resp)


def test_fast_solve_constrained_and_unconstrained(toy_ctx_constrained, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CACHE", tmp_path)
    ctx = toy_ctx_constrained
    assert scan.is_power_constrained(ctx) and ctx.target == pytest.approx(np.median(ctx.lambda_bkg))
    cfg = scan.load({"model": "pwl", "case": "toy", "others": "benchmark", "solve_for": "L0",
                     "scan": {"L0": {"log": [1e40, 1e50], "n": 6}}, "fixed": {"index": 2.0},
                     "settings": {"sky_distance": "skymap"},
                     "mc": {"method": "fast", "seed": 11, "n_per_point": 300, "n_grid_fast": 41,
                            "cl": [0.9], "n_spot": 20}})
    res = scan.run_solve(cfg, ctx, method="fast")
    assert res["power_constrained"] and res["p_bkg_unc"] > res["p_bkg"]
    assert res["curve_P"][0, 0] == pytest.approx(res["p_bkg"], abs=1e-3)
    assert res["curve_P_unc"][0, 0] == pytest.approx(res["p_bkg_unc"], abs=1e-3)
    assert np.all(res["curve_P_unc"] >= res["curve_P"] - 1e-12)
    ul, ulu = res["ul"][0.9][0], res["ul_unc"][0.9][0]
    assert np.isfinite(ul) and ulu <= ul
    assert scan.exclusion(res, threshold="unconstrained")["ul"][0] == ulu
    grid = scan.run_grid(cfg, ctx, method="fast")
    assert np.all(grid["P_unc"] >= grid["P"] - 1e-12) and grid["done_unc"].all()
    again = scan.run_solve(cfg, ctx, method="fast", points_sel=[])     # everything from the cache
    assert again["ul_unc"][0.9][0] == ulu
    spot = scan.spot_check(cfg, ctx, res)
    assert spot["done"].all() and spot["n"][0] == 20 and spot["x"][0] == scan.spot_strength(ul)
    assert spot["frac_unc"][0] >= spot["frac"][0]
    assert scan.spot_check(cfg, ctx, res, points_sel=[])["frac"][0] == spot["frac"][0]
