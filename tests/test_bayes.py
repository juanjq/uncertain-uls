"""Tests of uuls.bayes (docs/design/study3.md Sec. 9, items 1-6) on synthetic grids and on tests/toy.py."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import gammainccinv

sys.path.insert(0, str(Path(__file__).parent))
import toy  # noqa: E402

from uuls import bayes, paths, priors as P, realisations as R, response, scan  # noqa: E402


# --- synthetic grids: cell volumes, prior-only recovery, classical agreement ---------------------------------

def fake_lik(axes, L=None, option="A", region_prob=0.7, q=None):
    """A Likelihood dict on `axes` = [(name, values, spacing)] with L = 1 (prior only) or the given grid."""
    shape = tuple(len(a[1]) for a in axes)
    return {"axes": [a[0] for a in axes], "values": [np.asarray(a[1], float) for a in axes],
            "spacing": [a[2] for a in axes], "L": np.ones(shape) if L is None else L, "L0": 1.0,
            "option": option, "region_prob": region_prob, "headline_cl": 0.9, "q": q}


PRIORS = {
    "L": P.LogUniform(1e40, 1e52, source="t"),
    "tc": P.Uniform(3.0, 30.0, source="t"),
}


@pytest.mark.parametrize("n_L, n_tc", [(101, 10), (37, 28)])
def test_prior_only_recovers_the_prior(n_L, n_tc):
    """With L = 1 the posterior is the prior on every axis (log and linear): the CDF at every cell edge equals the
    prior CDF, so the cell volumes are right."""
    axes = [("L", np.geomspace(1e40, 1e52, n_L), "log"), ("tc", np.geomspace(3, 30, n_tc), "log")]
    post = bayes.posterior(fake_lik(axes), PRIORS)
    assert post["mass"].sum() == pytest.approx(1.0)
    for name, edges in zip(("L", "tc"), post["edges"]):
        m = bayes.marginal(post, name)
        assert np.allclose(m["cdf"], PRIORS[name].cdf(edges), atol=1e-12)
        assert np.allclose(bayes.marginal_prior(post, name)["cdf"], m["cdf"])
    # equal-tailed quantiles: exact for the log-uniform prior in its own (log) coordinate
    q = bayes.quantiles(bayes.marginal(post, "L"), [0.1, 0.5, 0.9])
    assert np.allclose(np.log10(q), [40.0 + 1.2, 46.0, 40.0 + 10.8], atol=1e-9)
    # a linear axis with a uniform prior: uniform density in theta_c
    axes_lin = [("tc", np.linspace(3, 30, 55), "lin")]
    p1 = bayes.posterior(fake_lik(axes_lin), PRIORS)
    m = bayes.marginal(p1, "tc")
    assert np.allclose(bayes.quantiles(m, [0.25, 0.9]), [3 + 0.25 * 27, 3 + 0.9 * 27], atol=1e-9)
    assert np.allclose(m["density"], 1.0 / 27.0)


def test_cell_volumes_log_axis_proportional_to_x():
    """On a log axis the cell of node x has extent proportional to x; a prior uniform in x gets weights proportional to it."""
    x = np.geomspace(1.0, 10.0, 12)
    e = bayes.axis_edges(x, "log")
    assert np.allclose(np.diff(e) / x, np.diff(e)[0] / x[0])
    w = bayes.axis_weights(x, "log", P.Uniform(1.0, 10.0, source="t"))
    assert w.sum() == pytest.approx(1.0) and np.allclose(w, np.diff(np.clip(e, 1.0, 10.0)) / 9.0)
    # a prior narrower than the grid zeroes the cells outside it and the grid cells beyond are clipped
    w2 = bayes.axis_weights(x, "log", P.LogUniform(2.0, 5.0, source="t"))
    assert w2.sum() == pytest.approx(1.0) and w2[0] == 0.0 and w2[-1] == 0.0
    # a prior wider than the grid is refused unless truncated
    axes = [("L", x, "log")]
    with pytest.raises(ValueError, match="beyond the grid"):
        bayes.posterior(fake_lik(axes), {"L": P.LogUniform(0.1, 100.0, source="t")})
    post = bayes.posterior(fake_lik(axes), {"L": P.LogUniform(0.1, 100.0, source="t")}, truncate=True)
    assert post["mass"].sum() == pytest.approx(1.0)


def test_draw_weights_uniform_without_signal():
    n = 50
    q = np.ones((4, 3, n), np.float16)
    lik = fake_lik([("L", np.geomspace(1, 10, 4), "log"), ("tc", np.linspace(3, 30, 3), "lin")], q=q)
    post = bayes.posterior(lik, {"L": P.LogUniform(1, 10, source="t"), "tc": P.Uniform(3, 30, source="t")})
    w = bayes.draw_weights(lik, post["prior_mass"])
    assert np.allclose(w, 1.0 / n)


def test_classical_agreement_zero_background_toy():
    """Zero background, threshold k = 1: P_det = 1 - exp(-s), L = exp(-s). With a uniform prior the Bayesian 90% upper
    limit is the classical (Helene, n = 0) one, s = ln 10 (up to the prior truncation at s_max: exact value
    -ln(1 - 0.9 (1 - exp(-s_max))))."""
    s = np.linspace(0.0, 20.0, 4001)
    lik = fake_lik([("s", s, "lin")], L=np.exp(-s))
    post = bayes.posterior(lik, {"s": P.Uniform(0.0, 20.0, source="t")})
    ul = bayes.credible_upper(bayes.marginal(post, "s"), 0.9)
    assert ul == pytest.approx(-np.log(1 - 0.9 * (1 - np.exp(-20.0))), rel=2e-4)
    assert ul == pytest.approx(np.log(10.0), rel=1e-3)
    assert ul == pytest.approx(float(gammainccinv(1, 0.1)), rel=1e-3)        # the count_ul of n = 0, mu = 0
    assert response.count_ul(0, 0.0, 0.9) == pytest.approx(np.log(10.0))
    # with the per-draw route: every draw has the same L, so the draw weights are uniform and L is the mean
    q = np.exp(-s)[:, None] * np.ones((1, 5))
    lik["q"] = q.astype(np.float16)
    assert np.allclose(bayes.draw_weights(lik, post["prior_mass"]), 0.2)


def test_hpd_levels_and_marginals_of_a_gaussian():
    x = np.linspace(-6, 6, 241)
    y = np.linspace(-6, 6, 241)
    L = np.exp(-0.5 * (x[:, None] ** 2 + y[None, :] ** 2))
    lik = fake_lik([("x", x, "lin"), ("y", y, "lin")], L=L)
    pri = {"x": P.Uniform(-6, 6, source="t"), "y": P.Uniform(-6, 6, source="t")}
    post = bayes.posterior(lik, pri)
    reg = bayes.hpd(post, [0.5, 0.9, 0.95])
    assert reg[0.9]["mass"] >= 0.9 and reg[0.9]["mass"] < 0.91
    # area of the 90% region of a unit 2D Gaussian: pi r^2, r^2 = -2 ln(0.1)
    assert reg[0.9]["volume"] == pytest.approx(np.pi * -2 * np.log(0.1), rel=0.03)
    assert reg[0.5]["mask"].sum() < reg[0.9]["mask"].sum() < reg[0.95]["mask"].sum()
    assert np.all(reg[0.5]["mask"] <= reg[0.9]["mask"])
    m = bayes.marginal(post, "x")
    assert bayes.credible_interval(m, 0.6827) == pytest.approx((-1.0, 1.0), abs=0.02)
    assert bayes.credible_upper(m, 0.5) == pytest.approx(0.0, abs=1e-6)


def test_mixture_and_region_posterior():
    axes = [("L", np.geomspace(1e40, 1e52, 25), "log")]
    pri = {"L": P.LogUniform(1e40, 1e52, source="t")}
    L = 1.0 / (1.0 + (np.geomspace(1e40, 1e52, 25) / 1e47) ** 2)
    assert np.array_equal(bayes.mixture(L, 1.0), L)
    assert np.allclose(bayes.mixture(L, 0.686), 0.686 * L + 0.314)
    assert bayes.region_posterior(fake_lik(axes, region_prob=0.686), pri) == pytest.approx(0.686)
    assert bayes.region_posterior(fake_lik(axes, L=L, region_prob=1.0), pri) == pytest.approx(1.0)
    p = bayes.region_posterior(fake_lik(axes, L=L, region_prob=0.686), pri)
    assert 0.0 < p < 0.686      # a non-detection in R makes "the source was in R" less likely than its prior P_R
    # the likelihood floor 1 - P_R caps how much a point can be disfavoured
    assert bayes.mixture(0.0, 0.686) == pytest.approx(0.314)


def test_prior_edge_table_and_quantiles_move_with_the_edges():
    L = np.geomspace(1e38, 1e54, 161)
    lik = fake_lik([("L", L, "log")], L=np.full(L.size, 0.5))       # saturated likelihood: the upper edge sets the limit
    tab = bayes.prior_edge_table(lik, {"L": P.LogUniform(1e40, 1e52, source="t")}, "L", [1e38, 1e40], [1e50, 1e52, 1e54])
    q = np.asarray(tab["q0.9"]).reshape(2, 3)
    assert np.allclose(np.log10(q[1]), [40 + 0.9 * 10, 40 + 0.9 * 12, 40 + 0.9 * 14], atol=1e-6)
    assert np.allclose(np.log10(q[0]), [38 + 0.9 * 12, 38 + 0.9 * 14, 38 + 0.9 * 16], atol=1e-6)


def test_config_errors_listed_together():
    bad = {"model": "pwl", "case": "toy", "others": "benchmark", "solve_for": "L0",
           "scan": {"L0": {"log": [1e40, 1e50], "n": 5}}, "fixed": {"index": 2.0},
           "bayes": {"likelihood": "Z", "bogus": 1, "outcome": "detected",
                     "priors": {"L0": {"dist": "loguniform", "min": 1e40, "max": 1e50}, "x": 1}}}
    with pytest.raises(bayes.ConfigError) as e:
        bayes.load(bad)
    msg = str(e.value)
    for text in ("bayes.bogus: unknown", "bayes.likelihood must be one of", "only 'not_detected'",
                 "bayes.priors.L0: every prior needs source", "bayes.priors.x: not a scan axis"):
        assert text in msg, text
    with pytest.raises(bayes.ConfigError, match="`bayes:` section is required"):
        bayes.load({k: v for k, v in bad.items() if k != "bayes"})


def test_shipped_configs_load():
    for p in sorted((paths.REPO / "studies" / "3_bayesian" / "configs").glob("*.yaml")):
        b = bayes.load(p)
        assert set(b.priors) == set(b.axes) and b.option in bayes.OPTIONS
        for v in b.variants.values():
            assert set(v) == set(b.axes)


# --- the toy engine: identity with study 2, top-hat analytic limit, reweighting -------------------------------

@pytest.fixture(scope="module")
def toy_ctx():
    """Toy field with a power-constrained Lambda* (Lambda_obs below the background median), a fast response and a
    PE sample inside the region."""
    reduced = toy.toy_reduced()
    gw = toy.toy_gwmap(reduced.geom)
    f = SimpleNamespace(name="toy", reduced=reduced, gwmap=gw)
    inj0 = R.PWLInjector2D(gw, reduced=reduced)
    bkg = R.run_fields([f], inj0, np.zeros(60), seed=5, use_cache=False)["lambda"]
    obs = float(np.quantile(bkg, 0.25))
    resp = response.build([f], lambda_obs=obs, lambda_bkg=bkg, use_cache=False)
    rng = np.random.default_rng(3)
    n = 300
    pe = {"ra": 150.15 + rng.normal(0, 0.1, n), "dec": 29.9 + rng.normal(0, 0.1, n),
          "luminosity_distance": rng.uniform(100, 400, n), "theta_v": rng.uniform(0, 40, n)}
    return scan.Context(case="toy", fields=[f], lambda_obs=obs, lambda_bkg=bkg, resp=resp, pe=pe)


def toy_cfg(**over):
    raw = {"model": "grb_apparent", "structure": "tophat", "case": "toy", "others": "benchmark",
           "scan": {"L_TeV_11h": {"log": [1e42, 1e48], "n": 4}, "theta_c": {"lin": [5.0, 35.0], "n": 4}},
           "solve_for": "L_TeV_11h",
           "settings": {"sky_distance": "pe"}, "mc": {"method": "fast", "seed": 11, "n_per_point": 250, "cl": [0.9]},
           "bayes": {"likelihood": "A", "unconstrained": True,
                     "priors": {"L_TeV_11h": {"dist": "loguniform", "min": 1e42, "max": 1e48, "source": "test"},
                                "theta_c": {"dist": "uniform", "min": 5.0, "max": 35.0, "source": "test"}}}}
    raw.update(over)
    return raw


def test_identity_with_study2(toy_ctx, tmp_path, monkeypatch):
    """Option A reproduces scan.run_grid bit for bit: the bayes pass, the entries it writes for run_grid and an
    independent run_grid in another cache give the same P; L = 1 - P exactly; the unconstrained map is A_prime."""
    bcfg = bayes.load(toy_cfg())
    assert scan.is_power_constrained(toy_ctx)
    monkeypatch.setattr(paths, "CACHE", tmp_path / "a")
    lik = bayes.likelihood(bcfg, toy_ctx)
    shared = scan.run_grid(bcfg.scan, toy_ctx, method="fast")          # read back from the entries the bayes pass wrote
    monkeypatch.setattr(paths, "CACHE", tmp_path / "b")
    ref = scan.run_grid(bcfg.scan, toy_ctx, method="fast")             # computed from scratch by study 2's own loop
    assert np.array_equal(shared["P"], ref["P"]) and np.array_equal(shared["P_unc"], ref["P_unc"])
    assert np.array_equal(shared["P_theta_v"], ref["P_theta_v"], equal_nan=True)
    assert np.array_equal(lik["L"], 1.0 - ref["P"])
    assert np.array_equal(lik["L_unc"], 1.0 - ref["P_unc"])
    assert np.allclose(lik["L_theta_v"], 1.0 - ref["P_theta_v"], rtol=0, atol=1e-14, equal_nan=True)   # mean of 1 - p per bin
    assert np.allclose(lik["err"], ref["err"], rtol=1e-12)
    via = bayes.likelihood_from_scan(bcfg, toy_ctx)
    assert np.array_equal(via["L"], lik["L"]) and via["region_prob"] == lik["region_prob"]
    assert np.array_equal(bayes.likelihood_from_scan(bcfg, toy_ctx, "A_prime")["L"], lik["L_unc"])
    # the mean of the per-draw likelihood is L (float16 storage: relative 5e-4 per draw, averaged out)
    assert np.allclose(lik["q"].astype(float).mean(axis=-1), lik["L"], atol=2e-3)
    # the floor: L(no signal) = 1 - P_bkg, reached at the smallest strength
    assert lik["L0"] == pytest.approx(1 - lik["p_bkg"]) and np.all(lik["L"] <= lik["L0"] + 1e-12)
    # a second call computes nothing (cache) and returns the same numbers
    again = bayes.likelihood(bcfg, toy_ctx)
    assert np.array_equal(again["L"], lik["L"]) and again["timing_s"] < lik["timing_s"]


def test_tophat_analytic_limit(toy_ctx, tmp_path, monkeypatch):
    """L -> infinity: a top-hat jet is detected when theta_v <= theta_c and invisible beyond, so
    L(theta_c) -> (1 - P_bkg)(1 - F(theta_c)) with F the CDF of the draws' theta_v (Ronchini Eqs. 25-27), and the
    posterior weights of the draws are p_GW(theta_v) x Theta(theta_v - theta_c)."""
    monkeypatch.setattr(paths, "CACHE", tmp_path)
    raw = toy_cfg()
    raw["scan"]["L_TeV_11h"] = {"log": [1e42, 1e60], "n": 4}
    raw["bayes"]["priors"]["L_TeV_11h"] = {"dist": "loguniform", "min": 1e42, "max": 1e60, "source": "test"}
    bcfg = bayes.load(raw)
    lik = bayes.likelihood(bcfg, toy_ctx)
    tv = lik["draws"]["theta_v"]
    tc = lik["values"][1]
    top = lik["L"][-1]                                       # strength 1e60
    expect = (1.0 - lik["p_bkg"]) * np.array([np.mean(tv > c) for c in tc])
    assert np.allclose(top, expect, atol=1e-9)
    # posterior weights of the draws at that strength: zero where the source is on, the PE weight elsewhere
    q = lik["q"][-1].astype(float)                           # (n_theta_c, n)
    for j, c in enumerate(tc):
        on = tv <= c
        assert np.all(q[j][on] < 1e-3)
        assert np.allclose(q[j][~on], 1.0 - lik["p_bkg"], atol=1e-3)


def test_reweighting_equals_study2_theta_v(toy_ctx, tmp_path, monkeypatch):
    """With the prior concentrated in one cell, the weighted theta_v histogram is the histogram of the draws times
    (1 - P_theta_v) of study 2, normalised."""
    monkeypatch.setattr(paths, "CACHE", tmp_path)
    bcfg = bayes.load(toy_cfg())
    lik = bayes.likelihood(bcfg, toy_ctx)
    k, j = 2, 1                                              # cell (L index 2, theta_c index 1)
    e = [bayes.axis_edges(v, s) for v, s in zip(lik["values"], lik["spacing"])]
    narrow = {"L_TeV_11h": P.LogUniform(*(np.exp(np.log(lik["values"][0][k]) + np.array([-0.05, 0.05]))), source="t"),
              "theta_c": P.Uniform(lik["values"][1][j] - 0.1, lik["values"][1][j] + 0.1, source="t")}
    post = bayes.posterior(lik, narrow, truncate=True)
    assert post["prior_mass"][k, j] == pytest.approx(1.0)
    W = bayes.draw_weights(lik, post["prior_mass"])
    edges = lik["theta_v_edges"]
    n_b = np.histogram(lik["draws"]["theta_v"], edges)[0]
    got = np.histogram(lik["draws"]["theta_v"], edges, weights=W)[0]
    q_bin = lik["L_theta_v"][k, j]                           # = 1 - P_theta_v of study 2
    want = np.where(n_b > 0, q_bin * n_b, 0.0)
    want = want / want.sum()
    assert np.allclose(got, want, atol=5e-3)


def test_options_b_c_d(toy_ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CACHE", tmp_path)
    base = toy_cfg(scan={"L_TeV_11h": {"log": [1e40, 1e50], "n": 6}}, solve_for="L_TeV_11h",
                   fixed={"theta_c": 40.0})
    base["bayes"] = {"likelihood": "A", "priors": {"L_TeV_11h": {"dist": "loguniform", "min": 1e40, "max": 1e50,
                                                                 "source": "test"}}}
    A = bayes.likelihood(bayes.load(base), toy_ctx)
    rawb = dict(base); rawb["bayes"] = {**base["bayes"], "likelihood": "B", "threshold": {"sigma": 2.0}}
    B = bayes.likelihood(bayes.load(rawb), toy_ctx)
    # a higher threshold detects less: L_B >= L_A and the floor 1 - P_bkg(thr) is larger
    assert np.all(B["L"] >= A["L"] - 1e-12) and B["L0"] > A["L0"]
    rawc = dict(base); rawc["bayes"] = {**base["bayes"], "likelihood": "C"}
    C = bayes.likelihood(bayes.load(rawc), toy_ctx)
    rawd = dict(base); rawd["bayes"] = {**base["bayes"], "likelihood": "D"}
    D = bayes.likelihood(bayes.load(rawd), toy_ctx)
    # the toy data are all zeros (n_b = 0 below mu_b = 3.9): the classical limit is 0 and C excludes every source with s > 0
    # (the step of main.tex `like` at an under-fluctuation); with n_b = 4 near mu_b the limit is 5 counts and L(C) -> 1
    assert np.all(C["L"] == 0.0)
    try:
        toy_ctx._models["n_obs"] = [np.full(fr.mu.shape, 4.0, np.float32) for fr in toy_ctx.resp.fields]
        monkeypatch.setattr(paths, "CACHE", tmp_path / "n4")
        C = bayes.likelihood(bayes.load(rawc), toy_ctx)
        D = bayes.likelihood(bayes.load(rawd), toy_ctx)
    finally:
        toy_ctx._models.pop("n_obs", None)
    assert np.all((C["L"] >= 0) & (C["L"] <= 1)) and C["L"][0] == pytest.approx(1.0)
    assert np.all(np.diff(C["L"]) <= 1e-12) and C["L"][-1] == 0.0      # more signal never raises the step likelihood
    assert D["L"][0] > 0.9 and np.all(D["L"] >= 0) and D["L"][-1] < 1e-3
    # the unit pieces
    n = np.array([0.0, 3.0, 10.0])
    mu = np.array([0.0, 1.5, 4.0])
    ul = response.count_ul(n, mu, 0.95)
    from scipy.stats import poisson
    for ni, mi, ui in zip(n, mu, ul):
        assert poisson.cdf(ni, mi + ui) == pytest.approx(0.05, rel=1e-6) or ui == 0.0


def test_threshold_for_sigma_empirical_and_analytic(toy_ctx):
    thr2, pb2, src2 = bayes.threshold_for_sigma(toy_ctx, 0.5)
    assert src2 == "empirical" and pb2 == pytest.approx(0.3085, abs=0.06) and thr2 >= toy_ctx.target
    thr5, pb5, src5 = bayes.threshold_for_sigma(toy_ctx, 5.0)
    assert src5 == "analytic" and thr5 > thr2 and 0 < pb5 < 1e-3
    # exact at the build target
    assert response.background_tail(toy_ctx.resp, toy_ctx.target) == pytest.approx(toy_ctx.resp.p_bkg, rel=1e-6)
