import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).parent))
import toy  # noqa: E402

from uuls import lambda_stat, realisations as R, response  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    reduced = toy.toy_reduced()
    gw = toy.toy_gwmap(reduced.geom)
    field = SimpleNamespace(name="toy", reduced=reduced, gwmap=gw)
    inj = R.PWLInjector2D(gw, reduced=reduced)
    bkg = R.run(reduced, gw, inj, np.zeros(200), seed=1000, use_cache=False)["lambda"]
    obs = R.observed_lambda(reduced, gw)["lambda"]
    resp = response.build([field], lambda_obs=obs, lambda_bkg=bkg, use_cache=False)
    return field, inj, bkg, resp


def test_thresholds_are_minimal():
    rng = np.random.default_rng(0)
    mu = rng.uniform(0.5, 50, (6, 7))
    lp = rng.uniform(-20, -1, (6, 7))
    roi = np.ones_like(mu, bool)
    roi[0, 0] = False
    k = response.count_thresholds(mu, lp, roi, target=-4.0)
    assert k[0, 0] == response.K_NEVER
    kk = k[roi].astype(float)
    assert np.all(lambda_stat.signed_ts(kk, mu[roi]) + lp[roi] > -4.0)
    assert np.all((kk == 0) | (lambda_stat.signed_ts(kk - 1, mu[roi]) + lp[roi] <= -4.0))


def test_tail_is_poisson_sf():
    k = np.array([0, 1, 5, 30, response.K_NEVER])
    mean = np.array([2.0, 2.0, 3.5, 20.0, 5.0])
    assert np.allclose(response.tail(k, mean), [1.0, *poisson.sf(k[1:4] - 1, mean[1:4]), 0.0])


def test_expected_counts_match_gammapy_and_are_linear(setup):
    field, _, _, resp = setup
    ds = field.reduced.stacked
    coord = R.jitter_in_bin(field.gwmap.geom, 21, 18, np.random.default_rng(2))
    ds.models = R._sky_model(coord, R._pwl(1e-11, 2.0, 1.0))
    sig = ds.npred_signal().data * ds.mask_safe.data
    ds.models = None
    kern = lambda_stat.tophat_kernel(lambda_stat.correlation_radius_bins(ds.counts.geom, 0.1))
    ref = lambda_stat.correlated_background(sig, kern)
    s = response.expected_counts(resp, coord, response.pwl_spectra(resp, 1e-11)[0, 0])
    patch, y0, x0 = s.counts[0][0], s.iy0[0][0], s.ix0[0][0]
    m = patch.shape[0]
    assert abs(patch.max() / ref.max() - 1) < 0.05
    assert np.abs(patch - ref[y0:y0 + m, x0:x0 + m]).max() < 0.05 * ref.max()
    s2 = response.expected_counts(resp, coord, response.pwl_spectra(resp, 3e-11)[0, 0])
    assert np.allclose(s2.counts[0], 3 * s.counts[0], rtol=1e-6)


def test_tabulated_spectra_reproduce_power_law(setup):
    resp = setup[3]
    e = np.logspace(-2, 2.5, 200)
    tab = response.tabulated_spectra(resp, e, 1e-11 * e ** -2.0)
    assert np.allclose(tab, response.pwl_spectra(resp, 1e-11)[0, 0], rtol=0.01)


def test_p_det_limits(setup):
    field, inj, _, resp = setup
    coord = response.sample_positions(inj, 50, seed=3)
    s1 = response.unit_signal(resp, inj, coord)
    p = response.p_det_grid(resp, s1, [0.0, 1e-13, 1e-12, 1e-11, 1e-9])
    assert np.allclose(p[0], resp.p_bkg)
    assert np.all(np.diff(p, axis=0) >= -1e-12)
    assert np.all(p[-1] > 0.999)
    assert np.all(response.p_det(resp, s1.scaled(1e-12), "peak")
                  <= response.p_det(resp, s1.scaled(1e-12), "indep") + 1e-12)


def test_fast_agrees_with_full_on_toy(setup, tmp_path):
    field, inj, _, resp = setup
    x = [2e-12, 5e-12, 1.2e-11]
    v = response.validate(resp, [field], inj, x, n_per_strength=60, seed=7, n_positions=2000,
                          rules=("alpha",), cache_root=tmp_path, verbose=False)
    assert v["max_abs_dp"]["alpha"] < 0.15
    full = response.exceedance_curve(resp, inj, x, method="full", fields=[field], n_per_strength=60,
                                    seed=7, cache_root=tmp_path, verbose=False)
    assert np.allclose(full["frac"], v["full"]["frac"])          # same cached realisations
    with pytest.raises(ValueError):
        response.exceedance_curve(resp, inj, x, method="other")


def test_fast_upper_limit_reaches_cl(setup):
    field, inj, bkg, resp = setup
    out = response.upper_limit([field], inj, resp.lambda_obs, bkg, method="fast", resp=resp,
                               n_positions=2000, seed=4)
    assert np.isfinite(out["ul"]) and out["reached"]
    p = response.exceedance_curve(resp, inj, [out["ul"]], n_positions=2000, seed=4)["frac"][0]
    assert abs(p - 0.95) < 2e-3


def test_with_target_equals_a_build_at_that_threshold(setup):
    field, inj, bkg, resp = setup
    assert response.with_target(resp, resp.target, bkg) is resp
    t = float(np.quantile(bkg, 0.8))                 # above the median: build uses Lambda* = lambda_obs = t
    ref = response.build([field], lambda_obs=t, lambda_bkg=bkg, use_cache=False)
    new = response.with_target(resp, t, bkg)
    assert new.target == ref.target == t
    assert np.array_equal(new.fields[0].k, ref.fields[0].k)
    assert new.p_bkg == pytest.approx(ref.p_bkg) and new.alpha_bkg == pytest.approx(ref.alpha_bkg)
    s1 = response.unit_signal(resp, inj, response.sample_positions(inj, 40, seed=5))
    for x in (0.0, 3e-12, 1e-11):
        assert np.allclose(response.p_det(new, s1.scaled(x)), response.p_det(ref, s1.scaled(x)))
    low = response.with_target(resp, float(np.quantile(bkg, 0.2)), bkg)     # lower threshold: higher P
    assert np.all(response.p_det(low, s1.scaled(3e-12)) >= response.p_det(resp, s1.scaled(3e-12)) - 1e-12)
    assert resp.fields[0].k is not new.fields[0].k                         # the original is untouched
