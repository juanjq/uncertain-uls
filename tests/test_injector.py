import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import toy  # noqa: E402

from uuls import priors as P, realisations as R  # noqa: E402
from uuls.grbmodel import apparent, recipe  # noqa: E402
from uuls.grbmodel.injector import GRBInjector  # noqa: E402


@pytest.fixture(scope="module")
def reduced():
    return toy.toy_reduced()


def _pe(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return {"ra": 150 + rng.normal(0, 0.1, n), "dec": 30 + rng.normal(0, 0.1, n),
            "luminosity_distance": rng.uniform(100, 400, n), "theta_v": rng.uniform(0, 40, n)}


def _priors():
    return {"p": P.Normal(2.2, 0.1, source="t"), "beta2": P.Normal(-1.45, 0.48, min=-3, max=-0.5, source="t")}


def _inj(reduced, kind="gaussian", strength_param=None, priors=None, point=None):
    point = point or {"theta_c": 10.0, "L_TeV_11h": 1e45}
    if strength_param == "L_TeV_11h":
        point = {k: v for k, v in point.items() if k != "L_TeV_11h"}
    return GRBInjector(apparent.Apparent(kind), point, priors or _priors(), _pe(), reduced.run_gti_s,
                       [0, 1], np.geomspace(0.3, 40, 30), strength_param=strength_param)


def test_apparent_profiles():
    f = apparent.angular_profile
    assert f(9.9, 10, "tophat") == 1 and f(10.1, 10, "tophat") == 0
    assert np.isclose(f(10, 10, "gaussian"), np.exp(-0.5))
    assert np.isclose(f(10, 10, "powerlaw", s=4), 0.5)
    m = apparent.Apparent("gaussian")
    r = m.anchor_ratio([0.0, 10.0], [recipe.T_ANCHOR_S, 4 * recipe.T_ANCHOR_S], {"theta_c": 10.0, "beta2": -1.0})
    assert np.allclose(r, [[1, 0.25], [np.exp(-0.5), 0.25 * np.exp(-0.5)]])


def test_draws_match_realisations(reduced):
    inj = _inj(reduced)
    d = inj.draws(5, seed=7)
    for i in range(5):
        one = inj(np.random.default_rng([7, i]), 1.0)
        assert one.params["pe_index"] == d["pe_index"][i]
        assert np.isclose(one.params["beta2"], d["beta2"][i]) and np.isclose(one.params["p"], d["p"][i])
        assert np.isclose(one.params["theta_v"], d["theta_v"][i])


def test_priors_sorted_order(reduced):
    a = _inj(reduced, priors=_priors())
    b = _inj(reduced, priors=dict(reversed(list(_priors().items()))))
    da, db = a.draws(4, 3), b.draws(4, 3)
    assert np.array_equal(da["p"], db["p"]) and np.array_equal(da["beta2"], db["beta2"])


def test_factorisation_and_strength(reduced):
    inj = _inj(reduced)
    d = inj.draws(6, 1)
    ref = inj.spectra(d)
    jets = inj.jets(d)
    fac = jets["L_TeV_11h"][:, None, None] * inj.ratio_run(d, jets)[:, :, None] * inj.unit_spectra(d, jets)[:, None, :]
    assert np.allclose(fac, ref, rtol=1e-12)
    assert np.allclose(inj.spectra(d, 2.0), 2 * ref)            # multiplier
    one = inj(np.random.default_rng([1, 0]), 1.0)
    assert np.allclose(one.spectrum.values, ref[0])
    assert one.spectrum.obs_ids == [0, 1]
    zero = inj(np.random.default_rng([1, 0]), 0.0)
    assert not np.any(zero.spectrum.values)
    solve = _inj(reduced, strength_param="L_TeV_11h")
    s = solve(np.random.default_rng([1, 0]), 3e44)
    assert s.params["L_TeV_11h"] == 3e44
    assert np.allclose(s.spectrum.values, ref[0] * 3e44 / 1e45)


def test_fake_counts_strength_zero_runspectra(reduced):
    inj = _inj(reduced)
    one = inj(np.random.default_rng([2, 0]), 1.0)
    c0, n0 = R.fake_counts(reduced, one, 0.0, 11)
    cb, _ = R.fake_stacked(reduced.stacked, one.coord, None, 11)
    assert n0 == 0 and np.array_equal(c0, cb)
    c1, n1 = R.fake_counts(reduced, one, 1.0, 11)
    assert n1 > 0


def test_pwl3d_routes(reduced):
    gw = toy.toy_gwmap(reduced.geom)
    pe = _pe(50)
    inj = R.PWLInjector3D(gw, sky_distance="pe", pe=pe)
    out = inj(np.random.default_rng([0, 1]), 1e44)
    k = out.params["pe_index"]
    assert np.isclose(out.params["distance"], pe["luminosity_distance"][k])
    assert np.isclose(out.coord.ra.deg, pe["ra"][k])
    sup = np.zeros(gw.prob.shape, bool)
    sup[18:22, 18:22] = True
    inj2 = R.PWLInjector3D(gw, support=sup)
    for i in range(20):
        o = inj2(np.random.default_rng([0, i]), 1e44)
        assert sup[o.params["iy"], o.params["ix"]]
    # default describe unchanged (existing cache keys)
    assert set(R.PWLInjector3D(gw).describe()) == {"kind", "band_TeV", "index", "e_ref_TeV",
                                                   "restrict_to_mask", "apply_k_correction", "jitter"}
