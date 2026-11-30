"""uuls.planning: the planning response, the L average, stacking (docs/study4_design.md Sec. 8, items 7-9)."""
import numpy as np
import pytest
from scipy.special import exp1

from uuls import planning, priors as P
from uuls import response as R

LP = P.from_spec({"dist": "loguniform", "min": 1e40, "max": 1e52, "source": "test"}, "L")


def _resp(kappa=(1.0,), alpha=1.0):
    r = planning.PlanningResponse(np.array(kappa), alpha)
    lo, hi = np.log(LP.lo), np.log(LP.hi)
    m = int(np.ceil((hi - lo) / planning.Y_STEP))
    edges = lo + planning.Y_STEP * np.arange(m + 1)
    edges[-1] = hi
    r.set_L_weights(lo + 0.5 * planning.Y_STEP, planning.log_uniform_weights(LP, edges))
    return r


def test_analytic_zero_background_k1():
    """k = 1, P_bkg = 0: Delta P = 1 - exp(-s) for any mu; with L log-uniform the L average is
    G = 1 + (E1(s_max) - E1(s_min)) / ln(s_max / s_min)."""
    r = _resp()
    s = np.logspace(-3, 3, 7)
    for mu in (0.05, 1.0, 20.0):
        d = r.delta(np.full(s.shape, 1), np.full(s.shape, mu), np.log(s))
        assert np.allclose(d, -np.expm1(-s), atol=2e-4)
    for s1 in (1e-47, 1e-46, 3e-46, 1e-45, 1e-44):           # unit counts per erg/s
        smin, smax = LP.lo * s1, LP.hi * s1
        want = 1.0 + (exp1(smax) - exp1(smin)) / np.log(smax / smin)
        got = float(r.G(np.array([1]), np.array([1.0]), np.array([np.log(s1)]))[0])
        assert got == pytest.approx(want, abs=1e-4)


def test_delta_p_is_zero_without_signal_and_monotonic():
    r = _resp(kappa=(0.5, 0.3, 0.2), alpha=0.5)
    y = np.linspace(-10, 10, 40)
    d = r.delta(np.full(y.shape, 12), np.full(y.shape, 3.0), y)
    assert d[0] < 1e-6 and np.all(np.diff(d) >= -1e-6) and d[-1] > 0.99


def test_planning_matches_response_on_toy_field():
    """Test 8: per-event P_det of a source at a bin centre, planning formula against `response.p_det`."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import toy
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    red = toy.toy_reduced(n_runs=1, bkg_per_bin=0.5, aeff_m2=1e5)
    gw = toy.toy_gwmap(red.geom)
    fake_obs, bkg = -3.0, np.linspace(-4.0, 0.0, 200)
    resp = R.build(red, gw, lambda_obs=fake_obs, lambda_bkg=bkg, verbose=False, use_cache=False)
    fr = resp.fields[0]
    ny, nx = fr.mu.shape
    iy, ix = ny // 2, nx // 2
    # unit spectrum: power law, counts s for amplitude a: compute the kernel profile of this node
    e = resp.energy_true_edges
    spec = R.pwl_spectra(resp, np.array([1e-10, 1e-9, 5e-9]), 2.0)
    sig = R.expected_counts(resp, (np.array([iy] * 3), np.array([ix] * 3)), spec)
    p_real = R.p_det(resp, sig, p_bkg=resp.p_bkg)
    # planning: kappa from the same kernels, u = sum_E F w, mu, k at the source bin
    w = fr.weight[0][:, iy, ix].astype(float)
    ker = fr.kernels[fr.node[iy, ix]].astype(float)
    u_tot = (spec[:, 0, :] * w[None]).sum(axis=1)
    uE = spec[1, 0, :] * w
    kappa = (ker * uE[:, None, None]).sum(0) / uE.sum()
    pr = planning.PlanningResponse(kappa, resp.alpha)
    k = int(fr.k[iy, ix]); mu = float(fr.mu[iy, ix])
    dp = pr.delta(np.full(3, k), np.full(3, mu), np.log(u_tot))
    p_plan = resp.p_bkg + (1 - resp.p_bkg) * dp
    assert np.allclose(p_plan, p_real, atol=0.01), (p_plan, p_real)


def test_stacking_two_identical_tiles_is_one_tile_of_twice_the_live_time():
    """Test 9: counts and background add; G at (2 s, 2 mu) is what the one doubled run gives."""
    r = _resp(kappa=(0.6, 0.2, 0.2), alpha=0.5)
    tpl = type("T", (), {})()
    nz, nr, naz = 3, 4, 4
    tpl.zenith = np.array([0.0, 30.0, 60.0]); tpl.r = np.linspace(0.05, 2.55, nr); tpl.az = np.array([0.0, 90.0, 180.0, 270.0])
    tpl.mu_az = np.full((nz, naz, nr), 2.0)
    ctx = {"ratio": np.ones((1, 2)), "u1": np.full((1, nz, naz, nr), 3e-45), "kt_two_ln_p": np.array([-12.0]), "tpl": tpl,
           "resp": r, "kind": "L_average", "zc": np.full((1, 2), 30.0), "azc": np.full((1, 2), 45.0), "lam": -4.5}
    stack = planning._make_stack(ctx)
    ev, rr = np.array([0]), np.array([0.5])
    s1, mu1, g1, _ = stack(0, 0, ev, rr, np.zeros(1), np.zeros(1))
    s2, mu2, g2, _ = stack(0, 1, ev, rr, s1, mu1)
    assert s2[0] == pytest.approx(2 * s1[0]) and mu2[0] == pytest.approx(2 * mu1[0], rel=1e-5)
    assert g2[0] >= g1[0]
    # one tile of twice the live time = counts x2, background x2
    from uuls.response import count_thresholds
    k = int(count_thresholds(np.array([4.0]), np.array([-12.0]), np.ones(1, bool), -4.5)[0])
    direct = float(r.G(np.array([k]), np.array([4.0]), np.log(np.array([2 * s1[0]])))[0])
    assert g2[0] == pytest.approx(direct, abs=1e-6)


def _toy_model():
    """WeightModel by hand: 4 candidates (3 on the sky, one without events), 6 events, 2 slots."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_tiling import toy_world
    st, cands, sl, zen = toy_world(n_slots=2)
    # candidates far apart: take the extreme ones of the toy candidate list
    order = np.argsort(cands.ra)
    pick = [order[0], order[len(order) // 2], order[-1], order[1]]
    from uuls import tiling
    sub = tiling.Candidates(ra=cands.ra[pick], dec=cands.dec[pick], pix=cands.pix[pick], nside=cands.nside,
                                     hr_nside=cands.hr_nside, nested=True, prob=cands.prob, highres=cands.highres,
                                     credible=0.9, location=cands.location)
    ev_of = {0: [0, 1], 1: [2, 3], 2: [4, 5], 3: []}
    ptr = np.concatenate([[0], np.cumsum([len(ev_of[i]) for i in range(4)])])
    pe = np.array(sum((ev_of[i] for i in range(4)), []), np.int32)
    V = np.array([[0.30, 0.10, 0.20, 0.50, 0.05, 0.40], [0.10, 0.20, 0.30, 0.10, 0.60, 0.20]], np.float32)
    wm = planning.WeightModel(cands=sub, slots=sl, zen_mid=np.zeros((4, 2)), cand_ptr=ptr, pair_event=pe,
                              pair_r=np.zeros(6, np.float32), V=V, w=0.01, n_events=6, p_support=0.06,
                              event_ra=np.zeros(6), event_dec=np.zeros(6), event_pix=np.zeros(6, int),
                              T0=np.zeros((2, 6, 3), np.float32), meta={"FOV": 0.1})
    return wm, V


def test_weight_model_is_additive_over_disjoint_tiles_and_zero_on_empty_candidate():
    """Test 4: the total of disjoint tiles is the sum of the singles; a tile on a candidate with no probability adds nothing."""
    wm, V = _toy_model()
    singles = [wm.total(None, None, [(c, 0)]) for c in range(3)]
    assert singles[0] == pytest.approx(0.01 * (0.30 + 0.10))
    # events (0,1) | (2,3) | (4,5), slots 0, 1, 0
    both = wm.total(None, None, [(0, 0), (1, 1), (2, 0)])
    exact = 0.01 * (V[0, 0] + V[0, 1] + V[1, 2] + V[1, 3] + V[0, 4] + V[0, 5])
    assert both == pytest.approx(exact)
    assert wm.total(None, None, [(0, 0), (3, 1)]) == pytest.approx(singles[0])           # candidate 3 has no events


def test_weight_model_value_and_commit_follow_the_independent_field_rule():
    wm, V = _toy_model()
    g = wm.reset()
    v0 = g.value(0, np.arange(4))
    assert v0[3] == 0.0 and v0[0] == pytest.approx(0.01 * (V[0, 0] + V[0, 1]))
    g.commit(0, 0)
    assert g.p_prev[0] == pytest.approx(V[0, 0])
    # a later tile seeing event 0 again: only the part not yet detected counts, 1 - P = (1 - P_1)(1 - P_2)
    wm2, _ = _toy_model()
    wm2.pair_event = np.array([0, 1, 0, 3, 4, 5], np.int32)      # candidate 1 also sees event 0
    g2 = wm2.reset()
    g2.commit(0, 0)
    gain = g2.value(1, np.array([1]))[0]
    assert gain == pytest.approx(0.01 * ((1 - V[0, 0]) * V[1, 2] + V[1, 3]), rel=1e-6)
    g2.commit(1, 1)
    assert g2.p_prev[0] == pytest.approx(1 - (1 - V[0, 0]) * (1 - V[1, 2]))


def test_overlap_follows_the_same_source_in_both_tiles():
    """Two tiles see one event. The source has one luminosity: P = E_L[1 - (1 - dP_1(L))(1 - dP_2(L))], larger than the product of
    the L averages 1 - (1 - E dP_1)(1 - E dP_2) used by the independent-field rule, because both rise with L."""
    wm, V = _toy_model()
    nL = 40
    lnL = np.linspace(-4, 4, nL)
    dp_of = lambda shift: (1.0 / (1.0 + np.exp(-(lnL - shift)))).astype(np.float32)

    def stack(c, slot, ev, r, s_acc, mu_acc):
        dp = np.tile(dp_of(0.0 if slot == 0 else 0.5), (ev.size, 1))
        return s_acc + 1.0, mu_acc, dp.mean(axis=1), dp

    wm2 = planning.WeightModel(cands=wm.cands, slots=wm.slots, zen_mid=wm.zen_mid, cand_ptr=wm.cand_ptr,
                               pair_event=np.array([0, 1, 0, 3, 4, 5], np.int32), pair_r=wm.pair_r, V=V, w=wm.w,
                               n_events=6, p_support=wm.p_support, event_ra=wm.event_ra, event_dec=wm.event_dec,
                               event_pix=wm.event_pix, T0=wm.T0, stack=stack, lnL=lnL, meta=wm.meta)
    g = wm2.reset()
    g.commit(0, 0)                       # event 0 and 1 seen at slot 0
    gain = g.value(1, np.array([1]))[0]  # candidate 1 sees event 0 again (and events 3)
    d1, d2 = dp_of(0.0), dp_of(0.5)
    exact_event0 = np.mean(d2 * (1 - d1))
    indep_event0 = np.mean(d2) * (1 - np.mean(d1))
    assert exact_event0 < indep_event0                      # the correlated survival leaves less to gain than the independent rule says
    expected = 0.01 * (exact_event0 + V[1, 3])              # event 3 is new: its stored (L-averaged) value
    assert gain == pytest.approx(expected, rel=1e-5)
    g.commit(1, 1)
    both = 1 - np.mean((1 - d1) * (1 - d2))
    assert g.p_prev[0] == pytest.approx(both, rel=1e-5)


@pytest.mark.slow
def test_weight_map_rerun_recomputes_nothing(tmp_path):
    """Test 11: the same parameters load the weight map from the cache (templates from the project cache, weight map in tmp_path)."""
    import time

    from uuls import tiling_run

    ref = tiling_run.reference("S191216ap")
    cfg = tiling_run.planning_config("headline")
    cfg["n_events"] = 400
    tpl = planning.templates()
    t = time.time()
    a = planning.weight_map(ref.case.skymap, cfg, ref.cands, ref.sl, ref.zen, -4.5, ref.settings, tpl=tpl, verbose=False, root=tmp_path)
    t1 = time.time() - t
    t = time.time()
    b = planning.weight_map(ref.case.skymap, cfg, ref.cands, ref.sl, ref.zen, -4.5, ref.settings, tpl=tpl, verbose=False, root=tmp_path)
    t2 = time.time() - t
    assert t2 < t1 / 3 and np.array_equal(np.asarray(a.V[:, :200]), np.asarray(b.V[:, :200]))
    assert a.w == b.w and a.n_events == b.n_events == 400
