"""Study 2 GRB model: regression against the old code (tests/data/grbmodel_reference.npz, written by
running gwuls once), conventions, and the exact factorisations (amplitude, time stretch)."""
import numpy as np
import pytest

from uuls.grbmodel import atlas as A
from uuls.grbmodel import observer, offaxis, recipe
from uuls.grbmodel import structure as S

REF = np.load(__file__.replace("test_grbmodel.py", "data/grbmodel_reference.npz"))
COARSE = {"n_alpha": 80, "n_psi": 24}


def same(a, b, rtol=1e-10):
    """Equal up to floating-point noise. The port is bit for bit with the old code on the machine
    that wrote the reference; vectorised exp/log differ in the last bits between CPUs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=0.0)


def test_recipe_relations_reproduce_old_code():
    dl = np.random.default_rng(12).normal(0, 0.5, 50)
    assert same(recipe.x_ray_luminosity_11h(REF["lx_E"], dl), REF["lx_11h"])
    lr = np.random.default_rng(13).normal(0, 0.3, 50)
    assert same(recipe.tev_luminosity_11h(REF["lx_11h"], lr), REF["ltev_11h"])
    assert same(recipe.deceleration_time_s(REF["tdec_ek"], REF["tdec_g"], 0.1), REF["tdec"])
    q = recipe.derive({})
    assert q["t_dec_core_s"] == REF["bench_t_dec_core_s"]
    assert q["L_TeV_11h"] == pytest.approx(float(REF["bench_ltev"]), rel=1e-12)
    cut = recipe.derive({"L_TeV_11h": 1e45, "dlogLX": 3.0})
    assert cut["L_TeV_11h"] == 1e45


def test_structure_conventions():
    th = REF["struct_theta"]
    eps, g0 = S.gaussian(th, 14.125, 199.5, "abe")
    assert same(eps, REF["struct_eps"]) and same(g0, REF["struct_gamma0"])
    eps_n, g0_n = S.gaussian(th, 14.125, 199.5, "nava")
    assert np.allclose(eps_n, np.exp(-np.radians(th) ** 2 / (2 * np.radians(14.125) ** 2)))
    assert same(g0_n, g0)                              # Gamma_0 identical
    eps_abe_sqrt2, _ = S.gaussian(th, 14.125 * np.sqrt(2), 199.5, "abe")
    assert np.allclose(eps_abe_sqrt2, eps_n, rtol=1e-12)         # theta_c,Abe = sqrt(2) theta_c
    assert same(S.theta_max_deg(REF["thmax_tc"], REF["thmax_gc"]), REF["thmax"])
    assert S.Structure("tophat").theta_max_deg(10.0, 100.0) == 10.0
    with pytest.raises(ValueError):
        S.Structure("powerlaw")


@pytest.mark.parametrize("k", [0, 4, 7])
def test_offaxis_bit_for_bit_with_old_code(k):
    shape = offaxis.JetShape.from_point({})
    out = offaxis.relative_light_curve(shape, REF["off_theta_v"][k], REF["off_time"], S.GAUSSIAN_ABE)
    assert same(out, REF["off_lum"][k])


def test_offaxis_second_jet_bit_for_bit():
    shape = offaxis.JetShape(5.0, 500.0, 2.0, -2.0, 2.4, 3e51 * 4, 0.01)
    out = offaxis.relative_light_curve(shape, REF["off2_theta_v"][2], REF["off_time"], S.GAUSSIAN_ABE)
    assert same(out, REF["off2_lum"][2])


def test_gti_samples_and_run_spectra_vs_old_code():
    gtis = [REF["rs_gti_0"], REF["rs_gti_1"]]
    t, w_run, w_all, dur = observer.gti_time_samples(gtis, 16)
    assert same(t, REF["gts_t"]) and same(w_run, REF["gts_w_run"])
    assert same(w_all, REF["gts_w_all"]) and same(dur, REF["gts_dur"])
    sp, info = observer.run_spectra(A.Direct(S.GAUSSIAN_ABE), {}, REF["rs_theta"], REF["rs_d"], REF["rs_z"],
                                    gtis, REF["rs_e_obs"], 1.0, ebl="dominguez")
    assert same(info["ebl"], REF["rs_ebl"])
    # the old code went through a tabulated GRBModel (161 times) and a 32-point anchor integral
    assert np.max(np.abs(np.log10(sp / REF["rs_spectra"]))) < 3e-3


def test_amplitude_factorisation():
    """L(E', t_a; 0) integrated over 0.3-1 TeV is L_TeV_11h; spectra are linear in L_TeV_11h."""
    model = A.Direct(**COARSE)
    gti = [np.array([[recipe.T_ANCHOR_S - 1.0, recipe.T_ANCHOR_S + 1.0]])]
    e = np.geomspace(0.3, 1.0, 2001)
    sp, _ = observer.run_spectra(model, {"p": 2.4}, [0.0], [1.0], [0.0], gti, e, L_TeV_11h=3e44)
    cm2 = 4 * np.pi * (1.0 * 3.0856775814913673e24) ** 2
    lum = np.trapezoid(sp[0, 0] * e ** 2, np.log(e)) * cm2 * 1.602176634   # TeV -> erg
    assert lum == pytest.approx(3e44, rel=1e-4)
    sp2, _ = observer.run_spectra(model, {"p": 2.4}, [0.0], [1.0], [0.0], gti, e, L_TeV_11h=6e44)
    assert np.allclose(sp2, 2 * sp, rtol=1e-14)


@pytest.mark.parametrize("theta_v", [0.0, 25.0])
def test_time_stretch_factorisation(theta_v):
    """(E_k_iso/n) x s^3 -> anchor_ratio(theta_v, t; s) = anchor ratio at s = 1 of (t/s, t_a/s)."""
    s = 2.0
    t = np.geomspace(30.0, 1e6, 15)
    ref = offaxis.JetShape(14.1, 200.0)
    big = offaxis.JetShape(14.1, 200.0, ek_iso_erg=ref.ek_iso_erg * s ** 3)
    assert big.t_dec_core_s / ref.t_dec_core_s == pytest.approx(s, rel=1e-12)
    a = offaxis.anchored_light_curve(big, theta_v, t, **COARSE)
    num = offaxis.relative_light_curve(ref, theta_v, t / s, **COARSE)
    den = offaxis.relative_light_curve(ref, 0.0, np.array([recipe.T_ANCHOR_S / s]), **COARSE)[0]
    assert np.max(np.abs(np.log10(a / (num / den)))) < 5e-3
    # n_ism enters only through E_k_iso / n
    same = offaxis.JetShape(14.1, 200.0, ek_iso_erg=ref.ek_iso_erg * 10, n_cm3=ref.n_cm3 * 10)
    assert np.allclose(offaxis.relative_light_curve(same, theta_v, t, **COARSE),
                       offaxis.relative_light_curve(ref, theta_v, t, **COARSE), rtol=1e-10)


@pytest.fixture(scope="module")
def tiny_atlas(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    spec = A.AtlasSpec(name="tiny", theta_c=(8.0, 14.0), Gamma_c=(150.0, 250.0), beta2=(-1.8, -1.2),
                       theta_v=(0.0, 10.0, 20.0), tau=tuple(10.0 ** np.arange(-2, 6.01, 1 / 8)), **COARSE)
    for i, *_ in spec.nodes():
        A.build_node(spec, i, root=root)
    assert A.status(spec, root=root).all()
    return A.Atlas.load(spec, root=root), spec, root


def test_atlas_node_values_and_cache(tiny_atlas):
    at, spec, root = tiny_atlas
    node = A.compute_node(spec, 14.0, 250.0, -1.2)
    assert same(at.table[1, 1, 1], node)
    assert same(A.build_node(spec, 7, root=root), node)      # read back, not recomputed


def test_atlas_matches_direct(tiny_atlas):
    """On the nodes the atlas is the element integral; with another E_k_iso/n (time stretch) and
    between theta_c / Gamma_c / beta2 nodes it is close. (The tiny atlas has 10 deg theta_v steps
    and 1/8 dex tau steps; interpolation accuracy of the real atlas is studied in 3_atlas.)"""
    at, spec, _ = tiny_atlas
    direct = A.Direct(**COARSE)
    t = np.geomspace(60.0, 1e5, 9)
    node = {"theta_c": 14.0, "Gamma_c": 250.0, "beta2": -1.2}
    cases = [(node, 0.0, 1e-3), (node, 10.0, 1e-3),
             ({**node, "E_gamma_iso": 5e51, "n_ism": 0.01}, 0.0, 0.05),
             ({**node, "E_gamma_iso": 5e51, "n_ism": 0.01}, 10.0, 0.05),
             ({"theta_c": 11.0, "Gamma_c": 200.0, "beta2": -1.5}, 0.0, 0.02)]
    for jet, th, tol in cases:
        r_a = at.anchor_ratio([th], t, jet)
        r_d = direct.anchor_ratio([th], t, jet)
        assert np.max(np.abs(np.log10(r_a / r_d))) < tol, (jet, th)


def test_atlas_refuses_outside(tiny_atlas):
    at, _, _ = tiny_atlas
    with pytest.raises(ValueError, match="theta_c"):
        at.anchor_ratio([0.0], [100.0], {"theta_c": 30.0, "Gamma_c": 200.0, "beta2": -1.5})
    with pytest.raises(ValueError, match="beta1"):
        at.anchor_ratio([0.0], [100.0], {"theta_c": 10.0, "Gamma_c": 200.0, "beta2": -1.5, "beta1": 1.9})


@pytest.fixture(scope="module")
def tiny_atlas_p(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache_p")
    spec = A.AtlasSpec(name="tiny_p", theta_c=(8.0, 14.0), Gamma_c=(150.0, 250.0), beta2=(-1.8, -1.2),
                       theta_v=(0.0, 10.0, 40.0), tau=tuple(10.0 ** np.arange(-2, 6.01, 1 / 8)),
                       p=(2.0, 2.4), **COARSE)
    for i, *_ in spec.nodes():
        A.build_node(spec, i, root=root)
    return A.Atlas.load(spec, root=root), spec, root


def test_atlas_p_axis(tiny_atlas_p):
    """p axis: exact on its nodes, interpolated between, extrapolated up to 0.2 beyond, refused further."""
    at, spec, root = tiny_atlas_p
    assert at.table.shape == (2, 2, 2, 2, 3, len(spec.tau))
    direct = A.Direct(**COARSE)
    t = np.geomspace(60.0, 1e5, 9)
    node = {"theta_c": 14.0, "Gamma_c": 250.0, "beta2": -1.2}
    for p, tol in ((2.0, 0.01), (2.4, 0.01), (2.2, 0.015), (2.5, 0.025)):   # incl. 1/8 dex tau steps
        for th in (0.0, 40.0):
            jet = {**node, "p": p}
            d = np.log10(at.anchor_ratio([th], t, jet) / direct.anchor_ratio([th], t, jet))
            assert np.max(np.abs(d)) < tol, (p, th)
    with pytest.raises(ValueError, match="p outside"):
        at.anchor_ratio([0.0], t, {**node, "p": 2.7})
    # a node at a given p has the same cache key with or without a p axis
    flat = A.AtlasSpec(name="flat", theta_c=spec.theta_c, Gamma_c=spec.Gamma_c, beta2=spec.beta2,
                       theta_v=spec.theta_v, tau=spec.tau, p=2.4, **COARSE)
    assert A.status(flat, root=root).all()
    assert np.array_equal(A.Atlas.load(flat, root=root).table, at.table[:, :, :, 1])


# --- theta_c interpolation in x = theta_v / theta_c (study 3) -----------------------------------------------

def _synthetic_atlas(interp):
    """An atlas whose table is a function of x = theta_v / theta_c and tau only (a perfectly self-similar jet)."""
    from dataclasses import replace
    from uuls.grbmodel import atlas as A

    spec = replace(A.SLIM, name="synthetic", theta_c=(3.0, 6.0, 12.0), Gamma_c=(50.0, 100.0), beta2=(-2.0, -1.0),
                   theta_v=tuple(float(v) for v in np.arange(0, 91, 3)), tau=(0.1, 1.0, 10.0), interp=interp)
    tv = np.asarray(spec.theta_v)
    table = np.empty(spec.shape, np.float32)
    for i, tc in enumerate(spec.theta_c):
        table[i] = (-(tv[:, None] / tc) ** 2 * 0.5 + 0.1 * np.log10(np.asarray(spec.tau))[None, :])[None, None, :, :]
    return A.Atlas(spec, table)


def test_theta_c_interpolation_in_x():
    ang, x = _synthetic_atlas("angle"), _synthetic_atlas("x")
    q = {"theta_c": np.array([3.0, 6.0, 12.0, 4.2, 8.5]), "Gamma_c": np.full(5, 70.0), "beta2": np.full(5, -1.5)}
    tau = np.full((5, 1), 1.0)
    tv = np.array([9.0, 12.0, 24.0, 12.0, 30.0])
    exact = -(tv / q["theta_c"]) ** 2 * 0.5
    on = slice(0, 3)
    assert np.allclose(x.log10_R(tv, tau, q)[on, 0], ang.log10_R(tv, tau, q)[on, 0], atol=1e-5)   # on a node the modes agree
    err_x = np.abs(x.log10_R(tv, tau, q)[3:, 0] - exact[3:])
    err_a = np.abs(ang.log10_R(tv, tau, q)[3:, 0] - exact[3:])
    assert np.all(err_x < 0.5 * err_a) and np.all(err_x < 0.1)            # the self-similar jet is far better interpolated in x
    # no extrapolation in theta_c, clamped theta_v beyond 90 deg
    q2 = {**q, "theta_c": np.array([2.9, 12.1, 3.0, 12.0, 6.0])}
    assert np.all(np.isfinite(x.log10_R(np.full(5, 90.0), tau, q2)))


def test_dense_spec_contains_the_slim_nodes_and_keeps_study2_keys():
    from uuls.grbmodel import atlas as A

    assert len(A.DENSE.theta_c) == 47 and set(A.SLIM_P.theta_c) <= set(A.DENSE.theta_c)
    assert A.DENSE.theta_c[0] == pytest.approx(3 * 10 ** (-6 / 36), rel=1e-9) and A.DENSE.interp == "x"
    assert "interp" not in A.SLIM_P.describe() and A.SLIM_P_X.describe()["interp"] == "x"
    # a slim node has the same cache key in the slim and dense specs
    a = A.SLIM_P.nodes()[123]
    j = [n for n in A.DENSE.nodes() if n[1:] == a[1:]]
    assert len(j) == 1
    from uuls import cache
    assert cache.key(A.SLIM_P.node_params(*a[1:])) == cache.key(A.DENSE.node_params(*a[1:]))
