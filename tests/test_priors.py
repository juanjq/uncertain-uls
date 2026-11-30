import numpy as np
import pytest
from scipy import integrate

from uuls import priors as P
from uuls.grbmodel import recipe

REF = np.load(__file__.replace("test_priors.py", "data/grbmodel_reference.npz"))


def same(a, b, rtol=1e-10):
    """Equal up to floating-point noise. The port is bit for bit with the old code on the machine
    that wrote the reference; vectorised exp/log differ in the last bits between CPUs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=0.0)

SPECS = [
    {"dist": "uniform", "min": -1.0, "max": 2.0},
    {"dist": "loguniform", "min": 1e-4, "max": 1.0},
    {"dist": "normal", "mean": -1.45, "sigma": 0.48},
    {"dist": "normal", "mean": -1.45, "sigma": 0.48, "min": -3.0, "max": -0.5},
    {"dist": "lognormal", "median": 200.0, "sigma_dex": 0.2},
    {"dist": "lognormal", "median": 14.1, "sigma_dex": 0.2, "min": 3.0, "max": 30.0},
    {"dist": "broken_powerlaw", "x_break": 1400.0, "index_lo": -0.8, "index_hi": -2.6, "min": 0.1, "max": 1e5},
]


@pytest.mark.parametrize("spec", SPECS)
def test_density_normalised_and_quantile_inverse(spec):
    p = P.from_spec(spec)
    lo, hi = p.support
    a, b = (max(lo, p.quantile(1e-9)), min(hi, p.quantile(1 - 1e-9)))
    u = np.linspace(np.log(a), np.log(b), 20001) if a > 0 else None
    if u is not None:
        x = np.exp(u)
        mass = integrate.trapezoid(p.pdf(x) * x, u)
    else:
        x = np.linspace(a, b, 20001)
        mass = integrate.trapezoid(p.pdf(x), x)
    assert mass == pytest.approx(1.0, abs=2e-3)
    q = np.array([0.01, 0.16, 0.5, 0.84, 0.99])
    assert np.allclose(p.cdf(p.quantile(q)), q, atol=1e-9)


@pytest.mark.parametrize("spec", SPECS)
def test_sample_matches_cdf(spec):
    p = P.from_spec(spec)
    s = p.sample(np.random.default_rng(1), 20000)
    lo, hi = p.support
    assert s.min() >= lo and s.max() <= hi
    for q in (0.16, 0.5, 0.84):
        assert np.mean(s <= p.quantile(q)) == pytest.approx(q, abs=0.012)


def test_truncation_outside_is_minus_inf():
    p = P.from_spec(SPECS[3])
    assert np.isneginf(p.logpdf([-3.5, 0.0])).all()
    assert np.isfinite(p.logpdf([-2.0])).all()
    assert p.describe() == {"dist": "normal", "mean": -1.45, "sigma": 0.48, "min": -3.0, "max": -0.5}


def test_fixed_and_errors():
    f = P.from_spec(0.2)
    assert np.all(f.sample(np.random.default_rng(0), 3) == 0.2)
    assert f.quantile(0.3) == 0.2
    with pytest.raises(ValueError, match="unknown keys"):
        P.from_spec({"dist": "normal", "mean": 0, "sigma": 1, "sgima": 2})
    with pytest.raises(ValueError, match="unknown dist"):
        P.from_spec({"dist": "gauss"})
    with pytest.raises(ValueError, match="needs the parameter name"):
        P.from_spec({"dist": "population"})


def test_population_samplers_reproduce_old_code():
    r = lambda: np.random.default_rng(11)  # noqa: E731
    pop = lambda n, **k: P.from_spec({"dist": "population", **k}, name=n)  # noqa: E731
    assert same(pop("E_peak").sample(r(), 2000), REF["draw_epeak"])
    assert same(pop("E_gamma_iso").sample(r(), 2000), REF["egiso_from_epeak"])
    assert same(pop("E_gamma_iso", via="direct").sample(r(), 2000), REF["draw_egiso_direct"])
    assert same(pop("theta_c").sample(r(), 2000), REF["draw_theta_c"])
    assert same(pop("Gamma_c").sample(r(), 2000), REF["draw_gamma_c"])
    assert same(pop("p").sample(r(), 2000), REF["draw_p"])
    rr = r()
    assert same(pop("beta1").sample(rr, 2000), REF["draw_beta1"])
    assert same(pop("beta2").sample(rr, 2000), REF["draw_beta2"])


def test_eiso_population_logpdf_is_the_amati_transform():
    p = recipe.population_prior("E_gamma_iso")
    assert p.quantile(0.5) == pytest.approx(2.0e50, rel=0.05)      # benchmark median
    e = np.geomspace(6e46, 2e55, 30001)
    assert integrate.trapezoid(p.pdf(e) * e, np.log(e)) == pytest.approx(1.0, abs=2e-3)
    s = p.sample(np.random.default_rng(3), 20000)
    assert np.mean(s <= p.quantile(0.84)) == pytest.approx(0.84, abs=0.012)


def test_plot_runs():
    import matplotlib
    matplotlib.use("Agg")
    ax = P.plot(P.from_spec(SPECS[4]), n_sample=1000)
    assert ax.get_xscale() == "linear"
    ax = P.plot(recipe.population_prior("E_gamma_iso"))
    assert ax.get_xscale() == "log"
