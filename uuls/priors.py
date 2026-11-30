"""Prior distributions of model parameters: sampling, density, quantiles, description.

    prior = from_spec({"dist": "normal", "mean": -1.45, "sigma": 0.48, "min": -3.0, "max": -0.5,
                       "source": "Abe+26 Sec. 3.3, truncated"})
    x = prior.sample(rng, 1000)        # (n,) floats
    prior.logpdf(x)                    # normalised log density, -inf outside the support
    prior.quantile([0.16, 0.5, 0.84])  # inverse CDF
    prior.describe()                   # plain dict (part of cache keys and result tables)

Every prior has `unit` (str, "" for dimensionless) and `source` (str, where the numbers come from).
Densities are with respect to x itself (not log x), also for LogUniform and LogNormal.

Distributions and their parameters (all accept `min`/`max` truncation):

    uniform         min, max
    loguniform      min, max                       (> 0)
    normal          mean, sigma
    lognormal       median, sigma_dex              log10 x ~ N(log10 median, sigma_dex)
    broken_powerlaw x_break, index_lo, index_hi, min, max
                    p(x) ~ (x/x_break)^index_lo below x_break, ^index_hi above, continuous
    fixed           value
    population      the recipe's own prior of that parameter (uuls.grbmodel.recipe.population_prior),
                    optional `via` (e.g. "direct" for E_gamma_iso)

Sampling of an untruncated normal or lognormal draws `rng.normal(mean, sigma, n)` and of a broken
power law draws one `rng.uniform` per sample through the inverse CDF, exactly as the old reference
code (gwuls.grb_phenomenological), so a seeded draw reproduces it number for number. Truncated
priors sample by inverse CDF on a uniform restricted to [F(min), F(max)].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import special

_LN10 = np.log(10.0)


def _ndtr(x):
    return special.ndtr(x)


def _ndtri(q):
    return special.ndtri(q)


class Prior:
    """Base class. Subclasses implement `_cdf`, `_ppf`, `_logpdf` of the untruncated law and
    `_raw_sample`; truncation to [lo, hi] is handled here."""

    name = "prior"
    unit: str = ""
    source: str = ""
    lo: float = -np.inf
    hi: float = np.inf

    # --- to implement -------------------------------------------------------------
    def _cdf(self, x):
        raise NotImplementedError

    def _ppf(self, q):
        raise NotImplementedError

    def _logpdf(self, x):
        raise NotImplementedError

    def _raw_sample(self, rng, n):
        return self._ppf(rng.uniform(0.0, 1.0, n))

    def _params(self) -> dict:
        raise NotImplementedError

    def _natural_support(self):
        return -np.inf, np.inf

    # --- truncation -----------------------------------------------------------------
    @property
    def truncated(self) -> bool:
        a, b = self._natural_support()
        return bool(self.lo > a or self.hi < b)

    @property
    def support(self) -> tuple[float, float]:
        a, b = self._natural_support()
        return float(max(a, self.lo)), float(min(b, self.hi))

    def _mass(self):
        a, b = self.support
        return self._cdf(a), self._cdf(b)

    # --- public -------------------------------------------------------------------------
    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """(n,) draws."""
        if not self.truncated:
            return np.asarray(self._raw_sample(rng, int(n)), dtype=float)
        fa, fb = self._mass()
        return np.asarray(self._ppf(rng.uniform(fa, fb, int(n))), dtype=float)

    def logpdf(self, x) -> np.ndarray:
        """Normalised log density at x (same shape), -inf outside the support."""
        x = np.asarray(x, dtype=float)
        a, b = self.support
        inside = (x >= a) & (x <= b)
        out = np.full(x.shape, -np.inf)
        if np.any(inside):
            fa, fb = self._mass() if self.truncated else (0.0, 1.0)
            out[inside] = self._logpdf(x[inside]) - np.log(fb - fa)
        return out

    def pdf(self, x) -> np.ndarray:
        return np.exp(self.logpdf(x))

    def cdf(self, x) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), *self.support)
        fa, fb = self._mass() if self.truncated else (0.0, 1.0)
        return (self._cdf(x) - fa) / (fb - fa)

    def quantile(self, q) -> np.ndarray:
        """Inverse CDF at q in [0, 1] (same shape)."""
        q = np.asarray(q, dtype=float)
        fa, fb = self._mass() if self.truncated else (0.0, 1.0)
        return np.asarray(self._ppf(fa + q * (fb - fa)), dtype=float)

    def describe(self) -> dict:
        d = {"dist": self.name, **self._params()}
        if self.truncated:
            a, b = self._natural_support()
            if self.lo > a:
                d["min"] = float(self.lo)
            if self.hi < b:
                d["max"] = float(self.hi)
        if self.unit:
            d["unit"] = self.unit
        if self.source:
            d["source"] = self.source
        return d

    def __repr__(self):
        return f"{type(self).__name__}({self.describe()})"


@dataclass(repr=False)
class Uniform(Prior):
    min: float
    max: float
    unit: str = ""
    source: str = ""
    name = "uniform"

    def __post_init__(self):
        if not self.max > self.min:
            raise ValueError("uniform: need max > min")
        self.lo, self.hi = float(self.min), float(self.max)

    def _natural_support(self):
        return self.lo, self.hi

    def _cdf(self, x):
        return (np.asarray(x) - self.min) / (self.max - self.min)

    def _ppf(self, q):
        return self.min + np.asarray(q) * (self.max - self.min)

    def _logpdf(self, x):
        return np.full(np.shape(x), -np.log(self.max - self.min))

    def _raw_sample(self, rng, n):
        return rng.uniform(self.min, self.max, n)

    def _params(self):
        return {"min": float(self.min), "max": float(self.max)}

    def describe(self):
        d = {"dist": self.name, **self._params()}
        if self.unit:
            d["unit"] = self.unit
        if self.source:
            d["source"] = self.source
        return d


@dataclass(repr=False)
class LogUniform(Uniform):
    name = "loguniform"

    def __post_init__(self):
        if not (self.min > 0 and self.max > self.min):
            raise ValueError("loguniform: need 0 < min < max")
        self.lo, self.hi = float(self.min), float(self.max)

    def _cdf(self, x):
        return np.log(np.asarray(x) / self.min) / np.log(self.max / self.min)

    def _ppf(self, q):
        return self.min * (self.max / self.min) ** np.asarray(q)

    def _logpdf(self, x):
        return -np.log(np.asarray(x)) - np.log(np.log(self.max / self.min))

    def _raw_sample(self, rng, n):
        return self._ppf(rng.uniform(0.0, 1.0, n))


@dataclass(repr=False)
class Normal(Prior):
    mean: float
    sigma: float
    min: float = -np.inf
    max: float = np.inf
    unit: str = ""
    source: str = ""
    name = "normal"

    def __post_init__(self):
        if not self.sigma > 0:
            raise ValueError("normal: need sigma > 0")
        if not self.max > self.min:
            raise ValueError("normal: need max > min")
        self.lo, self.hi = float(self.min), float(self.max)

    def _cdf(self, x):
        return _ndtr((np.asarray(x) - self.mean) / self.sigma)

    def _ppf(self, q):
        return self.mean + self.sigma * _ndtri(np.asarray(q))

    def _logpdf(self, x):
        z = (np.asarray(x) - self.mean) / self.sigma
        return -0.5 * z ** 2 - np.log(self.sigma * np.sqrt(2 * np.pi))

    def _raw_sample(self, rng, n):
        return rng.normal(self.mean, self.sigma, size=n)

    def _params(self):
        return {"mean": float(self.mean), "sigma": float(self.sigma)}


@dataclass(repr=False)
class LogNormal(Prior):
    median: float
    sigma_dex: float
    min: float = 0.0
    max: float = np.inf
    unit: str = ""
    source: str = ""
    name = "lognormal"

    def __post_init__(self):
        if not (self.median > 0 and self.sigma_dex > 0):
            raise ValueError("lognormal: need median > 0 and sigma_dex > 0")
        self.lo, self.hi = float(self.min), float(self.max)
        self._mu = np.log10(self.median)

    def _natural_support(self):
        return 0.0, np.inf

    def _cdf(self, x):
        x = np.asarray(x, dtype=float)
        with np.errstate(divide="ignore"):
            return _ndtr((np.log10(x) - self._mu) / self.sigma_dex)

    def _ppf(self, q):
        return 10.0 ** (self._mu + self.sigma_dex * _ndtri(np.asarray(q)))

    def _logpdf(self, x):
        x = np.asarray(x, dtype=float)
        z = (np.log10(x) - self._mu) / self.sigma_dex
        return -0.5 * z ** 2 - np.log(self.sigma_dex * np.sqrt(2 * np.pi) * x * _LN10)

    def _raw_sample(self, rng, n):
        return 10.0 ** rng.normal(self._mu, self.sigma_dex, size=n)

    def _params(self):
        return {"median": float(self.median), "sigma_dex": float(self.sigma_dex)}


@dataclass(repr=False)
class BrokenPowerLaw(Prior):
    """p(x) ~ (x/x_break)^index_lo for min <= x < x_break, (x/x_break)^index_hi up to max.
    Neither index may be -1."""
    x_break: float
    index_lo: float
    index_hi: float
    min: float
    max: float
    unit: str = ""
    source: str = ""
    name = "broken_powerlaw"

    def __post_init__(self):
        if not (0 < self.min < self.x_break < self.max):
            raise ValueError("broken_powerlaw: need 0 < min < x_break < max")
        if -1.0 in (self.index_lo, self.index_hi):
            raise ValueError("broken_powerlaw: index -1 not supported")
        self.lo, self.hi = float(self.min), float(self.max)
        xb, a, b = self.x_break, self.index_lo, self.index_hi
        self._w_lo = xb ** (-a) * ((xb ** (a + 1.0) - self.min ** (a + 1.0)) / (a + 1.0))
        self._w_hi = xb ** (-b) * ((self.max ** (b + 1.0) - xb ** (b + 1.0)) / (b + 1.0))
        self._norm = self._w_lo + self._w_hi

    def _natural_support(self):
        return self.lo, self.hi

    @property
    def truncated(self):
        return False

    def _cum(self, x):
        """Unnormalised CDF."""
        x = np.asarray(x, dtype=float)
        xb, a, b = self.x_break, self.index_lo, self.index_hi
        lo = xb ** (-a) * (np.minimum(x, xb) ** (a + 1) - self.min ** (a + 1)) / (a + 1)
        hi = xb ** (-b) * (np.maximum(x, xb) ** (b + 1) - xb ** (b + 1)) / (b + 1)
        return np.where(x < xb, lo, self._w_lo + hi)

    def _cdf(self, x):
        return self._cum(x) / self._norm

    def _inv_cum(self, u):
        """Inverse of the unnormalised CDF, the old code's arithmetic."""
        u = np.asarray(u, dtype=float)
        xb, a, b = self.x_break, self.index_lo, self.index_hi
        x = np.empty(u.shape, dtype=float)
        in_lo = u < self._w_lo
        target_lo = u[in_lo] / xb ** (-a)
        x[in_lo] = (target_lo * (a + 1.0) + self.min ** (a + 1.0)) ** (1.0 / (a + 1.0))
        target_hi = (u[~in_lo] - self._w_lo) / xb ** (-b)
        x[~in_lo] = (target_hi * (b + 1.0) + xb ** (b + 1.0)) ** (1.0 / (b + 1.0))
        return x

    def _ppf(self, q):
        q = np.asarray(q, dtype=float)
        return self._inv_cum(np.atleast_1d(q) * self._norm).reshape(q.shape)

    def _raw_sample(self, rng, n):
        return self._inv_cum(rng.uniform(0.0, self._norm, size=n))

    def _logpdf(self, x):
        x = np.asarray(x, dtype=float)
        idx = np.where(x < self.x_break, self.index_lo, self.index_hi)
        return idx * np.log(x / self.x_break) - np.log(self._norm)

    def _params(self):
        return {"x_break": float(self.x_break), "index_lo": float(self.index_lo),
                "index_hi": float(self.index_hi), "min": float(self.min), "max": float(self.max)}


@dataclass(repr=False)
class Fixed(Prior):
    value: float
    unit: str = ""
    source: str = ""
    name = "fixed"

    def __post_init__(self):
        self.lo = self.hi = float(self.value)

    def _natural_support(self):
        return self.lo, self.hi

    @property
    def truncated(self):
        return False

    def sample(self, rng, n):
        return np.full(int(n), float(self.value))

    def logpdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x == self.value, 0.0, -np.inf)

    def cdf(self, x):
        return np.where(np.asarray(x, dtype=float) >= self.value, 1.0, 0.0)

    def quantile(self, q):
        return np.full(np.shape(q), float(self.value))

    def _params(self):
        return {"value": float(self.value)}


@dataclass(repr=False)
class Population(Prior):
    """The recipe's own prior of parameter `param`: `base` pushed through an optional monotone
    increasing map (`forward`, `inverse`, `log_dinverse` = log d inverse/dx). Without a map it
    behaves exactly as `base`. Example: E_gamma_iso = Amati(E_peak), E_peak ~ broken power law."""
    param: str
    base: Prior
    forward: object = None
    inverse: object = None
    log_dinverse: object = None
    via: str = ""
    unit: str = ""
    source: str = ""
    name = "population"

    def __post_init__(self):
        if self.forward is None:
            self.lo, self.hi = self.base.support
        else:
            a, b = self.base.support
            self.lo, self.hi = float(self.forward(np.array(a))), float(self.forward(np.array(b)))

    def _natural_support(self):
        return self.lo, self.hi

    @property
    def truncated(self):
        return False

    def _f(self, x):
        return x if self.forward is None else self.forward(x)

    def sample(self, rng, n):
        return np.asarray(self._f(self.base.sample(rng, n)), dtype=float)

    def logpdf(self, x):
        if self.forward is None:
            return self.base.logpdf(x)
        x = np.asarray(x, dtype=float)
        out = np.full(x.shape, -np.inf)
        ok = x > 0 if self.lo >= 0 else np.ones(x.shape, bool)
        out[ok] = self.base.logpdf(self.inverse(x[ok])) + self.log_dinverse(x[ok])
        return out

    def cdf(self, x):
        x = np.asarray(x, dtype=float)
        return self.base.cdf(x if self.inverse is None else self.inverse(np.clip(x, self.lo, self.hi)))

    def quantile(self, q):
        return np.asarray(self._f(self.base.quantile(q)), dtype=float)

    def _params(self):
        d = {"param": self.param, "base": self.base.describe()}
        if self.forward is not None:
            d["map"] = getattr(self.forward, "__doc__", None) or "monotone map"
        if self.via:
            d["via"] = self.via
        return d


_CLASSES = {"uniform": Uniform, "loguniform": LogUniform, "normal": Normal, "lognormal": LogNormal,
            "broken_powerlaw": BrokenPowerLaw, "fixed": Fixed}
_META = ("unit", "source")


def from_spec(spec, name: str | None = None) -> Prior:
    """A prior from its config entry.

    spec: dict with "dist" (see the module docstring) and its parameters, optional "min"/"max",
    "unit", "source"; or a bare number (-> Fixed). name: the parameter name, needed for
    "population". Unknown keys raise ValueError naming them.
    """
    if isinstance(spec, (int, float)):
        return Fixed(float(spec))
    if isinstance(spec, Prior):
        return spec
    spec = dict(spec)
    dist = spec.pop("dist", None)
    if dist == "population":
        if name is None:
            raise ValueError("from_spec: 'population' needs the parameter name")
        from .grbmodel import recipe
        via = spec.pop("via", None)
        bad = set(spec) - {"source", "unit"}
        if bad:
            raise ValueError(f"population prior of {name}: unknown keys {sorted(bad)}")
        return recipe.population_prior(name, via=via)
    if dist not in _CLASSES:
        raise ValueError(f"unknown dist {dist!r}; choose from {sorted(_CLASSES) + ['population']}")
    cls = _CLASSES[dist]
    allowed = set(cls.__dataclass_fields__) | {"min", "max"}
    bad = set(spec) - allowed
    if bad:
        raise ValueError(f"{dist} prior{' of ' + name if name else ''}: unknown keys {sorted(bad)}")
    if dist in ("uniform", "loguniform", "broken_powerlaw"):
        return cls(**{k: (float(v) if k not in _META else v) for k, v in spec.items()})
    kw = {k: (float(v) if k not in _META else v) for k, v in spec.items()}
    return cls(**kw)


def plot(prior: Prior, ax=None, n_sample: int = 0, seed: int = 0, log_x: bool | None = None,
         q_range=(1e-3, 1 - 1e-3), label: str | None = None, **kw):
    """Plot the density of `prior` (and, with n_sample > 0, a histogram of that many draws).

    For a log-scale x axis (default when the support is positive and spans > 1.5 dex) the
    density plotted is per log10 x, so the area under it is still 1. Returns the axis.
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots()[1]
    if isinstance(prior, Fixed):
        ax.axvline(prior.value, label=label, **kw)
        return ax
    lo, hi = prior.quantile(q_range[0]), prior.quantile(q_range[1])
    if log_x is None:
        log_x = bool(lo > 0 and np.log10(hi / lo) > 1.5)
    x = np.geomspace(lo, hi, 400) if log_x else np.linspace(lo, hi, 400)
    dens = prior.pdf(x) * (x * _LN10 if log_x else 1.0)
    line, = ax.plot(x, dens, label=label, **kw)
    if n_sample:
        s = prior.sample(np.random.default_rng(seed), n_sample)
        bins = np.geomspace(lo, hi, 60) if log_x else np.linspace(lo, hi, 60)
        h, e = np.histogram(s, bins=bins)
        width = np.diff(np.log10(e)) if log_x else np.diff(e)
        ax.stairs(h / (n_sample * width), e, color=line.get_color(), alpha=0.5)
    if log_x:
        ax.set_xscale("log")
    ax.set_ylabel("density per log10 x" if log_x else "density")
    return ax
