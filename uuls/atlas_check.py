"""Error of the light-curve atlas against the direct element integral (study 2 notebook 3, study 3 notebook 2).

    jets, tv = random_jets(40, seed=5)                    # theta_c log-uniform over the atlas range, other parameters from their priors
    ref = direct_ratios(jets, tv, n_jobs=2)               # (n, 12) anchored ratio at T_OBS, cached ("atlas_check_direct")
    err = max_error(atlas.Atlas.load("slim_p_x"), jets, tv, ref)    # (n,) max |log10 atlas / direct| over T_OBS [dex]
    summary(err)                                          # median, 90%, max, fraction above 0.05 and 0.1 dex

`controlled_jets` puts every parameter except theta_c on an atlas node (theta_v on an integer degree) and theta_c at fixed
fractions of a node gap, which isolates the error of the theta_c interpolation. The direct integral is
`atlas.Direct` (~0.4 s per jet and angle); its results use the same cache keys as studies/2_model_ul/3_atlas.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import cache
from .grbmodel import atlas as A, recipe

T_OBS = np.geomspace(60.0, 86400.0, 12)      # observer-frame-like times, 1 min to 1 day [s]
TOLERANCE_DEX = 0.05                           # design Sec. 6.3
TOLERANCE_FRACTION = 0.10                      # at most this fraction of the jets above the tolerance


def random_jets(n: int, seed: int = 5, spec: A.AtlasSpec | None = None):
    """n random jets as in studies/2_model_ul/3_atlas: theta_c log-uniform over the spec's range, Gamma_c, beta2, p from their
    (clipped) priors, E_gamma_iso log-uniform 1e49-1e53 erg, theta_v uniform in cos. -> (dict of (n,) arrays, theta_v (n,) deg)."""
    spec = spec or A.SLIM_P
    rng = np.random.default_rng(seed)
    lo, hi = np.log10(min(spec.theta_c)), np.log10(max(spec.theta_c))
    jets = {"theta_c": 10 ** rng.uniform(lo, hi, n),
            "Gamma_c": np.clip(recipe.population_prior("Gamma_c").sample(rng, n), spec.Gamma_c[0], spec.Gamma_c[-1]),
            "beta2": np.clip(recipe.population_prior("beta2").sample(rng, n), -3.0, -0.5),
            "E_gamma_iso": 10 ** rng.uniform(49, 53, n),
            "p": np.clip(recipe.population_prior("p").sample(rng, n), 1.8, 2.6)}
    return jets, np.degrees(np.arccos(rng.uniform(0, 1, n)))


def controlled_jets(n: int, seed: int = 11, spec: A.AtlasSpec | None = None, fractions=(0.25, 0.5, 0.75), gap_stride: int = 1):
    """n jets with Gamma_c, beta2 on nodes, p in {2.0, 2.2, 2.4}, E_gamma_iso = 1e51 erg, theta_v an integer degree (cos-uniform), and
    theta_c at one of `fractions` of the gap between two neighbouring nodes `gap_stride` apart (in log). -> (list of n jet dicts, theta_v)."""
    spec = spec or A.SLIM_P
    rng = np.random.default_rng(seed)
    nodes = np.log10(spec.theta_c)
    k = rng.integers(0, nodes.size - gap_stride, n)
    f = rng.choice(fractions, n)
    tc = 10 ** (nodes[k] + f * (nodes[k + gap_stride] - nodes[k]))
    g, b, p = rng.choice(spec.Gamma_c, n), rng.choice(spec.beta2, n), rng.choice([2.0, 2.2, 2.4], n)
    tv = np.round(np.degrees(np.arccos(rng.uniform(0, 1, n))))
    jets = [{"theta_c": float(tc[i]), "Gamma_c": float(g[i]), "beta2": float(b[i]), "p": float(p[i]), "E_gamma_iso": 1e51}
            for i in range(n)]
    return jets, tv


def _direct_one(args):
    jet, tv = args
    direct = A.Direct()
    params = {"jet": jet, "theta_v": tv, "t": T_OBS, "model": direct.describe()}
    return cache.cached("atlas_check_direct", params, lambda: direct.anchor_ratio([tv], T_OBS, jet)[0], verbose=False)


def as_list(jets, n=None) -> list:
    """A dict of (n,) arrays as a list of dicts of floats (a list is returned unchanged)."""
    if isinstance(jets, list):
        return jets
    n = len(next(iter(jets.values())))
    return [{k: float(v[i]) for k, v in jets.items()} for i in range(n)]


def direct_ratios(jets, theta_v, n_jobs: int = 1) -> np.ndarray:
    """Direct anchored light curves at T_OBS for each jet and viewing angle (cached per jet). -> (n, len(T_OBS))."""
    todo = [(j, float(t)) for j, t in zip(as_list(jets), theta_v)]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_direct_one, todo, chunksize=2))
    else:
        res = [_direct_one(a) for a in todo]
    return np.array(res)


def max_error(model, jets, theta_v, ref) -> np.ndarray:
    """max over T_OBS of |log10 model / direct| for each jet. model: a LightCurveModel (Atlas). -> (n,) dex."""
    return np.array([np.max(np.abs(np.log10(model.anchor_ratio([tv], T_OBS, j)[0] / r)))
                     for j, tv, r in zip(as_list(jets), theta_v, ref)])


def summary(err, tolerance: float = TOLERANCE_DEX) -> dict:
    """median, 90% quantile, max, fraction above `tolerance` and above twice it. -> dict."""
    e = np.asarray(err, float)
    return {"n": int(e.size), "median": float(np.median(e)), "q90": float(np.quantile(e, 0.9)), "max": float(e.max()),
            "frac_above": float(np.mean(e > tolerance)), "frac_above_2x": float(np.mean(e > 2 * tolerance))}
