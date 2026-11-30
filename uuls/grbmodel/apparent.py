"""Apparent-structure light-curve model (Ronchini et al. 2024, ApJL 970, L20, Eqs. 11-13).

Ronchini et al. describe the jet by its apparent (isotropic-equivalent) luminosity as seen from
the viewing angle, L(theta_v) = L0 l(theta_v), with

    top-hat   (Eq. 11)  l = 1 for theta_v <= theta_c, 0 beyond (no off-axis tail)
    Gaussian  (Eq. 12)  l = exp(-theta_v^2 / (2 theta_c^2))
    power law (Eq. 13)  l = 1 / (1 + (theta_v / theta_c)^s)

Their model is time independent (prompt emission). For the TeV afterglow the same angular
profile multiplies an on-axis power-law decay anchored at t_a (rest frame):

    anchor_ratio(theta_v, t') = l(theta_v; theta_c, s) (t' / t_a)^beta2

so L_TeV_11h plays the role of L0 at t' = t_a = 11 h, and beta2 (the recipe's decay index)
carries it to the observation. No rise, no deceleration, no off-axis peak delay: this is the
"apparent" counterpart of the element integral (atlas.Direct / atlas.Atlas), useful to compare
with Ronchini's constraints and as an analytic check (for a top-hat with L -> infinity the
detection probability tends to P(theta_v <= theta_c)).

`jets` keys used: theta_c (deg), beta2, and s (power law only; default S_DEFAULT).
"""
from __future__ import annotations

import numpy as np

from . import recipe

KINDS = ("tophat", "gaussian", "powerlaw")
S_DEFAULT = 4.0          # Ronchini et al. 2024 show s = 2 and 4


def angular_profile(theta_v_deg, theta_c_deg, kind: str = "gaussian", s=S_DEFAULT) -> np.ndarray:
    """l(theta_v) of Ronchini Eqs. 11-13. Arrays broadcast; angles in deg. -> array."""
    th = np.asarray(theta_v_deg, dtype=float)
    tc = np.asarray(theta_c_deg, dtype=float)
    if kind == "tophat":
        return (th <= tc).astype(float)
    if kind == "gaussian":
        return np.exp(-0.5 * (th / tc) ** 2)
    if kind == "powerlaw":
        return 1.0 / (1.0 + (th / tc) ** np.asarray(s, dtype=float))
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


class Apparent:
    """LightCurveModel: anchor_ratio = l(theta_v) (t'/t_a)^beta2 (see module docstring).

    Apparent(kind="gaussian", anchor_time_s=recipe.T_ANCHOR_S)."""

    def __init__(self, kind: str = "gaussian", anchor_time_s: float = recipe.T_ANCHOR_S):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self.anchor_time_s = float(anchor_time_s)

    def anchor_ratio(self, theta_v_deg, t_rest_s, jets) -> np.ndarray:
        """theta_v (n,), t_rest_s (n_t,) or (n, n_t), jets (theta_c, beta2, s) -> (n, n_t)."""
        theta_v = np.atleast_1d(np.asarray(theta_v_deg, dtype=float))
        n = theta_v.size
        t = np.asarray(t_rest_s, dtype=float)
        t = np.broadcast_to(t if t.ndim == 2 else t[None, :], (n, t.shape[-1]))

        def get(name, default):
            return np.broadcast_to(np.asarray(jets.get(name, default), dtype=float), (n,))

        tc, b2, s = get("theta_c", recipe.BENCHMARK["theta_c"]), get("beta2", recipe.BENCHMARK["beta2"]), \
            get("s", S_DEFAULT)
        lv = angular_profile(theta_v, tc, self.kind, s)
        return lv[:, None] * (t / self.anchor_time_s) ** b2[:, None]

    def describe(self) -> dict:
        return {"model": "apparent", "kind": self.kind, "anchor_time_s": self.anchor_time_s,
                "source": "Ronchini et al. 2024 Eqs. 11-13 x (t'/t_a)^beta2"}
