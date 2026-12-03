"""uuls.tiling.merit: the figure of merit C(S) and the conditional-on-region trap (docs/design/study4.md Secs. 1, 7; tests 4-6)."""
import numpy as np
import pytest

from uuls import priors as P
from uuls import tiling

PB = 0.5
X = (np.arange(20) + 0.5) / 20


def lik_of(pdet, region_prob, p_bkg=PB):
    return {"axes": ["x"], "values": [X], "spacing": ["lin"], "L": 1.0 - np.asarray(pdet, float),
            "L0": 1.0 - p_bkg, "p_bkg": p_bkg, "region_prob": region_prob, "option": "A", "headline_cl": 0.9}


PRIORS = {"x": P.from_spec({"dist": "uniform", "min": 0.0, "max": 1.0, "source": "test"}, "x")}


def test_convention_trap_small_deep_region_wins_F1_but_not_C():
    # A: a small, deep region (P_R = 0.05): strong conditional exclusion for x > 0.2
    pdet_a = np.where(X > 0.2, 0.97, PB)
    # B: a large, shallow one (P_R = 0.7)
    pdet_b = np.where(X > 0.2, 0.70, PB)
    a = tiling.merit(lik_of(pdet_a, 0.05), PRIORS)
    b = tiling.merit(lik_of(pdet_b, 0.70), PRIORS)
    assert a["F1_mass"] > b["F1_mass"]                                  # F1 prefers the small deep region
    assert b["C"] > a["C"]                                              # C does not
    pbar_a = np.mean(pdet_a)                                            # uniform prior, 20 equal cells
    assert a["C"] == pytest.approx(0.05 * (pbar_a - PB) / (1 - PB), rel=1e-9)
    assert a["F2_mass"] == 0.0 and b["F2_mass"] == 0.0                  # no unconditional 90% exclusion at these P_R
    assert 0 <= a["F4"] <= 1.0 + 1e-9 and a["F5"] >= 0


def test_floor_zero_exposure_gives_exactly_zero_merit():
    m = tiling.merit(lik_of(np.full(20, PB), 0.8), PRIORS)
    assert m["C"] == pytest.approx(0.0, abs=1e-12)
    assert m["F5"] == pytest.approx(0.0, abs=1e-12)                      # P_full = p_bkg everywhere: no information
    assert m["F1_mass"] == 0.0
    assert m["F4"] == pytest.approx(1.0)
    full = 0.8 * np.full(20, PB) + 0.2 * PB
    assert np.allclose(full, PB)                                         # P_full = P_bkg


def test_C_is_additive_over_disjoint_regions_at_fixed_threshold():
    # two disjoint tiles, each seeing a different part of the parameter space and covering P_R = 0.2 and 0.3 of the map.
    # at fixed Lambda* the probability of detecting a source is the sum of the excess of each tile (rare overlaps neglected)
    ex1, ex2 = np.where(X > 0.5, 0.4, 0.0), np.where(X > 0.2, 0.2, 0.0)
    def c(pr, ex):
        return tiling.merit(lik_of(PB + (1 - PB) * ex, pr), PRIORS)["C"]
    combined = tiling.merit(lik_of(PB + (1 - PB) * (0.2 * ex1 + 0.3 * ex2) / 0.5, 0.5), PRIORS)["C"]
    assert combined == pytest.approx(c(0.2, ex1) + c(0.3, ex2), rel=1e-9)
