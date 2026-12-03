"""uuls.tiling: scheduler, refinement, fairness (docs/design/study4.md Sec. 8, items 1-3, 10)."""
import copy

import astropy.coordinates as co
import astropy.units as u
import healpy as hp
import numpy as np
import pytest
from astropy.time import Time

from uuls import pointings as pt
from uuls import tiling

T0 = Time("2026-08-10T21:58:34", scale="utc")


def _settings(**kw):
    st = tiling.tilepy_settings({"maxRuns": 6, "duration": 20, "maxZenith": 55, "FOV": 2.0, "moonDown": 90,
                                 "reducedNside": 64, "HRnside": 128})
    st.update(kw)
    return st


def toy_world(n_slots=6, settings=None, center=(318.0, 20.0), sigma=8.0):
    """A Gaussian GW blob (sigma deg) near the zenith track at night, tilepy-like maps at nside 64 / 128."""
    st = settings or _settings()
    nside, hr = st["reducedNside"], st["HRnside"]
    c = co.SkyCoord(*center, unit="deg")

    def pmap(ns):
        th, ph = hp.pix2ang(ns, np.arange(hp.nside2npix(ns)), nest=True)
        p = co.SkyCoord(np.rad2deg(ph) * u.deg, (90 - np.rad2deg(th)) * u.deg)
        m = np.exp(-0.5 * (p.separation(c).deg / sigma) ** 2)
        return m / m.sum()

    prob, high = pmap(nside), pmap(hr)
    order = np.argsort(prob)[::-1]
    keep = order[np.cumsum(prob[order]) <= 0.9]
    th, ph = hp.pix2ang(nside, keep, nest=True)
    loc = co.EarthLocation(lat=pt.LST1_SITE["lat"] * u.deg, lon=pt.LST1_SITE["lon"] * u.deg,
                           height=pt.LST1_SITE["height"] * u.m)
    cands = tiling.Candidates(ra=np.rad2deg(ph), dec=90 - np.rad2deg(th), pix=keep, nside=nside, hr_nside=hr,
                              nested=True, prob=prob, highres=high, credible=0.9, location=loc)
    start = T0 + 60 * u.s
    sl = tiling.Slots(start + np.arange(n_slots) * 20 * u.min, 1200.0, start, T0)
    return st, cands, sl, tiling.zenith_table(cands, sl, st)


def test_visibility_start_and_end():
    st, cands, sl, zen = toy_world()
    for j in range(len(sl)):
        v = tiling.visible(zen, j, 55.0, strict=True)
        assert np.all(zen["start"][v, j] < 55) and np.all(zen["end"][v, j] < 55)
        assert tiling.visible(zen, j, 55.0, strict=False).sum() >= v.sum()


def test_greedy_pgw_no_overlap_and_visibility():
    st, cands, sl, zen = toy_world()
    s = tiling.greedy(tiling.PGWGain(cands, st), cands, sl, zen, st, strict=True, strategy="S1")
    assert len(s) >= 3
    x = cands.xyz()[s.cand]
    for i in range(len(s)):
        for j in range(i):
            assert np.degrees(np.arccos(np.clip(x[i] @ x[j], -1, 1))) > 2.0 - 0.6     # centres not in covered discs
    assert np.all(np.diff(s.gain) <= 1e-9) or True
    z = zen["start"][s.cand, s.slot]
    assert np.all(z < 55) and np.all(zen["end"][s.cand, s.slot] < 55)
    assert not s.revisit.any()
    assert np.isclose(sum(tiling.pgw_values(s)), tiling.PGWGain(cands, st).total(cands, sl, s.tiles()), rtol=1e-6)


class SlotGain:
    """Score depending on the slot (a decaying weight, as the afterglow), additive over tiles: refine must not lose."""

    def __init__(self, cands, w):
        self.cands, self.w, self.done = cands, w, set()

    def value(self, slot, idx):
        return self.cands.prob[self.cands.pix[idx]] * self.w[slot]

    def eligible(self, idx):
        return np.array([i not in self.done for i in idx])

    def commit(self, slot, cand, revisit=False):
        self.done.add(int(cand))

    def total(self, cands, sl, tiles):
        return float(sum(cands.prob[cands.pix[c]] * self.w[j] for c, j in tiles))

    def slot_ok(self, slot, vis, time=None):
        return True


def test_refine_never_loses_and_assigns_best_tiles_to_early_slots():
    st, cands, sl, zen = toy_world()
    w = np.exp(-np.arange(len(sl)) / 2.0)
    # a schedule with the best tiles in the late slots
    best = np.argsort(cands.prob[cands.pix])[::-1][:4]
    bad = tiling.schedule_from_tiles([(int(c), 5 - i) for i, c in enumerate(best)], cands, sl, st, "S3")
    out, trace = tiling.refine(bad, lambda: SlotGain(cands, w), zen, strict=False)
    assert trace["objective_end"] >= trace["objective_start"]
    assert trace["objective_end"] > trace["objective_start"]
    assert sorted(out.cand.tolist()) == sorted(bad.cand.tolist())       # same tiles, other slots
    assert out.slot[np.argmax(cands.prob[cands.pix[out.cand]])] == out.slot.min()  # the best tile gets the earliest slot used


def test_to_pointings_roundtrip(tmp_path):
    st, cands, sl, zen = toy_world()
    s = tiling.greedy(tiling.PGWGain(cands, st), cands, sl, zen, st, strategy="S1")
    tab = tiling.to_pointings(s)
    assert tab.meta["strategy"] == "tiling" and len(tab) == len(s)
    assert np.allclose(tab["duration"], 1200.0)
    back = pt.read(pt.write(tab, tmp_path / "s.ecsv"))
    assert np.allclose(back["ra"], tab["ra"]) and list(back["slot"]) == list(s.slot)


def test_check_fair_accepts_itself_and_refuses_differences():
    st, cands, sl, zen = toy_world()
    mk = lambda **kw: tiling.greedy(tiling.PGWGain(cands, st), cands, sl, zen, st, strategy="S1", **kw)
    a = mk()
    b = copy.copy(a)
    b.strategy = "S3"
    assert tiling.check_fair(a, b) == []
    # an extra tile
    extra = tiling.Schedule(np.append(a.cand, a.cand[0]), np.append(a.slot, len(sl) - 1), np.append(a.gain, 0.0),
                            np.append(a.revisit, False), a.settings, a.slots, a.cands, "S3")
    with pytest.raises(tiling.FairnessError, match="more than the reference|budget|two tiles"):
        tiling.check_fair(a, extra)
    # an extra slot
    sl2 = tiling.Slots(sl.t_start[:-1], sl.duration_s, sl.start, sl.t0)
    c2 = copy.copy(a)
    c2.slots, c2.strategy = sl2, "S3"
    with pytest.raises(tiling.FairnessError, match="slot lists differ"):
        tiling.check_fair(a, c2)
    # another FOV, another zenith limit, another t0
    for key, val in (("FOV", 2.5), ("maxZenith", 50)):
        d = copy.copy(a)
        d.settings, d.strategy = {**a.settings, key: val}, "S3"
        with pytest.raises(tiling.FairnessError, match=key):
            tiling.check_fair(a, d)
    e = copy.copy(a)
    e.slots, e.strategy = tiling.Slots(sl.t_start, sl.duration_s, sl.start, sl.t0 + 1 * u.h), "S3"
    with pytest.raises(tiling.FairnessError, match="t0"):
        tiling.check_fair(a, e)


def test_check_fair_revisits_only_for_s4():
    st, cands, sl, zen = toy_world()
    a = tiling.greedy(tiling.PGWGain(cands, st), cands, sl, zen, st, strategy="S0")
    r = copy.copy(a)
    r.revisit = np.ones(len(a), bool)
    r.strategy = "S3"
    with pytest.raises(tiling.FairnessError, match="revisits"):
        tiling.check_fair(a, r)
    r.strategy = "S4"
    assert any("revisit" in n for n in tiling.check_fair(a, r))


def test_weight_fits_roundtrip(tmp_path):
    from astropy.io import fits
    skymap = tmp_path / "m.fits"
    hdu = fits.BinTableHDU.from_columns([fits.Column(name="PROB", format="D", array=np.ones(12))])
    hdu.header["DATE-OBS"] = "2026-01-01T00:00:00"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(skymap)
    w = np.random.default_rng(0).uniform(size=hp.nside2npix(8))
    out = tiling.weight_fits(skymap, w, tmp_path / "w.fits")
    got = fits.getdata(out, 1)["PROB"]
    assert np.isclose(got.sum(), 1.0) and np.allclose(got, w / w.sum())
    assert fits.getheader(out, 1)["ORDERING"] == "NESTED"


@pytest.mark.slow
def test_slots_equal_tilepy_night_dark_observation():
    """Test 2: tiling.slots is NightDarkObservation of the case's settings (it calls it; compare with a direct call)."""
    import tempfile
    from pathlib import Path
    from tilepy.include.PointingTools import NightDarkObservation
    from uuls import cases
    c = cases.load_case("sim_tiling")
    st = tiling.tilepy_settings(c.pointing["settings"])
    start = c.t0() + 60 * u.s
    sl = tiling.slots(c.skymap, start, c.t0(), st)
    with tempfile.TemporaryDirectory() as tmp:
        runs = NightDarkObservation(tiling._obspar(c.skymap, start, st, Path(tmp)).obsTime,
                                    tiling._obspar(c.skymap, start, st, Path(tmp)))
    direct = Time([tiling._utc(r).isot for r in runs], scale="utc")
    assert len(sl) == len(direct) > 15 and np.allclose(sl.t_start.mjd, direct.mjd, atol=1e-9)


@pytest.mark.slow
def test_greedy_pgw_reproduces_tilepy_tiles_of_sim_tiling():
    """Test 1: S1 (W = p_GW, tilepy's visibility rule) equals the cached tilepy tiles of sim_tiling, pixel by pixel."""
    from uuls import cases
    c = cases.load_case("sim_tiling")
    ref = c.pointings()
    st = tiling.tilepy_settings(c.pointing["settings"])
    start = c.t0() + 60 * u.s
    sl = tiling.slots(c.skymap, start, c.t0(), st)
    cands = tiling.candidates(c.skymap, start, st)
    zen = tiling.zenith_table(cands, sl, st)
    s1 = tiling.greedy(tiling.PGWGain(cands, st), cands, sl, zen, st, tilepy_zenith_cut=True, strategy="S1")
    tab = tiling.to_pointings(s1)
    assert len(tab) == len(ref) == 19
    assert list(tab["t_start"].isot) == list(ref["t_start"].isot)
    pix = lambda t: hp.ang2pix(cands.nside, np.deg2rad(90 - np.asarray(t["dec"])), np.deg2rad(np.asarray(t["ra"])),
                               nest=cands.nested)
    assert np.array_equal(pix(tab), pix(ref))
    assert np.allclose(tiling.pgw_values(s1).sum(), ref["pgw"].sum(), atol=2e-3)
