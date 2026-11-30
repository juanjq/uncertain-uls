"""Scheduling for study 4: one greedy scheduler, several scores (docs/study4_design.md Secs. 4, 5, 7).

    st = tilepy_settings({"maxRuns": 20, "duration": 20, "maxZenith": 55, "FOV": 2.0, "moonDown": 90})
    sl = slots(skymap, start, t0, st)                  # the dark-time slots, tilepy's own list
    cands = candidates(skymap, start, st)              # centres of the 90% region, tilepy's own grid
    zen = zenith_table(cands, sl, st)
    s1 = greedy(PGWGain(cands, st), cands, sl, zen, st, strategy="S1")   # reproduces tilepy 2D (test 1)
    s3 = greedy(weight_model, cands, sl, zen, st, strict=True, strategy="S3")   # model-aware: Gain from uuls.planning
    pointings = to_pointings(s3)                       # Pointings table, strategy "tiling"

Why our own scheduler (design Sec. 0.2). tilepy 2D scores each candidate by the GW probability in a disc and takes the
best one slot after slot. It cannot take a weight that depends on the slot (afterglow fading, zenith of the slot),
so the model-aware strategies cannot be run through it. The scheduler here reuses tilepy's slot list
(`NightDarkObservation`), candidate grid (`GetRegionPixReduced`), HEALPix maps and visibility test; the only thing a
strategy changes is the `Gain` object that scores (candidate, slot). With `PGWGain` and no end-of-slot check the
scheduler reproduces the tilepy tiles pixel by pixel (tests/test_tiling.py), so any later difference comes from the
score.

A `Gain` is the interface of a score:
    value(slot, idx) -> (len(idx),)  score of the candidates `idx` at slot `slot`, given the tiles committed so far
    eligible(idx) -> bool (len(idx),) False for candidates the strategy refuses (tilepy: centre already covered)
    slot_ok(slot, vis) -> bool       tilepy's `ZenithAngleCut` (only PGWGain needs it)
    commit(slot, cand, revisit)      record a tile
    total(cands, slots_, tiles) -> float   score of a whole set of (cand, slot) tiles from scratch (for refine)
    copy() -> Gain                   an independent copy of the current state

Scores and revisits. A tile whose centre is within `link_deg` of an earlier one is a revisit (its counts stack on
that field, `uuls.fields`); tilepy never does this (its candidate must have an uncovered centre pixel), so revisits are
allowed only when `revisits=True` (strategy S4, flagged in the schedule and in `check_fair`).

Refinement (`refine`, design Sec. 4.3). Keep the chosen tiles, reassign them to slots with a linear assignment on the
stand-alone value matrix (tile x slot, invisible = -inf), accept the result if the full objective improves, then try
single-tile swaps and moves to empty slots until nothing improves. The objective is `Gain.total` of the whole set, so
overlaps are counted.

Fairness (design Sec. 5): `check_fair(a, b)` raises `FairnessError` unless the two schedules share t0, start delay, slot
list, tile radius, maximum zenith, candidate grid, instrument settings and tile budget.
"""
from __future__ import annotations

import copy
import datetime as dt
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import astropy.coordinates as co
import astropy.units as u
import healpy as hp
import numpy as np
import yaml
from astropy.time import Time
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from . import cache, paths
from . import pointings as pt

VERSION = 1


class FairnessError(ValueError):
    """Two schedules differ in something the comparison holds fixed (design Sec. 5)."""


# --------------------------------------------------------------------------------------------
# settings, slots, candidates

def tilepy_settings(overrides: dict | None = None) -> dict:
    """tilepy settings of the LST-1 2D tiling: `pointings.TILEPY_LST1` updated by `overrides` (a case's
    `pointings.settings`). In: dict or None. Out: dict (a copy)."""
    cfg = dict(pt.TILEPY_LST1)
    cfg.update(overrides or {})
    return cfg


def _utc(d) -> Time:
    """A (possibly tz-aware) datetime as astropy Time, UTC."""
    if getattr(d, "tzinfo", None) is not None:
        d = d.astimezone(dt.timezone.utc).replace(tzinfo=None)
    return Time(d, scale="utc")


@dataclass(eq=False)
class Slots:
    """Dark-time run slots. t_start: Time (n,), UTC; duration_s: slot length; start: first possible run
    (t0 + start_delay); t0: merger time."""
    t_start: Time
    duration_s: float
    start: Time
    t0: Time

    def __len__(self):
        return len(self.t_start)

    @property
    def mid(self) -> Time:
        return self.t_start + 0.5 * self.duration_s * u.s

    @property
    def end(self) -> Time:
        return self.t_start + self.duration_s * u.s


@dataclass(eq=False)
class Candidates:
    """Candidate tile centres: the reduced-nside pixels inside the `credible` region of the map (tilepy's
    `GetRegionPixReduced`). ra, dec: (n,) deg; pix: (n,) pixel ids in the map's scheme at `nside`; prob, highres:
    tilepy's 2D probability maps at `nside` and `hr_nside` (map scheme); nested: scheme flag; credible: level."""
    ra: np.ndarray
    dec: np.ndarray
    pix: np.ndarray
    nside: int
    hr_nside: int
    nested: bool
    prob: np.ndarray = field(repr=False)
    highres: np.ndarray = field(repr=False)
    credible: float = 0.9
    location: object = field(default=None, repr=False)

    def __len__(self):
        return len(self.ra)

    @property
    def coords(self) -> co.SkyCoord:
        return co.SkyCoord(self.ra * u.deg, self.dec * u.deg, frame="icrs")

    def xyz(self) -> np.ndarray:
        return hp.ang2vec(0.5 * np.pi - np.deg2rad(self.dec), np.deg2rad(self.ra))


def _obspar(skymap_path, start: Time, settings: dict, outdir: Path):
    return pt._tilepy_obspar(Path(skymap_path), Time(start).utc, settings, outdir)


def slots(skymap_path, start, t0, settings: dict) -> Slots:
    """The slots tilepy would use: `NightDarkObservation(start, obspar)` with the case's settings (Sun below
    `sunDown`, Moon below `moonDown`, `maxNights`, runs of `duration` min, a last run shorter than `minDuration`
    dropped). Same object as tilepy's, so the same slots (test 2).
    In: skymap path (only to build the tilepy parameters), start (Time, first possible run), t0 (Time), settings.
    Out: Slots."""
    from tilepy.include.PointingTools import NightDarkObservation

    def compute():
        with tempfile.TemporaryDirectory() as tmp, pt._quiet():
            obspar = _obspar(skymap_path, start, settings, Path(tmp))
            runs = NightDarkObservation(obspar.obsTime, obspar)
        return [_utc(r).isot for r in runs]

    params = {"version": VERSION, "start": Time(start).utc.isot, "settings": settings}
    iso = cache.cached("tiling_slots", params, compute, verbose=False)     # ~40 s of skyfield set-up
    t = Time(iso, format="isot", scale="utc") if len(iso) else Time([], format="mjd")
    return Slots(t_start=t, duration_s=float(settings["duration"]) * 60.0, start=Time(start).utc, t0=Time(t0).utc)


def candidates(skymap_path, start, settings: dict, credible: float | None = None) -> Candidates:
    """Candidate centres of the `credible` region (default `settings["percentageMOC"]`, 0.9): tilepy's own
    `GetRegionPixReduced` on its `SkyMap` map at `reducedNside`, plus its maps at `reducedNside` and `HRnside`.
    In: skymap path, start (Time), settings, credible. Out: Candidates."""
    import tilepy.include.TilingDetermination  # noqa: F401
    from tilepy.include.MapManagement import SkyMap, create_map_reader
    from tilepy.include.PointingTools import GetRegionPixReduced

    credible = float(settings["percentageMOC"] if credible is None else credible)
    nside, hr = int(settings["reducedNside"]), int(settings["HRnside"])
    with tempfile.TemporaryDirectory() as tmp, pt._quiet():
        obspar = _obspar(skymap_path, start, settings, Path(tmp))
        raw = create_map_reader(obspar)
        sky = SkyMap(obspar, raw)
        prob = np.asarray(sky.getMap("prob", nside), float)
        highres = np.asarray(sky.getMap("prob", hr), float)
        ra, dec, _ = GetRegionPixReduced(prob, credible, nside, sky.scheme)
        location = obspar.location
    nested = bool(sky.is_nested)
    pix = hp.ang2pix(nside, 0.5 * np.pi - np.deg2rad(dec), np.deg2rad(ra), nest=nested)
    return Candidates(ra=np.asarray(ra, float), dec=np.asarray(dec, float), pix=np.asarray(pix), nside=nside,
                      hr_nside=hr, nested=nested, prob=prob, highres=highres, credible=credible, location=location)


def zenith_table(cands: Candidates, sl: Slots, settings: dict | None = None) -> dict:
    """Zenith angle of every candidate centre at the start, middle and end of every slot (deg), as astropy
    AltAz at the observatory of the tilepy settings (the transform tilepy applies at the slot start).
    Out: {"start", "mid", "end"} zenith and {"az_start", "az_mid", "az_end"} azimuth (deg): (n_cand, n_slot) float arrays."""
    loc = cands.location
    c = cands.coords
    out = {}
    for name, times in (("start", sl.t_start), ("mid", sl.mid), ("end", sl.end)):
        cols, azs = [], []
        for t in times:
            aa = c.transform_to(co.AltAz(obstime=t, location=loc))
            cols.append(90.0 - aa.alt.deg)
            azs.append(aa.az.deg)
        out[name] = np.array(cols).T if cols else np.zeros((len(c), 0))
        out["az_" + name] = np.array(azs).T if azs else np.zeros((len(c), 0))
    return out


def coverage_mask(zen: dict, cov: dict, margin: int = 1) -> np.ndarray:
    """(n_cand, n_slot) bool: simulst can simulate a run pointed at the candidate in the slot, tested at the start, middle and end
    of the run (`simdata.coverage_ok`, nearest grid cell and `margin` neighbours). Put it in `zen["ok"]` and `visible` applies it
    (docs/study4_design.md implementation note 8)."""
    from . import simdata

    ok = np.ones(zen["start"].shape, bool)
    for k in ("start", "mid", "end"):
        ok &= simdata.coverage_ok(cov, zen[k], zen["az_" + k], margin)
    return ok


def visible(zen: dict, slot: int, max_zenith: float, strict: bool = True) -> np.ndarray:
    """Candidates with zenith < max_zenith at the slot start (tilepy's rule) and, if `strict`, also at its end
    (design Sec. 4.3: stricter than tilepy; simulst refuses zenith >= 60 deg at any time of the run). -> bool."""
    ok = zen["start"][:, slot] < max_zenith
    if strict:
        ok &= zen["end"][:, slot] < max_zenith
    if "ok" in zen:                   # simulst coverage (coverage_mask)
        ok &= zen["ok"][:, slot]
    return ok


# --------------------------------------------------------------------------------------------
# schedules

@dataclass(eq=False)
class Schedule:
    """Result of a strategy, tiles in time order.

    cand, slot: (m,) int indices into `cands` and `slots`; gain: (m,) score at selection (units of the strategy's
    Gain); revisit: (m,) bool; settings: tilepy settings used; strategy: "S0".."S5"; meta: free dict (weight, model,
    credible, nsb, production, version, ...)."""
    cand: np.ndarray
    slot: np.ndarray
    gain: np.ndarray
    revisit: np.ndarray
    settings: dict
    slots: Slots
    cands: Candidates
    strategy: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.cand)

    @property
    def ra(self) -> np.ndarray:
        return self.cands.ra[self.cand]

    @property
    def dec(self) -> np.ndarray:
        return self.cands.dec[self.cand]

    @property
    def t_start(self) -> Time:
        return self.slots.t_start[self.slot]

    def tiles(self) -> list[tuple[int, int]]:
        return [(int(c), int(s)) for c, s in zip(self.cand, self.slot)]

    def replace(self, cand, slot, gain=None, revisit=None, **meta) -> "Schedule":
        order = np.argsort(slot, kind="stable")
        cand, slot = np.asarray(cand, int)[order], np.asarray(slot, int)[order]
        g = np.zeros(len(cand)) if gain is None else np.asarray(gain, float)[order]
        r = np.zeros(len(cand), bool) if revisit is None else np.asarray(revisit, bool)[order]
        return Schedule(cand, slot, g, r, self.settings, self.slots, self.cands, self.strategy,
                        {**self.meta, **meta})


def schedule_from_tiles(tiles, cands, sl, settings, strategy="", meta=None) -> Schedule:
    """Schedule from (cand, slot) pairs (any order). Revisits are detected from the centres (within link_deg of an
    earlier tile)."""
    tiles = sorted(tiles, key=lambda t: t[1])
    cand = np.array([t[0] for t in tiles], int)
    slot = np.array([t[1] for t in tiles], int)
    return Schedule(cand, slot, np.zeros(len(cand)), _revisit_flags(cands, cand), settings, sl, cands, strategy,
                    dict(meta or {}))


def _revisit_flags(cands, cand, link_deg=1.0) -> np.ndarray:
    xyz = cands.xyz()[cand]
    flags = np.zeros(len(cand), bool)
    cosl = np.cos(np.deg2rad(link_deg))
    for i in range(1, len(cand)):
        flags[i] = bool(np.any(xyz[:i] @ xyz[i] > cosl))
    return flags


def to_pointings(schedule: Schedule, obs_id_start: int = 1):
    """Pointings table (strategy "tiling") of a schedule: obs_id, ra, dec, t_start, duration (s) and the extra columns
    `slot` (index in the slot list), `gain` (score at selection), `revisit`. meta: t0, strategy "tiling",
    `schedule` (strategy id), `tilepy` (settings, as tilepy_2d writes them). In: Schedule. Out: Pointings."""
    s = schedule
    # tilepy writes run times to the whole second (strftime); the same here, so that S0 and S1 have identical runs
    t_sec = Time([t.strftime("%Y-%m-%dT%H:%M:%S") for t in s.t_start.utc.to_datetime()], format="isot", scale="utc") \
        if len(s) else s.t_start
    tab = pt.make(s.ra, s.dec, t_sec, s.slots.duration_s, "tiling", t0=s.slots.t0,
                  obs_id=np.arange(obs_id_start, obs_id_start + len(s)), slot=s.slot.astype(int),
                  gain=s.gain.astype(float), revisit=s.revisit.astype(bool))
    tab.meta["schedule"] = s.strategy
    tab.meta["tilepy"] = {k: s.settings[k] for k in ("FOV", "maxZenith", "duration", "maxRuns", "sunDown",
                                                       "moonDown", "useGreytime", "minProbcut", "reducedNside",
                                                       "HRnside") if k in s.settings}
    tab.meta["window_start"] = s.slots.start.isot
    return tab


# --------------------------------------------------------------------------------------------
# the tilepy score and the greedy loop

class PGWGain:
    """tilepy 2D score (S0/S1): GW probability of the HR pixels within `FOV` of the candidate that earlier tiles have
    not covered. A candidate whose centre pixel (reduced nside) is covered is not eligible, as in
    `ComputeProbability2D` (design Sec. 4.1). `slot_ok` is tilepy's `ZenithAngleCut` (the probability of the pixels
    visible at the slot start must reach `minProbcut`). Revisits are never eligible here.

    In: cands, settings (FOV, minProbcut, maxZenith). Disc membership is built once (sparse candidate x HR pixel)."""

    def __init__(self, cands: Candidates, settings: dict, location=None):
        self.cands = cands
        self.settings = settings
        radius = np.deg2rad(float(settings["FOV"]))
        xyz = cands.xyz()
        rows, cols = [], []
        for i, v in enumerate(xyz):
            d = hp.query_disc(cands.hr_nside, v, radius, nest=cands.nested)
            rows.append(np.full(len(d), i))
            cols.append(d)
        npix = hp.nside2npix(cands.hr_nside)
        self.disc = sparse.csr_matrix((np.ones(sum(map(len, rows)), np.float32),
                                       (np.concatenate(rows), np.concatenate(cols))), shape=(len(cands), npix))
        self.remaining = cands.highres.copy()
        self.covered_red = np.zeros(hp.nside2npix(cands.nside), bool)
        self._vis_pix = None
        self._vis_prob = {}

    def copy(self) -> "PGWGain":
        g = object.__new__(PGWGain)
        g.__dict__.update(self.__dict__)
        g.remaining = self.remaining.copy()
        g.covered_red = self.covered_red.copy()
        return g

    def eligible(self, idx) -> np.ndarray:
        return ~self.covered_red[self.cands.pix[idx]]

    def value(self, slot: int, idx) -> np.ndarray:
        return np.asarray(self.disc[idx] @ self.remaining, float)

    def commit(self, slot: int, cand: int, revisit: bool = False) -> None:
        hr = self.disc[cand].indices
        self.remaining[hr] = 0.0
        v = self.cands.xyz()[cand]
        red = hp.query_disc(self.cands.nside, v, np.deg2rad(float(self.settings["FOV"])), nest=self.cands.nested)
        self.covered_red[red] = True

    def slot_ok(self, slot: int, vis: np.ndarray, time: Time | None = None) -> bool:
        """tilepy ZenithAngleCut: probability of the reduced-nside pixels with zenith < maxZenith at the slot start
        >= minProbcut. Pixels without probability are skipped (they add nothing to the sum)."""
        if time is None:
            return bool(vis.any())
        if slot in self._vis_prob:
            return self._vis_prob[slot] >= float(self.settings["minProbcut"])
        if self._vis_pix is None:
            self._vis_pix = np.flatnonzero(self.cands.prob > 0)
            th, ph = hp.pix2ang(self.cands.nside, self._vis_pix, nest=self.cands.nested)
            self._vis_coord = co.SkyCoord(np.rad2deg(ph) * u.deg, (90.0 - np.rad2deg(th)) * u.deg, frame="icrs")
        alt = self._vis_coord.transform_to(co.AltAz(obstime=time, location=self.cands.location)).alt.deg
        p = float(self.cands.prob[self._vis_pix][alt >= 90.0 - float(self.settings["maxZenith"])].sum())
        self._vis_prob[slot] = p
        return p >= float(self.settings["minProbcut"])

    def total(self, cands, slots_, tiles) -> float:
        hit = np.zeros(self.remaining.size, bool)
        for c, _ in tiles:
            hit[self.disc[c].indices] = True
        return float(self.cands.highres[hit].sum())


def greedy(gain, cands: Candidates, sl: Slots, zen: dict, settings: dict, *, strict: bool = False,
           min_gain: float | None = None, max_runs: int | None = None, revisits: bool = False,
           tilepy_zenith_cut: bool = False, strategy: str = "", meta: dict | None = None) -> Schedule:
    """Greedy scheduler: for every slot in time order, take the visible, eligible candidate of largest gain and keep
    the tile if its gain is >= `min_gain` (tilepy: `minProbcut`), up to `max_runs` tiles (tilepy: `maxRuns`).

    In: gain (a Gain, mutated: pass a copy to keep the original), cands, slots, zen (zenith_table), settings, strict
    (zenith limit also at the slot end), min_gain (default settings["minProbcut"]), max_runs (default
    settings["maxRuns"]), revisits (allow candidates within link_deg of earlier tiles; the Gain must handle them),
    tilepy_zenith_cut (call `gain.slot_ok(slot, vis, time)`, the `ZenithAngleCut` of tilepy), strategy, meta.
    Out: Schedule (tiles in time order). Revisit tiles are flagged."""
    min_gain = float(settings["minProbcut"]) if min_gain is None else float(min_gain)
    max_runs = int(settings["maxRuns"]) if max_runs is None else int(max_runs)
    max_z = float(settings["maxZenith"])
    cand, slot, gains = [], [], []
    for j in range(len(sl)):
        if len(cand) >= max_runs:
            break
        vis = visible(zen, j, max_z, strict)
        if tilepy_zenith_cut and not gain.slot_ok(j, vis, sl.t_start[j]):
            continue
        idx = np.flatnonzero(vis)
        if idx.size == 0:
            continue
        if not revisits:
            idx = idx[gain.eligible(idx)]
        if idx.size == 0:
            continue
        v = gain.value(j, idx)
        b = int(np.argmax(v))
        if v[b] < min_gain:
            continue
        cand.append(int(idx[b]))
        slot.append(j)
        gains.append(float(v[b]))
        gain.commit(j, int(idx[b]), False)
    cand, slot = np.array(cand, int), np.array(slot, int)
    return Schedule(cand, slot, np.array(gains, float), _revisit_flags(cands, cand), settings, sl, cands, strategy,
                    {"version": VERSION, **(meta or {})})


def pgw_values(schedule: Schedule) -> np.ndarray:
    """GW probability of each tile not already covered by an earlier one (tilepy's `PGW` column), from the HR map and
    the disc of radius FOV. -> (m,)."""
    g = PGWGain(schedule.cands, schedule.settings)
    out = []
    for c, s in zip(schedule.cand, schedule.slot):
        out.append(float(g.value(int(s), np.array([c]))[0]))
        g.commit(int(s), int(c))
    return np.array(out)


# --------------------------------------------------------------------------------------------
# refinement

def refine(schedule: Schedule, gain_factory, zen: dict, *, strict: bool = True, max_sweeps: int = 10,
           value=None) -> tuple[Schedule, dict]:
    """Better slot assignment for the tiles of `schedule` (design Sec. 4.3).

    1. Value matrix V[t, j] (tile t at slot j alone, `value(j, np.array([c]))` of a fresh Gain, -inf if not
       visible) and `scipy.optimize.linear_sum_assignment` on -V: the best one-to-one assignment of the tiles to
       slots. Accepted if the full objective (`Gain.total` of the set, overlaps counted) does not fall.
    2. Single-tile moves (to a free slot) and swaps of two tiles' slots, best improvement first, until no change
       improves the objective by more than 1e-9 or `max_sweeps` sweeps.
    Tiles never change centre; the number of tiles and the slot list are unchanged (fairness).

    In: schedule, gain_factory() -> a fresh Gain (no tiles committed), zen, strict (visibility at the slot end),
    max_sweeps, value (optional callable (j, idx) -> scores overriding the fresh Gain's value for step 1).
    Out: (Schedule, trace dict: objective before, after assignment, after swaps, n_moves, n_swaps, sweeps)."""
    cands, sl, settings = schedule.cands, schedule.slots, schedule.settings
    max_z = float(settings["maxZenith"])
    tiles = [(int(c), int(s)) for c, s in zip(schedule.cand, schedule.slot)]
    nj = len(sl)
    vis = np.array([visible(zen, j, max_z, strict) for j in range(nj)]).T     # (n_cand, n_slot)
    fresh = gain_factory()
    val = (lambda j, idx: fresh.value(j, idx)) if value is None else value

    def objective(ts):
        return float(gain_factory().total(cands, sl, ts))

    base = objective(tiles)
    trace = {"objective_start": base}
    V = np.full((len(tiles), nj), -np.inf)
    for t, (c, _) in enumerate(tiles):
        for j in range(nj):
            if vis[c, j]:
                V[t, j] = float(val(j, np.array([c]))[0])
    big = 1e6
    cost = np.where(np.isfinite(V), -V, big)
    rows, cols = linear_sum_assignment(cost)
    cand_tiles = [(tiles[t][0], int(j)) for t, j in zip(rows, cols) if np.isfinite(V[t, j])]
    best = tiles
    if len(cand_tiles) == len(tiles):
        o = objective(cand_tiles)
        trace["objective_assignment"] = o
        if o >= base - 1e-12:
            best, base = cand_tiles, o
    else:
        trace["objective_assignment"] = base
    n_moves = n_swaps = 0
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        improved = False
        used = {j for _, j in best}
        best_o, best_change = base, None
        for t, (c, j) in enumerate(best):
            for j2 in range(nj):
                if j2 != j and j2 not in used and vis[c, j2]:
                    trial = best[:t] + [(c, j2)] + best[t + 1:]
                    o = objective(trial)
                    if o > best_o + 1e-9:
                        best_o, best_change = o, ("move", trial)
            for t2 in range(t + 1, len(best)):
                c2, j2 = best[t2]
                if vis[c, j2] and vis[c2, j]:
                    trial = list(best)
                    trial[t], trial[t2] = (c, j2), (c2, j)
                    o = objective(trial)
                    if o > best_o + 1e-9:
                        best_o, best_change = o, ("swap", trial)
        if best_change is not None:
            kind, best = best_change
            base = best_o
            n_moves += kind == "move"
            n_swaps += kind == "swap"
            improved = True
        if not improved:
            break
    trace.update(objective_end=base, n_moves=n_moves, n_swaps=n_swaps, sweeps=sweeps)
    out = schedule_from_tiles(best, cands, sl, settings, schedule.strategy, schedule.meta)
    out.meta["refined"] = True
    return out, trace


# --------------------------------------------------------------------------------------------
# fairness

_FIXED_SETTINGS = ("FOV", "maxZenith", "duration", "reducedNside", "HRnside", "sunDown", "moonDown", "useGreytime",
                   "maxRuns", "minDuration", "lat", "lon", "height")


def check_fair(a: Schedule, b: Schedule, allow_revisits: tuple = ("S4",), allow_more_tiles: bool = False) -> list[str]:
    """Assert that schedules `a` and `b` can be compared (design Sec. 5). Held fixed and checked: merger time t0,
    start of the window, slot list (start times and duration), tile radius FOV, maximum zenith and the other
    instrument settings, candidate grid (reduced nside; the credible level may differ, it is reported), the NSB and
    the IRF production recorded in `meta`, the tile budget (`maxRuns`; a schedule may leave slots empty but never add
    one: `b` may not have more tiles than the reference `a` unless `allow_more_tiles`), and for every tile: its slot exists and is used once, the zenith at the slot start is below maxZenith.
    Revisits are allowed only for strategies in `allow_revisits` and are reported.
    Out: list of notes (strings) on what differs but is allowed; raises FairnessError otherwise."""
    notes, bad = [], []
    for name, f in (("t0", lambda s: s.slots.t0.isot), ("start", lambda s: s.slots.start.isot),
                    ("slot duration", lambda s: s.slots.duration_s), ("nside", lambda s: s.cands.nside),
                    ("nsb", lambda s: s.meta.get("nsb")), ("production", lambda s: s.meta.get("production"))):
        if f(a) != f(b):
            bad.append(f"{name}: {f(a)} != {f(b)}")
    if len(a.slots) != len(b.slots) or not np.array_equal(a.slots.t_start.mjd, b.slots.t_start.mjd):
        bad.append("slot lists differ")
    for k in _FIXED_SETTINGS:
        if a.settings.get(k) != b.settings.get(k):
            bad.append(f"setting {k}: {a.settings.get(k)} != {b.settings.get(k)}")
    for s in (a, b):
        if len(s) > min(int(s.settings["maxRuns"]), len(s.slots)):
            bad.append(f"{s.strategy}: {len(s)} tiles exceed the budget")
        if len(set(s.slot.tolist())) != len(s):
            bad.append(f"{s.strategy}: two tiles in one slot")
        outside = len(s) and (s.slot.min() < 0 or s.slot.max() >= len(s.slots))
        if outside:
            bad.append(f"{s.strategy}: a tile is outside the slot list")
        if len(s) and not outside:
            z = zenith_table(s.cands, Slots(s.slots.t_start[s.slot], s.slots.duration_s, s.slots.start, s.slots.t0),
                             s.settings)["start"]
            zt = z[s.cand, np.arange(len(s))]
            if np.any(zt >= float(s.settings["maxZenith"])):
                bad.append(f"{s.strategy}: a tile starts at zenith >= {s.settings['maxZenith']} deg")
        if s.revisit.any():
            if s.strategy in allow_revisits:
                notes.append(f"{s.strategy}: {int(s.revisit.sum())} revisit tile(s), flagged")
            else:
                bad.append(f"{s.strategy}: revisits are not allowed")
    if a.cands.credible != b.cands.credible:
        notes.append(f"candidate region {a.cands.credible} ({a.strategy}) against {b.cands.credible} ({b.strategy})")
    if len(b) > len(a) and not allow_more_tiles:
        bad.append(f"{b.strategy} has {len(b)} tiles, more than the reference {a.strategy} ({len(a)})")
    if len(a) != len(b):
        notes.append(f"{a.strategy} has {len(a)} tiles, {b.strategy} {len(b)} (slots may stay empty)")
    if bad:
        raise FairnessError("; ".join(bad))
    return notes


# --------------------------------------------------------------------------------------------
# event time, files and case YAMLs

def late_t0(skymap_path, after, hours: float = 2.0, max_zenith: float = 55.0, step_min: float = 5.0,
            dark_after_hours: float = 4.0) -> Time:
    """Merger time of the late-t0 variant (design Sec. 5): `hours` before the skymap peak comes below `max_zenith` (rises
    into the observable sky), on the first night after `after` in which the Sun stays below -18 deg from that time until
    `dark_after_hours` after the rise (so the first slots see only part of the region and enough dark time follows). Scans in
    `step_min` steps for up to 400 days. In: skymap path, after (Time), hours, max_zenith, step_min, dark_after_hours.
    Out: Time (UTC)."""
    from . import eventtime

    peak = eventtime.peak_direction(skymap_path)
    loc = co.EarthLocation(lat=pt.LST1_SITE["lat"] * u.deg, lon=pt.LST1_SITE["lon"] * u.deg,
                           height=pt.LST1_SITE["height"] * u.m)
    t = Time(after).utc + np.arange(0, 400 * 24 * 60 / step_min) * step_min * u.min
    per_day = int(24 * 60 / step_min)
    prev_up = None
    for d in range(400):
        tt = t[d * per_day:(d + 1) * per_day]
        fr = co.AltAz(obstime=tt, location=loc)
        up = (90.0 - peak.transform_to(fr).alt.deg) < max_zenith
        for i in range(len(tt)):
            if up[i] and prev_up is False:
                rise = tt[i]
                chk = rise + np.arange(-hours * 60, dark_after_hours * 60 + 1, 30.0) * u.min
                sun = co.get_sun(chk).transform_to(co.AltAz(obstime=chk, location=loc)).alt.deg
                if np.all(sun < -18.0):
                    return rise - hours * u.hour
            prev_up = bool(up[i])
    raise ValueError("no night found for the late-t0 variant")


def weight_fits(skymap_path, weight_map: np.ndarray, path, nested: bool = True) -> Path:
    """FITS for tilepy (strategy S2): a HEALPix map with the column PROB = W / sum(W), in the given scheme, the DATE-OBS of
    the original skymap in the header. tilepy then tiles W as it tiles a GW map (one static map, design Sec. 4.2).
    In: skymap path (header source), weight_map (npix,), path, nested. Out: path."""
    from astropy.io import fits
    from astropy.table import Table

    w = np.clip(np.asarray(weight_map, float), 0, None)
    w = w / w.sum()
    tab = Table({"PROB": w})
    nside = hp.npix2nside(w.size)
    hdu = fits.table_to_hdu(tab)
    hdu.header["PIXTYPE"] = "HEALPIX"
    hdu.header["ORDERING"] = "NESTED" if nested else "RING"
    hdu.header["NSIDE"] = nside
    hdu.header["INDXSCHM"] = "IMPLICIT"
    hdu.header["COORDSYS"] = "C"
    with fits.open(skymap_path) as h:
        for k in ("DATE-OBS", "OBJECT"):
            for ext in h:
                if k in ext.header:
                    hdu.header[k] = ext.header[k]
                    break
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return path


def write_case(schedule: Schedule, base_case: str, name: str, t0_fixed=None, root: Path | None = None) -> Path:
    """Case YAML `configs/cases/<name>.yaml` for a schedule: a copy of `base_case` (case name) with the pointings
    strategy `file` pointing to `schedules/<name>.ecsv` (written beside it) and the schedule's sha1 in the YAML, so
    that cache keys follow the content. t0_fixed: Time to write `t0: {mode: fixed, time: ...}` instead of the base's
    rule (late-t0 variant). The YAML is rewritten only if its content changed (mtime is part of cache keys).
    In: Schedule, base case name, new name, t0_fixed, root (cases folder). Out: path of the YAML."""
    import hashlib

    root = Path(root or (paths.CONFIGS / "cases"))
    d = yaml.safe_load((paths.CONFIGS / "cases" / f"{base_case}.yaml").read_text())
    tab = to_pointings(schedule)
    ecsv = root / "schedules" / f"{name}.ecsv"
    pt.write(tab, ecsv)
    sha = hashlib.sha1(ecsv.read_bytes()).hexdigest()[:12]
    d["name"] = name
    d["pointings"] = {"strategy": "file", "file": f"schedules/{name}.ecsv", "sha1": sha,
                      "schedule": schedule.strategy, "settings": dict(d["pointings"].get("settings") or {})}
    if t0_fixed is not None:
        d["t0"] = {"mode": "fixed", "time": Time(t0_fixed).utc.isot}
    text = (f"# Generated by uuls.tiling.write_case from {base_case} (schedule {schedule.strategy}); do not edit.\n"
            + yaml.safe_dump(d, sort_keys=False))
    path = root / f"{name}.yaml"
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return path


# --------------------------------------------------------------------------------------------
# figure of merit (design Sec. 1)

def _bin_entropy(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(p * np.log(p) + (1 - p) * np.log1p(-p))


def merit(lik: dict, priors: dict, coords: dict | None = None, cl: float = 0.9, truncate: bool = False) -> dict:
    """Figures of merit of one schedule from a study-3 likelihood grid (`bayes.likelihood`, option A, conditional on the
    observed region R) and the weight over psi `priors` (design Secs. 1.1, 7).

    With P_det(psi) = 1 - L(psi) the detection probability for a source inside R, P_R = lik["region_prob"], p_bkg the background
    fraction above Lambda*, w the prior mass of each cell:
      pred_cond  = sum w P_det                      conditional prior-predictive detection probability
      C          = P_R (pred_cond - p_bkg) / (1 - p_bkg)         F3, the headline; = (P_pred,full - p_bkg) / (1 - p_bkg);
                 C_err its Monte Carlo error (common random numbers: point errors summed linearly)
      P_full(psi) = P_R P_det + (1 - P_R) p_bkg     unconditional detection probability (design eq. 1)
      F1_mass / F1_area  prior mass / area in the coordinates of `coords` where P_det >= cl (conditional exclusion)
      F2_mass / F2_area  the same for P_full >= cl (unconditional exclusion; empty unless P_R is large)
      F4         V90(posterior with L_mix) / V90(prior): expected HPD shrinkage after a non-detection
      F5         expected information gain, nats: H(<P_full>) - <H(P_full)> for the binary outcome Lambda > Lambda*
    In: lik (bayes.likelihood dict, option A), priors (axis -> uuls.priors.Prior), coords (bayes coords), cl, truncate (renormalise
    priors wider than the grid, e.g. the population theta_c, on the grid: `bayes.posterior(truncate=True)`).
    Out: dict with the keys above and p_bkg, region_prob."""
    from . import bayes

    L = np.asarray(lik["L"], float)
    pdet = 1.0 - L
    pr, pb = float(lik["region_prob"]), float(lik["p_bkg"])
    post = bayes.posterior(lik, priors, coords, truncate)
    w = post["prior_mass"]
    vol = post["volume"]
    pred_cond = float(np.sum(w * pdet))
    full = pr * pdet + (1.0 - pr) * pb
    err = lik.get("err")
    # Monte Carlo error of C: the grid points share their draws (common random numbers), so their errors are taken as fully correlated
    c_err = None if err is None else float(pr * np.sum(w * np.nan_to_num(np.asarray(err, float))) / (1.0 - pb))
    out = {"C": pr * (pred_cond - pb) / (1.0 - pb), "C_err": c_err, "pred_cond": pred_cond, "pred_full": float(np.sum(w * full)),
           "region_prob": pr, "p_bkg": pb,
           "F1_mass": float(np.sum(w[pdet >= cl])), "F1_area": float(np.sum(vol[pdet >= cl])),
           "F2_mass": float(np.sum(w[full >= cl])), "F2_area": float(np.sum(vol[full >= cl])),
           "F5": float(_bin_entropy(np.sum(w * full)) - np.sum(w * _bin_entropy(full))), "cl": cl}
    mix = dict(lik, L=bayes.mixture(L, pr))
    pm = bayes.posterior(mix, priors, coords, truncate)
    v_post = bayes.hpd(pm, [cl])[cl]["volume"]
    v_prior = bayes.hpd(bayes.posterior(dict(lik, L=np.ones_like(L)), priors, coords, truncate), [cl])[cl]["volume"]
    out["F4"] = float(v_post / v_prior)
    return out


def expected_context(ctx):
    """Context of the expected (Asimov-like) evaluation: Lambda* is the median of the background-only Lambda, whatever the
    simulated data fluctuated to (Lambda_obs is put below every background realisation, so `ulfit.target_lambda` returns the
    median), and the response is rebuilt at that threshold (`response.with_target`). Design Sec. 6.1: rankings use the
    expected value; the realised one (Lambda* = Lambda_obs when the data fluctuate up) is reported per seed in notebook 6.
    In: scan.Context. Out: a new scan.Context (same fields, data, PE; own cache key)."""
    import dataclasses

    from . import response as R

    lam = np.asarray(ctx.lambda_bkg, float)
    lam_obs = float(np.nanmin(lam) - 1.0)
    median = float(np.median(lam[np.isfinite(lam)]))
    resp = R.with_target(ctx.resp, median, lam)
    return dataclasses.replace(ctx, lambda_obs=lam_obs, resp=resp)


def evaluate(case: str, config: str | Path | None = None, priors: dict | None = None, coords=None, verbose: bool = False,
             write: bool = True, with_lik: bool = False) -> dict:
    """Expected evaluation of the schedule of case `case` (design Sec. 6.1): simulated DL3 (case seed), fields, background
    realisations and response (study 1 tools, cached), then `bayes.likelihood` of `config` (default
    studies/4_tiling/configs/ltev_thetac_slim.yaml) at Lambda* = background median, then `merit`. Every expensive step is
    cached by the tool that runs it.
    In: case name (configs/cases/), config path or name (studies/4_tiling/configs, else studies/3_bayesian/configs), priors (default: the config's bayes priors), coords.
    Out: dict from `merit` plus case, config, lam_star, n_fields, n_tiles, seconds; written to
    outputs/results/4_tiling/<case>/<config>.json when `write`. with_lik: also returns the likelihood dict under "lik"."""
    import json
    import time

    from . import bayes, scan

    t = time.time()
    config = Path(config) if config is not None else Path("ltev_thetac_slim")
    if not config.suffix:                      # a name: study 4's configs first, then study 3's (bayes.load)
        own = paths.REPO / "studies" / "4_tiling" / "configs" / f"{config}.yaml"
        config = own if own.exists() else config
    bcfg = bayes.load(config, case=case)
    ctx = expected_context(scan.context(bcfg.scan))
    lik = bayes.likelihood(bcfg, ctx, with_draws=False, verbose=verbose)
    if not np.all(lik["done"]):
        raise RuntimeError("likelihood grid incomplete")
    pri = priors or bcfg.priors
    out = merit(lik, pri, coords or bcfg.coords)
    out.update(case=case, config=bcfg.name, lam_star=float(ctx.target), n_fields=len(ctx.fields), n_tiles=len(ctx.obs_ids),
               seconds=time.time() - t)
    if write:
        folder = paths.RESULTS / "4_tiling" / case
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{bcfg.name}.json").write_text(json.dumps(out, indent=2))
    if with_lik:
        out["lik"] = lik
    return out
