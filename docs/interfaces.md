# Tool interfaces

The contract between the tools in `uuls/`. Each tool owns its type; other tools use it only
through what is written here. Change this file first if an interface has to change.
Only the main entry points are listed; each module's docstrings list its helpers.

Conventions: angles in degrees, times as `astropy.time.Time` (UTC) or seconds since the merger
`t0` when stored as numbers, energies with units, ICRS frame. Distances in Mpc.
Cached functions take an optional `root=` / `cache_root=` (cache folder, used by tests).

## `uuls.gwmap`

```python
@dataclass(frozen=True, eq=False)   # holds arrays: no == or hashing
class GWMap:
    name: str                 # superevent, e.g. "S240615dg"
    t0: Time                  # merger time from the skymap header (cases may override it)
    geom: WcsGeom             # 2D image geometry the map lives on
    prob: np.ndarray          # (ny, nx) GW probability integrated over each bin (sum ~1 on a covering geom, error ~1e-5)
    mask: np.ndarray          # (ny, nx) bool, bins whose centre is inside the `credible` region
    credible: float           # e.g. 0.95
    r_grid: np.ndarray        # (n_r,) Mpc, starts at 1, never 0 (default 1-10000 Mpc, 1000 points)
    cdf: np.ndarray           # (ny, nx, n_r) distance CDF per bin
    cdf_valid: np.ndarray     # (ny, nx) bool, bins with a usable distance CDF

def read_healpix(path) -> HealpixSkymap      # uniq, prob, distmu, distsigma, distnorm, nside (per pixel, multi-order kept), t0, name
def on_geom(path, geom, credible=0.95, r_grid=None, root=None) -> GWMap     # cached ("gwmap"); energy axis of geom dropped
def credible_area_deg2(path, credible=0.9) -> float
```

## `uuls.gwpe`

```python
def standardize(raw_release_path, superevent, waveform_label=None, n_per_analysis=5000,
                seed=0, out_dir=None, overwrite=False) -> Path   # data/gw/pe_standardized/<name>.h5, rewrites index.csv
def load_samples(name_or_path) -> Table   # ra, dec (deg), luminosity_distance (Mpc), theta_jn, theta_v (deg, 0-90), analysis
def theta_v_given_distance(samples, d_edges) -> list[np.ndarray]
```

File attributes of a standardized file include `trigger_time_gps` and `trigger_time_source`, and, when a chosen
analysis has no `network_matched_filter_snr` column (GWTC-2.1/3 `C01:Mixed`), `network_snr_median` and
`network_snr_source` taken from the other analyses of the same release.

## `uuls.pointings`

A `Pointings` table is an `astropy.table.Table` with one row per observation run:

| column | type | meaning |
| --- | --- | --- |
| `obs_id` | int | unique within the table |
| `ra`, `dec` | float, deg | telescope pointing |
| `t_start` | Time | UTC start |
| `duration` | float, s | live time asked for |
| `wobble_angle` | float, deg | wobble only, position angle north through east |
| `pgw` | float | tilepy only, GW probability of the tile |

Metadata: `meta["t0"]` (merger time, isot), `meta["strategy"]` (`"on"`, `"wobble"`, `"grid"`, `"tilepy"`, `"real"`),
`meta["tilepy"]` (settings used, tilepy only). Saved as ECSV with `write(table, path)` / `read(path)`.

```python
def on(target, t_start, n_runs, run_duration, t0=None) -> Pointings
def wobble(target, t_start, n_runs, run_duration, offset=0.4, angles=(0, 90, 180, 270), t0=None) -> Pointings
def grid(center, t_start, n_side, spacing, run_duration, t0=None) -> Pointings
def tilepy_2d(skymap_path, t0, obs_window=None, settings=None) -> Pointings   # cached; settings override TILEPY_LST1
```

## `uuls.eventtime`

```python
def observable_time(target: SkyCoord, after, max_zenith=40, site="LST-1", need_dark=True) -> Time
    # first time with zenith < max_zenith and Sun < -18 deg; Moon ignored
def peak_direction(skymap_path, nside=128) -> SkyCoord
```

## `uuls.cases`

```python
def load_case(path_or_name) -> Case      # configs/cases/<name>.yaml
class Case:
    def t0(self) -> Time                 # real: skymap time; observable: eventtime.observable_time
    def target(self) -> SkyCoord
    def pointings(self) -> Pointings
    def analysis_center(self, pointings=None) -> SkyCoord
    def analysis_width(self, pointings=None) -> tuple[float, float]   # (along RA, along Dec), deg
    def summary(self) -> dict
```

## `uuls.simdata`

Runs simulst in its own environment (subprocess, `paths.SIMULST_PYTHON`, offline mode).

```python
@dataclass(frozen=True)
class PowerLawSource:
    ra: float; dec: float; amplitude: float  # cm-2 s-1 TeV-1 at 1 TeV
    index: float = 2.0

class SimulstRefusal(ValueError)             # names the refused run (obs_id, time, pointing, reason)

def simulate(pointings, nsb=0.14, source=None, seed=0, far_source="skip",
             production="2025_2p5") -> Path
    # cached ("simulst_dl3", key includes the production); returns a DL3 folder:
    # dl3_LST-1.Run<obs_id>.fits, bkg_Run<obs_id>.fits (simulst's background model, registered as
    # the run's bkg), hdu/obs index, runs.json (per run: production, source simulated or not, keywords).
    # Run k is seeded SeedSequence([seed, obs_id]).
    # production: simulst IRF production. "2025_2p5" (default): IRFs, exposure and sources out to
    # 2.5 deg offset; "2025": out to 1.1 deg (padded to 1.2). Same cuts and background library.
    # far_source: runs farther from the source than the production's max_source_offset (2.5 / 1.1 deg)
    # are simulated without it ("skip", flagged in runs.json) or refused ("refuse").
def run_summary(dl3_dir) -> Table
```

## `uuls.reduce`

```python
@dataclass
class ReducedData:
    geom: WcsGeom             # 3D, reco energy axis
    stacked: MapDataset       # counts, background, exposure, psf, edisp, mask_safe
    runs: list[MapDataset]    # one per run ("run<obs_id>"), zero outside its own safe mask
    run_gti_s: list[np.ndarray]   # per run, (n_intervals, 2) seconds since t0
    t0: Time
    settings: dict            # DEFAULT_SETTINGS as used, plus binsz, energy edges, obs_ids_used
    obs_ids: list[int]        # property

def analysis_geom(center, width=3.575, binsz=0.08, e_reco=(0.6, 20) TeV, bins_per_decade=4.5,
                  proj="AIR") -> WcsGeom          # width: float or (along RA, along Dec)
def from_dl3(dl3_dir, geom, t0, settings=None) -> ReducedData   # cached ("reduce")
```

`settings` keys (unknown keys are refused): `background` (`"ring"` | `"fov"` | `"model"`), `ring_r_in_deg`,
`ring_width_deg`, `ring_within_safe_mask`, `exclusion` ([[ra, dec, r], ...]), `offset_max_deg`, `safe_mask`,
`e_true_tev`, `true_bins_per_decade`, `obs_ids`, `bkg_pattern` (background file per run for real DL3 without
a bkg HDU), `correlation_radius_deg`.

## `uuls.lambda_stat`

```python
def ts_map(counts, background, correlation_radius_bins, mask=None) -> np.ndarray   # signed Cash TS, (ny, nx)
def global_lambda(ts, prob, mask) -> float          # max over mask of TS + 2 ln prob
class TSPrecomputed:                                 # fast path: background correlated once
    @classmethod
    def build(cls, background, prob, mask, correlation_radius_bins, safe_mask=None)
    def evaluate(self, counts) -> dict              # lambda, tsmax and their bins
def observed_region(dataset) -> np.ndarray          # (ny, nx) bool: exposure summed over true energy > 0 & any safe-mask bin
def roi(gw_mask, dataset, mode="observed") -> np.ndarray   # GW mask & observed_region ("observed") or GW mask ("gw_mask")
```

Region of interest (owner decision, 2026-11-24): Λ is maximised over ROI = GW 95% mask ∩ observed region, for data
and Monte Carlo alike, single- and multi-field. `roi="gw_mask"` reproduces the reference code.

## `uuls.realisations`

```python
@dataclass
class Injection:              # what an injector returns
    coord: SkyCoord
    spectrum: SpectralModel | RunSpectra   # RunSpectra: one spectrum per run (time-resolved models)
    params: dict              # recorded per realisation (distance, theta_v, ...)

# An injector is an object with __call__(rng, strength) -> Injection and describe() -> dict (cache key).
class PWLInjector2D(gwmap, index=2.0, jitter=True, reduced=None, roi="observed")
                                                 # strength = phi0 [cm-2 s-1 TeV-1], bin ~ prob in the ROI of `reduced`
                                                 # (without reduced: the GW mask, recorded as roi "gw_mask"); .support
class PWLInjector3D(gwmap, band_TeV, index=2.0, restrict_to_mask=False, apply_k_correction=False, jitter=True,
                    sky_distance="skymap"|"pe", pe=None, support=None)
                                                 # strength = L0 [erg/s]; skymap: sky + distance from the map (in
                                                 # `support` if given); pe: (ra, dec, d) of a sample of `pe`
# fake_counts: strength 0 is background only, also for RunSpectra; Poisson means capped at MAX_POISSON_MEAN = 1e15
# jitter: position uniform inside the drawn bin (two uniforms drawn after the bin and distance);
# params gain ra, dec. jitter=False is the bin centre (the reference behaviour).

def run(reduced, gwmap, injector, strengths, seed, n_jobs=1, first_index=0,
        correlation_radius_deg=0.1, use_cache=True, roi="observed") -> dict
    # cached ("realisations"); dict of (n,) arrays: strength, lambda, tsmax, bins, n_signal, fake_seed, + injector params.
    # Realisation i: injection rng default_rng([seed, i]), Poisson RandomState(seed + i). Independent of n_jobs.
def batch_function(reduced, gwmap, injector, seed, **run_kwargs) -> callable   # what ulfit.adaptive_fit calls
def precompute(reduced, gwmap, correlation_radius_deg=0.1, roi="observed") -> TSPrecomputed   # mask = lambda_stat.roi
def observed_lambda(reduced, gwmap, correlation_radius_deg=0.1, roi="observed") -> dict      # data, same ROI as `run`
# simulate/run warn if a 2D injector's support leaves the ROI.
def sample_sky_2d(gwmap, n, rng, support=None) / sample_sky_and_distance(gwmap, n, rng, sky_mask=None)
def jitter_in_bin(geom, iy, ix, rng) -> SkyCoord

# Several fields (uuls.fields). A field is any object with .reduced and .gwmap on its own geometry.
def run_fields(fields, injector, strengths, seed, n_jobs=1, first_index=0, correlation_radius_deg=0.1,
               use_cache=True, roi="observed") -> dict
    # cached ("realisations_fields"). One injection per realisation (rng default_rng([seed, i])); field k
    # faked with Poisson seed field_poisson_seed(seed + i, k) = seed + i (k = 0) or [seed + i, k], with the
    # source only if field_contains(field, coord); Lambda = max over fields of the max over each field's ROI. Keys as `run` plus
    # lambda_field, tsmax_field, lambda_fields (n, n_fields), n_fields_containing. A one-field list gives `run`.
def simulate_fields(...) / batch_function_fields(fields, injector, seed, **run_kwargs)
def evaluate_field(pre, counts) -> dict          # pre.evaluate, or -inf for a field with an empty ROI
```

`RunSpectra(energy_TeV, values, obs_ids=None)`: with several fields, `obs_ids` (the run of each row) is required.

## `uuls.fields`

One small geometry per group of runs (tiling). Global statistic Λ = max over fields of max over the field's
ROI bins (GW 95% mask ∩ the field's observed region) of (TS_b + 2 ln p_b). Overlapping fields are kept as they are (no merging): fields partition the
runs, so the two looks at an overlap are independent data; Λ is a max, so p_b is never summed; the Monte Carlo
applies the same rule. See the module docstring.

```python
@dataclass(eq=False)
class Field:
    name: str                 # "field<k>", k in order of the first run
    pointings: Table          # Pointings rows of the field
    center: SkyCoord          # mean pointing direction
    geom: WcsGeom             # 3D, AIR, width 2 (max offset + offset_max_deg), common binsz
    gwmap: GWMap | None       # gwmap.on_geom(skymap, geom), cached
    reduced: ReducedData | None   # reduce.from_dl3(dl3_dir, geom, t0, settings + obs_ids), cached
    obs_ids: list[int]        # property
    def contains(self, coord) -> bool

def split_fields(pointings, link_deg=1.0) -> list[Table]    # single linkage: pointings < link_deg apart share a field
def field_geom(pointings, offset_max_deg=2.5, binsz=0.08, e_reco=(0.6, 20) TeV, bins_per_decade=4.5, pad_deg=0) -> WcsGeom
def build_fields(case_or_pointings, dl3_dir=None, settings=None, *, skymap=None, t0=None, link_deg=None,
                 binsz=0.08, credible=0.95, ...) -> list[Field]
    # from a Case: pointings, skymap, t0, analysis.reduce (reduce settings) and analysis.fields.link_deg
def observed_lambda(fields, correlation_radius_deg=0.1, roi="observed") -> dict   # lambda, field, lambda_iy/ix, tsmax, lambda_fields
def coverage(fields, geom_or_coords) -> np.ndarray   # number of field geometries containing each bin centre / position
def sample_healpix(sky, n, rng, support=None) -> dict    # ra, dec, pix: pixel ~ prob, uniform inside the pixel
class PWLSkyInjector2D(sky, credible=0.95, index=2.0, support=None)   # position on the HEALPix map, in its credible region
                                                        # (& support, bool per pixel, e.g. flux_ul.roi_pixels)
class PWLSkyInjector3D(sky, band_TeV, index=2.0, restrict_to_credible=None, apply_k_correction=False)
                                                        # + d from the pixel's distance ansatz (>= 1 Mpc)
```

Case YAML (read by `build_fields`, ignored by `uuls.cases`): `analysis.fields.link_deg`, and `analysis.reduce`
(overrides of `reduce.DEFAULT_SETTINGS`; the simulated cases set `background: fov`).

## `uuls.flux_ul`

Study 1, the 2D flux UL of a case end to end (data, fields, observed Lambda, background, limit, closure), every
expensive step cached by the tool it calls. One field: `PWLInjector2D(gwmap, reduced=)`; several:
`PWLSkyInjector2D(sky, support=roi_pixels(...))`. Both draw inside the ROI; both run through
`realisations.run_fields`. Background, fit and closure seeds are `seed + k * SEED_STRIDE` (k = 1, 2, 3).

Two methods, option `method` (default `"fast"`; `"full"` is the reference):
- `"full"`: adaptive probit fit of full-MC realisations (`ulfit.adaptive_fit`), written to `<case>.json`;
- `"fast"`: the same background sample, then `response.fast_upper_limit` with alpha from
  `response.alpha_for` (calibrated on the case's cached validation sample, `response.calibration_sample`,
  when the full result and that sample exist; `ALPHA_SIGNAL` otherwise; recorded under `alpha`); closure
  (`n_closure` > 0) is a full-MC sample at the fast limit. Written to `<case>_fast.json`.

```python
DEFAULTS            # cl, index, x_lo, x_hi, n_bkg, n_scout, n_refine, max_sims, precision, n_closure, seed, ...,
                    # method ("fast"), n_positions (fast: positions averaged, 10000)
METHODS = ("fast", "full")
def flux_ul(case, n_jobs=1, write=True, verbose=True, details=False, **options) -> dict   # writes result_path(case, method)
def flux_ul_fields(fields, injector, **budget) -> (summary dict, details)        # full chain on given fields
def flux_ul_fields_fast(fields, injector, *, calibration_mc=None, n_positions=10000, **budget) -> (summary, details)
def result_path(name, method="fast") -> Path      # outputs/results/1_flux_ul/<name>.json (full) | <name>_fast.json
def load_result(name, method="fast") -> dict
def prepare(case, production="2025_2p5", index=2.0, roi="observed") -> dict  # case, dl3_dir, fields, sky, injector
def roi_pixels(sky, fields, credible=0.95, roi="observed") -> np.ndarray     # bool per HEALPix pixel
def roi_gw_prob(fields, sky=None, roi="observed") -> float
def background_lambda / fit_ul / closure_lambda / flux_values
```

Result keys: case, skymap, t0, data, method, roi_gw_prob, n_fields, obs_ids, lambda_obs, background {n, median,
p_value, significance}, target, amplitude / photon_flux / energy_flux {ul, lo_1sigma, hi_1sigma, lo_2sigma,
hi_2sigma, unit} (0.6-20 TeV), log10_ul_err_dex, closure, settings, timing_s. Full: fit {...}, closure {frac, err,
err_ul, err_tot, pull, n}, intervals = Monte Carlo profile. Fast: intervals = position-sampling error only,
plus lo_sys / hi_sys (the limit over the alpha range: the method systematic), alpha {alpha, source
("calibrated" | "default"), n_calibration, range}, fast {p_bkg, alpha_bkg, n_positions, reached, max_rule,
sys_dex}, closure {frac, err, pull, n} or None. `scripts/run_flux_ul.py <case> [--method full]`.

## `uuls.ulfit`

```python
@dataclass
class ULResult:               # ul, interval, probit params and covariance, gof, n_sims, converged, ...
    def report(self, label="x", unit="") -> str
    def to_dict(self) -> dict

def fit(strength, lambda_sim, lambda_obs, lambda_bkg, cl=0.95, bracket=None, target=None) -> ULResult
def adaptive_fit(simulate_batch, x_lo, x_hi, lambda_obs, lambda_bkg, cl=0.95, ...) -> ULResult   # scout + refine rounds
def target_lambda(lambda_obs, lambda_bkg) -> (lambda_star, p, S)
def closure_pull(result, lambda_closure) -> dict
```

## `uuls.spectra`

```python
pwl_photon_flux, pwl_energy_flux, pwl_e2dnde (amplitude, energy_edges, index=2.0, e_ref=1 TeV)
amplitude_from_photon_flux, amplitude_from_energy_flux
redshift_from_distance(d), k_correction(index, z)
luminosity_from_energy_flux, energy_flux_from_luminosity, amplitude_from_luminosity, luminosity_from_amplitude
flux_point(amplitude, energy_edges) -> FluxPoint
check_conversions() -> list      # raises if any check fails
```

## `uuls.priors`

```python
class Prior:                                  # Uniform, LogUniform, Normal, LogNormal, BrokenPowerLaw, Fixed, Population
    unit: str; source: str; support -> (lo, hi)
    def sample(self, rng, n) -> np.ndarray    # (n,); untruncated normal/lognormal/broken PL draw as the old code (same numbers per seed)
    def logpdf(self, x) -> np.ndarray         # normalised, density in x (not log x), -inf outside the support
    def cdf(self, x) / quantile(self, q) -> np.ndarray
    def describe(self) -> dict                # {"dist": ..., params, min/max if truncated, unit, source}
def from_spec(spec, name=None) -> Prior       # config entry {"dist": ..., ..., "min", "max", "unit", "source"}; number -> Fixed;
                                              # "population" -> recipe.population_prior(name, via=)
def plot(prior, ax=None, n_sample=0, seed=0, log_x=None, ...) -> Axes   # density (per log10 x on a log axis)
```

## `uuls.grbmodel`

Rest-frame model of study 2 (docs/design/study2.md). Times are rest-frame seconds since the merger
unless named `t_obs`; angles in degrees; luminosities erg/s in 0.3-1 TeV. A recipe point ("jets") is a
dict of scalars or (n,) arrays with keys of `recipe.PARAMETERS`; missing keys come from `recipe.BENCHMARK`.

```python
# recipe
SOURCES, PARAMETERS (name -> Parameter(symbol, unit, kind, population, benchmark, source, atlas_range)), BENCHMARK
def population_prior(name, via=None) -> priors.Population          # via="direct" only for E_gamma_iso
def derive(point, structure=None) -> dict   # + E_k_iso, L_X_11h, L_TeV_11h (given L_TeV_11h cuts the Berger chain),
                                            #   t_dec_core_s (isotropic E_k), theta_max_deg
T_ANCHOR_S = 11 h (rest frame), ANCHOR_BAND_TEV = (0.3, 1.0)

# structure
class Structure(kind="gaussian"|"tophat"|"powerlaw", convention="nava"|"abe", a=None, b=None, floor=5)
    __call__(theta, theta_c, Gamma_c) -> (eps/eps_c, Gamma_0); theta_max_deg(theta_c, Gamma_c); describe()
GAUSSIAN_NAVA (default: exp(-theta^2/2theta_c^2) in eps and Gamma_0-1), GAUSSIAN_ABE (old code: no 2 in eps)

# offaxis
JetShape(theta_c_deg, Gamma_c, beta1, beta2, p, ek_iso_erg, n_cm3); .from_point(point); .t_dec_core_s
def relative_light_curve(shape, theta_v, t_rest_s, structure=GAUSSIAN_NAVA, n_alpha=240, n_psi=128,
                         cut_offset_deg=0.0) -> (n_t,)       # element integral, units of the core element at 11 h
def anchored_light_curve(shape, theta_v, t_rest_s, structure, anchor_time_s=T_ANCHOR_S) -> (n_t,)   # / rel(0, t_a)

# atlas: LightCurveModel = anything with
    anchor_ratio(theta_v (n,), t_rest_s (n_t,) | (n, n_t), jets) -> (n, n_t)   # L_band(theta_v, t') / L_band(0, t_a)
    describe() -> dict
class Direct(structure, anchor_time_s, n_alpha, n_psi, cut_offset_deg)        # reference, ~1 s per jet and angle
class Atlas(spec, table); Atlas.load(spec=None, root=None, allow_missing=False)   # spec: AtlasSpec, name, or None = DEFAULT_SPEC
    # log10 R(theta_v, tau = t'/t_dec,core; theta_c, Gamma_c, beta2[, p]), multilinear; beta1, structure fixed;
    # refuses theta_c, Gamma_c, beta2, theta_v outside the nodes; tau extrapolated linearly in log;
    # p (if the spec has a p axis) interpolated, extrapolated up to P_EXTRAPOLATE = 0.2 beyond, refused further;
    # without a p axis the jets' p is ignored in the light curve
AtlasSpec(name, theta_c, Gamma_c, beta2, theta_v, tau, structure, beta1, p (float | tuple of nodes), ek_ref_erg,
          n_ref_cm3, n_alpha, n_psi, interp="angle"); .nodes() -> [(i, theta_c, Gamma_c, beta2, p)]; .shape (theta_c, Gamma_c, beta2[, p], theta_v, tau)
    # interp (study 3, docs/design/study3.md Sec. 6.3): "angle" = multilinear in (log theta_c, ..., theta_v, log tau)
    # (study 2, unchanged, not part of describe()); "x" = between two theta_c nodes a < theta_c < b the table is read at
    # theta_v' = x theta_node, x = theta_v / theta_c (clamped to the node range, 90 deg), and the two values are
    # interpolated linearly in log theta_c. On a node the two modes agree exactly.
SLIM (p = 2.2), SLIM_P (p = 2.0, 2.2, 2.4; DEFAULT_SPEC), SLIM_P_X (= SLIM_P with interp "x"), DENSE (47 theta_c
nodes 3 deg x 10^(k/36), k = -6..40, a superset of the slim nodes, p axis, interp "x"), SPECS; build_node(spec, index, root=None) (cached
"grb_atlas_node"; a node's key does not depend on whether the spec has a p axis); status(spec) -> (n_nodes,) bool
# batch build: scripts/build_atlas.py --spec slim_p --status | --node i | --local --n-jobs 2 | --condor --submit

# observer
def ebl_transmission(energy_obs_TeV, z, reference="franceschini17") -> (n_E,) | (n_z, n_E)   # tables in paths.EBL
class EBLTable(energy_obs_TeV, reference="franceschini17", z_max=2.0, n_z=401); __call__(z (n,)) -> (n, n_E)
def gti_time_samples(run_gti_s, n_per_interval=16) -> (t_obs, w_run, w_all, durations)
def run_spectra(model, jets, theta_v, d_Mpc, z, run_gti_s, energy_obs_TeV, L_TeV_11h=1.0, ebl=None,
                band_TeV=(0.3, 1.0), n_per_interval=16) -> (spectra (n, n_runs, n_E) cm-2 s-1 TeV-1, info)
    # F = (1+z)^2/(4 pi d^2) L((1+z)E, t/(1+z)) EBL, GTI-averaged per run; linear in L_TeV_11h
# apparent (Ronchini et al. 2024 Eqs. 11-13; in apparent.py while atlas.py is being extended)
def angular_profile(theta_v, theta_c, kind="gaussian"|"tophat"|"powerlaw", s=4.0) -> array
class Apparent(kind, anchor_time_s=T_ANCHOR_S)     # LightCurveModel: l(theta_v) (t'/t_a)^beta2 (jets: theta_c, beta2, s)

# injector
class GRBInjector(model, point, priors, pe, run_gti_s, obs_ids, energy_TeV, strength_param=None,
                  ebl="franceschini17", band_TeV=(0.3, 1.0), n_per_interval=16)
    # point: grid + fixed values; priors: name -> Prior (nuisances, drawn in sorted name order);
    # pe: ra, dec, luminosity_distance, theta_v (the events, already conditioned on the region).
    # __call__(rng, strength) -> Injection(coord (exact PE position), RunSpectra (n_runs, n_E) in obs_ids order,
    #   params pe_index, ra, dec, distance, theta_v, z, nuisances, L_TeV_11h); rng.spawn(2) -> (sky, nuisances).
    # strength: L_TeV_11h [erg/s] with strength_param="L_TeV_11h", else a multiplier of the model's L (0 = background)
    draws(n, seed, first_index=0) -> dict   # the draws of realisations i (default_rng([seed, i])), vectorised
    jets(d, strength) / ratio_run(d) (n, n_runs) / unit_spectra(d) (n, n_E) / spectra(d, strength) (n, n_runs, n_E)
    # spectra = L_TeV_11h * ratio_run * unit (exact; the fast scan uses it); describe() -> dict
```

## `uuls.response`

Fast detection response: P(Lambda > Lambda*) for a point source from Poisson tails, without Monte Carlo
(method and validation: `studies/0_tools/07_response.ipynb`). Same Lambda*, ROI and field rule as
`realisations.run_fields`; the full Monte Carlo stays the reference.

```python
@dataclass(eq=False)
class Response:               # fields: list[FieldResponse]; energy_true_edges (n_Et + 1,) TeV; obs_ids (row order
                              # of spectra); target (Lambda*), lambda_obs, p_bkg, n_bkg, alpha_bkg (diagnostic),
                              # max_rule ("alpha"), alpha (ALPHA_SIGNAL = 0.5), settings (incl. the cache key)
@dataclass(eq=False)
class FieldResponse:          # geom (2D), obs_ids, weight (n_runs, n_Et, ny, nx) cm2 s TeV, node, kernels
                              # (correlated PSF), mu, log_prob, roi, k (count threshold), p0 = P_b(0), all (ny, nx)
@dataclass
class Signal:                 # counts[f] (n, m, m) correlated signal on the patch of field f, iy0/ix0[f], inside[f]

def build(reduced_or_fields, gwmaps=None, *, lambda_obs, lambda_bkg, correlation_radius_deg=0.1, roi="observed",
          patch_half=3, max_rule="alpha", alpha=None) -> Response          # cached ("response")
    # list of fields (.reduced, .gwmap), or reduced(s) + gwmap(s). Lambda* = ulfit.target_lambda.
def pwl_spectra(resp, amplitude, index=2.0, e_ref_TeV=1.0) -> (n, n_runs, n_Et)   # bin-averaged dN/dE
def tabulated_spectra(resp, energy_TeV, values) -> (..., n_Et)                      # e.g. RunSpectra.values
def expected_counts(resp, position, spectra) -> Signal
    # position: SkyCoord (n,) or (iy, ix) (single field); spectra (n, n_runs, n_Et) | (n, n_Et) | (n_Et,),
    # cm-2 s-1 TeV-1 on resp.energy_true_edges. Linear (Signal.scaled).
def p_det(resp, signal, max_rule=None, alpha=None, p_bkg=None) -> (n,)
    # 1 - (1 - P_rest) prod_f (1 - P_patch,f); max_rule "alpha" | "indep" (upper bound) | "peak" (lower bound)
def sample_positions(injector, n, seed=0) -> SkyCoord     # as PWLInjector2D / PWLSkyInjector2D draw them
def detection_curve(resp, injector, strengths, method="fast" | "full", n_positions=10000, seed=0, fields=None,
                    n_per_strength=200, **run_kwargs) -> dict      # strength, frac, err, n
def upper_limit(fields, injector, lambda_obs, lambda_bkg, method="fast" | "full", cl=0.95, resp=None, seed=0,
                n_jobs=1, **kwargs) -> dict                        # "full": flux_ul.fit_ul (ULResult under "result")
def fast_upper_limit(resp, injector, cl=0.95, x_lo=1e-14, x_hi=1e-9, n_positions=10000, seed=0) -> dict
def validate(resp, fields, injector, strengths, n_per_strength=200, seed=0, rules=(...), **run_kwargs) -> dict
    # full MC (run_fields, cached) vs fast at the same positions and on fresh ones; max_abs_dp, chi2 per rule
def with_target(resp, target, lambda_bkg) -> Response     # same response at another Lambda* (k, P_b(0), P_bkg
                                                          # recomputed; seconds, not cached)
def calibrate(resp, injector, mc) -> dict                          # ML alpha from full-MC realisations
def alpha_for(resp, injector, mc=None) -> dict    # calibrated alpha (cached, "response_alpha") or ALPHA_SIGNAL;
                                                  # alpha, source, n_calibration, range (ALPHA_RANGE = (0.44, 0.54)
                                                  # widened to the calibrated value: the method systematic)
def calibration_sample(fields, injector, x_ul_full, n_per_strength=150) -> dict | None   # cache lookup only
def validation_strengths(x_ul_full) -> np.ndarray # VALIDATION_FACTORS x the full UL rounded to 2 digits
def prepare_case(case) -> dict                                     # study-1 fields, injector, Lambda_obs, bkg, resp
def npred_check(resp, reduced, coord, amplitude=1e-11, index=2.0, k_field=0) -> dict   # fast vs gammapy s_b
# study 3 (docs/design/study3.md Secs. 3, 11); none of them changes what the functions above return
def with_target(resp, target, lambda_bkg, p_bkg=None) -> Response   # p_bkg given: used instead of the empirical fraction
def background_tail(resp, target) -> float          # analytic P_bkg(Lambda > target) = 1 - (prod_b (1 - P_b(0)))^alpha_bkg,
                                                    # alpha_bkg of resp; for targets beyond the reach of the background sample
def observed_correlated_counts(resp, fields) -> list[(ny, nx) float]   # n_b of the data per field (top-hat, safe mask, as Lambda)
def source_bin(signal) -> dict      # per source: field, iy, ix (the patch bin with the largest s_b over fields), s_b, inside
def bin_log_ratio(resp, signal, n_obs) -> (n,)      # option D: ln[Pois(n_b | mu_b + s_b) / Pois(n_b | mu_b)] at the source bin
                                                    # = n_b ln(1 + s_b / mu_b) - s_b; 0 where mu_b = 0 or the source is outside
def bin_below_ul(resp, signal, n_obs, cl=0.95) -> (n,)  # option C: 1 where s_b <= count_ul at the source bin (1 outside the data), else 0
def count_ul(n_obs, mu, cl=0.95) -> array           # option C: classical per-bin signal UL, s_UL = max(0, gammainccinv(n + 1, 1 - cl) - mu)
                                                    # (P(N <= n | mu + s_UL) = 1 - cl)
```

Consumers choose `method="fast"` or `"full"` through `detection_curve` / `upper_limit` (and `flux_ul.flux_ul`).
Alpha: calibrated per dataset when a full-MC sample exists, else 0.5; the method systematic of a fast limit is
its spread over the alpha range, not the peak / indep bounds. Batch validation and calibration sample:
`scripts/response_validate.py <case>` (seed `VALIDATION_SEED`, strengths `validation_strengths(stored full UL)`).

## `uuls.scan`

Study 2 scans (docs/design/study2.md Secs. 0, 2, 4). Config YAML in `studies/2_model_ul/configs/`.
Conditional statement: events are drawn inside the observed region (a bin of a field's ROI), and every result
carries `region_prob` (GW probability of that region) next to the CL, never multiplied. CL levels from
`mc.cl`, headline `mc.headline_cl` (default 0.9).

```python
class ConfigError(ValueError)                 # .problems: every problem of the config, one per line
def load(path | name | dict, name=None, case=None) -> Config   # validates everything (design Sec. 2)
Config: name, model, structure, case, others, axes [Axis(name, values, unit, spacing)], solve_for, priors,
        fixed, settings (scan.SETTINGS defaults), mc (scan.MC defaults), roles, sources; grid_axes, solve_axis, cl
def resolved_table(cfg) -> Table              # name, role, value, unit, source
def describe(cfg) -> dict                     # cache key / result header
def points(cfg) -> list[dict]                 # grid points of the non-solved axes, C order
@dataclass Context(case, fields, lambda_obs, lambda_bkg, resp=None, sky=None, pe=None, ...)
    # target (Lambda*), in_region (PE), region_prob, obs_ids / run_gti_s (resp.obs_ids order), key()
def context(cfg) -> Context                   # response.prepare_case + gwpe.load_samples + skymap_events, one cache
                                              # entry "scan_context" keyed on input files only (same arrays on PIC workers)
def region_mask(fields, ra, dec) -> (n,) bool
def skymap_events(ctx, n=50000, seed=0) -> dict   # sky_distance "skymap": (Omega, d) from the map in the region,
                                                  # theta_v from PE samples in the same distance bin
def injector_for(cfg, ctx, point)             # GRBInjector | PWLInjector3D (skymap: support = ROI; pe) | study-1 2D
def run_grid(cfg, ctx, method="fast"|"full", points_sel=None, n_jobs=1) -> dict
    # P, err (grid shape over all axes; a solved axis is a strength axis), n, lo/hi (full, Clopper-Pearson 95%),
    # P_theta_v, done, + header (config, case, cl, headline_cl, region_prob, statement, table, target, ...)
def run_solve(cfg, ctx, method="fast"|"full", points_sel=None, n_jobs=1) -> dict
    # ul {cl: grid}, ceiling; fast: curve_x, curve_P, err_dex; full (headline CL, ulfit.adaptive_fit):
    # ul_lo/hi_1sigma, ceiling_err, n_sims, converged, fit
    # fast (grid and solve) also *_unc: the same with Lambda* = Lambda_obs instead of the power-constrained
    # median (P_unc, err_unc, ul_unc, curve_P_unc, ceiling_unc, slope_unc, done_unc); header power_constrained,
    # p_bkg, p_bkg_unc, threshold_statement. fast solve: slope = dP/dlog10 x at the headline limit
def lambda_star(ctx, threshold="constrained"|"unconstrained") -> float
def response_for(ctx, threshold) -> Response  # ctx.resp at that Lambda* (memoised)
def limit_slope(curve_x, curve_P, ul) -> array          # dP/dlog10 x at the limits
def limit_method(result, steep_slope=None) -> array     # "probit" (slope >= mc.steep_slope) | "spot" | "none"
def spot_check(cfg, ctx, fast, points_sel=None, n=None, n_jobs=1) -> dict
    # mc.n_spot full-MC realisations at the fast limit per column (cached, "scan_point" kind "spot"):
    # x, frac, err, pull vs CL, slope, shift_dex, frac_unc (above Lambda_obs), P_unc_fast, done
def exclusion(result, cl=None, threshold="constrained") -> dict   # excluded / robust / uncertain / allowed
                                              # (grid) or ul (solve); threshold "unconstrained" reads *_unc
def contours(result, level=None, key="P"|"P_unc") -> list[(m, 2) arrays]
def save_result(result, cfg, kind) -> Path    # outputs/results/2_model_ul/<case>/<config>/<kind>_<method>.json
```

Hooks for study 3 (they split or expose what `run_grid` does; results unchanged, tests/test_bayes.py::test_identity):

```python
def fast_p_draws(resp, sig, strengths) -> (n_x, n)       # p_det of every draw at every strength (what run_grid averages)
def iter_fast_signals(cfg, ctx, points_sel=None, verbose=False)
    # generator over the grid points (fast method): (i, point, strengths, draws, sig); draws = the common random numbers of
    # the config (dict of (n,) arrays: theta_v, distance, nuisances, ...), sig = Signal at strength 1; the basis is built once
def store_fast_point(cfg, ctx, point, strengths, threshold, p, draws) -> dict   # writes the "scan_point" entry run_grid would
                                                    # write from the per-draw p (n_x, n) (if absent) and returns it
```

Threshold: Lambda* = ulfit.target_lambda (power-constrained; docs/design/study2.md Sec. 9); the unconstrained
Lambda* = Lambda_obs comes with every fast result. Quoted solve limits: the fast curve; full-MC check by
`limit_method` (probit fit for steep curves, `spot_check` for flat ones).
Per point one cache entry ("scan_point"; method-specific key; unconstrained entries add the threshold). Seeds: mc.seed at every point and column
(common random numbers; solve: batches and design seed mc.seed). Fast: the expected counts of the draws are
computed once per run for unit spectra (response.expected_counts) and weighted per point by
L_TeV_11h x ratio_run. Batch: `scripts/run_scan.py <config> [--case] [--solve] --method fast|full
--points i:j|a,b [--condor --submit] [--collect]`. GW170817 inputs: `scripts/prepare_gw170817.py`.

## `uuls.bayes`

Study 3 (docs/design/study3.md; implementation notes there too). Posterior of the parameters of interest psi (the scan
axes, at most 3) given the non-detection: posterior ~ prior x L(psi), L(psi) = E over the draws of the per-draw
likelihood, option A: 1 - P_det (the study-2 map). Conditional on the observed region; `region_prob` always beside it.
Config: a study-2 config plus a `bayes:` section (`scan.load` refuses unknown sections, so `bayes.load` removes it first).

```yaml
bayes:
  likelihood: A                  # A | A_prime | B | C | D   (design Sec. 3)
  threshold: {sigma: 3}          # B only: Lambda_thr as a global significance (or {lambda: x})
  priors:                        # one entry per scan axis, each with source:, normalised over its own support
    L_TeV_11h: {dist: loguniform, min: 1.0e40, max: 1.0e52, source: "..."}
    theta_c:   {dist: uniform, min: 3, max: 30, source: "..."}
  variants:                      # named alternative priors (axes not listed keep the default); reweighting only
    theta_c_loguniform: {theta_c: {dist: loguniform, min: 3, max: 30, source: "..."}}
  coords: {L_TeV_11h: log, theta_c: lin}   # coordinates of the HPD regions and densities (default log for log axes)
```

Levels are `mc.cl`, the headline `mc.headline_cl`: nothing is hard-coded.

```python
OPTIONS = ("A", "A_prime", "B", "C", "D")
@dataclass class BayesConfig: scan (scan.Config), name, case, option, threshold, priors {axis: Prior}, variants
                              {name: {axis: Prior}}, coords {axis: "log" | "lin"}, path
def load(source, name=None, case=None) -> BayesConfig      # path | name in studies/3_bayesian/configs | dict; scan.ConfigError
def describe(bcfg) -> dict                                  # cache key
def likelihood(bcfg, ctx, option=None, points_sel=None, verbose=False, with_draws=True) -> dict
    # fast method, one cache entry per grid point ("bayes_point": L, err, per-theta_v-bin L, the per-draw likelihood in float16),
    # also writes the "scan_point" entries of run_grid (the same objects, so study 2 reads them back).
    # keys: axes, values, units, spacing, L (grid shape of scan.axes, option A: 1 - P_det), err (MC error of the mean),
    #   L_theta_v (grid + (n_bins,)), theta_v_edges, L0 (likelihood of a source with no signal: 1 - P_bkg for A), option,
    #   target, lambda_obs, p_bkg, power_constrained, region_prob, statement, done (grid bool), draws (dict of (n,) arrays),
    #   q (grid + (n,) float16 per-draw likelihood; omitted from save_result)
def likelihood_from_scan(bcfg, ctx, option="A") -> dict    # same dict from scan.run_grid (the study-2 cache; no per-draw part)
def axis_edges(values, spacing) -> (n + 1,)                # cell edges: geometric mid-points on log axes, arithmetic on lin, ends extrapolated
def axis_weights(values, spacing, prior) -> (n,)           # prior mass of each cell, prior.cdf(edge) differences (support clipped)
def cell_weights(axes, priors) -> grid                      # outer product of axis_weights: pi x Delta per cell (design Sec. 5.2)
def posterior(lik, priors, coords=None, truncate=False) -> dict
    # prior_mass, mass (sums to 1 over the grid), density (per unit volume in `coords`), volume, evidence (sum_k w_k L_k / sum_k w_k),
    # edges, coords, axes, values; the grid must cover each prior's support unless truncate=True (then renormalised on the grid)
def project(post, keep) -> dict                             # marginal posterior over the axes `keep` (a posterior dict with fewer axes)
def hpd(post, levels) -> {level: {"mask", "density_threshold", "mass", "volume"}}   # highest posterior density cells in `coords`
def marginal(post, axis) -> dict                            # x, edges, mass, density (per unit coord), cdf at edges
def conditional(post, axis, other_index) -> dict            # p(axis | the other axis at that grid index), same keys
def quantiles(marg, q) -> array                             # inverse CDF, linear in the axis coordinate within a cell
def credible_upper(marg, level) -> float / credible_interval(marg, level) -> (lo, hi)   # equal-tailed
def normalised_likelihood(lik) -> grid                      # K = L / L0 (the posterior / prior ratio)
def draw_weights(lik, prior_mass) -> (n,)                   # W_i = sum_k w_k q_ki, normalised to sum 1 (needs lik["q"])
def weighted_quantiles(x, w, q) / weighted_hist(x, w, bins) -> (density, edges)
def mixture(L, region_prob) -> L_mix = P_R L + 1 - P_R      # sources outside the region have no data: likelihood 1
def region_posterior(lik, priors) -> float                  # P(e in R | D) = P_R int pi L / int pi L_mix
def prior_predictive(lik, priors) -> float                  # sum_k w_k P_det,k (what study 4 maximises); option A
def prior_edge_table(lik, priors, axis, lows, highs, level=None) -> Table   # upper `level` quantile of `axis` for each (min, max)
def summary(lik, post, levels=None) -> dict                   # HPD regions, marginals with quantiles/intervals at every level, evidence, P(e in R | D), prior predictive: posterior_<prior>.json
def bootstrap_quantiles(lik, priors, axis, q, n_boot=200, seed=0) -> (n_boot, len(q))   # resampling the draws (needs lik["q"])
def threshold_for_sigma(ctx, sigma) -> (lambda_thr, p_bkg, source)   # B: empirical quantile if the sample reaches it, else analytic tail
def save_result(result, bcfg, kind) -> Path                 # outputs/results/3_bayesian/<case>/<config>/<kind>.json
```

Option definitions per draw i at strength x (the same draws and counts as study 2): A: 1 - p_det(resp at Lambda*);
A_prime: the same at Lambda* = Lambda_obs; B: 1 - p_det(resp at Lambda_thr); C: 1 if s_b < count_ul(n_b, mu_b, 0.95) at the
source bin else 0 (main.tex `like`, Ronchini); D: exp(bin_log_ratio) (main.tex `like2`). A, A_prime, B are exact for the
binary datum "Lambda < threshold"; C and D use the source bin only.

## `uuls.bayes_check`

Validation of study 3 that needs the full Monte Carlo (design Sec. 9, items 7, 8, 10).

```python
def sbc_truths(bcfg, lik, n, seed=0, priors=None) -> dict               # n truths: theta_c from its cell prior (grid nodes), L log-uniform in the prior range
def run_outcomes(bcfg, ctx, truths, seed=None, n_jobs=1, verbose=False) -> (n,) bool   # full MC (realisations.run_fields, cached): Lambda > Lambda* per truth
def posterior_given_outcome(bcfg, lik, outcome, priors=None) -> dict   # prior x (1 - P_det) for "not exceeded", prior x P_det for "exceeded"
def sbc_ranks(bcfg, lik, truths, outcomes, seed=0) -> dict   # rank (PIT, randomised on discrete axes) of each truth per axis, and HPD membership per level
def rank_uniformity(ranks, n_bins=10) -> dict            # chi2, p-value, counts
def injection_recovery(bcfg, ctx, lik, truths, n_exp, n_jobs=1) -> list[dict]   # fixed truths, n_exp full-MC outcomes each; coverage of the HPD regions
def emcee_tophat(bcfg, ctx, ..., n_steps) -> dict         # (log L, theta_c, theta_v) chain of the apparent top-hat, theta_v sampled as in Ronchini
```

## `uuls.bayes_plot`, `uuls.atlas_check`, scripts

```python
# bayes_plot: shared plots of study-3 notebooks; they compute no statistic
def map2d(ax, post, regions=None, quantity="density", cmap="viridis", colors=None, label_levels=True) -> QuadMesh
def hpd_handles(regions, colors=None) -> list[Line2D]       # legend proxies for the contours
def marginal_plot(ax, marg, prior=None, **kw) / quantile_lines(ax, marg, levels, **kw) / degree_axis(ax, axis="x", ticks=...)
# atlas_check: error of an atlas against the direct element integral (study 2 notebook 3, study 3 notebook 2)
T_OBS, TOLERANCE_DEX = 0.05, TOLERANCE_FRACTION = 0.10
def random_jets(n, seed=5, spec=None) -> (jets dict, theta_v)      # all parameters off their nodes
def controlled_jets(n, seed=11, spec=None, fractions=(0.25, 0.5, 0.75), gap_stride=1) -> (list of jets, theta_v)   # only theta_c off a node
def direct_ratios(jets, theta_v, n_jobs=1) -> (n, 12)               # cached "atlas_check_direct"
def max_error(model, jets, theta_v, ref) -> (n,) dex; summary(err, tolerance=0.05) -> dict
# scripts
#   scripts/run_scan.py <config> --bayes [--case] [--points i:j] [--condor --chunk n --submit] [--collect]   bayes.likelihood per point (config of studies/3_bayesian/configs)
#   scripts/build_atlas.py --spec dense --condor --chunk 12 --submit | --nodes a,b,c
#   scripts/run_bayes_check.py sbc|injection|emcee <config> [--case] ...    outputs/results/3_bayesian/<case>/<config>/{sbc,injection,emcee}.json
```


## `uuls.tiling` (study 4, docs/design/study4.md)

Scheduling and the figure of merit. Nothing here simulates data; heavy steps are cached ("tiling_*", "planning_*").
A `Schedule` is what a strategy returns; `to_pointings` turns it into the `Pointings` table every other tool reads.

```python
@dataclass(eq=False)
class Slots:                 # the dark-time run slots (tilepy NightDarkObservation, the same object)
    t_start: Time (n,)       # UTC
    duration_s: float
    start: Time              # first possible run (t0 + start_delay)
    t0: Time
@dataclass(eq=False)
class Candidates:            # centres of the reduced-nside pixels inside the `credible` region of the map
    ra, dec: (n,) deg; pix: (n,) reduced-nside pixel ids (tilepy scheme); nside, hr_nside, nested: ...
    prob, highres: tilepy's 2D maps at reduced / HR nside
@dataclass(eq=False)
class Schedule:              # one row per tile, in time order
    cand: (m,) int into Candidates; slot: (m,) int into Slots; gain: (m,) score at selection time
    revisit: (m,) bool; settings: dict (tilepy settings incl. FOV, maxZenith, duration, reducedNside, ...)
    slots: Slots; cands: Candidates; strategy: str; meta: dict (weight name, model, version ...)
    ra, dec, t_start, pgw (properties)

def tilepy_settings(overrides=None) -> dict                       # pointings.TILEPY_LST1 + overrides
def slots(skymap_path, start, t0, settings) -> Slots              # NightDarkObservation(start, obspar)
def candidates(skymap_path, start, settings, credible=None) -> Candidates   # GetRegionPixReduced; credible default settings["percentageMOC"]
def zenith_table(cands, slots, settings) -> dict                  # start, mid, end: (n_cand, n_slot) deg
def visible(zen, slot, max_zenith, strict=True) -> (n_cand,) bool # zenith < max at the start (tilepy) and, strict, at the end
class PGWGain:                # S0/S1 score: GW probability of the HR pixels in the disc, not yet covered (tilepy ComputeProbability2D)
class Gain (protocol): value(slot, idx) -> (len(idx),), commit(slot, cand), total(schedule) -> float, copy()
def greedy(gain, cands, slots, zen, settings, *, strict=False, min_gain=None, max_runs=None, revisits=False) -> Schedule
    # per slot in time order: the visible candidate of largest gain, kept if >= min_gain (tilepy: minProbcut)
def refine(schedule, gain_factory, value=None, max_sweeps=10) -> (Schedule, dict)   # assignment + swaps + moves; dict: trace of the objective
def to_pointings(schedule, obs_id_start=1) -> Pointings          # strategy "tiling"; extra columns gain, revisit, pgw
def weight_fits(skymap_path, weight_map, path) -> Path            # S2: PROB = W / sum W, nside of the map, for tilepy
def check_fair(a, b, allow_revisits=("S4",)) -> list[str]         # [] if the schedules compare; raises FairnessError otherwise (see Sec. 5)
def late_t0(skymap_path, after, hours=2.0, max_zenith=55.0) -> Time
def merit(ctx, lik, priors) -> dict                                # C, P_R, P_pred, p_bkg, F1/F2 areas ... from a study-3 likelihood (Sec. 1)
def write_case(schedule, base_case, name, ...) -> Path            # configs/cases/<name>.yaml with pointings.strategy "file"
```

`uuls.pointings`: new strategy `file` (case level) reads a Pointings ECSV (path relative to the case YAML): the same code
as `real`. Generated schedules have `meta["strategy"] == "tiling"` (added to `pointings.STRATEGIES`).

## `uuls.planning` (study 4, docs/design/study4.md Sec. 2-3)

```python
NODES: zenith 0-55 deg in 5 deg steps, azimuth sectors (0, 90, 180, 270)
def templates(production="2025_2p5", nsb=0.14, zenith=..., az=..., root=None) -> Templates   # cached "planning_templates"
    # one background-only simulst run per node, reduced and turned into a response.FieldResponse (same chain as the data);
    # radial profiles at the nodes: weight (n_Et, n_r) cm2 s TeV (exposure x dEt x safe edisp fraction), mu (n_r) correlated
    # background counts per 0.08 deg bin, kernel profile kappa (P, P), per zenith
class PlanningResponse(templates, lam_star, p_bkg_fn, alpha): # P_det of one source in one bin at (offset r, zenith z) from unit counts
    def table(self, k) -> ...  ; def delta_p(self, s1, mu, k) ; def G(self, log_s1, mu, k)   # lookups; G = prior mean over log L
def average_over_L(prior, n=240) -> weights                    # log-uniform L grid (prior from uuls.priors)
def planning_events(sky, pe, n, seed, support) -> dict            # ra, dec, d, theta_v, w (probability weight), as scan.skymap_events on a given support
def event_unit_counts(events, draws, templates, ...) -> (n_e, n_r, n_z) unit counts table
def weight_map(skymap_path, cfg, cands, slots, zen, ...) -> WeightModel    # cached "planning_weight"
class WeightModel(Gain): value(slot, idx), commit, total(schedule), map(slot, nside) -> (npix,), p_gw_map, ratio
```

The scheduler and the figures only call `WeightModel` (a `Gain`); the planning response is never used to compare strategies.

Additions made while implementing study 4 (same modules; see their docstrings):

```python
# uuls.tiling
def merit(lik, priors, coords=None, cl=0.9) -> dict   # C, pred_cond, pred_full, region_prob, p_bkg, F1_mass/area, F2_mass/area, F4, F5 (from a bayes.likelihood grid, option A)
def expected_context(ctx) -> scan.Context              # Lambda* = background median whatever the data did (response.with_target); design Sec. 6.1
def evaluate(case, config=None, priors=None, coords=None, verbose=False, write=True, with_lik=False) -> dict
    # simulated DL3 (case seed) -> fields -> background -> response -> bayes.likelihood of studies/4_tiling/configs/ltev_thetac_slim.yaml -> merit;
    # outputs/results/4_tiling/<case>/<config>.json
def schedule_from_tiles(tiles, cands, slots, settings, strategy, meta) -> Schedule
def pgw_values(schedule) -> (m,)                       # tilepy's PGW column
# uuls.planning
def event_inputs(skymap_path, bcfg, kind, slots, tpl, n_ev, seed, ...) -> (events, draws, GRBInjector, energy grid)
def compare_with_response(skymap_path, cfg_planning, wm, ctx, tiles, lam_star, ...) -> dict   # planning V against response.p_det on real tiles
# uuls.tiling_run (study-4 pipeline)
def reference(event, variant="standard") -> Reference   # S0 case, slots, candidates, zenith table; checks S1 == S0
def variant_case(event, variant) -> str                  # writes configs/cases/<case>_late.yaml (t0 mode fixed)
def build(ref, lam_star, which, planning_kind="headline", iterate=False, n_events=None) -> dict   # schedules (+ case YAMLs) S2, S3, S4, S3_95
def lam_star_of(case) -> float                           # median of the background-only Lambda sample
def final_simulation(case, seed, n_check=0) -> dict      # simulst DL3 seed, studies 1-3 tools, merit realised and expected
# uuls.tiling_plot: pixel_map, draw_tiles, zenith_plot (no statistics)
# scripts/run_tiling.py build | evaluate | final | check  [--condor --submit]
```

Case YAML: `t0: {mode: fixed, time: "<ISO UTC>"}` (new), `pointings: {strategy: file, file: schedules/<name>.ecsv}` (new; relative to the YAML).
Configs of study 4: `studies/4_tiling/configs/{events,planning_headline,planning_population,ltev_thetac_slim}.yaml`.
