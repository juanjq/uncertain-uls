# Study 4 design: model-aware tiling against standard tiling

Status: design (2026-11-27); implemented the same day, see "Decisions (2026-11-27)" and "Implementation notes" at the end. Builds on `docs/design/plan.md` §6, §9–§11, `docs/design/study2.md` §8–9,
`docs/design/study3.md` §4, §12–13, `docs/interfaces.md`, `docs/design/tiling_event_candidates.md` and
`configs/cases/sim_tiling.yaml`. Nothing here changes a result of studies 1–3.

## 0. Proposed decisions in one place

1. Headline figure of merit: the expected constraining power
   C(S) = Σ_Ω p_GW(Ω) ⟨ΔP_S(Ω)⟩, ΔP = (P_det − P_bkg)/(1 − P_bkg), averaged over d, θ_v | Ω, the nuisances and a
   stated prior on the parameters of interest. It is unconditional by construction (a pixel outside the observed
   region contributes 0), additive over sky pixels, and has a frequentist reading (prior-averaged excess power of
   the Λ test) and a Bayesian one (C = 1 − Z/Z₀, the fraction of normalised evidence a non-detection removes; §1).
   Conditional exclusion areas, HPD shrinkage and expected information gain are reported for the final schedules only.
2. Scheduler: our own greedy scheduler in `uuls.tiling` that reuses tilepy's slot list and candidate grid, so that
   the only difference between strategies is the score. tilepy cannot take a time-dependent weight (§4).
3. The score is computed by a planning response (radial exposure and background templates from simulst maps at
   zenith nodes, §3). The comparison never uses the planning response: every schedule is evaluated with the same
   `uuls.response` on simulated maps, then the final schedules with simulst DL3 and the study 1–3 tools (§6).
4. Events: S191216ap (`sim_tiling`), plus GW170608_020116 and S190924h_021846 from `docs/design/tiling_event_candidates.md`.
5. Fairness: same slots (start, duration, number), same tile radius, same maximum zenith, same t₀, same candidate
   centres, same analysis (fields, ROI, Λ*, background method). Checked by one function, not by hand (§5).

## 1. Figures of merit

Notation: S a schedule (tiles k = (centre c_k, slot j_k)); R_S its observed region (ROI = GW 95% mask ∩ observed
region, plan §10.9); P_R = p_GW(R_S); ψ the parameters of interest, η the nuisances, e = (Ω, d_L, θ_v);
P_S(ψ, η, e) = P(Λ > Λ* | source) from `uuls.response`, P_bkg = P(Λ > Λ* | no source).

The quantity every statement of studies 2 and 3 is built from, written without the conditioning on R:

    P_full,S(ψ) = P_R P̄_S,R(ψ) + (1 − P_R) P_bkg,                       (1)

because a source outside R_S leaves no signal and Λ exceeds Λ* with the background probability. Study 2 quotes
P̄_S,R (conditional) next to P_R; study 3 §4 writes the same split as the mixture likelihood
L_mix = P_R (1 − P̄_R) + 1 − P_R. Both are exact consequences of (1).

### 1.1 Candidates

| | definition | linear in tiles? | unconditional? | cost per evaluation | verdict |
|---|---|---|---|---|---|
| F1 conditional 90% exclusion area | prior mass (or area in (log L, θ_c)) where P̄_S,R ≥ 0.9 | no (threshold) | no | one study-2 scan | reported, never compared alone |
| F2 unconditional 90% exclusion | where P_full,S ≥ 0.9 | no | yes | same | needs P_R ≥ (0.9 − P_bkg)/(1 − P_bkg) ≈ 0.8: empty for most schedules; reported |
| F3 expected constraining power C(S) | Σ_Ω p_GW(Ω) ⟨ΔP_S(Ω)⟩_{d,θ_v\|Ω; η; ψ∼π} | yes, up to overlaps and the Λ* shift | yes | seconds (a map sum) | headline |
| F4 expected HPD shrinkage | V₉₀(posterior)/V₉₀(prior) after a non-detection, with L_mix | no | yes | one study-3 posterior | reported; set by the prior edges (study 3 §5.1) |
| F5 expected information gain | I(ψ; outcome) = H(P̄_pred) − ⟨H(P_full(ψ))⟩_π for the binary outcome Λ > Λ* | no | yes | from the same surface | cross-check of F3 |

Why F3. Per sky pixel,

    W_j(Ω) = p_GW(Ω) E_{d, θ_v | Ω} E_{η∼π} E_{ψ∼π} [ (P_det(s(Ω, d, θ_v, ψ, η, t_j)) − P_bkg) / (1 − P_bkg) ]   (2)

is the plan §6 weight with the floor removed, and C(S) is the sum of W over what S covers (with the multi-field rule
when a pixel is seen twice, §4.3). Then:
- C(S) = (P̄_pred,S − P_bkg)/(1 − P_bkg), with P̄_pred the prior-predictive detection probability
  (`bayes.prior_predictive` on the full sky). So "maximise the chance of detecting the counterpart" and "maximise
  the prior mass a non-detection disfavours" are the same objective.
- Bayesian reading: with K = L_mix/L₀ (study 3 §7.3), E_π[K] = 1 − C. A non-detection lowers the normalised evidence
  by C; the posterior is π K/(1 − C).
- Frequentist reading: C is the prior-weighted mean excess power of the Λ test over the whole GW posterior. The
  frequentist exclusion has no prior, so a weight over ψ has to be chosen to rank schedules anyway; F3 makes that
  choice explicit (the prior π, quoted with every result) instead of hiding it in a threshold.
- It is cheap: an expected value from the response, no data simulation.

Why the floor is removed. With the power-constrained Λ* (median of the background), P_det ≥ P_bkg ≈ 0.5 everywhere,
also for an undetectable source. Without the subtraction, every covered pixel would add 0.5 p_GW whatever its depth,
and the score would reward area for its own sake.

Why not F1 as the headline. It is the house statement, but it is conditional on R_S, and R_S is what the strategy
chooses: one deep tile on a nearby part of the arc gives a strong conditional exclusion with P_R = 0.05. See §7.

F4 and F5 are computed on the final schedules from the study-3 surface (mixture likelihood, same priors). If F3 and
F5 rank the schedules differently, that is a finding to report, not a reason to change the headline (decision 2).

### 1.2 What ψ, and with which weight

C depends on the model and on the weight π(ψ). Proposal:
- Headline model: the study-3 headline config `ltev_thetac` (Gaussian jet, ψ = (L_TeV,11h, θ_c), study-2 nuisance
  priors), with π = the study-3 headline prior (log-uniform L on [1e40, 1e52] erg/s, θ_c uniform on [2.04, 38.7]°).
- Second weight: the recipe population (`others: population`, E_γ,iso from its population, `baseline` config). This
  is "probability of detecting a typical GRB", the astrophysical answer.
- Alternative models: `pwl_skymap` (power law, 3D, 1/d² only, no θ_v) and the apparent top-hat (Ronchini). Their
  W maps differ in a way that explains the result (§2.2).

Prior-edge dependence. Under log-uniform L, ⟨ΔP⟩_L ≈ max(0, log L_max − log L_reach(Ω, d, θ_v, t))/(log L_max − log L_min):
raising L_max adds the same amount to every pixel that can be reached at all, so the ranking moves towards plain
p_GW × P(reachable); lowering it favours deep pixels. The edge table of study 3 is repeated for W and for the
schedules (decision 3).

## 2. The constraining-power map W_j(Ω)

### 2.1 Construction

1. Events. `scan.skymap_events` (skymap route: Ω and d from the 3D map inside the 95% region, θ_v from PE samples
   in the same distance bin), N = 5e4, seed fixed. The distance and the θ_v | d selection enter here; tilepy 2D sees
   neither.
2. Nuisances. Drawn per event as in `GRBInjector.draws` (common random numbers, the same draws for every slot,
   candidate and strategy).
3. Unit spectra per event and slot. `GRBInjector.ratio_run` / `observer.run_spectra` with the slot's GTI in place of
   a run's GTI (the slots are known before any data: tilepy's `NightDarkObservation`). Light curve from the atlas
   (DENSE θ_c nodes, or the 10 slim nodes for a first pass). The fading and, for off-axis observers, the late peak
   enter here; this is the time dependence tilepy cannot see.
4. Expected counts per event for a candidate tile: s = L × Σ_E F_unit(E, slot) A_eff(E, r, z_j) T_live K(r_c, E),
   with r the event's offset from the candidate centre and z_j the centre's zenith at mid-slot (planning response,
   §3). Linear in L.
5. Detection. Per-bin threshold k from the template background μ(r, z_j), log p_b of the event's 0.08° bin and the
   planning Λ*; P_det from the Poisson tail with the alpha rule of `uuls.response` (ALPHA_SIGNAL, or the sim_tiling
   calibration 0.54).
6. Prior average over L in closed form on a lookup: for log-uniform L, G(log s₁; μ, k) = ∫ π(log L) ΔP(L s₁) d log L
   is a 1D table per (μ, k) class, built once. θ_c is a sum over its grid nodes with the prior cell masses
   (`bayes.cell_weights`).
7. W_j(c) for candidate c and slot j: the sum of p-weighted ΔP̄ over the events inside its disc. Events are
   assigned to candidate discs once (sparse matrix candidates × events: about 2300 candidates, up to about 4000 events per
   2.0° disc, since the best tile holds 8% of the probability).

The map W_j(Ω) itself (for figures) is the same sum over events in each HEALPix pixel of nside 128, per slot.

### 2.2 What to expect, and what the figures must show

- Low-L regime: P_det ∝ 1/d², W favours the near side of the 3D map (DISTMU varies along the arc).
- High-L regime: P_det saturates at the off-axis ceiling, set by θ_v < θ_max(θ_c); far pixels favour small θ_v
  (Malmquist selection already in the PE), so W shifts weight to far pixels. The prior on L decides which regime
  dominates.
- Time: afterglow fading (β₂ ≈ −1.45) makes early slots worth more; the zenith of each slot changes the threshold
  energy and exposure, which tilepy 2D also ignores (`zenithWeighting` is not used by its 2D path).
- The Λ statistic contains 2 ln p_b, so low-probability bins need a larger TS: W already penalises them, on top of
  the p_GW factor.
- Notebook 3 shows, per slot: p_GW, the distance map, ⟨ΔP⟩ alone, W, and the ratio W/p_GW (where model-aware and
  standard tiling disagree).

## 3. Planning response

The scheduler needs P_det for every (candidate, slot), about 2300 × 20, before any data exist. Building simulated
datasets for each is out of reach (§9). Proposal:

- Templates: `simdata.simulate_maps` (new, subprocess to simulst's `simulate_maps`, `poisson=False`) for a 20-min run
  at zenith nodes 0–55° in 5° steps and 4 azimuth sectors (48 maps, NSB 0.14, production 2025_2p5). From each:
  exposure A_eff T_live (E_true, r) and correlated background μ(r) in rings of offset, PSF at the node.
- The 2.5° IRFs depend on offset only, so radial profiles are exact for the exposure; the background library has
  some azimuthal structure, which the 4 sectors capture.
- Λ* for planning: the background median for the schedule, from the analytic tail
  P_bkg(Λ > t) = 1 − Π_b(1 − P_b(0))^α_bkg (`response.background_tail`, α_bkg = 0.93 on sim_tiling), recomputed after
  the schedule is built and the scheduler run once more with it (one iteration is expected to be enough; checked).
- Validation (notebook 2): for the 19 tilepy tiles of `sim_tiling`, planning P_det against `uuls.response` built on
  the same tiles' simulated maps, at the same event positions and spectra. Tolerance: tile score W within 5%, per-event
  |ΔP| < 0.03 for 90% of the events. If it fails, the score uses fewer zenith nodes and the real response on a
  shortlist of candidates per slot (top 20 by p_GW and by planning W).

The planning response only decides where to point. Every number compared between strategies comes from §6.

## 4. Scheduler

### 4.1 What tilepy does (installed tilepy 3.1.1, `tilepy/include/TilingDetermination.py::PGWinFoV`,
`PointingTools.py::ComputeProbability2D`, `NightDarkObservation`)

- Slots: `NightDarkObservation` returns run start times of fixed duration in dark time (Sun < sunDown, Moon below
  moonDown; `moonDown: 90` in the case, so the Moon is ignored), up to `maxNights`, a run shorter than `minDuration`
  at the end of a window dropped.
- Candidates: the centres of the nside-128 pixels inside the `percentageMOC` (0.9) region of the same map
  (`GetRegionPixReduced`).
- Per slot: candidates with zenith < maxZenith at the slot start (not checked at the end), score = sum of the
  nside-512 map inside a disc of radius FOV over pixels not yet covered; best taken if ≥ `minProbcut`, else the slot
  is skipped. Covered pixels are removed (no revisit). One static map for the whole night. `zenithWeighting` is read
  but unused in 2D.

The reference schedule (`sim_tiling`, t₀ = 2026-08-10T21:58:34): 19 tiles of 20 min starting 1 to 361 min after
t₀, zenith at the start 14.5° to 54.5° (tile 18 starts at 54.5°, so the end-of-slot check below would move it),
Σ pgw = 0.746; the analysis region holds P_R = 0.835 (95% mask ∩ observed, exposure out to 2.5°). From the study-3
`ltev_thetac` result, the conditional prior-predictive P_det is 0.735 with P_bkg = 0.484, so the headline merit of the
standard tiling is about C(S0) ≈ 0.835 × (0.735 − 0.484)/(1 − 0.484) ≈ 0.41. This is the number S3 has to beat.

### 4.2 Feeding tilepy a weight map

Possible: tilepy reads any HEALPix FITS with a `PROB` column through `HealpixMapReader`, and `SkyMap.getMap("prob")`
is the only map the 2D path uses. Writing W/ΣW as `PROB` (or overriding `SkyMap.getMap`) makes tilepy tile W. But:
- one static map: W must be frozen at one time; fading, the zenith of each slot and off-axis peaks are lost;
- the candidate region becomes the 90% region of W, not of p_GW (different candidates from the standard run);
- `minProbcut` becomes a cut on W;
- no revisits, no stacking.
So tilepy with W is kept as an intermediate strategy (S2 below), which separates the effect of the weight from
the effect of time.

### 4.3 Our scheduler (`uuls.tiling`)

- Slots: tilepy's `NightDarkObservation` with the case's tilepy settings (same object, so the same slots).
- Candidates: the same nside-128 centres of the 90% p_GW region (variant: 95%, the ROI mask).
- Visibility: zenith < maxZenith at the slot start and end (stricter than tilepy; simulst refuses ≥ 60° at any time).
- Score: W_j(c) minus what earlier tiles already give. An event seen by earlier tiles with detection probability
  P_prev gains ΔP_new (1 − P_prev) (independent fields, the `fields`/`response` rule). A candidate within link_deg
  (1.0°) of an earlier tile is a revisit: its counts add to that field (stacking), gain ΔP(s_prev + s_new) − ΔP(s_prev).
- Greedy per slot in time order, as tilepy. With W = p_GW, no revisits and no end-of-slot check, it must reproduce
  tilepy's tiles (test 1), which proves that any difference later comes from the score.
- Refinement: keep the chosen tiles, reassign them to slots by `scipy.optimize.linear_sum_assignment` on the value
  matrix (tile × slot, visibility as −∞), then single-tile swaps until no gain. Coverage with probability weights is
  submodular, so greedy is within 1 − 1/e of the best set for a fixed slot order; the refinement addresses the order.
- Lookahead (beam search over slots) only if the refinement gains more than 5% in C on any event (decision 4).

### 4.4 Strategies compared

| id | scheduler | score | purpose |
|---|---|---|---|
| S0 | tilepy 2D | p_GW | the reference (`sim_tiling` as it is) |
| S1 | uuls.tiling greedy | p_GW | regression: equals S0 |
| S2 | tilepy 2D | static W at mid-night, as PROB | weight only, no time |
| S3 | uuls.tiling greedy | W_j(Ω) | headline model-aware |
| S4 | S3 + refinement + revisits | W_j(Ω) | what more scheduling buys |
| S5 (optional) | tilepy 3D (galaxies) | dP/dV of galaxies | the other standard; S191216ap passes tilepy's distCut (340 + 2 × 78 < 500 Mpc), needs a galaxy catalogue (decision 6) |

Each model-aware strategy is built once per model weight (§1.2), and cross-evaluated (§6.3).

## 5. Fairness

The comparison holds fixed, and `tiling.check_fair(a, b)` asserts:
- the event time t₀ (case rule: first dark time after `after` with the peak below 40° zenith) and the start delay (60 s);
- the slot list (start times and durations from the same `NightDarkObservation` call); a schedule may leave a slot
  empty but never add one, so the total time is ≤ the reference and equal unless stated;
- the tile radius FOV 2.0° for scoring, the IRF production and NSB, max zenith 55°;
- the candidate centres (same nside-128 grid; revisits allowed only in S4, flagged);
- the analysis: `fields` with link_deg 1.0, ROI = 95% mask ∩ observed, the same correlation radius, background method
  and Λ* rule, the same study-2/3 configs and seeds.

Not held fixed, on purpose: the sky positions and their order, which is what is compared.

Event time variants. With S191216ap the whole 90% region is observable at once, so order matters only through
fading and zenith. One variant per event with t₀ two hours before the region rises (the first slots see only part of
it) tests the case where order matters most (decision 5).

## 6. From a schedule to results

### 6.1 Expected evaluation (all schedules, no data simulation)

1. Schedule → `Pointings` ECSV → case YAML `configs/cases/sim_tiling_<strategy>[_<model>].yaml`, pointing strategy
   `file` (new name for what `real` does today: read an ECSV; decision 7). Everything else copied from `sim_tiling`.
2. Maps: `simdata.simulate_maps` per run (expected counts, `poisson=False`), reduced to `ReducedData` with the
   simulst background as the model (`reduce.from_maps`, new). This is an Asimov dataset.
3. `fields.build_fields`, background realisations (Λ* = their median; study 1 tools), `response.build`.
4. C(S) from `response.p_det` on the scan draws (the same draws as study 2/3, `scan.iter_fast_signals`), which is
   `bayes.prior_predictive` on the full sky with the floor removed. F1, F2 (`scan.run_grid` fast, `scan.exclusion`),
   F4 (`bayes.posterior` with `bayes.mixture`), F5 from the same surface. Study-3 grids at the slim θ_c nodes for all
   schedules, the dense grid for the final ones.

### 6.2 Full simulation (final schedules only: S0, S3, S4 per event)

1. `simdata.simulate` (simulst DL3, background only) with 3 data seeds per schedule.
2. Study 1 (`flux_ul`, fast with full closure), study 2 (`scan.run_solve` fast + `spot_check`), study 3
   (`bayes.likelihood`, `bayes.summary`) unchanged, through the generated case YAMLs.
3. Realised Λ_obs differs between schedules and seeds (power constraint, under-fluctuations). The realised results
   are shown per seed next to the expected ones; strategies are ranked on the expected values only.
4. Direct check of C: `bayes_check.run_outcomes` (full Monte Carlo on the schedule's reduced data, 400 truths from
   the prior) gives the realised detection fraction, which must equal P̄_pred,S within its binomial error. This is the
   only check that needs no planning approximation at all.

### 6.3 Cross-evaluation

A matrix of C (and F1 with P_R) with schedules in rows (S0, S3 optimised for each weight) and evaluation weights in
columns (headline, population, power law, apparent top-hat). The diagonal is what each schedule was built for; the
regret off the diagonal says how much model-aware tiling costs if the model is wrong.

## 7. The conditional-on-region convention and tiling

The house convention (study 2 decision 6, study 3 §4) quotes a CL conditional on the source being in the observed
region, with P_R beside it, never multiplied. For one schedule this is honest. Across schedules it is not a figure
of merit, because the strategy chooses R and therefore P_R:

- A schedule that puts all slots on a deep, nearby corner of the arc gets a high P̄_S,R and a large conditional
  exclusion with a small P_R. Ranking schedules by F1 would reward it.
- The study-4 rule: strategies are ranked by C(S), which is P_R × the conditional mean excess, i.e. (1). A pixel adds
  exactly p_GW(Ω) ⟨ΔP⟩ and nothing for being "in the region"; a pixel outside R adds 0. Covering low-probability area
  can only help through its own p_GW × ΔP.
- The floor P_bkg is subtracted (§1.1), otherwise the region term (1 − P_R) P_bkg would make covered area count by
  itself.
- The trials effect is kept: more area raises the median of the background Λ, which lowers ΔP everywhere. The planning
  Λ* and the evaluation Λ* both include it.
- Every comparison table shows, per schedule: C, P_R, the conditional exclusion (F1) and the unconditional one (F2)
  side by side, so that a reader sees when a schedule "wins" F1 by shrinking R.
- Test 5 (§8) builds this trap on a toy and checks that C does not fall into it.

Under the Bayesian reading this is the mixture likelihood of study 3 §4: the full-sky posterior is the only one whose
evidence can be compared across schedules, because the conditional posteriors condition on different events.

## 8. Tests (`tests/test_tiling.py`, `tests/test_planning.py`; seconds, on `tests/toy.py` unless noted)

1. Regression: greedy with W = p_GW and tilepy's visibility rule reproduces the cached tilepy tiles of `sim_tiling`
   (same slots, centres equal pixel by pixel). Uses the cached tilepy output; marked slow if it needs tilepy itself.
2. Slots: `tiling.slots` equals tilepy's `NightDarkObservation` for the case settings.
3. Visibility: no tile at zenith ≥ maxZenith at slot start or end; S2 output checked the same way (tilepy checks
   only the start).
4. Additivity: C of disjoint tiles equals the sum of their C at fixed Λ*; a tile on zero p_GW changes C only by the
   Λ* shift.
5. Convention trap: a toy map with a small deep region and a large shallow one. Schedule A covers the small one
   (higher conditional P̄, lower P_R), B the large one. Assert F1(A) > F1(B) and C(B) > C(A) for the chosen numbers, and
   that C(A) = P_R,A (P̄_A − P_bkg)/(1 − P_bkg).
6. Floor: with zero exposure everywhere C = 0 exactly, and P_full = P_bkg.
7. Analytic toy: zero background, k = 1 (P_bkg = 0): ΔP = 1 − e^{−s}; with s = L s₁ and L log-uniform on
   [L_min, L_max], G = 1 + (E₁(s_max) − E₁(s_min))/ln(s_max/s_min), s_min,max = L_min,max s₁; the lookup agrees to 1e-4.
8. Planning vs response on a toy field: per-event P_det within 0.01.
9. Revisit rule: two tiles on the same centre give the same counts as one tile of twice the live time.
10. Fairness: `check_fair` refuses a schedule with an extra slot, another FOV, another t₀ or zenith limit.
11. Cache: a rerun of the W map and of the scheduler with the same parameters recomputes nothing.

Validation in notebooks: planning response (notebook 2), C against the full-MC detection fraction (§6.2.4,
notebook 6), scheduler refinement convergence (notebook 4).

## 9. Runtime (2 CPUs here, PIC HTCondor available)

Measured: see §9.1. Estimated from study-3 timings (`sim_tiling`, 19 fields, 2e4 draws: unit counts 51 s, light
curve per θ_c point 19 s) unless marked.

| step | where | cost |
|---|---|---|
| tilepy 2D per event | here | ~1 min (cached) |
| slot list, candidates, disc assignment | here | seconds |
| planning templates (48 simulst maps) | here | 48 × t_map ≈ 3 min (§9.1), once per production and NSB |
| unit counts per event and slot, 5e4 events, 20 slots | here | ~2–4 min |
| light-curve weights, 10 slim θ_c nodes (47 dense) | here (PIC for dense) | ~8 min (~40 min) per event and model |
| greedy + refinement | here | < 1 min per strategy |
| expected evaluation per schedule: 20 simulst maps, reduce, 500 background realisations, response | here | 20 × t_map ≈ 1 min + ~5 min |
| C, F1, F2 on the slim grid per schedule | here | ~10 min |
| F4, F5 on the dense (L, θ_c) grid, final schedules | PIC (`scripts/run_scan.py --bayes`) | ~50 min CPU each |
| simulst DL3, 3 seeds × 20 runs per final schedule | PIC | 60 × t_dl3 |
| full-MC detection check, 400 truths per final schedule | here or PIC | ~15 min |

Totals: per event, all strategies on the expected path, a few hours here; the final full simulation (3 events × 3
schedules) on PIC in an afternoon. Batch entry point `scripts/run_tiling.py <event> <strategy> [--condor]`.

### 9.1 Probes (this machine, 2026-11-27, load average about 100 on 2 CPUs, so upper bounds)

- Loading the `sim_tiling` case and its cached tilepy tiling: 65 s, almost all of it imports.
- simulst `simulate_maps` (`poisson=False`), one 20-min run, production 2025_2p5, NSB 0.14, in the simulst env:
  t_map ≈ 3 s per run once the IRFs and library are loaded (second call of a process: 2.9 s, at dec −14°, 02:00 UTC);
  the first call of a process also pays the imports and library load. Output: 5° × 5° TAN map, 25 true-energy bins.
  So the 48 templates take a few minutes, and the maps of a 20-run schedule about 1 min.
- simulst DL3 (`simulate_pointing`, events) was not timed here; t_dl3 is larger than t_map (event sampling and
  writing), which is why only the final schedules use it, on PIC.

## 10. Notebooks (`studies/4_tiling/`)

1. `1_standard_tiling`: tilepy 2D on the three events; slots, zenith per tile, coverage, P_R; S1 reproduces S0.
2. `2_planning_response`: simulst templates, radial profiles, planning P_det against `uuls.response` on the 19 tiles.
3. `3_constraining_power_maps`: W_j(Ω) and its pieces per slot (p_GW, distance, θ_v | d, fading, zenith), per model;
   prior-edge dependence.
4. `4_model_aware_tiling`: S2, S3, S4 for the headline weight; refinement gains; maps of the schedules over W.
5. `5_expected_comparison`: every schedule on Asimov data through `uuls.response`: C, P_R, F1, F2, F4, F5 in one
   table and the (L, θ_c) maps side by side; the convention discussion (§7) on the actual numbers.
6. `6_simulated_data`: final schedules through simulst DL3 and studies 1–3 per seed; realised against expected;
   full-MC detection fraction against C.
7. `7_cross_models`: the cross-evaluation matrix (§6.3) and the population weight.
8. `8_other_events`: GW170608_020116 and S190924h (and the late-t₀ variants): the comparison of notebooks 1, 4, 5 in
   short form.

## 11. Tools to add (interfaces into `docs/interfaces.md` before coding)

- `uuls/tiling.py`: `slots(t0, settings)`, `candidates(skymap, settings, credible=0.9)`, `visible(cands, slot,
  max_zenith)`, `greedy(gain, cands, slots, revisits=False)`, `refine(schedule, value)`, `to_pointings(schedule)`,
  `weight_fits(skymap, W, path)` (for S2), `check_fair(a, b)`, `merit(schedule, ...)`.
- `uuls/planning.py`: `templates(production, nsb, zenith_nodes, az_sectors)` (cached), `PlanningResponse`,
  `event_unit_counts(events, slots)`, `average_over_L(prior)` (lookup G), `weight_map(cfg, events, slots, ...)`
  (cached per event, model, prior).
- `uuls/simdata.simulate_maps(pointings, ...)` (subprocess, cached) and `uuls/reduce.from_maps(...)`.
- `uuls/pointings`: strategy `file` (ECSV) beside `real`; `cases` accepts it.
- `scan.context` reads a case YAML by name from `configs/cases/`; generated cases go there with a `sim_tiling_`
  prefix (or `context` gains a path argument).
- `scripts/run_tiling.py`.

## 12. Open decisions for the owner

1. Headline figure of merit. Recommendation: C(S) (F3), the floor-subtracted, prior-averaged, unconditional
   P_det-weighted probability; F1 with P_R, F2, F4, F5 reported on the final schedules.
2. If F3 and the expected information gain F5 rank schedules differently, which one decides? Recommendation: F3 stays
   the headline (linear, cheap, the same as detection probability); the disagreement is reported.
3. Weight over ψ. Recommendation: the study-3 headline prior (log-uniform L_TeV,11h on [1e40, 1e52] erg/s, θ_c uniform
   on [2.04, 38.7]°), with the population weight as the second schedule and an L_max edge table (1e50, 1e52, 1e54).
4. Scheduler depth. Recommendation: greedy in time order plus assignment refinement and swaps; beam-search lookahead
   only if refinement gains more than 5% in C.
5. Event time. Recommendation: the case rule for all three events, plus one late-t₀ variant per event (region rising
   two hours into the night).
6. tilepy 3D (galaxy-weighted) as a second standard. Recommendation: skip in the first pass; add it if a GLADE+ copy is
   available at PIC (S191216ap passes tilepy's 500 Mpc distCut).
7. Schedule files. Recommendation: add a pointing strategy `file` (the same code as `real`) and write generated case
   YAMLs to `configs/cases/sim_tiling_<strategy>.yaml`, so `scan.context` and every study-1–3 tool work unchanged.
8. Revisits (pointing the same field again). Recommendation: allowed only in S4, and flagged, since tilepy never does it.
9. Candidate region. Recommendation: the 90% p_GW region for every strategy (tilepy's `percentageMOC`), with the 95%
   region as a variant for S3, because W may prefer the edge of the map.
10. Robustness events. Recommendation: GW170608_020116 (340 Mpc, 19 nominal fields, GWTC-2.1) and S190924h (546 Mpc,
    19 fields, dec +5); both skymaps are already in `data/gw/skymaps/`, their PE (Zenodo 6513631, `mixed_cosmo.h5`)
    must be downloaded and standardized.
11. Data seeds in the full simulation. Recommendation: 3 per final schedule, ranking on the expected values only.


## Decisions (2026-11-27)

The owner accepted all 11 recommendations of §12. Each entry says what was chosen, why, where it is implemented, and, where the decision is conditional, provisional or undecided,
the open alternative and what would settle it. Status is one of settled, conditional (outcome recorded: resolved or pending) or open. Notebooks are in `studies/4_tiling/`:
1 standard tiling, 2 planning response, 3 constraining-power maps, 4 model-aware tiling, 5 expected comparison, 6 simulated data, 7 cross models, 8 other events.
Numbers are C(S) of the expected evaluation (Monte Carlo error 0.001).

Headline result. On S191216ap, GW170608_020116 and S190924h at the case's merger time no model-aware schedule beats the standard tiling by more than the planning response can resolve:
C(S3)/C(S0) = 0.997, 0.990, 0.998 (S4: 0.998, 0.996, 1.000; S2: 0.992, 0.993, 0.989). With the merger two hours before the region rises the schedules differ by up to a few percent in both
directions (S3 +3.2% on S190924h, -4.1% on GW170608_020116, -2.5% on S191216ap). The objective is flat: once zenith, azimuth, fading and overlap are counted a tile is worth about the same
wherever it points, and the gain of any strategy is below the 1-2% accuracy of the planning response (notebook 2).

1. Headline figure of merit: C(S) (F3). Status: settled. Chosen: C(S) = sum_Omega p_GW <Delta P>, floor-subtracted, prior-averaged, unconditional; F1 (with P_R), F2, F4, F5 reported. Why: additive
   per pixel, cheap, the Bayesian reading C = 1 - E[K] and the frequentist reading of §1.1, and it cannot be gamed by shrinking the region (§7). Implemented: `tiling.merit` (C, C_err, P_R, F1, F2, F4, F5
   from a `bayes.likelihood` grid), `tiling.expected_context`, `tiling.evaluate`, notebook 5, tests `tests/test_merit.py` (trap on a toy, floor, additivity). Checks: C(S0) of S191216ap is 0.4065 (the design
   estimated 0.41); the full Monte Carlo detection fraction of 400 prior draws equals the conditional prior-predictive probability within its error on the three S0 (pulls -0.3, +1.9, +0.4; notebook 6 for S3 and S4).
   The trap of §7 occurs on real numbers: on S191216ap F1 ranks S2 > S3 > S4 > S0, C and F5 the opposite (notebook 5).
2. F3 against F5 when they rank schedules differently. Status: conditional, resolved as "F3 stays, the disagreement is reported". Outcome: C and F5 rank the four schedules identically in 4 of the 6
   event/variant groups; they differ for GW170608_020116 (S2 and S4 swap, C 0.0012 apart) and S190924h standard (F5 puts S4 and S3 above S0, whose C is tied with S4 within 0.0001). Every disagreement is
   between schedules whose C differ by less than 1%. Open alternative: F5 as the headline; a case where the two disagree by more than their errors would settle it, none was found. Implemented:
   `tiling.merit`, notebook 5.
3. Weight over psi. Status: settled for the headline weight and the edge table; the population weight is built and cross-evaluated (conditional on its value, resolved: no gain). Outcome (notebook 7, C on S191216ap): S0 is best in 6 of 8 evaluation weights; the S3 built for the population weight has C 0.1082 under the population weight, below S0 (0.1107) and the headline S3 (0.1099); regrets of the afterglow-weight schedules are at most 1.3% of C, 2.4% for the power-law weight.
   Chosen: study-3 headline prior (log-uniform L_TeV,11h on [1e40, 1e52] erg/s, uniform theta_c on [2.04, 38.7] deg), population weight for a second schedule, L_max edge table 1e50 / 1e52 / 1e54.
   Implemented: `planning.weight_map` (`planning_headline.yaml`, `planning_population.yaml`, `L_prior` override), notebook 3 (edge table of W: S3 of 1e50 shares 17 of 19 tiles with S3 of 1e52, 1e54
   gives the same schedule as 1e52) and notebook 7 (cross evaluation).
4. Scheduler depth. Status: conditional, resolved: no lookahead. Chosen: greedy in time order plus assignment, swaps and moves (`tiling.refine`); beam search only if the refinement gains more than 5% in
   C on any event. Outcome: S4 (greedy with revisits allowed, then refinement) against S3 gains +0.1%, -0.0%, +0.6%, +0.1%, +0.2%, +0.1% in C over the six event/variant groups (+0.3% in planning
   units on S191216ap). The refinement stopped at its limit of 10 single changes (10 swaps, no moves; each sweep applies one change and the last still improved the objective), so these are lower
   bounds on a full local search, but the gains are an order of magnitude below the 5% trigger. No lookahead was built. Open: a global optimisation; it would be settled by a gain above the planning
   accuracy, which the flat objective makes unlikely. Implemented: `tiling.greedy`, `tiling.refine`, notebooks 4 and 5.
5. Event time. Status: settled. Case rule for every event, plus a late-t0 variant (t0 two hours before the skymap peak comes below 55 deg zenith, on a night with 4 h of dark time after it). Implemented:
   `tiling.late_t0`, `tiling_run.variant_case`, case mode `t0: {mode: fixed}`, notebooks 4 and 8. The late variants have 18 slots and 15-17 tiles.
6. tilepy 3D (S5). Status: conditional on a GLADE+ copy at PIC; outcome: not run (resolved as skipped). No GLADE+ copy was found: the only galaxy catalogue on disk is a filtered one in another analysis folder
   (`analysis/scripts/common/tools/filtered_glade_catalog.csv`), not in tilepy's format and of unknown completeness. Open: S5 needs GLADE+ in tilepy's galaxy-catalogue format. S191216ap passes tilepy's
   distCut (340 + 2 x 78 < 500 Mpc). Given the flat weight over sky position found here, a galaxy weight is the one standard that could still differ from p_GW: the most informative missing run.
7. Schedule files. Status: settled. Pointing strategy `file` (`uuls/cases.py`; strategy `tiling` for the tables in `uuls/pointings.py`), generated YAMLs `configs/cases/<S0 case>_<S>[_pop|_Lmax..].yaml` and ECSVs
   in `configs/cases/schedules/`, written by `tiling.write_case`; `scan.context` and every study 1-3 tool read them unchanged.
8. Revisits. Status: settled. Allowed only in S4 and flagged (`Schedule.revisit`, `tiling.check_fair`). Outcome: none was chosen on any event.
9. Candidate region. Status: settled for 90% everywhere; the 95% variant of S3 was conditional on its cost, outcome: it gives the same 19 tiles as the 90% schedule on S191216ap, so it was not evaluated
   separately and not built for the other events. Implemented: `tiling.candidates(credible=)`, `tiling_run.build(which="S3_95")`, notebook 4.
10. Robustness events. Status: settled. GW170608_020116 and S190924h, PE from Zenodo 6513631 (`data/README.md`), standardized by `gwpe.standardize`; cases `sim_tiling_GW170608_020116`, `sim_tiling_S190924h` and
    their late variants; notebook 8. Outcome: same conclusion as S191216ap. Found on the way: simulst cannot simulate a few pointings (implementation note 8); tilepy's S0 of GW170608_020116 contained one,
    so its S0 is S1 with the instrument coverage mask (`Reference.s0_is_tilepy` is False, notebook 8).
11. Data seeds. Status: settled as designed, results partly pending. 3 per final schedule (seeds 2, 3, 4), ranking on the expected values only; final schedules S0, S3, S4 of each event at the standard
    merger time. Implemented: `scripts/run_tiling.py final|chain`, `tiling_run.final_simulation`, notebook 6. All 27 runs are in `outputs/results/4_tiling/<case>_seed<k>/final.json` (see notebook 6).

Pending / open items (not lost):
- tilepy 3D (item 6), needs GLADE+.
- The power-law and top-hat columns of the cross evaluation use configs with their own grids (note 17).
- Beam-search lookahead (item 4): not built, trigger not met.
- The planning response cannot resolve differences below 1-2% (notebook 2); a shortlist rescoring with the real response (design §3 fallback) was not built.

## Implementation notes

Ambiguities met while implementing; the conservative option was taken and is marked (conservative). Each is also written where it is implemented.

1. Slot list. 22 slots exist on the night of `sim_tiling` (tilepy takes 19 of them: later slots fall below `minProbcut`). Every strategy uses the same 22 slots and at most as many tiles as the
   reference (S0) has (`check_fair`: "a schedule may leave a slot empty but never add one"), so that no strategy gets observing time that S0 did not use (conservative).
2. Time resolution. tilepy writes run start times to the whole second; `tiling.to_pointings` does the same, so S1 is S0 bit for bit and DL3 caches are shared.
3. Planning templates (design §3, §11). The templates come from the same chain as the data: one background-only simulst DL3 run of 20 min per (zenith, azimuth) node (`simdata.simulate`), `reduce.from_dl3` with
   `background: model`, `response.build_field`, then azimuthal averages in rings of 0.1 deg (`planning.templates`). The design proposed simulst `simulate_maps` and a new `reduce.from_maps`; they were not built (conservative:
   no second implementation of the exposure, edisp, PSF kernels and background; the DL3 route costs 26 s per run on a loaded machine, 48 runs once). Open alternative: `simdata.simulate_maps`, if the templates ever
   have to be rebuilt for many productions or NSB levels; what would settle it is the template time against the maps' ~3 s. The four azimuth sectors are kept and the planning interpolates between the two nearest at the
   tile's azimuth: the background differs between sectors by up to 100% at 40-50 deg zenith (notebook 2, `Templates.az_spread`); a first version averaged them, which the notebook-2 numbers showed to be wrong (the planning is built from the sectors from then on).
4. Planning approximations (module docstring of `uuls/planning.py`, validated in notebook 2): a source at a bin centre (no bilinear split), mu and k shared by the patch bins, an energy-averaged kernel kappa, the alpha rule with
   alpha = 0.5 (`response.ALPHA_SIGNAL`), P_bkg cancels in Delta P. The exposure radius is 2.5 deg (the analysis `offset_max_deg`), not the 2.0 deg of the tilepy score disc, because the response sees events out to 2.5 deg (conservative for the
   figure of merit, which the real response evaluates). Two tiles seeing the same event: the design's rule (P_new (1 - P_prev) with the L average taken per tile) was implemented first and overcounts overlaps, because the same source has the same luminosity in both tiles (E_L[(1-a)(1-b)] >= (1-E a)(1-E b)); the first S3 and S4 built with it covered the overlaps the planning rewarded and lost 4% in C against S0 in the real evaluation (`outputs/results/4_tiling/_v1_independent_rule/`). The weight model now follows Delta P(L) of every event on a 48-point ln L grid and combines the tiles at fixed L, averaging afterwards (`planning.WeightModel`, test `test_overlap_follows_the_same_source_in_both_tiles`).
5. Planning Lambda* (design §3). The planning threshold is the median of the background sample of S0's data, rounded to 0.05, and is part of the cache key. The iteration "rebuild with the median of the new schedule" is implemented
   (`scripts/run_tiling.py build --iterate`); its outcome is recorded under Decisions, item 12 below.
6. Score threshold. A model-aware tile is kept whatever its gain (no `minProbcut` analogue): with the threshold taken as 1% of the largest possible C (`WeightModel.w_max`) the strategies left slots empty that S0 used, which is unfair to them; the tile budget
   is the number of tiles of S0 (Implementation note 1), so a strategy may still leave slots empty but never add tiles.
7. Evaluation by DL3, not by maps (design §6.1). Every schedule is evaluated on a background-only simulst DL3 of the case seed (`simdata.simulate`, study-1 tools), with Lambda* forced to the median of the background sample
   (`tiling.expected_context`: Lambda_obs is put below every background realisation, `ulfit.target_lambda` then returns the median). The response uses only the exposure, edisp, PSF and the background model, so
   this is the Asimov evaluation of the design up to the Poisson noise of the counts, which only enters through the per-run background normalisation of `background: fov`. Grid: `studies/4_tiling/configs/ltev_thetac_slim.yaml`,
   the study-3 headline with 12 theta_c nodes (every fourth dense-atlas node; the cell edges reach the prior edges 2.04 and 38.7 deg exactly) and 101 values of L (12 x 101 points, ~9 min per schedule on one core), not the dense 47 nodes.
8. simulst coverage (found while running the robustness events). 12 of 7200 (zenith, azimuth) cells, all near zenith 39-40 deg, make simulst's IRF cut interpolation fail with a Qhull error that `simdata.simulate` cannot turn into a
   refusal. tilepy picked a tile there for GW170608_020116, whose S0 therefore cannot be simulated. `simdata.coverage` probes the grid once (cached), `tiling.coverage_mask` marks (candidate, slot) pairs whose start, middle or end (with a
   one-cell margin) fall on a bad cell, and `tiling.visible` applies it. For events where tilepy's tiling contains such a tile, S0 is `tiling.greedy` with `PGWGain` and the mask (case `<case>_S0`): the same rule as tilepy on the same slots,
   candidates and maps with the instrument's coverage as an extra visibility condition (`Reference.s0_is_tilepy` is False and the difference is shown in notebook 8). S2 is also built by this greedy on its weight map (tilepy and the greedy agree on S191216ap's map, notebook 4).
9. Late-t0 variant (Decision 5). t0 is 2 h before the skymap peak comes below the zenith limit (55 deg), on the first night after the case's `after` date in which the Sun stays below -18 deg from t0 until 4 h after that rise
   (`tiling.late_t0`), so that the first slots see only part of the region and enough dark time follows. The variant case has `t0: {mode: fixed}`.
10. S4 revisits and stacking. A candidate within 1 deg (`fields` link) of an earlier tile joins its field: counts and background add before the lookup, the gain is `(1 - P_prev)(G' - G)/(1 - G)`; candidates in 1-2 deg of an earlier tile are
    allowed in S4 only (S3 keeps tilepy's rule: no centre inside an earlier disc). Refinement is `tiling.refine`: assignment, moves and swaps on the full objective.
11. Edge table (Decision 3). The upper edge of the luminosity prior is a planning option (`L_prior` in the planning config); the edge-table weight maps use 20000 events (cache), the headline 50000.
12. Planning Lambda* iteration (note 5, resolved). The planning threshold is the median of S0's background sample; the schedules' own medians come out 0.1 to 0.6 higher or lower (S191216ap S3 -4.29 against
    the planning -4.50, GW170608_020116 -4.30 against -4.44, S190924h -4.78 against -4.22). The iteration was not run: on the S3 tiles of S191216ap the mean Delta P from `uuls.response` at the schedule's own
    threshold and at -4.5 differ by 0.1% (0.5090 against 0.5094), far below the 1-2% accuracy of the planning response, so a second pass cannot change a schedule that the planning accuracy cannot resolve.
    `build --iterate` is reserved and does nothing.
13. Overlap rule (design §4.3, corrected). The rule "P_new (1 - P_prev)" with the L average taken per tile is not what the response gives: a source has one luminosity in all tiles that see it, so the survival is
    E_L[prod (1 - Delta P_t(L))] >= prod (1 - E_L Delta P_t). The first S3 and S4 used the design's rule, picked tiles in overlaps, and came out 4% below S0 in C (S3 0.3897, S4 0.3810 against S0 0.4065; kept in
    `outputs/results/4_tiling/_v1_independent_rule/`). The weight model now keeps Delta P(L) of every event on a 48-point ln L grid (`WeightModel.surv`; test `test_overlap_follows_the_same_source_in_both_tiles`).
14. Template azimuth (notes 3 and 4, resolved). The four azimuth sectors are kept; the background differs between them by about 100% at zenith 35-55 deg, the exposure by 15-30% (notebook 2). The planning
    interpolates in zenith, azimuth (circular, between the two nearest sectors) and offset.
15. Numerical range. The unit counts per erg/s are 1e-40 to 1e-50, outside float32. An early version stored them in float32 (subnormals, flushed to zero) and wrote the pair values through a memmap read back at
    once; one batch build then returned a schedule with zero gains that a local rerun on the cached maps did not reproduce. Both suspects were removed (float64 throughout, the pair values written once at the end
    and held in memory in the building process) and every schedule in this study was rebuilt afterwards; the cause of that one failure is not established.
16. Tile budget and empty slots. S3 and S4 use up to the tile count of S0 and every slot for which an eligible, visible candidate exists; S190924h at its standard merger time gets 18 tiles for S3 and S4 against 19
    for S0 (one slot has no candidate that is visible at both ends of the run and not inside an earlier disc). S2 has S0's count.
17. Cross-evaluation columns (design §6.3). The power-law column uses the 2D flux model (`pwl_flux`, `studies/4_tiling/configs/pwl_flux_slim.yaml`, log-uniform phi0 on [1e-14, 1e-9] cm-2 s-1 TeV-1), because the 3D power law
    of study 3 (`pwl_skymap`) works on one field only. The apparent top-hat is study 3's `apparent_tophat` with its grid (theta_c 1-30 deg). The population column uses `studies/4_tiling/configs/baseline_slim.yaml`
    (study-3 baseline with 12 theta_c nodes) with the `E_population` variant and the population theta_c, truncated to the grid. The S3_pop schedule uses the population weight with no L average. Upper edge 1e54 (20000
    events) gave the same schedule as 1e52 and was not evaluated separately.
18. Realised C (notebook 6). `tiling.merit` of the realised threshold uses its own floor p_bkg(Lambda_obs): when the data fluctuate up (S190924h seed 3, p-value 0.006) the floor drops to 0.006 and C rises to 0.57. The
    realised C is therefore not comparable to the expected one; it is shown to document what the realised limits look like, and schedules are ranked on the expected C.
19. Condor and shared caches. Two jobs that simulate the same DL3 at once corrupt it (simdata's cache entry is removed and rewritten by whichever starts second): jobs that share a case run in one process
    (`run_tiling.py chain`, several `--config` values in one `evaluate` job), and schedules with identical tiles are evaluated once.
20. Notebook 4's refinement stopped at the sweep limit and its S2 equals tilepy 2D on the weight map (checked in notebook 4 against `pointings.tilepy_2d`).
