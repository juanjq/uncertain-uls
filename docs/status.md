# Status (v0.1.0, 2026-11-30)

Studies 0 to 4 are implemented and their notebooks are committed with outputs. All results use the
simulated cases `sim_wobble`, `sim_gw170817`, `sim_tiling` and the study-4 tiling events.

## Done

- **Study 0.** Each tool with its checks: GW map, pointings, simulated DL3, reduction, Λ and the
  upper-limit fit, multiple fields, fast response.
- **Study 1.** Flux upper limit over the GW region. Fast method checked against the full Monte Carlo.
- **Study 2.** Limits on afterglow parameters in (E_iso, θ_c) and (L_TeV, θ_c), other parameters
  marginalised over priors. Includes off-axis jets and a comparison with Ronchini et al. (2024).
- **Study 3.** Bayesian posterior from the likelihood of no detection on the same grid, with prior
  sensitivity and validation, compared with study 2.
- **Study 4 (closed).** On S191216ap, GW170608_020116 and S190924h, model-aware tiling matches
  standard tilepy tiling within 1%, below the accuracy of the method. For these events and this model,
  tiling on GW probability is enough.

## Waiting on real data

`real_S240615dg` is not run because its DL3 is not accessible. The notebooks skip it and will run
unchanged once `data/dl3_real/` or `$UULS_REAL_DL3` exists. Two things depend on it:

- the check against the old `gwuls` result for S240615dg (φ₀ = 2.34e-12);
- the background on real data: the ring background absorbs part of any source, which the Monte Carlo
  does not reproduce, so a real-data limit would come out too low.

## Known limitations and open items

| Topic | Issue | Details |
| --- | --- | --- |
| Study 3 | Dense atlas does not meet its interpolation tolerance; Γ_c refinement not built | `design/study3.md` §13 note 7 |
| Study 3 | Not done: real-data option D, posterior for a detection, injection recovery on `sim_tiling` | `design/study3.md` §13 note 14 |
| Study 2 | Some priors (n, β₂ truncation, `EPEAK_MIN_KEV`, Amati without scatter) to revisit | `design/study2.md` §8 item 7 |
| Study 2 | Far off-axis physics (no lateral spreading, Γ floor) sets the 90-95% contours | `design/study2.md` §6 item 3 |
| Study 4 | Not done: tilepy 3D (needs GLADE+), rescoring with the full response, lookahead | `design/study4.md`, "Pending / open items" |
| simulst | Crashes (Qhull) near zenith 39-40° and north azimuth; masked in study 4, fix belongs in simulst | `design/study4.md`, Implementation notes 8 |
