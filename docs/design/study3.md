# Study 3 design: Bayesian constraints from the LST-1 non-detection

Status: implemented (2026-11-26; see "Implementation notes" at the end for what the implementation decided or changed). Builds on `docs/design/study2.md` (§8 owner decisions) and the
owner's method notes (`../../main.tex`, Sec. "Bayesian methodology", "Choice of prior", "Comparison"). Cases:
`sim_gw170817`, `sim_wobble`, `sim_tiling`; `real_S240615dg` when its DL3 is here.

## 0. Proposed decisions in one place

1. The marginal posterior of the parameters of interest is prior × (1 − P̄_det(ψ)), where P̄_det is the
   quantity study 2 already computes (same config, same draws, same Λ*). Study 3 does not build a new
   likelihood engine: it reads `scan.run_grid` on a finer grid and adds priors, cell volumes, credible regions and
   reweighting of the draws.
2. Headline likelihood: L(ψ) = P(Λ < Λ* | ψ) with Λ* = `ulfit.target_lambda` (§3, option A). Variants computed
   for comparison: the Ronchini-like step (main.tex eq. `like`), the per-pixel Poisson likelihood ratio
   (eq. `like2`), and a fixed pre-set threshold.
3. Sampler: a deterministic grid over the parameters of interest (≤ 3), Monte Carlo prior draws (common random
   numbers) for the event and the nuisances, and posterior weights on the draws for the nuisance and θ_v
   posteriors. emcee only as a cross-check on one low-dimensional model.
4. Region: conditional on the observed region (owner decision 6 of study 2), quoted with its GW probability. The
   full-sky mixture is a derived number, never the headline (§4).
5. Priors: log-uniform in the luminosity or energy with both edges quoted; θ_c uniform over the atlas range
   (Ronchini) as default, log-uniform and population as variants. A uniform prior in L is shown but not
   used for the headline, because the likelihood saturates (§5).
6. Dense θ_c atlas: 47 θ_c nodes at 1/36 dex (2.0–38.7°), the 10 slim nodes reused, plus interpolation along
   θ_v/θ_c; about 90 CPU-h on PIC (§6.3).

## 1. What Ronchini et al. (2024) do, and how it maps onto this project

Paper: Ronchini et al. 2024, ApJL 970, L20 (arXiv:2405.10752), GW230529. Note that this is the prompt γ-ray emission
(Swift-BAT, Fermi-GBM, 1 keV–10 MeV, ±20 s), not an afterglow. The statistics carry over unchanged.

- Parameters: on-axis apparent luminosity L_0, θ_c (and s, L_off for some structures), plus θ_v. Apparent profiles
  l(θ_v): top-hat, Gaussian exp(−θ_v²/2θ_c²), power law 1/(1 + (θ_v/θ_c)^s), top-hat + isotropic (their
  Eqs. 11–15). These are our `grbmodel.apparent` models.
- Likelihood (their Eqs. 17–18): L(θ, θ_v) = P_ND(θ, θ_v) = ∫ P(F < UL(Ω)) p_GW(Ω, D_L | θ_v) dΩ dD_L. UL(Ω) is a
  per-pixel flux UL (5σ, the least constraining of three spectral templates, min of BAT and GBM). P(F < UL) is
  evaluated by counting injected sources with deterministic flux below the UL, so it is a step function. That is
  main.tex eq. `like`.
- θ_v is sampled as a parameter with the folded GW prior π(θ_v) = p_GW(θ_v) + p_GW(π − θ_v) on [0, π/2] (their
  Eq. 24), and position and distance come from the PE conditional on θ_v. Drawing (Ω, d, θ_v) jointly from one PE
  sample is the same thing. Our `gwpe` already folds θ_v into 0–90°.
- Priors: log L_0 uniform 45–55, log L_off uniform 40–50, θ_c uniform 0.1–30°, s uniform (1–10).
- Sampling: a linear grid of 30 bins per parameter for ≤ 3 parameters; emcee for the 4-parameter models.
- Results: 50% (90%) percentiles of the marginals. The headline (top-hat, L_0 ≳ 1e48 erg/s and θ_c ≳ 15° excluded
  at 90%) is read from the 2D contour. The marginal 90% percentile of L_0 (4.7e53) is set by the prior's upper
  edge, because the likelihood saturates: P(F < UL) → Θ(θ_v − θ_c) as L_0 → ∞ (their Eqs. 25–27).
- Uncovered sky: Earth-occulted pixels have no UL; the paper reports the coverage ε_cov (63%, 62%) but does not
  say how those pixels enter Eq. 18. We do not follow them on this point (§4).

Relation to the owner's notes (main.tex):

| main.tex | here |
|---|---|
| eq. `like`: fraction of draws with F_b < F_UL^b | option C (§3): a step at a per-bin UL. Kept only to reproduce Ronchini. |
| eq. `like2`: mean of L_b(F)/L_b(0), per-pixel likelihood profile | option D (§3): the Poisson likelihood ratio of the correlated counts at the source bin. Kept as the "proper likelihood" variant. |
| (not in main.tex) | option A, the headline: mean over draws of 1 − P_det(s | b) from `uuls.response`, with the global Λ and the same Λ* as the frequentist analysis. This is eq. `like` with the step replaced by the exact Poisson probability of not exceeding Λ*. |
| posterior ∝ L π Δλ, Δλ ∝ λ on a log grid | the same, written once in `bayes.cell_weights` (§5.2) |
| "Choice of prior": uniform vs log-uniform with λ_min quoted | log-uniform with both λ_min and λ_max quoted; uniform shown but fails here (§5.1) |
| nuisances drawn from the full sky map | draws conditioned on the observed region, same as study 2; the full-sky version is the mixture of §4 |

## 2. The posterior

Notation: ψ = parameters of interest (grid: (L_TeV,11h, θ_c), (E_γ,iso, θ_c), or the apparent models' (L_0, θ_c, s));
η = nuisances (Γ_c, β₂, p, E_γ,iso when L_TeV,11h is scanned, n if given a prior); e = (Ω, d_L, θ_v) the event. D =
LST-1 data.

    p(ψ, η, e | D, GW) ∝ π(ψ) π(η) p_GW(e) × L(D | ψ, η, e)

p_GW(e) is the PE posterior (its priors on Ω, d, θ_JN are the astrophysical priors wanted here; the GW likelihood
does not depend on ψ, η). Marginal over η and e:

    p(ψ | D) ∝ π(ψ) × E_{η∼π, e∼p_GW}[ L(D | ψ, η, e) ]

With option A, L(D | ψ, η, e) = 1 − P_det(s(ψ, η, e) | b(e)), so the expectation is 1 − P̄_det(ψ), the study-2 map
(`scan.run_grid`, method `fast`). Study 2 and study 3 share the same quantity and differ only in how they turn it into
a statement: an exclusion at fixed ψ where P̄_det ≥ CL, against a posterior that weights ψ by its prior.

Nuisance and event posteriors come free. The draws (η_i, e_i), i = 1..N, are the same at every grid point (common
random numbers, `GRBInjector.draws`). The joint posterior sample is {(ψ_k, i)} with weights
w_ki ∝ π(ψ_k) Δψ_k (1 − p_ki), and the marginal weight of draw i is W_i = Σ_k w_ki. Weighted histograms of W give
p(θ_v | D), p(d | D), p(Γ_c | D), and so on. One (N,) vector per config is enough, so the (n_points, N) array of p_ki
is never stored.

## 3. Likelihood options

All options are averaged over the same draws, and for all of them a source outside the data has L = 1.

| | definition | uses | proper likelihood? | cost | comparable to study 2 |
|---|---|---|---|---|---|
| A (headline) | P(Λ < Λ* \| ψ), Λ* = `target_lambda` (Λ_obs, or the background median if Λ_obs is below it) | global Λ, trials, Poisson tails | exact for the binary datum "Λ < Λ*" when Λ* is the median (pre-set threshold). Censored at the observed value when Λ* = Λ_obs. | existing `response.p_det`, 0.3–0.4 s per 2e4 draws | identical surface |
| A′ | as A with Λ* = Λ_obs always (no power constraint) | same | as A | needs a `target=` override in `response.build` | differs where Λ_obs < median (`sim_wobble`: −5.46 vs −4.09) |
| B | P(Λ < Λ_thr) with a pre-set threshold (3σ or 5σ global) | same | exact (binary datum) | as A, with a new `response.build` at Λ_thr. Past MC reach, P_bkg comes from the analytic background tail (alpha_bkg). | threshold dependence |
| C (main.tex `like`, Ronchini) | fraction with s_b < s_UL,b, per-bin 95% count UL from (n_b, μ_b) | local data only, step | no (a step at a frequentist limit) | trivial | shows how much the step costs |
| D (main.tex `like2`) | mean of Pois(n_b \| μ_b + s_b) / Pois(n_b \| μ_b) at the source bin b, correlated counts | the counts where the source is | yes, for the one bin used | trivial: n_b, μ_b and the patch centre of `Signal` already exist | no power constraint; an under-fluctuation at the true position constrains strongly |
| E | density p(Λ_obs \| ψ) | Λ_obs | yes | finite differences of `p_det` at Λ_obs ± δ; Λ is a max of discrete Poisson terms, so the density is noisy | no |

Recommendation: A for the headline and the comparison, because it is the same object as study 2 and isolates the
change of statement. D is the principled Bayesian variant (no trials factor is needed in a likelihood: the
marginalisation over position does that job) and shows what the power constraint costs. C is only for the
Ronchini reproduction. Leave E out: it is noisy and adds nothing over A and D.

Caveats:
- For D, correlated counts in neighbouring bins are not independent, so D must use one bin per draw (the source
  bin), never a product over the patch. A full binned likelihood (uncorrelated pixels, per energy and run, PSF
  kernel) is the next step if D proves useful; it needs uncorrelated kernels in `response`.
- D treats μ_b as known. That is fine for the simulated cases (FoV model background). On real data with the ring
  background, μ_b has a statistical error and the ring absorbs part of the source (plan §10.2), so D needs the
  on/off form and a check before it is used on `real_S240615dg`.
- With A and Λ* = median, L(ψ → 0) = 1 − P_bkg = 0.5 on every case. The constant cancels in the posterior.

## 4. Sources outside the observed region

Region R = union over fields of the ROI bins (GW 95% mask ∩ observed region), the region study 2 conditions on.
P_R = its GW probability (`Context.region_prob`).

- Conditional (headline, owner decision): draws from p_GW(e | e ∈ R), giving p(ψ | D, e ∈ R) ∝ π(ψ) (1 − P̄_det,R(ψ)).
  Quoted as "credible region assuming the source was in the observed region", next to P_R. This is what
  `scan.pe_subset` / `skymap_events` already do.
- Full sky (main.tex draws from the full map): outside R there is no data, so L = 1 for every option. Hence
  L_mix(ψ) = P_R (1 − P̄_det,R(ψ)) + (1 − P_R). This is exact and is obtained from the conditional surface plus one
  number. It is not a product of a CL by a probability. The likelihood floor 1 − P_R caps how much any ψ can be
  disfavoured (for `sim_gw170817` with P_R = 0.686 the posterior density can drop by at most a factor 3.2).
- A purely Bayesian bonus: the posterior probability that the source was in R,
  P(e ∈ R | D) = P_R ∫ π (1 − P̄_det,R) / ∫ π L_mix. It depends on the prior, so it is reported with it.

Recommendation: keep the conditional statement as the headline everywhere. Show L_mix and P(e ∈ R | D) in one
notebook (`6_region`), labelled as a derived statement. Use the same P_R definition as the draws: with
`sky_distance: skymap`, P_R is the map probability; with `pe`, P_R is the PE fraction. The GWTC-1 GW170817 PE has the
sky fixed at NGC 4993 (standard deviation of RA and Dec is 0), so its PE fraction is 1, while the skymap gives 0.686.
The `sim_gw170817` configs therefore use `sky_distance: skymap`, and study 3 must too.

## 5. Priors, grid and cell volumes

### 5.1 Priors (one cell per prior in `4_posterior`, each with its source)

- L_TeV,11h (and L_0 for the apparent models): log-uniform on [L_min, L_max]. Default [1e40, 1e52] erg/s; L_min below
  the reach of every case and L_max ≈ 10 × the largest plausible on-axis TeV luminosity. Both edges are quoted with
  every result. Edge tests: L_min ∈ {1e38, 1e40, 1e42}, L_max ∈ {1e50, 1e52, 1e54}.
- Why not uniform in L (main.tex "Choice of prior", Röver et al.): it is the right choice when L(λ → ∞) → 0. Here the
  ceiling c(θ_c) = P̄_det(L → ∞) is below 1 for narrow jets (`sim_wobble`: 0.86–0.99 for θ_c ≤ 10°), so
  1 − P̄_det → 1 − c > 0, the posterior under a uniform prior is dominated by its upper edge, and the "UL" becomes
  ≈ 0.9 L_max. Show it in `5_prior_sensitivity`; use it only for θ_c columns where the ceiling is ≥ 1 − 1e-3 (then it
  reproduces the classical comparison, §8.2).
- E_γ,iso (baseline scan): log-uniform [1e47, 1e53] erg, with the recipe population (Amati of the E_peak law) as the
  astrophysical variant.
- θ_c: uniform in θ_c on the atlas range [2, 38.7]° (Ronchini used 0.1–30°; below 2° the atlas has no nodes and
  Γ_c-limited jets are outside the recipe). Variants: log-uniform on the same range, and population lognormal
  (median 14.1°, 0.2 dex, Fong+15).
- Nuisances: exactly the study-2 config priors (`priors.from_spec`). That keeps 1 − P̄_det identical between studies.
- s (apparent power law): uniform 1–10 as Ronchini, only in `9_structures`.

### 5.2 Cell volumes

Posterior on the grid: P_k = L_k π(ψ_k) Δψ_k / Σ_m L_m π(ψ_m) Δψ_m (main.tex). `priors.logpdf` is a density in x,
not in log x, so on a log axis Δx_k ∝ x_k (geometric cell edges, mid-points in log). One function,
`bayes.cell_weights(axes, priors)`, returns π Δ for the whole grid. Every plot of a log axis shows the density per
unit log10 x. The prior-only test (§9.1) checks this.

## 6. Computation

### 6.1 What is reused

- `scan.load` / `context` / `injector_for` / `run_grid` (fast): P̄_det on the grid, the per-θ_v-bin means (already
  returned), cached per point (`scan_point`). Study 3 configs are study-2 configs with a `bayes:` section (priors on
  the scan axes, likelihood option, region mode). `scan.load` must accept and ignore that section, or `bayes.load`
  wraps it.
- `response`: `p_det` (option A), and `Signal` patch centre + `FieldResponse.mu` for D and C. Needed additions: a
  `target=` override in `build` (A′, B), and the observed correlated counts n_b per field (from `TSPrecomputed`).
- `grbmodel` atlas, apparent models, `GRBInjector.draws/jets/ratio_run/unit_spectra` unchanged.
- `priors`: `logpdf`, `quantile`, `describe`.
- New, small: a per-draw weight accumulator in the fast point loop (the W_i of §2), returned in place of storing
  p_ki.

### 6.2 Sampler: grid, not emcee

The parameters of interest are ≤ 3, and the likelihood is an average over thousands of draws whose expensive part
(unit expected counts per run) is shared by all ψ. A grid with common random numbers uses that sharing, gives a
smooth surface, and makes every prior variant free (reweighting the same surface). emcee would recompute the
per-draw sums at every step, would need p continuous (new expected counts for every p, or interpolation between p
nodes), cannot sample the discrete PE index, and gains nothing at ≤ 3 dimensions. Nuisances are integrated by the
Monte Carlo draws, which is exact up to the 1/√N error.

Grid: L axis 100 points log-spaced over [L_min, L_max] (a strength axis: one `p_det` call each, no new weights);
θ_c on the 47 dense atlas nodes; E_γ,iso 40 points over 6 dex. N = 20000 draws (MC error on 1 − P̄ is ≤ 7%
relative at P̄ = 0.99; the posterior error is propagated by bootstrap over draws). Convergence check: halve the
θ_c and L steps and double N, and quantiles must move < 0.05 dex.

emcee: one cross-check, the apparent top-hat (L_0, θ_c, θ_v with θ_v as a sampled parameter, as Ronchini do), where
the likelihood per step is cheap. The grid and emcee marginals must agree.

### 6.3 Dense θ_c atlas

Why: the slim atlas holds θ_c only at the 10 study-2 values (1/9 dex apart). Between them the off-axis light curve
moves by up to 0.6 dex (`studies/2_model_ul/3_atlas`), and the study-2 limits move by 2–4 dex in L per θ_c node near
the ceiling. A posterior integrated over θ_c, or a θ_c nuisance drawn from a prior, needs finer nodes.

Proposal:
1. First, at no compute cost: interpolate between θ_c nodes along constant x = θ_v/θ_c (at each bracketing node,
   read the table at θ_v′ = x θ_c,node, then interpolate in log θ_c). The jet is close to self-similar in x. Measure the
   error on the existing slim nodes by leaving one θ_c node out.
2. Nodes θ_c = 3° × 10^(k/36), k = −6..40 (2.04–38.7°, 47 nodes, 1/36 dex): a superset of the slim nodes, so the 10 built
   ones are reused. Γ_c, β₂, p, θ_v, τ as `SLIM_P`. New nodes 37 × 147 = 5439, at about 1 CPU-min each (atlas
   notebook) ≈ 90 CPU-h on PIC, about 1 h of wall time on 100 slots via `scripts/build_atlas.py --spec dense --condor`.
   The table is 47 × 7 × 7 × 3 × 73 × 241 float32 ≈ 0.5 GB (RAM is not a constraint: 500 GB).
3. If, with step 1, the random-jet error is still above 0.05 dex for > 10% of the jets, halve the Γ_c step as well
   (13 nodes, ≈ 2× the cost: ~180 CPU-h). Decide after step 1.

With the dense grid on the atlas nodes, the headline 2D posterior needs no θ_c interpolation at all; interpolation
is used only where θ_c is a drawn nuisance.

## 7. Outputs and the explicit comparison with study 2

Per case and config (`outputs/results/3_bayesian/<case>/<config>/`):
- `likelihood.json`: axes, L(ψ), MC error, per-θ_v-bin L, option, Λ*, P_R, the statement.
- `posterior_<prior>.json`: grid posterior, 50/90/95% HPD masks (headline 90%, from `mc.headline_cl`), 1D
  marginals with 50/90/95% quantiles, prior-edge table, posteriors of θ_v, d, Γ_c, β₂, p (weighted histograms),
  P(e ∈ R | D), prior predictive P(detect) = Σ π Δ P̄_det (the quantity study 4 maximises).
- Figures: 2D posterior with HPD contours over the study-2 exclusion lines; marginals per prior; θ_v prior vs
  posterior (Ronchini Fig.-style); a normalised-likelihood map.

What is comparable, and how it is shown (`8_vs_frequentist`):
1. The surface: 1 − P̄_det(ψ) is one object. Plot it once with both readings.
2. The frequentist 90% exclusion is the contour P̄_det = 0.9, an absolute level. The Bayesian 90% HPD with priors
   flat in the plotted coordinates is a contour of the same surface at a level set by the prior volume. Report the
   P̄_det level of the HPD boundary against L_max, to show directly why the two disagree and how the prior moves it.
3. Prior-free summary: the normalised likelihood K(ψ) = L(ψ)/L(0) = (1 − P̄_det)/(1 − P_bkg), the posterior/prior
   ratio. With P_bkg = 0.5, the frequentist 90% line is exactly K = 0.2. Show K contours (0.2, 0.1, 0.05) next to the
   HPD regions.
4. 1D: the frequentist column limits L_UL(θ_c) against the Bayesian conditional limits p(L | θ_c, D) per column
   (log-uniform with edges quoted; uniform only where the ceiling is ~1), and the θ_c-marginalised L limit, which
   has no frequentist counterpart (a profile, not a marginal, is the frequentist analogue).
5. Statements: a confidence limit with coverage by construction and a power constraint, against a credible
   region whose under-fluctuation protection comes from the prior. Under option A both share Λ*, so the power
   constraint is inherited; option D shows the Bayesian result without it.

## 8. Notebooks (`studies/3_bayesian/`)

1. `1_likelihood_options`: options A–E on a toy and on `sim_wobble` at the benchmark jet; the step (C) against the
   Poisson tail (A); D against A; relation to main.tex eqs. `like`, `like2` and Ronchini Eq. 18.
2. `2_dense_atlas`: θ_v/θ_c interpolation (leave-one-node-out on the slim atlas), dense spec, build status, error on
   random jets vs the direct integral.
3. `3_likelihood_surface`: L(ψ) on the fine grid per case and config; identity with study 2 at the shared points;
   MC error and bootstrap; per-θ_v-bin likelihood.
4. `4_posterior`: one cell per prior (plot + source), cell volumes, 2D posterior, HPD regions, marginals, posteriors of
   θ_v, d and the nuisances from the draw weights.
5. `5_prior_sensitivity`: L edges, uniform vs log-uniform, θ_c priors; the uniform-prior failure under saturation;
   normalised likelihood K.
6. `6_region`: conditional vs mixture; P(e ∈ R | D); the P_R definition per sky route (GW170817 caveat).
7. `7_validation`: the tests of §9 that need figures (prior-only, zero-background toy, top-hat analytic limit,
   simulation-based calibration, emcee cross-check).
8. `8_vs_frequentist`: the comparison of §7 on `sim_gw170817` (one config, both scans).
9. `9_structures`: apparent top-hat, Gaussian, power law (s = 2, 4, free) and the full afterglow with Ronchini's
   priors; a table in the form of Ronchini's Table 1 (50% and 90% percentiles, θ_v 16–84%).
10. `10_cases`: the headline configs on all cases (real S240615dg when available).

## 9. Tests and checks

Unit tests (`tests/test_bayes.py`, seconds, on `tests/toy.py`):
1. Prior-only recovery: with L ≡ 1 (zero exposure), the grid posterior equals the prior on every axis, log and
   linear (this checks the cell volumes), and the draw weights W_i are uniform (the θ_v posterior is the PE
   distribution).
2. Classical agreement: a toy with zero background and threshold k = 1 gives P_det = 1 − e^{−s}. With a uniform
   prior, the Bayesian 90% UL equals the frequentist one (s = ln 10, Helene n = 0) to MC precision.
3. Identity: option A on a study-2 config reproduces `scan.run_grid` P bit for bit (same seed).
4. Mixture: L_mix with P_R = 1 equals the conditional one; P(e ∈ R | D) = P_R when L ≡ 1.
5. Reweighting: on a grid with one point, the weighted θ_v histogram equals (1 − P_theta_v) from study 2 times the
   histogram of the draws, normalised.

Validation (notebook 7):
6. Top-hat analytic limit: for L → ∞, L(θ_c) → (1 − P_bkg)(1 − F(θ_c)) and p(θ_v | D) ∝ p_GW(θ_v) Θ(θ_v − θ_c)
   (Ronchini Eqs. 25–27; the study-2 ceiling test in posterior form).
7. Simulation-based calibration: draw ψ from the prior and the event and nuisances from theirs. Simulate the binary
   outcome "Λ ≥ Λ*" with the full Monte Carlo (`realisations.run_fields`, 300–500 truths), then compute the posterior
   given that outcome (∝ π P̄_det or π (1 − P̄_det)). The ranks of the true ψ must be uniform. This is exact for options
   A (median) and B, and it tests both the posterior code and the fast response. Report the coverage of the 90% HPD
   regions.
8. Injection recovery: fixed truths above and below the frequentist line, about 200 full-MC experiments each, with
   the fraction of 90% HPD regions containing the truth (frequentist coverage of a credible region, expected ≠ 90%,
   reported as is).
9. Agreement in limiting cases with study 2: with ceiling ≈ 1 and a sharp P̄_det(L) (wide jets, `sim_gw170817`), the
   uniform-prior conditional UL per θ_c column approaches the frequentist column limit (within the curve width).
   Narrow jets show the expected disagreement (prior-edge-driven).
10. emcee vs grid on the apparent top-hat: marginal quantiles within MC error.
11. Convergence: halving the grid steps and doubling N moves quantiles by < 0.05 dex.

## 10. Runtime (2 CPUs here; PIC for the atlas)

Measured on this machine with the cached study-2 contexts, 2e4 draws, `ltev_thetac` config:

| step | `sim_wobble` | `sim_tiling` (19 fields) |
|---|---|---|
| draws + unit counts per run (once per config) | 14 s | 51 s |
| light-curve weights per θ_c (or E_iso, θ_c) point | 2.5 s | 19 s |
| `p_det` per strength value | 0.29 s | 0.43 s |
| 2D (L, θ_c) grid, 100 × 47, one CPU | ≈ 25 min | ≈ 50 min |
| 2D (E_iso, θ_c) grid, 40 × 47, one CPU | ≈ 1.5 h | ≈ 4 h (cluster via `scripts/run_scan.py`) |

- Prior variants, HPD regions, mixture, reweighting: seconds (no likelihood recomputation).
- Dense atlas: ≈ 90 CPU-h on PIC (≈ 180 CPU-h with the Γ_c refinement), about 1–2 h of wall time.
- Simulation-based calibration and injection recovery: 300–500 + ~400 full-MC realisations at 0.5–2 s, under 30 min per case on
  2 CPUs, or on PIC.
- emcee cross-check: about 1–3 h on 2 CPUs.
- Total per case and headline config: under 1 h here, plus the one-off atlas on PIC.

## 11. Tools to add (interfaces to be written into `docs/interfaces.md` before coding)

- `uuls/bayes.py`: `load(cfg)` (study-2 config + `bayes:` section), `likelihood(cfg, ctx, option)` (calls
  `scan.run_grid`; options A, A′, B, C, D), `cell_weights(axes, priors)`, `posterior(lik, priors)`,
  `hpd(post, levels)`, `marginal(post, axis)`, `quantiles`, `draw_weights` (W_i), `mixture(lik, P_R)`,
  `region_posterior`, `prior_edge_table`, `normalised_likelihood`, `save_result`.
- `response.build(..., target=None)`; `response.observed_correlated_counts(resp, fields)`;
  `response.bin_log_ratio(resp, signal, n_obs)` (option D); `response.count_ul(resp, n_obs, cl)` (option C).
- `grbmodel.atlas`: `DENSE` spec and the x = θ_v/θ_c interpolation mode.
- `scan`: per-draw weight accumulation in the fast point loop.

## 12. Open decisions for the owner

1. Headline likelihood. Recommendation: option A, P(Λ < Λ*) with Λ* = `target_lambda`, so that it is the same
   surface as study 2. Show D (main.tex `like2`) as the proper-likelihood variant and C (`like`) only to reproduce
   Ronchini.
2. Power constraint in the Bayesian headline (Λ* = max(Λ_obs, median), A) or the raw Λ_obs (A′)? Recommendation: A,
   with A′ shown. The two differ only for under-fluctuations (`sim_wobble`).
3. Sampler. Recommendation: grid over ψ plus Monte Carlo prior draws with common random numbers and reweighting for
   the nuisances; emcee only as one cross-check (apparent top-hat).
4. Prior on the luminosity or energy. Recommendation: log-uniform with both edges quoted (default [1e40, 1e52] erg/s
   for L_TeV,11h, [1e47, 1e53] erg for E_γ,iso), with the edge table. No uniform-in-L headline, because the
   saturating likelihood makes it edge-dominated.
5. Prior on θ_c. Recommendation: uniform on [2, 38.7]° (Ronchini-like, truncated to the atlas), with log-uniform and
   population as variants.
6. Outside the observed region. Recommendation: keep the conditional statement as the headline with P_R beside it.
   Show the mixture L_mix = P_R L_R + 1 − P_R and P(e ∈ R | D) once, labelled as derived. Use the same P_R definition as
   the draws (map for `sky_distance: skymap`, which `sim_gw170817` needs because its PE sky is fixed).
7. Dense atlas. Recommendation: test θ_v/θ_c interpolation first; then 47 θ_c nodes at 1/36 dex (≈ 90 CPU-h on PIC).
   Add the Γ_c refinement only if the random-jet error stays above 0.05 dex.
8. Headline credible level and region type. Recommendation: 90% (as study 2 and Ronchini), HPD in the plotted
   coordinates (log L, θ_c), plus 1D 90% quantiles. HPD depends on the coordinates, so the coordinates are fixed in the
   config and quoted.
9. Option D on real data needs the on/off form of the background uncertainty (ring). Recommendation: simulated
   cases only until the real-data background question (plan §10.2) is settled.
10. Detection outcome. If a case has Λ_obs significant (detection), the same machinery gives a two-sided posterior
    (L ∝ P̄_det for "detected" under B). Recommendation: support it in `bayes.likelihood` (B with outcome flag) but do
    not design notebooks around it yet.

## 13. Implementation notes

Decisions taken while implementing the owner-accepted design (all of §12 followed). Each is also written where it is implemented
(module docstrings of `uuls/bayes.py`, `uuls/bayes_check.py`, `uuls/grbmodel/atlas.py`, the notebooks of `studies/3_bayesian`, `docs/interfaces.md`).
Where the design left a choice, the more conservative one was taken and is marked (conservative).

1. Layout. `bayes.load` strips the `bayes:` section and passes the rest to `scan.load`, so every study-2 check applies and `scan` is
   unchanged. Small hooks added to `scan` (no change of results, `tests/test_bayes.py::test_identity_with_study2`): `fast_p_draws`,
   `iter_fast_signals`, `store_fast_point`. Additions to `response` (`background_tail`, `observed_correlated_counts`, `source_bin`,
   `bin_log_ratio`, `bin_below_ul`, `count_ul`, `with_target(..., p_bkg=)`) and to `atlas` (`interp`, `SLIM_P_X`, `DENSE`) do not change what the existing functions return
   (the `interp` field is left out of `AtlasSpec.describe()` when it is "angle", so study-2 cache keys are unchanged). `scripts/run_scan.py --bayes` and
   `scripts/build_atlas.py --nodes/--chunk` run the heavy parts on the PIC pool.
2. Identity with study 2 (§9.3). Option A is computed as L = 1 - mean(p_det), so that L = 1 - P of `scan.run_grid` holds bit for bit; the pass also writes the
   `scan_point` entries `run_grid` would write. The per-theta_v-bin likelihoods are means of 1 - p and agree with 1 - P_theta_v to 1e-15 (not bitwise).
3. Per-draw likelihood storage (§6.1): the per-draw likelihood of every grid point is kept in the cache in float16 (relative precision 5e-4) for the draw weights and the bootstrap;
   every quoted likelihood is the float64 mean. 190 MB per config on the 47 x 101 grid.
4. A_prime is computed from the same draws only when `bayes.unconstrained: true` (it doubles the p_det calls); on for the headline config on the two power-constrained cases and the benchmark config.
5. Grids. L: 101 nodes from 1e38 to 1e54 (0.16 dex, wider than the headline prior so that the edge tests of §5.1 need no recomputation). theta_c: the 47 dense atlas nodes (grid = nodes, no interpolation in the headline).
   E_gamma_iso baseline scan: 37 values (1/6 dex, every third one a point of study 2's 13-value grid) instead of 40, so that the shared points are bit-identical to study 2's entries.
6. Prior range of theta_c (§5.1, §12.5). The headline prior is uniform on the dense-atlas range 2.04-38.7 deg. Ronchini's 0.1-30 deg is used only for the apparent structures (grid from 1 deg).
7. Dense atlas (§6.3, §12.7). Step 1 (interpolation in x = theta_v / theta_c on the slim nodes) failed the tolerance (26% of controlled jets above 0.05 dex against the 10% allowed; 52% with the study-2 interpolation), so the 5439 new
   nodes were built on PIC (454 jobs of 12 nodes, about 1 h of wall time; all jobs finished, none left in the queue). With them the theta_c interpolation error is at the level of the other axes: random jets with theta_c off a node 30% above 0.05 dex, with theta_c on a node 37%.
   The tolerance (<= 10% above 0.05 dex) is therefore still not met by the atlas as a whole; the remaining error is that of Gamma_c, beta2, p, theta_v (mainly theta_v > 60 deg) and tau interpolation, which the design's step 3
   (halving the Gamma_c step, 13 nodes, ~180 CPU-h) would address. Not built (conservative would be to build; the cost and the far-off-axis physics risk of study 2 argue against deciding it unasked): OPEN ISSUE for the owner.
   The effect of the theta_c discretisation on the posterior was measured instead (`7_validation`): halving the L and theta_c steps and doubling N moves the quantiles by at most 0.006 dex.
8. HPD region (§12.8). Density = mass / volume of the cell in the plotted coordinates, with the cell volume clipped to the prior support (otherwise the end cells would have half the density). The coordinates are `bayes.coords` of the config (log10 L, theta_c in deg for the headline).
9. Mixture and P(e in R | D) (§4): as in the design; P(e in R | D) is below P_R in every case (a non-detection in R lowers it). P_R is the map probability for the headline configs (skymap route) on all cases.
10. Likelihood options C and D (§3): the source bin is the bin of the correlated patch with the largest signal (over the fields that contain the source). C uses s_b <= UL (not <) so that a source with no signal is never excluded;
    the classical limit is s_UL = max(0, gammainccinv(n + 1, 1 - cl) - mu), which is 0 when n is well below mu: such draws exclude every source with s > 0 (the pathology of the step; visible as L0(C) = 0.96 on `sim_wobble`).
    B uses a pre-set global significance (3 or 5 sigma); beyond the reach of the background sample (fewer than 10 realisations above) the background probability is the analytic tail of `response.background_tail`
    (alpha_bkg calibrated at the median; an extrapolation, quoted as such). E not implemented (§3).
11. SBC and injection (§9.7, 9.8) use truths whose theta_c is a grid node (drawn with its cell prior mass) and whose L is continuous (drawn from its prior); the posterior is the grid posterior, so the quadrature of the L axis is part of what is tested.
    400 truths per case on `sim_gw170817`, `sim_wobble` and `sim_tiling` (10-13 min each on one CPU); injection recovery only on the first two. The injection truths are at 1/3 and 3 times the fast-map 90% limit of four theta_c columns (8-38 deg) whose limit lies inside the prior L range.
12. emcee cross-check (§9.10): on the apparent top-hat of `sim_gw170817`, with theta_v sampled (kernel +-2 deg over the draws, edge-corrected), from the per-draw likelihood of the in-jet case; 32 walkers x 40000 steps (3 min).
13. Item 9 of §9 (agreement with study 2 where the curve is steep) cannot be tested on the jet models: their detection curves are broad (study 2, §9), and even for the widest jets the uniform-prior credible limit is far from the frequentist one (1 to 2 dex). It is tested on the power law (`pwl_skymap`, slope 0.34 per dex):
    uniform prior +0.26 dex above the frequentist limit, log-uniform -0.66 dex. This is a finding, not a failure of the code.
14. Not done: `real_S240615dg` (its DL3 is not on disk); option D on real data (§12.9, simulated cases only); a detected-outcome posterior (§12.10, refused in `bayes.load`); injection recovery on `sim_tiling`; the Gamma_c refinement of the atlas (item 7).

