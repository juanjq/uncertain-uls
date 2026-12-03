# Methods

This page describes the analysis as it is implemented now, and why each choice was made. It is the
final state. The history of options and decisions is in [design/](design/), cited as e.g.
"study2 §9".

## The problem

LST-1 observes the localisation region of a gravitational-wave event and sees nothing significant.
We want to turn that non-detection into a statement about the gamma-ray source. The difficulty is
that we do not know where the source is, how far away it is, or at what angle we see its jet. All
three are only known as a probability distribution from the GW analysis. Every method below
treats them as nuisance parameters drawn from the GW posterior, rather than fixing them.

Notation used throughout:

| Symbol | Meaning |
| --- | --- |
| $\Omega$, $d_L$, $\theta_v$ | sky position, luminosity distance, viewing angle (the "event" $e$) |
| $b$ | a spatial bin of the analysis map (0.08°) |
| $p_b$ | GW probability of bin $b$ |
| $\psi$ | parameters of interest (e.g. $L_\mathrm{TeV}$, $\theta_c$) |
| $\eta$ | nuisance model parameters (e.g. $\Gamma_c$, $\beta_2$, $p$) |
| $\Lambda$ | the global test statistic (§2) |
| $\Lambda^*$ | the threshold on $\Lambda$ (§3) |
| $P_\mathrm{det}$ | probability that $\Lambda > \Lambda^*$ for a given source |

## 1. Inputs

**GW localisation.** Two products are used:

- The HEALPix skymap, with its 3D distance ansatz (DISTMU, DISTSIGMA, DISTNORM). It is projected
  onto the analysis grid to give $p_b$ and the 95% credible mask (`uuls.gwmap`).
- The parameter-estimation (PE) samples, reduced to an equal-weight mixture of the waveform
  analyses (`uuls.gwpe`). One PE sample gives $\Omega$, $d_L$ and $\theta_{JN}$ together, so their
  correlations are kept. The jet is bipolar, so $\theta_v = \min(\theta_{JN}, 180° - \theta_{JN})$.

The joint draw matters physically. Far events are seen preferentially face-on (the GW signal is
stronger face-on), so $\theta_v$ and $d_L$ are correlated in the PE. Drawing them independently
would lose this.

**LST-1 data.** All current results use simulated DL3 from simulst (all-sky IRFs of the 2025
production, NSB 0.14). The real case (S240615dg) will use the observed DL3 through the same code.
For simulated cases the skymap is not rotated; only the merger time is moved, to the first dark time
when the skymap peak is below 40° zenith (`uuls.eventtime`). This keeps the true GW geometry.

**Mock cases** (`configs/cases/`):

| Case | Event | Pointings | Why |
| --- | --- | --- | --- |
| `sim_wobble` | S240615dg | 4 × 20 min wobbles at 0.4° | single field, the standard follow-up |
| `sim_gw170817` | GW170817 (40 Mpc) | 4 × 20 min wobbles | a nearby BNS, where model limits actually bite |
| `sim_tiling` | S191216ap (340 Mpc, 480 deg²) | 19 tilepy tiles of 20 min | a large region that needs tiling |

S191216ap was chosen among GWTC events whose 90% area needs 10 to 50 LST fields, as the nearest of
the top-ranked ones ([design/tiling_event_candidates.md](design/tiling_event_candidates.md)).

**Data reduction** (`uuls.reduce`). Per run: counts, background, exposure, PSF and energy
dispersion on a 0.08° grid, reconstructed energy 0.6 to 20 TeV, safe mask at 2.5° offset.

The background is the run's background model with one normalisation per run fitted to the counts
outside exclusion regions (`fov` method). The ring background of the old code is still selectable,
but it is not the default: on real data the ring absorbs part of any source, which the Monte Carlo
does not reproduce, and the limit would come out too low (plan §10.2). This is an open issue for
real data.

## 2. The test statistic Λ

Counts and background are summed over energy and correlated with a top-hat of radius
$r_c = 0.1°$. This gives, per bin, the correlated counts $n_b$ and expected background $\mu_b$.
The per-bin Cash test statistic is signed (positive for an excess):

$$TS_b = \mathrm{sign}(n_b - \mu_b)\,\max\bigl(0,\; C(n_b, \mu_b) - C(n_b, n_b)\bigr), \qquad C(n, \mu) = 2(\mu - n \ln \mu).$$

The global statistic weights each bin by its GW probability:

$$\Lambda = \max_{b \in \mathrm{ROI}} \bigl(TS_b + 2 \ln p_b\bigr).$$

The term $2\ln p_b$ is a log-prior on position. A fluctuation in a likely bin counts more than the
same fluctuation in an unlikely one. Taking the maximum over the region includes the trials factor
automatically, because the background distribution of $\Lambda$ is computed with the same
maximum.

**Region of interest (ROI).** The ROI is the GW 95% credible mask intersected with the observed
region (exposure > 0 inside the safe mask). Bins of the GW region without data have $TS_b = 0$. If
they stayed in the ROI they would put a data-independent floor $2\ln p_b$ under $\Lambda$.

**Several fields (tiling).** Pointings closer than 1° form one field with its own geometry
(`uuls.fields`). Then $\Lambda$ is the maximum over fields of each field's $\Lambda$.

Overlapping fields are not merged: merging would chain a whole tiling into one huge geometry. This
is correct because the fields contain different runs, so their counts are independent, and the Monte
Carlo applies exactly the same rule. The cost is that in an overlap the sensitivity is that of the
better field rather than of both combined, which makes the limit slightly conservative.

## 3. Threshold and the region convention

These two conventions are shared by every study.

**Power-constrained threshold.**

$$\Lambda^* = \max\bigl(\Lambda_\mathrm{obs},\; \mathrm{median}\ \Lambda_\mathrm{bkg}\bigr)$$

Here $\Lambda_\mathrm{bkg}$ is the distribution of $\Lambda$ from background-only realisations
(`ulfit.target_lambda`).

Without the constraint, a downward fluctuation of the data would give a strong limit that says
nothing about the source, only about the fluctuation. With it, a model the data cannot tell apart
from background is never excluded. A consequence is that with $\Lambda^*$ at the median,
$P_\mathrm{det} \ge P_\mathrm{bkg} = 0.5$ for any source, including one with no signal.

Two of the three mock cases fluctuate downwards, so the constraint is active there. The
unconstrained result ($\Lambda^* = \Lambda_\mathrm{obs}$) is computed from the same draws and shown
next to the constrained one, so the cost of the constraint is visible. It is never the quoted
result.

**Conditional on the observed region.** Sources drawn outside the observed region are dropped,
not counted as undetected. Every result is quoted as "at CL X, assuming the source was in the
observed region", together with $P_R$, the GW probability of that region. The two numbers are
reported side by side and never multiplied. Multiplying a confidence level by a probability has no
clear meaning.

The full-sky statement can be derived exactly when needed. A source outside $R$ leaves no signal,
so

$$P_\mathrm{full}(\psi) = P_R\, \bar P_{\mathrm{det},R}(\psi) + (1 - P_R)\, P_\mathrm{bkg}.$$

Study 3 uses this as a mixture likelihood, and study 4 uses it to compare schedules (§8).

## 4. Study 1: flux upper limit

**Question.** What is the flux of a power-law source ($dN/dE \propto E^{-2}$) that LST-1 would
have detected with probability CL = 95%, if it was somewhere in the observed GW region?

**Monte Carlo (reference method).** One realisation proceeds as follows (`uuls.realisations`):

1. Draw a bin with probability $p_b$ inside the ROI, and a position uniform inside it.
2. Inject the source with amplitude $\phi_0$, folded through the IRFs of each run.
3. Draw Poisson counts from background plus source, and compute $\Lambda$ with the background
   treated as known.

The detection probability $P(\Lambda > \Lambda^* \mid \phi_0)$ is fitted with a probit in
$\log \phi_0$, with a floor $f_0$ (no signal), a ceiling $c$ (bright source; below 1 if part of the
region is poorly covered) and a width (`uuls.ulfit`):

$$f(x) = f_0 + (c - f_0)\,\Phi\!\left(z_0 + \frac{\log_{10} x - \log_{10} x_\mathrm{UL}}{s}\right), \qquad f(x_\mathrm{UL}) = \mathrm{CL}.$$

The limit $x_\mathrm{UL}$ is a fit parameter, and its Monte Carlo error is a profile-likelihood
interval. Realisations are placed adaptively where the curve carries information. A closure test
draws an independent sample at the fitted limit, and its detection fraction must equal the CL.

**Fast response (used for production).** The correlated count of a bin is a sum of independent
Poisson pixels, so it is exactly Poisson with mean $\mu_b + s_b$, where $s_b$ is the correlated
expected signal. For one bin:

$$TS_b + 2\ln p_b > \Lambda^* \iff n_b \ge k_b, \qquad P_b(s_b) = P\bigl(\mathrm{Pois}(\mu_b + s_b) \ge k_b\bigr).$$

A point source only changes a small patch of bins around it (PSF and top-hat). The rest of the ROI
behaves as in background-only data, and its contribution is known from the background
realisations. So

$$P_\mathrm{det} = 1 - (1 - P_\mathrm{rest}) \prod_\mathrm{patch} (1 - P_b)^{\alpha}.$$

Neighbouring patch bins share pixels, so they are not independent. The exponent $\alpha$ is an
effective number of independent looks per bin. It is calibrated on full Monte Carlo samples
(0.48 on `sim_wobble`, 0.54 on `sim_tiling`; default 0.5), and the spread over this range is
quoted as the method systematic.

This turns hours of Monte Carlo into seconds, and is what makes studies 2 to 4 possible. It is
validated against the full Monte Carlo in `studies/0_tools/07_response` and in study 1. The full
Monte Carlo remains the reference.

## 5. The GRB afterglow model

Used by studies 2 to 4 (`uuls.grbmodel`). It is the phenomenological TeV afterglow recipe of Nava
(2020) and Abe et al. (2026), ported from the old code with its physics unchanged.

**On-axis normalisation chain.**

$$E_{\gamma,\mathrm{iso}} = 10^{51}\,\mathrm{erg}\; 10^{0.036}\Bigl(\frac{E_\mathrm{peak}}{670\,\mathrm{keV}}\Bigr)^{1.1} \quad \text{(Amati, when drawn from the population)},$$

$$E_{k,\mathrm{iso}} = E_{\gamma,\mathrm{iso}}\frac{1-\eta_\gamma}{\eta_\gamma}, \qquad L_{X,11h} = 8.5\times10^{43}\Bigl(\frac{E_{\gamma,\mathrm{iso}}}{10^{51}\,\mathrm{erg}}\Bigr)^{0.83} 10^{\delta_X}\ \mathrm{erg\,s^{-1}}, \qquad L_{\mathrm{TeV},11h} = L_{X,11h}\, R.$$

$L_{\mathrm{TeV},11h}$ is the on-axis 0.3 to 1 TeV luminosity at 11 h after the merger, in the
rest frame. The papers do not specify the frame; the rest-frame reading follows the old code, and
`anchor_time_h` is a setting so that either reading can be run.

**Jet structure.** The jet is Gaussian, in the Nava/Ronchini convention:

$$\epsilon(\theta) = \epsilon_c\, e^{-\theta^2/2\theta_c^2}, \qquad \Gamma_0(\theta) = (\Gamma_c - 1)\, e^{-\theta^2/2\theta_c^2} + 1.$$

Abe et al. write the energy profile without the factor 2. The two conventions describe different
jets, not a relabelling (study2 §8). Jet elements where $\Gamma_0 < 5$ are left out.

**Off-axis light curve.** Each jet element carries the recipe's on-axis light curve for its own
energy and Lorentz factor: a rise with $\beta_1$ until its deceleration time, then a decay with
$\beta_2$. An observer at angle $\alpha$ from the element sees it Doppler-shifted by
$a = \delta(\alpha)/\delta(0)$: luminosity times $a^{2+p}$, time stretched by $1/a$. The elements
are summed at equal observer time (Lamb & Kobayashi 2017). Lateral spreading is not included.
This matters only far off-axis, but that is exactly what sets the 90 to 95% contours (an open
issue).

**Observer frame.** The source is placed at redshift $z(d_L)$ (Planck18). The flux includes EBL
absorption (Franceschini 2017), and the light curve is averaged over each run's good time
intervals.

**Making it fast.** Two factorisations are exact:

- The luminosity is linear in $L_{\mathrm{TeV},11h}$.
- $E_{k,\mathrm{iso}}$ and $n$ enter only through a time scale $\propto (E_{k,\mathrm{iso}}/n)^{1/3}$.

Everything else (the shape as a function of $\theta_v$, $\theta_c$, $\Gamma_c$, $\beta_2$, time) is
precomputed once in an "atlas" and interpolated. The atlas does not depend on the case.

**Parameters and priors** (`studies/*/configs/*.yaml`; every prior cites its source in the config):

| Parameter | Role | Treatment |
| --- | --- | --- |
| $L_{\mathrm{TeV},11h}$ or $E_{\gamma,\mathrm{iso}}$ | amplitude | scanned (parameter of interest) |
| $\theta_c$ | jet width | scanned |
| $\Gamma_c$ | core Lorentz factor | lognormal, median 200, 0.2 dex |
| $\beta_2$ | decay index | normal −1.45 ± 0.48, truncated to [−3, −0.5] |
| $p$ | photon index | normal 2.2 ± 0.1 |
| $\delta_X$, $\log R$ | scatter of $L_X$, TeV/X ratio | normal, 0.5 and 0.3 dex (only when $E_{\gamma,\mathrm{iso}}$ is scanned) |
| $\eta_\gamma$, $n$, $\beta_1$ | efficiency, density, rise | fixed: 0.2, 0.1 cm⁻³, 2.0 |

Moving a parameter between scanned, prior and fixed is a one-line change in the config.

## 6. Study 2: frequentist limits on model parameters

**Question.** Which values of $\psi = (L_{\mathrm{TeV},11h}, \theta_c)$ or
$(E_{\gamma,\mathrm{iso}}, \theta_c)$ would have produced a detection with probability ≥ 90%?

For each grid point $\psi$, the event $(\Omega, d_L, \theta_v)$ is drawn from one PE sample inside
the observed region, and the nuisances $\eta$ from their priors. Then

$$\bar P_\mathrm{det}(\psi) = \mathbb{E}_{e,\eta}\bigl[P(\Lambda > \Lambda^* \mid \psi, \eta, e)\bigr],$$

and $\psi$ is excluded where $\bar P_\mathrm{det} \ge 0.9$. Nuisances are integrated over and the
parameters of interest are not: this is a hybrid (Cousins–Highland) frequentist test. The same
Monte Carlo draws are used at every grid point (common random numbers), so the surface is smooth.

**Why these parameters.**

- $L_{\mathrm{TeV},11h}$ enters the counts linearly, so $P_\mathrm{det}$ is monotone in it and a
  limit can be solved for directly. It is the analogue of Ronchini's $L_0$.
- $E_{\gamma,\mathrm{iso}}$ is more physical but not monotone: a larger energy also delays the
  off-axis peak. It is used as a grid axis only.
- The TeV/X ratio $R$ is not scanned, because without an X-ray measurement it is set by its prior.

**The ceiling.** For a narrow jet, part of the PE has $\theta_v$ well outside the jet. Those
events stay undetected however bright the jet is, so $\bar P_\mathrm{det}$ saturates below 1. If
this ceiling is below 0.9, no luminosity is excluded for that $\theta_c$. This is a real feature of
the problem, not a numerical one.

**How a limit is quoted.** The fast curve $\bar P_\mathrm{det}(L)$ is the reference. Its slope at
the limit decides how it is checked:

- **Steep curve** (≥ 0.3 per dex, the power laws): an independent full Monte Carlo probit fit.
- **Flat curve** (the jet models, 0.02 to 0.22 per dex): a probit cannot follow the curve. A
  full Monte Carlo spot check at the limit is used instead. A flat curve also means a small error in
  $P$ moves the limit a lot, and that shift is quoted as the uncertainty.

## 7. Study 3: Bayesian posterior

**Question.** Given the non-detection, what is the posterior on $\psi$?

$$p(\psi \mid D) \propto \pi(\psi)\; \mathbb{E}_{\eta \sim \pi,\; e \sim p_\mathrm{GW}}\bigl[\mathcal{L}(D \mid \psi, \eta, e)\bigr].$$

**Likelihood.** The headline is the probability of the observed outcome ("$\Lambda$ below
threshold") with the same $\Lambda^*$ as study 2:

$$\mathcal{L}(\psi) = P(\Lambda < \Lambda^* \mid \psi) = 1 - \bar P_\mathrm{det}(\psi).$$

This is the same surface as study 2. The two studies therefore differ only in how they turn it into
a statement (absolute level 0.9 versus prior-weighted mass), not in the physics or the data.
Variants are kept for comparison:

- Ronchini et al.'s step at a per-bin flux limit (main.tex eq. `like`);
- the per-bin Poisson likelihood ratio (eq. `like2`), with no power constraint;
- a fixed 3σ or 5σ threshold.

**Priors.**

- $L$: log-uniform on [10⁴⁰, 10⁵²] erg/s, with both edges always quoted.
- $\theta_c$: uniform on the atlas range 2.04 to 38.7°.

A uniform prior in $L$ (the textbook choice) is not used for the headline. The likelihood does not
go to zero at large $L$ (the ceiling of §6), so a uniform prior would put most of the posterior mass
at the upper edge, and the "limit" would be about 0.9 times that edge. A prior-edge table shows how
much the result depends on the edges.

**Computation.** The posterior is computed on a grid: 101 values of $L$ × 47 $\theta_c$ atlas
nodes, with 20 000 Monte Carlo draws per point. Posteriors of $\theta_v$, $d_L$ and the nuisances
come from reweighting the draws, at no extra cost. Credible regions are highest-posterior-density
regions in ($\log L$, $\theta_c$) at 90%.

**Comparison with study 2.** The normalised likelihood

$$K(\psi) = \frac{\mathcal{L}(\psi)}{\mathcal{L}(0)} = \frac{1 - \bar P_\mathrm{det}}{1 - P_\mathrm{bkg}}$$

is the posterior-to-prior ratio and needs no prior. With $P_\mathrm{bkg} = 0.5$, the frequentist 90%
line is exactly $K = 0.2$. For the jet models the two statements differ by 1 to 2 dex, because the
detection curves are broad and the Bayesian result then depends on the prior. For the power law,
whose curve is steeper, the Bayesian limit is 0.26 dex above the frequentist one with a uniform
prior and 0.66 dex below it with a log-uniform prior.

**Validation.**

- Prior-only recovery.
- The analytic top-hat limit.
- Simulation-based calibration with 400 truths per case, simulated with the full Monte Carlo: the
  ranks must be uniform.
- Injection recovery.
- An emcee cross-check.
- Grid convergence: halving the steps moves the quantiles by ≤ 0.006 dex.

## 8. Study 4: tiling

**Question.** Does a tiling that knows the GRB model constrain it better than standard tiling on
GW probability?

**Figure of merit.** The expected constraining power of a schedule $S$:

$$C(S) = \sum_\Omega p_\mathrm{GW}(\Omega)\, \Bigl\langle \frac{P_\mathrm{det} - P_\mathrm{bkg}}{1 - P_\mathrm{bkg}} \Bigr\rangle_{d, \theta_v \mid \Omega;\ \eta;\ \psi \sim \pi}.$$

The choices, and why:

- **The floor $P_\mathrm{bkg}$ is subtracted.** Otherwise every covered pixel would add 0.5
  $p_\mathrm{GW}$ whatever its depth, and the score would reward area for its own sake.
- **It is unconditional.** A pixel outside the observed region contributes 0. The conditional
  exclusion area cannot be the ranking: the schedule chooses its own region, and one deep tile on a
  small region gives a large conditional exclusion with a tiny $P_R$. This trap does occur with the
  real numbers (on S191216ap the conditional area ranks the schedules in the reverse order).
- **It has a reading in both frameworks.** $C$ equals the prior-predictive detection probability
  (with the floor removed). In Bayesian terms it is the fraction of normalised evidence that a
  non-detection removes ($C = 1 - \mathbb{E}_\pi[K]$). So "maximise the chance of detection" and
  "maximise what a non-detection rules out" are the same objective.

**Scheduler** (`uuls.tiling`). tilepy cannot take a score that depends on time (fading, zenith of
each slot), so we use our own greedy scheduler. It reuses tilepy's slots, candidate grid and
visibility. With the GW-probability score it reproduces tilepy tile by tile, so any difference
comes from the score alone.

The score for a candidate and slot comes from a planning response (`uuls.planning`). Exposure and
background templates per zenith and azimuth come from simulst, and a closed-form average is taken
over the luminosity prior. An event seen by two tiles has the same luminosity in both, so overlaps
are combined at fixed $L$ and averaged afterwards. A first version that averaged per tile
over-rewarded overlaps and lost 4% (study4 note 13).

**Strategies.**

| Strategy | Description |
| --- | --- |
| S0 | tilepy on $p_\mathrm{GW}$ |
| S2 | tilepy on a static model-aware weight |
| S3 | greedy on the time-dependent weight |
| S4 | S3 with refinement and revisits allowed |

All strategies share the same slots, tile radius, zenith limit, candidates and analysis; this is
checked in code (`tiling.check_fair`). Schedules are compared only with the real response on
simulated data, never with the planning numbers. The final ones are also run through full simulst
DL3 (3 seeds each).

**Result.** On S191216ap, GW170608_020116 and S190924h, $C(S3)/C(S0)$ = 0.997, 0.990 and 0.998.
This is below the 1 to 2% accuracy of the planning response. When the merger is two hours before
the region rises, the strategies differ by a few percent in both directions.

The objective is flat: once zenith, fading and overlaps are counted, a tile is worth about the
same wherever it points. For these events and this model, tiling on GW probability is sufficient.
A galaxy-weighted tiling (tilepy 3D) was not run, for lack of a GLADE+ copy.

## References

- Nava (2020); Abe et al. (2026): the TeV afterglow recipe and population priors.
- Ronchini et al. (2024), ApJL 970, L20: Bayesian constraints on jet structure from non-detections.
- Lamb & Kobayashi (2017): off-axis structured-jet light curves.
- Berger (2014); Ghirlanda et al. (2016); Fong et al. (2015): X-ray luminosity, $E_\mathrm{peak}$
  and $\theta_c$ distributions.
- Franceschini & Rodighiero (2017): EBL.
- The owner's method notes, `../../main.tex`: relation to the code in plan §11.
