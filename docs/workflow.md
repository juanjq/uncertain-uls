# Workflow: from a case to one number

This page is the **product path**. It is what a collaborator needs in order to read, reproduce or
challenge a quoted limit. Everything not on this page is a study, a check or a closed question.

The path is the same for simulated and real data. The only thing that changes is the DL3 folder and
the pointings table, both named in the case YAML.

## The chain

```mermaid
flowchart LR
    A[case YAML<br/>event, pointings, data] --> B[DL3<br/>simulst or real]
    B --> C[fields<br/>reduce + GW map]
    C --> D[Lambda_obs<br/>Lambda*]
    D --> E[study 1<br/>flux UL phi0]
    D --> F[study 2<br/>P_det grid]
    E --> G[study 3<br/>posterior]
    F --> G
    E --> H[number]
    F --> H
    G --> H
```

Steps 1 to 4 are what a new event costs. Steps 5 and 6 are cheap on the same fields because they use
the fast response, and every point is cached, so a rerun with a new prior or a new CL only refits.

## Steps, functions and files

| # | Step | Function | Reads | Writes |
| --- | --- | --- | --- | --- |
| 1 | data | `flux_ul.dl3_dir` | case YAML; simulst, or `data/dl3_real` / `$UULS_REAL_DL3` | cache `simulst_dl3` (simulated only) |
| 2 | fields | `fields.build_fields` | DL3, skymap | cache `reduce`, `gwmap` |
| 3 | threshold | `fields.observed_lambda`, `ulfit.target_lambda` | fields, background realisations | cache `realisations_fields` |
| 4 | flux UL | `flux_ul.flux_ul` | fields, injector | `outputs/results/1_flux_ul/<case>[_fast].json` |
| 5 | model grid | `scan.load` -> `scan.context` -> `scan.run_grid` / `run_solve` | study-2 config, case | `outputs/results/2_model_ul/<case>/<config>/{grid,solve}_<method>.json` |
| 6 | posterior | `bayes.load` -> `bayes.likelihood` -> `bayes.posterior` -> `bayes.summary` | study-3 config, case | `outputs/results/3_bayesian/<case>/<config>/*.json` |

`flux_ul.prepare(case)` does steps 1 and 2 and returns `case, dl3_dir, fields, sky, injector`. Use it
when you want to look at the data without running the fit.

## Commands

```bash
python scripts/run_flux_ul.py real_S240615dg                       # study 1, fast (default)
python scripts/run_flux_ul.py real_S240615dg --method full         # study 1, reference
python scripts/run_scan.py ltev_thetac --case real_S240615dg --solve              # study 2, 90% contour
python scripts/run_scan.py ltev_thetac --case real_S240615dg --bayes              # study 3, posterior
python scripts/run_scan.py ltev_thetac --case real_S240615dg --bayes --collect    # assemble cached points only
```

With `--bayes` the config is read from `studies/3_bayesian/configs/`. `--collect` computes nothing;
it reassembles points already in the cache, which is how a Condor run is finished.

`--case` overrides the `case:` line of the model config, so one model config serves every event.
`--points` restricts a run to a slice of the grid (`--points 0:10`, `--points 3,57,120`), which is
what makes a spot check cheap.

The two confidence levels are conventions, not a choice to hide: study 1 quotes **95%**, studies 2
and 3 quote **90%** (`headline_cl`). State both when you quote both.

## What you control

| Knob | Where | What it decides |
| --- | --- | --- |
| Event and data | `configs/cases/<case>.yaml` | skymap, PE samples, pointings, data kind, `reduce` overrides, ROI |
| Model and priors | `studies/2_model_ul/configs/*.yaml`, `studies/3_bayesian/configs/*.yaml` | scanned axes, weights, prior edges, likelihood option |
| Monte Carlo | `mc:` block, `--n-jobs`, `--n-per-point`, `--n-full` | draws, seeds, CL, fast-response `alpha` |
| Threshold | `threshold="constrained"` (default) or `"unconstrained"` | power-constrained `Lambda*` or `Lambda* = Lambda_obs` |

Everything else is fixed by the method, not by the run: the definition of `Lambda`, the 0.08° bins,
the 0.1° top-hat, 0.6-20 TeV, the conditional-on-region convention, and the use of common random
numbers across grid points. Those are the things to defend in a talk, not to vary.

## The numbers you quote

- **Flux UL:** `amplitude` (`phi0`) and `energy_flux` with their 1 and 2 sigma intervals, next to
  `roi_gw_prob`. The fast method adds `alpha.range`, quoted as the method systematic.
- **Model exclusion:** `scan.exclusion(res)` for the excluded / robust / uncertain split, and
  `scan.contours(res, 0.9)` for the 90% contour in (`L_TeV_11h`, `theta_c`). The per-column limit is
  in `solve_<method>.json`.
- **Posterior:** `bayes.summary(...)` has the HPD regions, the 1D marginals with upper quantiles, the
  evidence, and the `statement` sentence that must travel with every number (conditional on the
  region, `region_prob` reported separately and never multiplied).

> Quote the region probability next to every limit. A limit conditional on the source being in the
> observed region is not a full-sky limit, and the two are never multiplied.

## Not in the product path

| Item | Why it is not needed |
| --- | --- |
| `studies/0_tools` | tool checks; read when a tool disagrees with the old code |
| `studies/2_model_ul` notebooks 2, 3, 4, 8, 9 | off-axis jets, atlas build, injection, model comparisons: closure of the method |
| `studies/3_bayesian` notebooks 7, 8, 9 | SBC, frequentist comparison, structures: validation of the method |
| `studies/4_tiling` | closed question; tiling on GW probability is enough for these events |

Keep them. They are the evidence that the product path is right, and they answer the questions a
referee will ask. They are not part of the run.

## Blockers for the real case

1. **DL3.** `data/dl3_real/` or `$UULS_REAL_DL3` must exist. Until then the real notebooks skip.
2. **Pointings.** `configs/cases/real_S240615dg_pointings.ecsv` does not exist; `Case.pointings()`
   raises until it is built from the observation index.
3. **Background.** `reduce.DEFAULT_SETTINGS["background"]` is `ring`, the simulated cases override it
   to `fov`, and `real_S240615dg.yaml` has no override. `docs/methods.md` §1 says the ring absorbs
   part of the source on real data and biases the limit low. This is a decision to take with the
   collaboration before the first real number, not a code default to inherit.
4. **Merger time.** `t0.mode: real` reads DATE-OBS from the skymap header; check it against the
   observing log once the pointings table exists.
