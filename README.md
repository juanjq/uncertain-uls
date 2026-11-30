# uncertain-uls

Gamma-ray upper limits for gravitational-wave events observed by LST-1, when the source position,
distance and orientation are known only through the GW posterior.

The project is a set of small tools (`uuls/`) and four studies that use them:

| Study | Question |
| --- | --- |
| `studies/0_tools` | What each tool does, with checks. Run once, in order. |
| `studies/1_flux_ul` | Frequentist flux upper limit over the GW region, on real or simulated data. |
| `studies/2_model_ul` | Constraints on GRB model parameters, the other parameters marginalised over priors. |
| `studies/3_bayesian` | The same constraints from the likelihood of no detection, compared with study 2. |
| `studies/4_tiling` | Standard tiling against tiling that uses the expected constraining power. |

Shared mock cases live in `configs/cases/`. Interfaces between tools: [`docs/interfaces.md`](docs/interfaces.md).

## Setup

Two conda environments. simulst pins an older gammapy, so it is only called as a subprocess.

```bash
# main environment
mamba env create -f env/uncertain-uls.yml
conda activate uncertain-uls
pip install --no-deps -e .
python -m ipykernel install --user --name uncertain-uls --display-name "Python (uncertain-uls)"

# simulst (simulated LST-1 data), offline mode
git clone <simulst repo> ../../lstreco/simulst        # or set UULS_SIMULST_REPO
cd ../../lstreco/simulst
mamba env create -n simulst -f environment.yml
# IRFs: copy irf_*.fits.gz of the 2025 all-sky production (NSB 0.07-0.50) keeping the tree, into data/irf/
#   source at PIC: /pnfs/pic.es/data/cta/LST/Data/MC/IRF/AllSky/20250212_v0.10.17_allsky_interp_dl2_irfs_nsb_<nsb>/TestingDataset/
SIMULST_IRF_ROOT=$PWD/data/irf PYTHONPATH=. python scripts/rebuild_library_from_wiki.py data/bkg_library_wiki
SIMULST_IRF_ROOT=$PWD/data/irf SIMULST_LIBRARY_ROOT=$PWD/data/bkg_library_wiki PYTHONPATH=. python scripts/check_offline.py
```

`uuls.paths` looks for simulst in two places, each with an environment-variable override:

- the repository: `$UULS_SIMULST_REPO`, default `<parent of gw>/lstreco/simulst` (`gw/uncertain-uls` and
  `lstreco/simulst` under the same parent), or else `simulst` next to this repo, whichever exists;
- the simulst python: `$UULS_SIMULST_PYTHON`, default `$CONDA_ENVS/simulst/bin/python`, with `CONDA_ENVS`
  defaulting to `<parent of gw>/softs/conda/envs`. If that file does not exist, `uuls.simdata` also tries a
  `simulst` env next to the running one and `<conda base>/envs/simulst`.

If the simulst env is somewhere else, set `UULS_SIMULST_PYTHON` to its `bin/python`. The IRF and library folders follow the repo
(`$SIMULST_IRF_ROOT`, `$SIMULST_LIBRARY_ROOT`, default `data/irf` and `data/bkg_library_wiki` inside it).
Real DL3 goes in `data/dl3_real/` or `$UULS_REAL_DL3`.

Check: `pytest -q -m "not slow"`. Markers (`pyproject.toml`): `slow` (more than about 30 s) and `simulst`
(needs the simulst env and the offline data); `pytest -q -m "not slow and not simulst"` runs without simulst.

## Status

Version 0.1.0. Studies 0 to 4 are implemented and their notebooks are committed with outputs.
All results are on simulated cases: `sim_wobble`, `sim_gw170817`, `sim_tiling` and the study-4 tiling
events. `real_S240615dg` is not run because the real DL3 is not yet accessible; the notebooks skip it and
run unchanged once `data/dl3_real` or `$UULS_REAL_DL3` exists. For the same reason the planned regression
against the old `gwuls` S240615dg number (`docs/plan.md` §3, phi0 = 2.34e-12) is pending.

- Study 0: each tool (GW map, pointings, simulated DL3, reduction, Lambda and probit UL fit, fields, fast response) with checks.
- Study 1: the 2D flux UL over the GW region, fast method against the full Monte Carlo reference, with background-only Lambda distributions, closure tests and a comparison of the cases.
- Study 2: limits on GRB afterglow parameters, other parameters marginalised over priors, from the light-curve atlas and the fast response: scans in (E_iso, theta_c) and (L_TeV, theta_c), off-axis jets, apparent top-hat structures against Ronchini et al., power law in 2D against 3D.
- Study 3: the Bayesian posterior from the likelihood of no detection on the same grid, with prior sensitivity, region treatment, validation (analytic top-hat, simulation-based calibration, emcee) and a comparison with study 2.
- Study 4: standard tiling against model-aware tiling on S191216ap, GW170608_020116 and S190924h. The model-aware schedules match standard tilepy tiling within 1% in the expected figure of merit, below the 1-2% accuracy of the planning response, and full simulst DL3 agrees with the expected values; GW-probability tiling is sufficient for these events and this model (`docs/plan.md` §13). Study 4 is closed.

## Reproducing the results

Run `studies/0_tools` first, then studies 1, 2, 3 and 4, each in the numbered order of its notebooks.
Every step is cached (see Caching), so a notebook run after a script loads what the script computed.
Notebook defaults are small; the heavy parts are in `scripts/`. Entry points marked (HTCondor) have a
`--condor [--submit]` option for the PIC pool; they write the job files under `cache/` and submit only with `--submit`.

| Script | Produces | Used by |
| --- | --- | --- |
| `prepare_gw170817.py` | skymap and PE of the `sim_gw170817` case under `data/gw/` | studies 0 to 3 on that case |
| `select_tiling_event.py` | ranked GWTC events for `sim_tiling`; copies skymaps to `data/gw/skymaps/` | `docs/tiling_event_candidates.md`, study 4 |
| `simulst_job.py`, `simulst_probe.py` | simulated DL3 and the simulst (zenith, azimuth) coverage grid | run by the simulst python through `uuls.simdata`, not called by hand |
| `response_validate.py` | full-MC validation sample of the fast response of a case | `studies/0_tools/07_response`, study 1 fast calibration |
| `run_flux_ul.py` | `outputs/results/1_flux_ul/<case>[_fast].json`, `--method fast` or `full` | study 1 |
| `build_atlas.py` (HTCondor) | light-curve atlas nodes (`--spec slim_p` for study 2, `--spec dense` for study 3) | studies 2 and 3 |
| `run_scan.py` (HTCondor) | study-2 grids and `--solve` limits, `--spot` checks, `--collect`; with `--bayes` the study-3 likelihood grids | studies 2 and 3 |
| `run_bayes_check.py` | `sbc`, `injection` and `emcee` checks of study 3 (needs `run_scan.py --bayes` first) | `studies/3_bayesian/7_validation` |
| `run_tiling.py` (HTCondor) | `build` schedules, `evaluate`, `final` (seeds) and `chain` for study 4 | `studies/4_tiling` |

Each script documents its options in its docstring. Large steps are resumable: finished nodes and scan points are skipped.

## Known limitations

- Real-data background: the ring background absorbs part of any source, which the Monte Carlo does not reproduce, so a real-data UL would be too low (`docs/plan.md` §10 item 2).
- Dense atlas: the interpolation tolerance (at most 10% of controlled jets above 0.05 dex) is not met, and the Gamma_c refinement is not built (`docs/study3_design.md` §13, note 7).
- Study 3 not done: option D on real data, detected-outcome posterior, injection recovery on `sim_tiling` (`docs/study3_design.md` §13, note 14).
- Study 2 priors not in the recipe (n, beta_2 truncation, `EPEAK_MIN_KEV`, Amati without scatter) are accepted for now and to be revisited (`docs/study2_design.md` §8 item 7).
- Far off-axis physics (no lateral spreading, Gamma floor, element normalisation) sets the 90-95% contours (`docs/study2_design.md` §6 item 3).
- simulst fails with a Qhull error in a few (zenith, azimuth) cells near zenith 39-40 deg and north azimuth; study 4 masks them, the fix belongs in simulst (`docs/study4_design.md`, Implementation notes 8).
- Study 4 pending: tilepy 3D needs GLADE+, shortlist rescoring with the full response, beam-search lookahead (`docs/study4_design.md`, "Pending / open items").

## Caching

Long steps are stored under `cache/<step>/<key>/`, where the key is a hash of the parameters
(and of the input files' size and date). Each entry has a readable `params.json`. Rerunning a
notebook with the same parameters loads the results. Delete a folder to force a recompute.
