# Running the heavy parts

Notebooks use small defaults so they run here in minutes. Large runs use the scripts in `scripts/`,
and the notebooks then load the results from the cache. Each script lists its options in its docstring.

Scripts marked HTCondor accept `--condor` to write job files under `cache/` for the PIC pool, and
`--condor --submit` to also submit them. Long runs resume: finished pieces are skipped.

| Script | What it does | Needed for |
| --- | --- | --- |
| `prepare_gw170817.py` | skymap and PE of the `sim_gw170817` case | studies 0 to 3 on that case |
| `select_tiling_event.py` | ranks GWTC events for the tiling case, copies skymaps | study 4 |
| `response_validate.py` | full Monte Carlo check of the fast response | `0_tools/07_response`, study 1 |
| `run_flux_ul.py` | flux upper limit of a case (`--method fast` or `full`) | study 1 |
| `build_atlas.py` (HTCondor) | light-curve atlas (`--spec slim_p` study 2, `--spec dense` study 3) | studies 2, 3 |
| `run_scan.py` (HTCondor) | parameter scans and limits; `--bayes` for study 3 | studies 2, 3 |
| `run_bayes_check.py` | `sbc`, `injection`, `emcee` checks (after `run_scan.py --bayes`) | `3_bayesian/7_validation` |
| `run_tiling.py` (HTCondor) | build, evaluate and simulate tiling schedules | study 4 |

`simulst_job.py` and `simulst_probe.py` are run by `uuls.simdata` inside the simulst env. Do not call them by hand.

## Cache

Long steps are stored in `cache/<step>/<key>/`. The key is a hash of the parameters and of the input
files. Each entry has a readable `params.json`. Same parameters means the result is loaded, not
recomputed. Delete a folder to force a recompute.

Results go to `outputs/results/<study>/`, figures to `outputs/figures/<study>/<notebook>/`.
