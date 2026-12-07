# uncertain-uls

Gamma-ray upper limits from LST-1 for gravitational-wave events, when the source position,
distance and viewing angle are known only through the GW posterior.

## What is here

| Study | Question |
| --- | --- |
| `studies/0_tools` | What each tool does, with checks. |
| `studies/1_flux_ul` | Flux upper limit over the GW region (frequentist). |
| `studies/2_model_ul` | Limits on GRB afterglow parameters (frequentist). |
| `studies/3_bayesian` | The same limits as a Bayesian posterior, compared with study 2. |
| `studies/4_tiling` | Standard tiling against tiling that uses the expected constraining power. |

All results so far are on simulated data. The real-data case waits for DL3 access.
Current state and known issues: [docs/status.md](docs/status.md).

## Quick start

```bash
mamba env create -f env/uncertain-uls.yml
conda activate uncertain-uls
pip install --no-deps -e .
pytest -q -m "not slow and not simulst"
```

Simulated data needs a second environment (simulst). See [docs/setup.md](docs/setup.md).

Run `studies/0_tools` first, then studies 1 to 4, each notebook in numbered order.
Notebook defaults are small; heavy runs go through `scripts/` ([docs/running.md](docs/running.md)).
Every long step is cached, so a rerun with the same parameters loads instead of recomputing.

## Layout

```
uuls/            shared tools (the package)
studies/         numbered notebooks, one folder per study
configs/cases/   the shared mock cases
scripts/         batch entry points (local or HTCondor)
tests/           pytest
docs/            documentation (see below)
data/ cache/ outputs/   inputs, cached results, figures (mostly not tracked)
```

## Documentation

- [docs/workflow.md](docs/workflow.md): the product path, in one page. Start here to run a case or to present one.
- [docs/methods.md](docs/methods.md): the scientific method of each study and why each choice was made.
- [docs/setup.md](docs/setup.md): environments, simulst, where data goes.
- [docs/running.md](docs/running.md): scripts, HTCondor, cache.
- [docs/status.md](docs/status.md): what is done, results, known limitations.
- [docs/interfaces.md](docs/interfaces.md): inputs and outputs of each tool (reference).
- [docs/design/](docs/design/): design notes and decision history of each study. Long; read only when
  you need the reasoning behind a choice.
- [data/README.md](data/README.md): where the GW inputs come from.
