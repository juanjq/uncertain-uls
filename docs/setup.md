# Setup

The project needs two conda environments. simulst (the LST-1 data simulator) uses an older gammapy,
so it lives in its own environment and is only called as a subprocess.

## 1. Main environment

```bash
mamba env create -f env/uncertain-uls.yml
conda activate uncertain-uls
pip install --no-deps -e .
python -m ipykernel install --user --name uncertain-uls --display-name "Python (uncertain-uls)"
```

The environment uses Python 3.12 and gammapy 2.2. Gammapy 2.2 is the first release
that fixes CVE-2026-134694 (code execution when reading a crafted FITS map);
all earlier versions are affected.

## 2. simulst (only for simulated data)

```bash
git clone <simulst repo> ../../lstreco/simulst
cd ../../lstreco/simulst
mamba env create -n simulst -f environment.yml
```

simulst runs offline. It needs the IRFs and a background library:

1. Copy the `irf_*.fits.gz` files of the 2025 all-sky production (NSB 0.07 to 0.50) into `data/irf/`
   of the simulst repo, keeping the folder tree. At PIC they are in
   `/pnfs/pic.es/data/cta/LST/Data/MC/IRF/AllSky/20250212_v0.10.17_allsky_interp_dl2_irfs_nsb_<nsb>/TestingDataset/`.
2. Build the library and check:

```bash
SIMULST_IRF_ROOT=$PWD/data/irf PYTHONPATH=. python scripts/rebuild_library_from_wiki.py data/bkg_library_wiki
SIMULST_IRF_ROOT=$PWD/data/irf SIMULST_LIBRARY_ROOT=$PWD/data/bkg_library_wiki PYTHONPATH=. python scripts/check_offline.py
```

## 3. If things are not in the default places

| Variable | What | Default |
| --- | --- | --- |
| `UULS_SIMULST_REPO` | simulst repository | `lstreco/simulst` next to `gw/`, or `simulst` next to this repo |
| `UULS_SIMULST_PYTHON` | python of the simulst env | `<parent of gw>/softs/conda/envs/simulst/bin/python`, then a `simulst` env next to the running one |
| `SIMULST_IRF_ROOT`, `SIMULST_LIBRARY_ROOT` | IRFs and background library | `data/irf`, `data/bkg_library_wiki` inside the simulst repo |
| `UULS_REAL_DL3` | real DL3 | `data/dl3_real/` |
| `UULS_DATA`, `UULS_CACHE`, `UULS_OUTPUTS` | data, cache and output folders | `data/`, `cache/`, `outputs/` in this repo |
| `UULS_PYTHON` | python used by HTCondor jobs | the python that writes the jobs |

Path lookup is in `uuls/paths.py` and `uuls/simdata.py`.

## 4. Tests

```bash
pytest -q -m "not slow and not simulst"   # fast, no simulst needed
pytest -q -m "not slow"                   # also the simulst tests
```

Markers are defined in `pyproject.toml`: `slow` (more than about 30 s) and `simulst`.
