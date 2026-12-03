# Data inputs

Only `data/README.md`, `data/ebl/`, `data/gw/skymaps/` and `data/gw/pe_standardized/` are tracked (see `.gitignore`).
Raw files and caches are not.

## `gw/pe_raw/` (raw PE releases, not tracked) and `gw/pe_standardized/`

Standardized with `uuls.gwpe.standardize` (equal-weight mixture, 5000 samples per analysis, seed 0); `index.csv` lists them.

| standardized name | event | source | raw file | analysis |
| --- | --- | --- | --- | --- |
| `S191216ap` | GW191216_213338 | Zenodo 8177023 (GWTC-3) | `IGWN-GWTC3p0-v2-GW191216_213338_PEDataRelease_mixed_cosmo.h5` | `C01:Mixed` |
| `GW170608_020116` | GW170608_020116 | Zenodo 6513631 (GWTC-2.1), downloaded 2026-11-27 from `https://zenodo.org/records/6513631/files/IGWN-GWTC2p1-v2-GW170608_020116_PEDataRelease_mixed_cosmo.h5` | same name | `C01:Mixed` |
| `S190924h` | GW190924_021846 | Zenodo 6513631 (GWTC-2.1), downloaded 2026-11-27 from `https://zenodo.org/records/6513631/files/IGWN-GWTC2p1-v2-GW190924_021846_PEDataRelease_mixed_cosmo.h5` | same name | `C01:Mixed` |
| `GW170817` | GW170817 | GWTC-1 (`prepare_gw170817.py`) | `IGWN-GWTC1p0-GW170817_124104-lowSpin_converted.h5` | `C01:IMRPhenomPv2NRT_lowSpin` |
| `S240615dg`, `S241125n` | GW240615_113620, GW241125_010116 | GWTC-5.0 | `*-combined_PEDataRelease.hdf5` | four analyses |

GW170608_020116 has no S-name (an O2 event); `GW170608_020116` is used as its name everywhere. S190924h is GW190924_021846.
Only these two files were taken from Zenodo record 6513631 (GWTC-2.1); the study 4 robustness events are listed in
`docs/design/tiling_event_candidates.md`.

## `gw/skymaps/`

PE skymaps (`Mixed`) of the same releases, copied by `scripts/select_tiling_event.py` (`S191216ap.fits`,
`GW170608_020116.fits`, `S190924h.fits`) and `scripts/prepare_gw170817.py`.
