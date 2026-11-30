"""Which (zenith, azimuth) can simulst simulate? Run by the simulst python (never by the main env), through `uuls.simdata.coverage`.

    <simulst env>/bin/python scripts/simulst_probe.py job.json

Job file: {"out": "<npz path>", "nsb": 0.14, "production": "2025_2p5", "zd_max": 60, "zd_step": 1.0, "az_step": 3.0}.
For every grid point it calls what simulate_pointing calls for every slice of a run, `irfs.gh_cuts_at` (IRF gammaness cuts, interpolated
between the IRF nodes) and `library.predicted` (background model), and records whether they raise. Writes `ok` (n_zd, n_az) bool
with the grid axes `zd`, `az` (deg). A few cells near zenith 39-40 deg fail with a Qhull error (the node triangulation of the IRF
interpolation is flat there); they are what `tiling` avoids.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from simulst import irfs as irf_mod                      # noqa: E402
from simulst.background.library import BackgroundLibrary  # noqa: E402
from simulst.productions import PRODUCTIONS              # noqa: E402


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    prod = PRODUCTIONS[job["production"]]
    lib = BackgroundLibrary.read(production=job["production"])
    zd = np.arange(0.0, float(job["zd_max"]), float(job["zd_step"]))
    az = np.arange(0.0, 360.0, float(job["az_step"]))
    ok = np.ones((zd.size, az.size), bool)
    for i, z in enumerate(zd):
        for j, a in enumerate(az):
            try:
                irf_mod.gh_cuts_at(prod, float(job["nsb"]), float(z), float(a))
                lib.predicted(float(job["nsb"]), float(z), float(a))
            except Exception:
                ok[i, j] = False
    np.savez(job["out"], zd=zd, az=az, ok=ok)
    print(f"{ok.size} points, {int((~ok).sum())} not simulatable", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
