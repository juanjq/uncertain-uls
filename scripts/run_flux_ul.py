"""Study 1 batch entry point: the 2D flux UL of one case (uuls.flux_ul.flux_ul).

    python scripts/run_flux_ul.py sim_wobble                       # fast method (uuls.response), the default
    python scripts/run_flux_ul.py sim_wobble --method full         # full Monte Carlo, the reference
    python scripts/run_flux_ul.py sim_tiling --method full --max-sims 6000 --n-bkg 5000 --n-closure 2000 --n-jobs 8

Every step is cached (simulst DL3, reduction, GW maps, each batch of realisations), so a rerun
with the same options only redoes the fits, and a larger budget reuses the batches already done
up to the round where the designs differ. Writes outputs/results/1_flux_ul/<case>.json (full) or
<case>_fast.json (fast; alpha calibrated on the case's cached validation sample when it exists,
see scripts/response_validate.py).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uuls import flux_ul  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", help="case name in configs/cases/ or a case YAML")
    d = flux_ul.DEFAULTS
    p.add_argument("--max-sims", type=int, default=d["max_sims"], help="realisations of the probit fit")
    p.add_argument("--n-scout", type=int, default=d["n_scout"])
    p.add_argument("--n-refine", type=int, default=d["n_refine"])
    p.add_argument("--n-bkg", type=int, default=d["n_bkg"], help="background-only realisations")
    p.add_argument("--n-closure", type=int, default=d["n_closure"])
    p.add_argument("--precision", type=float, default=d["precision"], help="target 1 sigma of log10 UL, dex")
    p.add_argument("--x-lo", type=float, default=d["x_lo"])
    p.add_argument("--x-hi", type=float, default=d["x_hi"])
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--roi", default=d["roi"], choices=("observed", "gw_mask"))
    p.add_argument("--production", default=d["production"])
    p.add_argument("--method", default=d["method"], choices=flux_ul.METHODS)
    p.add_argument("--n-positions", type=int, default=d["n_positions"], help="fast: source positions averaged")
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args(argv)
    opts = {k: getattr(a, k) for k in ("max_sims", "n_scout", "n_refine", "n_bkg", "n_closure",
                                       "precision", "x_lo", "x_hi", "seed", "roi", "production", "method", "n_positions")}
    t = time.time()
    res = flux_ul.flux_ul(a.case, n_jobs=a.n_jobs, **opts)
    amp, fx = res["amplitude"], res["energy_flux"]
    keys = ("case", "method", "roi_gw_prob", "lambda_obs", "target", "closure", "timing_s")
    print(json.dumps({k: res[k] for k in keys + (("alpha",) if res["method"] == "fast" else ())}, indent=1))
    print(f"phi0_UL = {amp['ul']:.3e} [{amp['lo_1sigma']:.3e}, {amp['hi_1sigma']:.3e}] {amp['unit']}")
    print(f"energy flux UL 0.6-20 TeV = {fx['ul']:.3e} [{fx['lo_1sigma']:.3e}, {fx['hi_1sigma']:.3e}] {fx['unit']}")
    if res["method"] == "fast":
        print(f"method systematic (alpha range {res['alpha']['range']}): [{amp['lo_sys']:.3e}, {amp['hi_sys']:.3e}]")
    print(f"written {flux_ul.result_path(res['case'], res['method'])} in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
