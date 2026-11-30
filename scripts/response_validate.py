"""Full-MC realisations that validate the fast response of a case (uuls.response.validate), cached.

    python scripts/response_validate.py sim_wobble --n-per 150 --n-jobs 2

Strengths: response.validation_strengths(stored full-MC UL of the case); seed
response.VALIDATION_SEED. A rerun with the same arguments loads the cache.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                          # noqa: E402

from uuls import response                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--n-per", type=int, default=150)
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    c = response.prepare_case(a.case)
    r = c["resp"]
    print(f"p_bkg {r.p_bkg:.3f} alpha_bkg {r.alpha_bkg:.3f} target {r.target:.3f}", flush=True)
    x = response.validation_strengths(c["result"]["amplitude"]["ul"])
    t = time.time()
    v = response.validate(r, c["fields"], c["injector"], x, n_per_strength=a.n_per,
                          seed=response.VALIDATION_SEED, n_jobs=a.n_jobs, verbose=True)
    print(f"validate {time.time() - t:.0f} s")
    print("full ", np.round(v["full"]["frac"], 3))
    for rule in v["same"]:
        print(f"{rule:5s}", np.round(v["same"][rule], 3), f"max|dP| {v['max_abs_dp'][rule]:.3f}",
              f"chi2 {v['chi2'][rule]:.1f}")


if __name__ == "__main__":
    main()
