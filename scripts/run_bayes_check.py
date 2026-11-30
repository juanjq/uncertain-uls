"""Full-Monte-Carlo and sampler checks of study 3 (uuls.bayes_check), for one case and config.

    python scripts/run_bayes_check.py sbc ltev_thetac --case sim_wobble --n 400 --n-jobs 2
    python scripts/run_bayes_check.py injection ltev_thetac --case sim_wobble --n-exp 200 --n-jobs 2
    python scripts/run_bayes_check.py emcee apparent_tophat --steps 40000

sbc: simulation-based calibration (design Sec. 9.7): truths from the prior, the binary outcome from the full MC, ranks of
the truths in their posterior and HPD coverage. injection: fixed truths at 1/3 and 3 times the fast-map 90% limit of four
theta_c values (8 to 38 degrees, where the limit lies inside the prior), `--n-exp` full-MC experiments each (9.8). emcee: the apparent top-hat with theta_v sampled (9.10).
The likelihood grid is read from the cache (run `scripts/run_scan.py <config> --bayes` first); every full-MC step is cached
by uuls.realisations. Results: outputs/results/3_bayesian/<case>/<config>/{sbc,injection,emcee}.json.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np   # noqa: E402

from uuls import bayes, bayes_check as BC, scan   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("sbc", "injection", "emcee"))
    ap.add_argument("config")
    ap.add_argument("--case", default=None)
    ap.add_argument("--n", type=int, default=400, help="sbc: number of truths")
    ap.add_argument("--n-exp", type=int, default=200, help="injection: experiments per truth")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--burn", type=int, default=4000)
    a = ap.parse_args()
    logging.getLogger("gammapy").setLevel(logging.ERROR)
    bcfg = bayes.load(a.config, case=a.case)
    ctx = scan.context(bcfg.scan)
    t = time.time()
    if a.what == "emcee":
        res = BC.emcee_tophat(bcfg, ctx, n_steps=a.steps, n_walkers=a.walkers, burn=a.burn, seed=a.seed)
        print(f"acceptance {res['acceptance']:.2f}, tau {res['tau']}, {len(res['chain'])} samples, {time.time() - t:.0f} s")
        res = {k: v for k, v in res.items()}
        out = bayes.save_result({**res, "chain": res["chain"][:: max(1, len(res["chain"]) // 20000)]}, bcfg, "emcee")
    else:
        lik = bayes.likelihood(bcfg, ctx, points_sel=[])
        if not lik["done"].all():
            raise SystemExit("the likelihood grid is incomplete: run scripts/run_scan.py --bayes first")
        if a.what == "sbc":
            truths = BC.sbc_truths(bcfg, lik, a.n, seed=a.seed)
            y = BC.run_outcomes(bcfg, ctx, truths, n_jobs=a.n_jobs, verbose=False)
            sb = BC.sbc_ranks(bcfg, lik, truths, y, seed=a.seed)
            res = {"n": a.n, "fraction_exceeded": float(y.mean()), "axes": sb["axes"],
                   "uniformity": {ax: BC.rank_uniformity(sb["u"][:, k]) for k, ax in enumerate(sb["axes"])},
                   "coverage": {lv: float(np.mean(m)) for lv, m in sb["in_hpd"].items()},
                   "u": sb["u"], "outcomes": y, "strength": truths["strength"], "index": truths["index"]}
            print({k: v for k, v in res.items() if k in ("n", "fraction_exceeded", "coverage")})
            for ax, u in res["uniformity"].items():
                print(ax, u)
        else:
            tc = [float(v) for v in np.geomspace(8.0, 38.0, 4)]
            truths = BC.injection_truths(bcfg, lik, tc)
            rec = BC.injection_recovery(bcfg, ctx, lik, truths, n_exp=a.n_exp, n_jobs=a.n_jobs)
            res = {"truths": truths, "recovery": rec}
            for r in rec:
                print(r)
        out = bayes.save_result({**res, "case": ctx.case, "config": bcfg.name, "seed": a.seed}, bcfg, a.what)
    print("wrote", out, f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
