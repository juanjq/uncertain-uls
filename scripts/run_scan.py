"""Run a study-2 scan (uuls.scan) locally or on the PIC HTCondor pool.

    python scripts/run_scan.py baseline --method fast                       # whole grid, writes results
    python scripts/run_scan.py baseline --method full --points 0:10 --n-jobs 2
    python scripts/run_scan.py baseline --method full --points 3,57,120     # spot checks
    python scripts/run_scan.py baseline --method full --condor [--chunk 1] [--points ...] [--submit]
    python scripts/run_scan.py baseline --method full --collect             # assemble cached points, write results
    python scripts/run_scan.py ltev_thetac --solve --method full --condor --submit
    python scripts/run_scan.py ltev_thetac --spot --points 5:10 --n-jobs 2   # full MC at the fast limits
    python scripts/run_scan.py ltev_thetac --bayes --points 0:4              # study 3: studies/3_bayesian/configs, bayes.likelihood

With --bayes the config is a study-3 config (studies/3_bayesian/configs) and a point is computed by
bayes.likelihood: one "bayes_point" entry (with the per-draw likelihood) that also writes the "scan_point"
entries study 2 reads; --collect assembles them into outputs/results/3_bayesian/<case>/<config>/likelihood.json.
Every point is one cache entry ("scan_point"), so jobs, reruns and the final --collect share
work. --case overrides the config's case. --n-full / --n-per-point override mc sizes (they are
part of the cache key). --spot: scan.spot_check (mc.n_spot full-MC realisations at the fast
headline limit of each column; the check for flat curves, see scan.limit_method). Results: outputs/results/2_model_ul/<case>/<config>/{grid,solve}_<method>.json.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np   # noqa: E402

from uuls import bayes, paths, scan   # noqa: E402


def _indices(spec, n):
    if spec is None:
        return list(range(n))
    if ":" in spec:
        a, b = (int(v) if v else None for v in spec.split(":"))
        return list(range(n))[slice(a, b)]
    return [int(v) for v in spec.split(",")]


def write_condor(args, idx, memory_gb=None, max_hours=12) -> Path:
    memory_gb = memory_gb or (6 if args.bayes else 3)     # study 3: dense atlas table and per-draw arrays
    folder = paths.CACHE / "scan_condor" / f"{args.config}_{args.case or 'default'}_{args.method}{'_bayes' if args.bayes else ''}"
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    py = os.environ.get("UULS_PYTHON", sys.executable)
    extra = [f"--method {args.method}"] + (["--bayes"] if args.bayes else []) + (["--solve"] if args.solve else []) + \
        (["--spot"] if args.spot else []) + \
        ([f"--case {args.case}"] if args.case else []) + \
        ([f"--n-full {args.n_full}"] if args.n_full else []) + \
        ([f"--n-per-point {args.n_per_point}"] if args.n_per_point else [])
    (folder / "job.sh").write_text(
        "#!/bin/bash\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"cd {REPO}\n"
        f"exec {py} scripts/run_scan.py {args.config} {' '.join(extra)} --no-write --points \"$1\"\n")
    (folder / "job.sh").chmod(0o755)
    chunks = [idx[i:i + args.chunk] for i in range(0, len(idx), args.chunk)]
    (folder / "points.txt").write_text("\n".join(",".join(map(str, c)) for c in chunks) + "\n")
    (folder / "job.sub").write_text(
        f"executable = {folder / 'job.sh'}\n"
        "arguments = $(pts)\n"
        f"initialdir = {REPO}\n"
        f"output = {folder / 'logs'}/$(Cluster).$(Process).out\n"
        f"error = {folder / 'logs'}/$(Cluster).$(Process).err\n"
        f"log = {folder / 'logs'}/condor.log\n"
        f"request_cpus = 1\nrequest_memory = {memory_gb} GB\n"
        f"+MaxRuntime = {int(max_hours * 3600)}\n"
        f"queue pts from {folder / 'points.txt'}\n")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--case", default=None)
    ap.add_argument("--method", choices=scan.METHODS, default=None)
    ap.add_argument("--solve", action="store_true", help="run_solve (solve_for configs) instead of run_grid")
    ap.add_argument("--spot", action="store_true", help="spot_check at the fast limits (solve_for configs)")
    ap.add_argument("--points", default=None, help="i:j or a,b,c (indices into scan.points)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-full", type=int, default=None)
    ap.add_argument("--n-per-point", type=int, default=None)
    ap.add_argument("--condor", action="store_true")
    ap.add_argument("--chunk", type=int, default=1, help="points per HTCondor job")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--collect", action="store_true", help="only assemble cached points")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--bayes", action="store_true", help="study-3 config: bayes.likelihood (fast method)")
    a = ap.parse_args()

    bcfg = bayes.load(a.config, case=a.case) if a.bayes else None
    cfg = bcfg.scan if a.bayes else scan.load(a.config, case=a.case)
    if a.n_full:
        cfg.mc["n_full"] = a.n_full
    if a.n_per_point:
        cfg.mc["n_per_point"] = a.n_per_point
    method = a.method or cfg.mc["method"]
    a.method = method
    idx = _indices(a.points, len(scan.points(cfg)))
    if a.condor:
        folder = write_condor(a, idx)
        print(f"wrote {folder}/job.sub ({len(idx)} points)")
        if a.submit:
            subprocess.run(["condor_submit", str(folder / "job.sub")], check=True)
        return
    t = time.time()
    ctx = scan.context(cfg)
    sel = [] if a.collect else idx
    if a.bayes:
        lik = bayes.likelihood(bcfg, ctx, points_sel=sel, verbose=True)
        print(f"{cfg.name} on {ctx.case} (bayes {bcfg.option}): {int(lik['done'].sum())}/{lik['done'].size} points, "
              f"{time.time() - t:.0f} s; region GW probability {ctx.region_prob:.3f}")
        if not a.no_write and lik["done"].all():
            print("wrote", bayes.save_result(lik, bcfg, "likelihood"))
        return
    if a.spot:
        fast = scan.run_solve(cfg, ctx, method="fast")
        sp = scan.spot_check(cfg, ctx, fast, points_sel=sel, n_jobs=a.n_jobs, verbose=True)
        for j in np.flatnonzero(np.ravel(sp["done"])):
            print(f"column {j}: x {np.ravel(sp['x'])[j]:.3g}, frac {np.ravel(sp['frac'])[j]:.3f} +- "
                  f"{np.ravel(sp['err'])[j]:.3f} (CL {sp['cl']}), pull {np.ravel(sp['pull'])[j]:+.2f}")
        print(f"{time.time() - t:.0f} s")
        return
    run = scan.run_solve if a.solve else scan.run_grid
    res = run(cfg, ctx, method=method, points_sel=sel, n_jobs=a.n_jobs, verbose=True)
    print(f"{cfg.name} on {ctx.case} ({method}): {int(res['done'].sum())}/{res['done'].size} points, "
          f"{time.time() - t:.0f} s; region GW probability {ctx.region_prob:.3f}")
    if not a.no_write:
        print("wrote", scan.save_result(res, cfg, "solve" if a.solve else "grid"))


if __name__ == "__main__":
    main()
