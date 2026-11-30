"""Study 4 batch entry point (uuls.tiling_run, uuls.tiling), locally or on the PIC HTCondor pool.

    python scripts/run_tiling.py build S191216ap [--variant late] [--which S2,S3,S4,S3_95] [--planning population] [--iterate]
        planning weight (cached), schedules S2/S3/S4 (and S3_95), case YAMLs configs/cases/<S0 case>_<S>[_pop].yaml
    python scripts/run_tiling.py evaluate <case>[,<case>...] [--config path] [--condor [--submit]]
        expected evaluation (uuls.tiling.evaluate): simulated DL3, fields, background, response, likelihood grid, C(S), F1..F5;
        writes outputs/results/4_tiling/<case>/<config>.json
    python scripts/run_tiling.py final <case> --seeds 2,3,4 [--condor [--submit]]
        full simulation of a final schedule: for each data seed a case copy with that seed, then study 1 (flux_ul fast), study 2
        (scan.run_solve fast on the headline config) and study 3 (bayes.likelihood + summary), results under
        outputs/results/4_tiling/<case>_seed<k>/
    python scripts/run_tiling.py chain <case> [--check 400]
        evaluate, then the full simulation of data seed 2 with the full-MC detection check (one job: they share the simulated DL3)
    python scripts/run_tiling.py check <case>[,...]   # print what is cached / written

Evaluations are independent jobs: with --condor one job per case (1 CPU, 8 GB, 12 h) is written to
cache/tiling_condor/<name>/ and submitted with --submit. Every step is cached, so reruns and the final table share work.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import yaml   # noqa: E402

from uuls import paths, tiling, tiling_run   # noqa: E402


def write_condor(name, cmds, memory_gb=8, max_hours=12) -> Path:
    folder = paths.CACHE / "tiling_condor" / name
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    py = os.environ.get("UULS_PYTHON", sys.executable)
    (folder / "job.sh").write_text(
        "#!/bin/bash\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"cd {REPO}\n"
        f"exec {py} scripts/run_tiling.py \"$@\"\n")
    (folder / "job.sh").chmod(0o755)
    (folder / "args.txt").write_text("\n".join(cmds) + "\n")
    (folder / "job.sub").write_text(
        f"executable = {folder / 'job.sh'}\n"
        "arguments = $(args)\n"
        f"initialdir = {REPO}\n"
        f"output = {folder / 'logs'}/$(Cluster).$(Process).out\n"
        f"error = {folder / 'logs'}/$(Cluster).$(Process).err\n"
        f"log = {folder / 'logs'}/condor.log\n"
        f"request_cpus = 1\nrequest_memory = {memory_gb} GB\n"
        f"+MaxRuntime = {int(max_hours * 3600)}\n"
        f"queue args from {folder / 'args.txt'}\n")
    return folder


def cmd_build(a):
    t = time.time()
    ref = tiling_run.reference(a.event, a.variant)
    lam = a.lam_star if a.lam_star is not None else tiling_run.lam_star_of(ref.case_name)
    which = tuple(a.which.split(","))
    over, tag = None, a.tag
    if a.lmax:
        over, tag = {"L_prior": {"min": 1e40, "max": a.lmax}}, f"_Lmax{int(round(__import__('math').log10(a.lmax)))}"
    res = tiling_run.build(ref, lam, which, a.planning, n_events=a.n_events, over=over, tag=tag)
    if a.iterate and "S3" in res:
        lam3 = tiling.evaluate(res["S3"].meta["case"], write=False)["lam_star"]
        print(f"planning Lambda* {lam:.3f} -> S3's own background median {lam3:.3f}")
        if abs(lam3 - lam) > 0.05:
            res = tiling_run.build(ref, lam3, which, a.planning, n_events=a.n_events, over=over, tag=tag)
    wm = res["weight"]
    print(f"{a.event} {a.variant}: S0 {len(res['S0'])} tiles, W total (planning units) S0 {res['S0'].meta['W_planning']:.4f}")
    for k in ("S2", "S3", "S4", "S3_95"):
        if k in res:
            s = res[k]
            print(f"  {k}: {len(s)} tiles, W {s.meta['W_planning']:.4f}, revisits {int(s.revisit.sum())}, "
                  f"case {s.meta['case']}; fair: {res['fair_notes'][k]}")
    print(f"{time.time() - t:.0f} s")


def cmd_evaluate(a):
    names = a.case.split(",")
    if a.condor:
        folder = write_condor(f"evaluate_{names[0]}_{len(names)}", [f"evaluate {n}" + (f" --config {a.config}" if a.config else "") for n in names])
        print(f"wrote {folder}/job.sub ({len(names)} jobs)")
        if a.submit:
            subprocess.run(["condor_submit", str(folder / "job.sub")], check=True)
        return
    for n in names:
        for cfg in (a.config.split(",") if a.config else [None]):    # configs of one case run one after the other (they share its DL3)
            r = tiling.evaluate(n, cfg, verbose=True)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))


def cmd_final(a):
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.condor:
        folder = write_condor(f"final_{a.case}", [f"final {a.case} --seeds {s}" + (f" --check {a.check}" if s == seeds[0] and a.check else "")
                                                  for s in seeds], memory_gb=10, max_hours=24)
        print(f"wrote {folder}/job.sub ({len(seeds)} jobs)")
        if a.submit:
            subprocess.run(["condor_submit", str(folder / "job.sub")], check=True)
        return
    for s in seeds:
        print(json.dumps(tiling_run.final_simulation(a.case, s, n_check=a.check if s == seeds[0] else 0, verbose=True), default=float))


def cmd_chain(a):
    """Expected evaluation, then the full simulation of the first seed (with the detection check): both read the same simulated DL3 (data seed 2),
    so they run in one job (two jobs would simulate it twice at once)."""
    for cfg in a.configs.split(","):
        r = tiling.evaluate(a.case, None if cfg == "ltev_thetac_slim" else cfg, verbose=True)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    print(json.dumps(tiling_run.final_simulation(a.case, 2, n_check=a.check, verbose=True), default=float))


def cmd_check(a):
    for n in a.case.split(","):
        d = paths.RESULTS / "4_tiling" / n
        print(n, sorted(p.name for p in d.glob("*.json")) if d.exists() else "no results")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("event")
    b.add_argument("--variant", default="standard")
    b.add_argument("--which", default="S2,S3,S4")
    b.add_argument("--planning", default="headline")
    b.add_argument("--iterate", action="store_true")
    b.add_argument("--lam-star", type=float, default=None)
    b.add_argument("--n-events", type=int, default=None)
    b.add_argument("--tag", default="", help="suffix of the case names (e.g. _it1 for the Lambda* iteration)")
    b.add_argument("--lmax", type=float, default=None, help="upper edge of the L prior (edge table); the case names get _Lmax<exp>")
    b.set_defaults(f=cmd_build)
    e = sub.add_parser("evaluate")
    e.add_argument("case")
    e.add_argument("--config", default=None, help="config name or path; several, comma-separated, run in sequence in one job")
    e.add_argument("--condor", action="store_true")
    e.add_argument("--submit", action="store_true")
    e.set_defaults(f=cmd_evaluate)
    f = sub.add_parser("final")
    f.add_argument("case")
    f.add_argument("--seeds", default="2,3,4")
    f.add_argument("--check", type=int, default=0, help="full-MC detection check with this many prior draws, on the first seed only")
    f.add_argument("--condor", action="store_true")
    f.add_argument("--submit", action="store_true")
    f.set_defaults(f=cmd_final)
    ch = sub.add_parser("chain")
    ch.add_argument("case")
    ch.add_argument("--check", type=int, default=400)
    ch.add_argument("--configs", default="ltev_thetac_slim", help="configs to evaluate before the full simulation, comma-separated")
    ch.set_defaults(f=cmd_chain)
    c = sub.add_parser("check")
    c.add_argument("case")
    c.set_defaults(f=cmd_check)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
