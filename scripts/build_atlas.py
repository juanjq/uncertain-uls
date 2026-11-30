"""Build the light-curve atlas of study 2 (uuls.grbmodel.atlas), one cached entry per node.

    python scripts/build_atlas.py --spec slim_p --status
    python scripts/build_atlas.py --spec slim_p --node 17                 # one node (what a job runs)
    python scripts/build_atlas.py --spec slim_p --local --n-jobs 2 [--max-nodes 4]
    python scripts/build_atlas.py --spec slim_p --condor [--submit]       # PIC HTCondor, missing nodes only
    python scripts/build_atlas.py --spec dense --condor --chunk 12 --submit   # 12 nodes per job (short nodes, many of them)
    python scripts/build_atlas.py --spec dense --nodes 5,9,12            # what a chunked job runs

Resumable: finished nodes are skipped everywhere; `--condor` writes cache/atlas_condor/<spec>/ with
job.sh, job.sub, nodes.txt (the missing node indices) and logs/, and submits with --submit.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from uuls import paths                      # noqa: E402
from uuls.grbmodel import atlas             # noqa: E402


def _one(args):
    name, i = args
    t = time.time()
    atlas.build_node(atlas.SPECS[name], i, verbose=True)
    return i, time.time() - t


def write_condor(spec, missing, memory_gb=2, max_hours=4, chunk=1):
    folder = paths.CACHE / "atlas_condor" / spec.name
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    py = os.environ.get("UULS_PYTHON", sys.executable)
    (folder / "job.sh").write_text(
        "#!/bin/bash\n"
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        f"cd {REPO}\n"
        f"exec {py} scripts/build_atlas.py --spec {spec.name} --nodes \"$1\"\n")
    (folder / "job.sh").chmod(0o755)
    groups = [missing[i:i + chunk] for i in range(0, len(missing), chunk)]
    (folder / "nodes.txt").write_text("".join(",".join(map(str, g)) + "\n" for g in groups))
    (folder / "job.sub").write_text(
        f"executable = {folder / 'job.sh'}\n"
        "arguments = $(node)\n"
        f"initialdir = {REPO}\n"
        f"output = {folder / 'logs'}/node_$(node).out\n"
        f"error = {folder / 'logs'}/node_$(node).err\n"
        f"log = {folder / 'logs'}/condor.log\n"
        "request_cpus = 1\n"
        f"request_memory = {memory_gb} GB\n"
        f"+MaxRuntime = {int(max_hours * 3600)}\n"
        f"queue node from {folder / 'nodes.txt'}\n")
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="slim_p", choices=sorted(atlas.SPECS))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true")
    g.add_argument("--node", type=int)
    g.add_argument("--nodes", help="comma-separated node indices, built one after the other in this process")
    g.add_argument("--local", action="store_true")
    g.add_argument("--condor", action="store_true")
    ap.add_argument("--chunk", type=int, default=1, help="nodes per condor job")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--submit", action="store_true")
    a = ap.parse_args(argv)

    spec = atlas.SPECS[a.spec]
    done = atlas.status(spec)
    missing = [i for i in range(done.size) if not done[i]]
    if a.status:
        print(f"atlas {spec.name}: {done.sum()} / {done.size} nodes done; shape {spec.shape}")
        return
    if a.node is not None:
        i, dt = _one((spec.name, a.node))
        print(f"node {i} done in {dt:.0f} s")
        return
    if a.nodes is not None:
        for i in (int(v) for v in a.nodes.split(",")):
            i, dt = _one((spec.name, i))
            print(f"node {i} done in {dt:.0f} s", flush=True)
        return
    if a.max_nodes is not None:
        missing = missing[:a.max_nodes]
    if a.local:
        with ProcessPoolExecutor(a.n_jobs) as ex:
            for i, dt in ex.map(_one, [(spec.name, i) for i in missing]):
                print(f"node {i} done in {dt:.0f} s", flush=True)
        return
    if not missing:
        print("nothing to do")
        return
    folder = write_condor(spec, missing, chunk=a.chunk)
    print(f"{len(missing)} nodes in {-(-len(missing) // a.chunk)} jobs written to {folder}")
    if a.submit:
        subprocess.run(["condor_submit", str(folder / "job.sub")], check=True)


if __name__ == "__main__":
    main()
