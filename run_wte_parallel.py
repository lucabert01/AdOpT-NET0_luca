"""
Solves the cases of several main_WtE_*.py scripts in one pool of parallel processes.

Each case runs in its own process as `python <script> --case <name> --threads <threads>`; the output of each
case is written to ./logs_parallel/<start time>/<script>__<case>.log.

Examples (on the server, e.g. 64 cores):
    python run_wte_parallel.py --jobs 8 --threads 8
    nohup python run_wte_parallel.py --jobs 8 --threads 8 > run_wte_parallel.out 2>&1 &
    python run_wte_parallel.py --list                      # only print the cases
    python run_wte_parallel.py --scripts main_WtE_CaL.py   # only some scripts
    # resume an interrupted rerun: skip the cases solved after the given time stamp
    python run_wte_parallel.py --jobs 8 --threads 8 --skip-solved-since 20261217090000

Keep jobs * threads <= number of cores, and check that jobs models fit in memory.
"""

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

from utilities.parallel_runs import is_solved_since, run_in_subprocesses

root = Path(__file__).resolve().parent

# script: folder of its results (used to skip solved cases)
scripts = {
    "main_WtE_CaL.py": "dataCaseStudy_WtE/raw_results/CaL",
    "main_WtE_technology_selection.py": "dataCaseStudy_WtE/raw_results/technology_selection",
    "main_WtE_capex_sensitivity.py": "dataCaseStudy_WtE/raw_results/capex_sensitivity",
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--jobs", type=int, default=4, help="cases solved at the same time (default 4)")
parser.add_argument("--threads", type=int, default=0, help="gurobi threads per case (default 0 = all cores)")
parser.add_argument("--scripts", nargs="+", default=list(scripts), choices=list(scripts))
parser.add_argument("--list", action="store_true", help="print the cases and exit")
parser.add_argument("--skip-solved-since", default=None, help="time stamp YYYYMMDDHHMMSS")
args = parser.parse_args()

tasks = []
for script in args.scripts:
    listing = subprocess.run(
        [sys.executable, str(root / script), "--list"], capture_output=True, text=True, cwd=root
    )
    if listing.returncode != 0:
        sys.exit(f"Could not list the cases of {script}:\n{listing.stderr}")
    for case in listing.stdout.split():
        if args.skip_solved_since and is_solved_since(root / scripts[script], case, args.skip_solved_since):
            print(f"Skipping {script} {case}: already solved since {args.skip_solved_since}")
            continue
        tasks.append((root / script, case))

if args.list:
    for script, case in tasks:
        print(f"{script.name}  {case}")
    print(f"{len(tasks)} cases")
    sys.exit(0)

log_path = root / "logs_parallel" / datetime.datetime.now().strftime("%Y%m%d%H%M%S")
failed = run_in_subprocesses(tasks, args.jobs, args.threads, log_path)
sys.exit(1 if failed else 0)
