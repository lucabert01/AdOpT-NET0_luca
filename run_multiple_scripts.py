import datetime
import subprocess
import sys
from pathlib import Path

# Runs the WtE scripts one after the other. Each script solves its cases one by one (or `jobs` at a time).
#
# To rerun only what is left after an interruption, set skip_solved_since to the time stamp (YYYYMMDDHHMMSS) at which
# the rerun started: the cases with results newer than that are skipped (all the others are solved again).
# With skip_solved_since = None every case is solved again.
# Example: if the first CaL result of the rerun is 20261218101530_el_price_100_costs, use "20261218101530".
skip_solved_since = None
jobs = 1  # cases solved at the same time in each script
threads = 0  # gurobi threads per case (0 = all cores); with jobs > 1 use cores / jobs

mains = [
    "main_WtE_CaL.py",
    "main_WtE_technology_selection.py",
    "main_WtE_capex_sensitivity.py",
]

root = Path(__file__).resolve().parent
options = ["--jobs", str(jobs), "--threads", str(threads)]
if skip_solved_since:
    options += ["--skip-solved-since", skip_solved_since]

failed = []
for script in mains:
    print(f"{datetime.datetime.now():%H:%M:%S} Starting {script} {' '.join(options)}", flush=True)
    # run() waits for the process to complete before moving to the next script. A failing script does not stop
    # the others: the failures are listed at the end
    result = subprocess.run([sys.executable, str(root / script)] + options, cwd=root)
    if result.returncode != 0:
        failed.append(script)
        print(f"{datetime.datetime.now():%H:%M:%S} FAILED {script} (exit code {result.returncode})\n", flush=True)
    else:
        print(f"{datetime.datetime.now():%H:%M:%S} Finished {script}\n", flush=True)

if failed:
    print("Failed scripts (see the error above):\n  " + "\n  ".join(failed))
    sys.exit(1)
print("All sequential simulations finished.")
