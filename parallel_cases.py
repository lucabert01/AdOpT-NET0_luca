"""
Hooks that let a main_*.py script run a single case in its own case-study folder, so that several cases can be
solved in parallel by run_cement_parallel.py.

Without the environment variables below (i.e. when the main script is run on its own) nothing changes: all cases
are run sequentially in the default case-study folder.

Environment variables (set by run_cement_parallel.py):
    ADOPT_CASEPATH    case-study folder used instead of the default one
    ADOPT_ONLY_CASES  comma separated list of the case names to run (all other cases are skipped)
    ADOPT_LIST_CASES  if set, the script prints its case names and exits
    ADOPT_THREADS     number of solver threads
"""

import os
import sys
from pathlib import Path

_only_cases = os.environ.get("ADOPT_ONLY_CASES")
ONLY_CASES = {c.strip() for c in _only_cases.split(",") if c.strip()} if _only_cases else None
IS_WORKER = "ADOPT_CASEPATH" in os.environ


def get_casepath(default):
    """Case-study folder of this run (created if it does not exist)"""
    casepath = Path(os.environ.get("ADOPT_CASEPATH", default))
    os.makedirs(casepath, exist_ok=True)
    return casepath


def list_cases(case_names):
    """In listing mode, prints the case names and exits"""
    if os.environ.get("ADOPT_LIST_CASES"):
        for case_name in case_names:
            print(f"CASE:{case_name}")
        sys.exit(0)


def selected(case_name):
    """True if the case has to be run"""
    return ONLY_CASES is None or case_name in ONLY_CASES


def skip_solved_cases(default):
    """A parallel worker always runs the case it is given"""
    return 0 if IS_WORKER else default


def configure(hub, casepath):
    """
    Adjusts the model configuration of a parallel worker (call it after read_data):
    - solver threads
    - Summary.xlsx is written to the case-study folder of the worker, since several processes appending to the same
      Summary.xlsx at the same time can overwrite each other's rows
    """
    if not IS_WORKER:
        return
    config = hub.data.model_config
    threads = os.environ.get("ADOPT_THREADS")
    if threads:
        config["solveroptions"]["threads"]["value"] = int(threads)
    config["reporting"]["save_summary_path"]["value"] = str(casepath)
