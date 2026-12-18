r"""
Runs the cases of the cement main scripts in parallel, each case in its own process and case-study folder.

Usage (from the repository folder, e.g. in the PowerShell terminal of PyCharm):
    python run_cement_parallel.py --list                       # show the cases, run nothing
    python run_cement_parallel.py -j 6                         # run all default studies, 6 cases at a time
    python run_cement_parallel.py -j 6 tech_selection oxy_only # run only some studies
    python run_cement_parallel.py -j 6 tech_selection --cases carbon_tax_100_el_price_50 carbon_tax_300_el_price_250

Studies: tech_selection, capex_sensitivity, oxy_only (default) and opex_sensitivity (only if named).

Each case writes its log to logs/cement_parallel/<start time>/<study>__<case>.log; this window only shows when a case
starts and finishes. The results go to the usual raw_results folders. Summary.xlsx is written in the case-study folder
of each case (CaseStudy_Cement_parallel/<study>__<case>), not in raw_results.
To keep it running after closing the terminal, start it detached:

    Start-Process python -ArgumentList "run_cement_parallel.py -j 6" -WindowStyle Hidden `
        -RedirectStandardOutput logs\cement_parallel.out -RedirectStandardError logs\cement_parallel.err
    Get-Content logs\cement_parallel.out -Wait
"""

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent

STUDIES = {
    "tech_selection": "main_cement.py",
    "capex_sensitivity": "main_cement_capex_sensitivity.py",
    "oxy_only": "main_cement_oxy_only.py",
    "opex_sensitivity": "main_cement_opex_sensitivity.py",
}
DEFAULT_STUDIES = ["tech_selection", "capex_sensitivity", "oxy_only"]

WORK_ROOT = REPO / "CaseStudy_Cement_parallel"
LOG_ROOT = REPO / "logs" / "cement_parallel"


def list_cases(study):
    """Asks the main script for its case names"""
    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as tmp:
        env["ADOPT_LIST_CASES"] = "1"
        env["ADOPT_CASEPATH"] = str(Path(tmp) / "case")
        out = subprocess.run(
            [sys.executable, STUDIES[study]], cwd=REPO, env=env, capture_output=True, text=True
        )
    if out.returncode != 0:
        raise RuntimeError(f"Could not list the cases of {study}:\n{out.stdout}\n{out.stderr}")
    return [line[len("CASE:"):] for line in out.stdout.splitlines() if line.startswith("CASE:")]


def start_case(study, case, threads, log_dir):
    casepath = WORK_ROOT / f"{study}__{case}"
    # always start from an empty folder, so that no json of a previous run is reused
    shutil.rmtree(casepath, ignore_errors=True)
    env = os.environ.copy()
    env["ADOPT_CASEPATH"] = str(casepath)
    env["ADOPT_ONLY_CASES"] = case
    env["ADOPT_THREADS"] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    log_file = open(log_dir / f"{study}__{case}.log", "w")
    proc = subprocess.Popen(
        [sys.executable, STUDIES[study]], cwd=REPO, env=env, stdout=log_file, stderr=subprocess.STDOUT
    )
    return proc, log_file


def fmt(seconds):
    return str(datetime.timedelta(seconds=int(seconds)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("studies", nargs="*", help=f"studies to run: {', '.join(STUDIES)}")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 4),
                        help="cases solved at the same time (default: number of cores / 4)")
    parser.add_argument("-t", "--threads", type=int, default=None,
                        help="solver threads per case (default: number of cores / jobs)")
    parser.add_argument("--cases", nargs="+", default=None, help="run only these case names")
    parser.add_argument("--list", action="store_true", help="only list the cases")
    args = parser.parse_args()

    studies = args.studies or DEFAULT_STUDIES
    unknown = [s for s in studies if s not in STUDIES]
    if unknown:
        parser.error(f"unknown studies {unknown}, choose from {list(STUDIES)}")
    threads = args.threads or max(1, (os.cpu_count() or 4) // args.jobs)

    queue = []
    for study in studies:
        cases = list_cases(study)
        if args.cases:
            cases = [c for c in cases if c in args.cases]
        queue += [(study, case) for case in cases]
        print(f"{study} ({STUDIES[study]}): {len(cases)} cases")
        for case in cases:
            print(f"    {case}")
    if args.cases:
        found = {c for _, c in queue}
        missing = [c for c in args.cases if c not in found]
        if missing:
            print(f"WARNING: cases not found in any study: {missing}")

    if args.list or not queue:
        return

    log_dir = LOG_ROOT / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{len(queue)} cases, {args.jobs} at a time, {threads} solver threads each. Logs: {log_dir}\n")

    t0 = time.time()
    running = {}  # (study, case) -> (proc, log_file, start)
    done, failed = [], []
    pending = list(queue)
    try:
        while pending or running:
            while pending and len(running) < args.jobs:
                study, case = pending.pop(0)
                proc, log_file = start_case(study, case, threads, log_dir)
                running[(study, case)] = (proc, log_file, time.time())
                print(f"[{fmt(time.time() - t0)}] START {study} / {case}")
            for key, (proc, log_file, start) in list(running.items()):
                if proc.poll() is None:
                    continue
                log_file.close()
                del running[key]
                status = "OK  " if proc.returncode == 0 else f"FAIL (exit {proc.returncode})"
                (done if proc.returncode == 0 else failed).append(key)
                print(f"[{fmt(time.time() - t0)}] {status} {key[0]} / {key[1]}  ({fmt(time.time() - start)}) "
                      f"- {len(done) + len(failed)}/{len(queue)} finished")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nInterrupted: stopping the running cases")
        for proc, log_file, _ in running.values():
            proc.terminate()
            log_file.close()
        raise

    print(f"\nFinished in {fmt(time.time() - t0)}: {len(done)} OK, {len(failed)} failed")
    for study, case in failed:
        print(f"    FAILED {study} / {case}: see {log_dir / f'{study}__{case}.log'}")
    if failed:
        rerun = " ".join(c for _, c in failed)
        print(f"Rerun the failed ones with: python run_cement_parallel.py -j {args.jobs} "
              f"{' '.join(sorted({s for s, _ in failed}))} --cases {rerun}")
        sys.exit(1)


if __name__ == "__main__":
    main()
