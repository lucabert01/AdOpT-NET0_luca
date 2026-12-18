"""
Helpers to run the cases of the main_WtE_*.py scripts one by one or in parallel.

Every main script defines a dict {case_name: kwargs} and a function run_case(case_name, threads, **kwargs) that
builds the case in its own input folder (CaseStudies_WtE/<study>/<case_name>) and solves it. Cases are fully
independent of each other, so they can be solved at the same time.

Command line options shared by all the main scripts (see parse_args):
    python main_WtE_CaL.py                      # all cases, one after the other (as before)
    python main_WtE_CaL.py --jobs 4 --threads 8 # all cases, 4 at a time, each in its own process
    python main_WtE_CaL.py --list               # print the case names
    python main_WtE_CaL.py --case el_price_100_costs
    python main_WtE_CaL.py --case-index 3       # e.g. with --case-index $SLURM_ARRAY_TASK_ID
    python main_WtE_CaL.py --jobs 4 --skip-solved-since 20261217090000  # resume an interrupted rerun

To run the cases of several scripts in one pool, use run_wte_parallel.py in the root of the repository.
"""

import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_args(description=""):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--list", action="store_true", help="print the case names and exit")
    parser.add_argument(
        "--case", action="append", default=None, help="run only this case (can be repeated)"
    )
    parser.add_argument(
        "--case-index",
        type=int,
        default=None,
        help="run only the case at this position of --list (0-based), e.g. $SLURM_ARRAY_TASK_ID",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="number of cases solved at the same time (default 1)"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="gurobi threads per case (default 0 = all cores; set it to cores/jobs when running in parallel)",
    )
    parser.add_argument(
        "--skip-solved-since",
        default=None,
        help="skip the cases that already have results with a time stamp >= this one (YYYYMMDDHHMMSS)",
    )
    return parser.parse_args()


def result_dirs(result_path, case_name):
    """Result folders of a case (<timestamp>_<case_name>, exact match) that contain results, oldest first"""
    pattern = re.compile(r"^\d{14}_" + re.escape(case_name) + r"$")
    return sorted(
        d
        for d in Path(result_path).iterdir()
        if d.is_dir() and pattern.match(d.name) and (d / "optimization_results.h5").exists()
    ) if Path(result_path).exists() else []


def is_solved_since(result_path, case_name, since):
    return any(d.name[:14] >= since for d in result_dirs(result_path, case_name))


def run_in_subprocesses(tasks, jobs, threads, log_path):
    """
    Solves cases in separate python processes, at most `jobs` at the same time.

    :param list tasks: list of (script, case_name)
    :param int jobs: number of processes running at the same time
    :param int threads: gurobi threads per process
    :param Path log_path: folder where the output of each case is written (<script>__<case>.log)
    :return: list of the tasks that failed
    """
    log_path = Path(log_path)
    log_path.mkdir(parents=True, exist_ok=True)
    print(f"Solving {len(tasks)} cases, {jobs} at a time, {threads or 'all'} gurobi threads each")
    print(f"Logs in {log_path.resolve()}")

    def run_one(script, case_name):
        log_file = log_path / f"{Path(script).stem}__{case_name}.log"
        start = time.time()
        with open(log_file, "w") as log:
            process = subprocess.run(
                [sys.executable, "-u", str(script), "--case", case_name, "--threads", str(threads)],
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=Path(script).resolve().parent,
            )
        return process.returncode, time.time() - start

    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(run_one, script, case): (script, case) for script, case in tasks}
        for n_done, future in enumerate(as_completed(futures), start=1):
            script, case = futures[future]
            returncode, duration = future.result()
            status = "ok" if returncode == 0 else f"FAILED (exit code {returncode})"
            print(
                f"[{n_done}/{len(tasks)}] {datetime.datetime.now():%H:%M:%S} "
                f"{Path(script).name} {case}: {status} in {duration / 60:.1f} min",
                flush=True,
            )
            if returncode != 0:
                failed.append((script, case))
    if failed:
        print("\nFailed cases (see the logs):")
        for script, case in failed:
            print(f"  {Path(script).name} --case {case}")
    return failed


def run_cases(script, cases, run_case, result_path, args):
    """
    Runs the cases of a main script according to the command line options (see parse_args)

    :param str script: path of the main script (__file__)
    :param dict cases: {case_name: kwargs of run_case}
    :param run_case: function run_case(case_name, threads, **kwargs)
    :param Path result_path: folder with the results of the script
    :param args: output of parse_args
    """
    names = list(cases)
    if args.list:
        print("\n".join(names))
        return

    if args.case is not None or args.case_index is not None:
        selected = list(args.case or [])
        if args.case_index is not None:
            selected.append(names[args.case_index])
        unknown = [c for c in selected if c not in cases]
        if unknown:
            sys.exit(f"Unknown case(s): {unknown}. Available cases:\n" + "\n".join(names))
    else:
        selected = names

    if args.skip_solved_since:
        skipped = [c for c in selected if is_solved_since(result_path, c, args.skip_solved_since)]
        for c in skipped:
            print(f"Skipping {c}: already solved since {args.skip_solved_since}")
        selected = [c for c in selected if c not in skipped]

    if args.jobs > 1 and len(selected) > 1:
        failed = run_in_subprocesses(
            [(script, c) for c in selected], args.jobs, args.threads, Path(result_path) / "logs"
        )
        if failed:
            sys.exit(1)
    else:
        for case_name in selected:
            print(f"\n===== Solving {case_name} =====", flush=True)
            run_case(case_name, args.threads, **cases[case_name])


def new_case_folder(study, case_name):
    """
    Fresh, empty folder in which the input data of a case are built.

    The folder is on the local disk (temp folder, or the folder in the environment variable ADOPT_CASE_DIR) and not in
    the repository: on network drives the long paths of the input data exceed the Windows path length limit, and a
    folder of a previous run can not always be deleted. A new folder is made for every run of a case.
    """
    base = Path(os.environ.get("ADOPT_CASE_DIR", Path(tempfile.gettempdir()) / "adopt_net0_cases")) / study
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{case_name}_", dir=base))


def remove_case_folder(casepath):
    """Deletes the input data of a case once it is solved (they are rebuilt at every run)"""
    shutil.rmtree(casepath, ignore_errors=True)


def check_result_path(result_path, case_name):
    """
    Checks, before solving, that the results of the case can be written: on network drives long paths fail
    (Windows path length limit), which would otherwise only show up after the solve.
    """
    test_dir = Path(result_path) / f"00000000000000_{case_name}"
    try:
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / "optimization_results.h5").write_text("test")
        (test_dir / "optimization_results.h5").unlink()
        test_dir.rmdir()
    except OSError as e:
        raise OSError(
            f"Cannot write the results of {case_name} in {Path(result_path).resolve()}: the path is probably too "
            f"long for Windows. Move the repository to a folder with a shorter path (e.g. C:\\adopt) or enable long "
            f"paths in Windows.\n{e}"
        ) from e


def write_atomic(path, text):
    """Writes a text file in one go, so that processes running at the same time never see it half written"""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    try:
        os.replace(tmp, path)
    except OSError:
        # e.g. network drives that refuse to replace a file that is open (Excel): write it directly
        tmp.unlink(missing_ok=True)
        path.write_text(text)
