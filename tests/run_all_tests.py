#!/usr/bin/env python3
"""Run every test under tests/ and report per-case pass/fail.

The suites are distributed (torchrun) and each file is launched in its own
torchrun invocation, because:
  - test_e2e.py creates its own process group instead of using the `dist_env`
    fixture, so it cannot share a pytest session with the fixture-based files;
  - a hang or hard crash in one file then cannot take the rest down with it.

Every rank runs the full set of cases and `assert_all_ranks` makes failures
collective, but results are still merged across ranks so a rank-local crash
cannot hide behind rank 0 reporting success.

Usage:
    python tests/run_all_tests.py                     # all files, 8 ranks
    python tests/run_all_tests.py --nproc 4
    python tests/run_all_tests.py --only test_combine test_planning
    python tests/run_all_tests.py -e MOONEP_USE_FABRIC=0
    python tests/run_all_tests.py --json regress.json # machine-readable report
    python tests/run_all_tests.py --build             # rebuild _C first

Exit code is 0 only when nothing failed, timed out or went missing.

Pair two --json reports with tests/diff_reports.py to compare a change against a
baseline case by case, which catches statuses flipping (e.g. PASSED -> SKIPPED)
that the summary counts alone would hide.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# pytest -v emits: tests/test_x.py::test_name[case] PASSED [ 42%]
_RESULT_RE = re.compile(
    r"^(?P<case>tests/\S+?::\S+?)\s+"
    r"(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b"
)

# Severity order used when merging one case across ranks: worst wins.
_RANK = {"PASSED": 0, "XPASS": 0, "SKIPPED": 1, "XFAIL": 1,
         "FAILED": 2, "ERROR": 2}

_GREEN, _RED, _YELLOW, _DIM, _RESET = (
    ("\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m")
    if sys.stdout.isatty() else ("", "", "", "", "")
)


def discover(only):
    files = sorted(glob.glob(os.path.join(REPO_ROOT, "tests", "test_*.py")))
    names = [os.path.basename(f) for f in files]
    if not only:
        return names
    picked = []
    for want in only:
        stem = want if want.endswith(".py") else want + ".py"
        if stem not in names:
            sys.exit(f"unknown test file: {want} (have: {', '.join(names)})")
        picked.append(stem)
    return picked


def parse_rank_logs(log_dir):
    """Return {case_id: status} merged over every rank's stdout."""
    merged = {}
    for path in glob.glob(os.path.join(log_dir, "*", "attempt_*", "*", "stdout.log")):
        try:
            with open(path, errors="replace") as fh:
                for line in fh:
                    m = _RESULT_RE.match(line.strip())
                    if not m:
                        continue
                    case, status = m.group("case"), m.group("status")
                    if case not in merged or _RANK[status] > _RANK[merged[case]]:
                        merged[case] = status
        except OSError:
            continue
    return merged


def collect_failure_text(log_dir, limit=2500):
    """Pull the FAILURES section out of one rank's log for diagnosis."""
    for path in sorted(glob.glob(
            os.path.join(log_dir, "*", "attempt_*", "*", "stdout.log"))):
        try:
            with open(path, errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        idx = text.find("= FAILURES =")
        if idx != -1:
            return text[idx:idx + limit]
    return ""


def run_file(name, nproc, timeout, extra_env, keep_logs):
    log_dir = tempfile.mkdtemp(prefix=f"moonep_reg_{name[:-3]}_")
    cmd = [
        "torchrun", f"--nproc_per_node={nproc}",
        "--redirects", "3", "--log-dir", log_dir,
        "-m", "pytest", f"tests/{name}", "-v", "--no-header", "-p", "no:cacheprovider",
    ]
    env = dict(os.environ)
    env.update(extra_env)

    started = time.time()
    status = "ok"
    try:
        proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, timeout=timeout,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc, status = -1, "timeout"
    except FileNotFoundError:
        sys.exit("torchrun not found on PATH")
    elapsed = time.time() - started

    cases = parse_rank_logs(log_dir)
    failure_text = collect_failure_text(log_dir) if (rc != 0 or status != "ok") else ""

    if keep_logs:
        print(f"    {_DIM}logs: {log_dir}{_RESET}")
    else:
        shutil.rmtree(log_dir, ignore_errors=True)

    return {"file": name, "returncode": rc, "state": status,
            "seconds": round(elapsed, 1), "cases": cases,
            "failure_text": failure_text}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nproc", type=int, default=8,
                    help="ranks per node passed to torchrun (default 8)")
    ap.add_argument("--timeout", type=int, default=2400,
                    help="per-file timeout in seconds (default 2400)")
    ap.add_argument("--only", nargs="+", metavar="FILE",
                    help="run only these test files")
    ap.add_argument("-e", "--env", action="append", default=[], metavar="K=V",
                    help="extra environment variable (repeatable)")
    ap.add_argument("--json", metavar="PATH", help="write a machine-readable report")
    ap.add_argument("--keep-logs", action="store_true",
                    help="keep the per-rank torchrun logs")
    ap.add_argument("--build", action="store_true",
                    help="rebuild moonep._C before running")
    args = ap.parse_args()

    extra_env = {}
    for item in args.env:
        if "=" not in item:
            sys.exit(f"--env expects K=V, got {item!r}")
        k, v = item.split("=", 1)
        extra_env[k] = v

    if args.build:
        print("building moonep._C ...")
        rc = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"],
                            cwd=REPO_ROOT, stdout=subprocess.DEVNULL).returncode
        if rc != 0:
            sys.exit("build failed")

    files = discover(args.only)
    print(f"MoonEP regression: {len(files)} file(s), nproc={args.nproc}"
          + (f", env={extra_env}" if extra_env else ""))
    print("=" * 78)

    results = []
    for name in files:
        print(f"\n{name}")
        res = run_file(name, args.nproc, args.timeout, extra_env, args.keep_logs)
        results.append(res)

        for case in sorted(res["cases"]):
            status = res["cases"][case]
            short = case.split("::", 1)[1]
            if status in ("PASSED", "XPASS"):
                tag, color = "PASS", _GREEN
            elif status in ("SKIPPED", "XFAIL"):
                tag, color = "SKIP", _YELLOW
            else:
                tag, color = "FAIL", _RED
            print(f"  {color}{tag}{_RESET}  {short}")

        if res["state"] == "timeout":
            print(f"  {_RED}TIMEOUT{_RESET} after {args.timeout}s"
                  f" -- results for this file are incomplete")
        elif not res["cases"]:
            print(f"  {_RED}NO RESULTS{_RESET} (rc={res['returncode']})"
                  f" -- the run died before reporting any case")
        elif res["returncode"] != 0 and not any(
                s in ("FAILED", "ERROR") for s in res["cases"].values()):
            # Every case reported success yet the launcher failed: usually a
            # teardown/cleanup problem. Surface it rather than swallow it.
            print(f"  {_YELLOW}WARNING{_RESET} all cases passed but torchrun"
                  f" exited {res['returncode']} (teardown?)")
        print(f"  {_DIM}{res['seconds']}s{_RESET}")

    # ---------------------------------------------------------------- summary
    n_pass = n_skip = n_fail = 0
    bad_files = []
    for res in results:
        for status in res["cases"].values():
            if status in ("PASSED", "XPASS"):
                n_pass += 1
            elif status in ("SKIPPED", "XFAIL"):
                n_skip += 1
            else:
                n_fail += 1
        healthy = (res["state"] == "ok" and res["cases"]
                   and not any(s in ("FAILED", "ERROR")
                               for s in res["cases"].values()))
        if not healthy:
            bad_files.append(res)

    print("\n" + "=" * 78)
    print(f"cases: {_GREEN}{n_pass} passed{_RESET}, "
          f"{_YELLOW}{n_skip} skipped{_RESET}, {_RED}{n_fail} failed{_RESET}"
          f"   ({len(files) - len(bad_files)}/{len(files)} files clean)")

    for res in bad_files:
        reason = (res["state"] if res["state"] != "ok"
                  else ("no results" if not res["cases"] else "case failures"))
        print(f"  {_RED}{res['file']}{_RESET}: {reason} (rc={res['returncode']})")
        if res["failure_text"]:
            for line in res["failure_text"].splitlines()[:12]:
                print(f"    {_DIM}{line}{_RESET}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"nproc": args.nproc, "env": extra_env,
                       "totals": {"passed": n_pass, "skipped": n_skip,
                                  "failed": n_fail},
                       "files": results}, fh, indent=2)
        print(f"\nreport written to {args.json}")

    return 1 if bad_files else 0


if __name__ == "__main__":
    sys.exit(main())
