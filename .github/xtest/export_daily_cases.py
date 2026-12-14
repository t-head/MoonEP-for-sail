#!/usr/bin/env python3
"""Export PCCL-style explicit cases from a clean MoonEP_test_suites checkout."""
import argparse
import csv
from pathlib import Path
import shlex
import subprocess

from run_daily_cases import PLANS, ROOT, load_plan
from run_moonep_cases import CSV_FIELDS, inline_option_value, literal_assignments, safe_relative_path, write_json


def export(suites, revision, plan):
    prefix, nodes, _, count = PLANS[plan]
    csv_path = Path("csv/perf") / f"{prefix}_plan.csv"
    with (suites / csv_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"unexpected header in {csv_path}")
        rows = list(reader)
    if len(rows) != count:
        raise ValueError(f"{csv_path}: expected {count} cases, found {len(rows)}")
    cases = []
    for row in rows:
        case = safe_relative_path(row["case path"])
        if (row["suite"] != f"{prefix}_suite" or row["cwd"] != "../MoonEP_test_suites/v2"
                or shlex.split(row["cmd"]) != ["xtest", "case", case.as_posix()]):
            raise ValueError(f"unexpected xtest reference in {csv_path}: {row['name']}")
        values = literal_assignments((suites / "v2" / case).read_text(encoding="utf-8"))
        if values["case_name"] != row["name"] or values["work_root"] != "MoonEP":
            raise ValueError(f"case identity or work root mismatch: {case}")
        command = values["command"]
        argv = shlex.split(command)
        processes = (int(inline_option_value(argv, "--nproc_per_node"))
                     if argv[0] == "torchrun" else values["num_pernode"])
        cases.append({"id": row["case ID"], "name": row["name"], "nodes": nodes,
                      "processes_per_node": processes, "check": "exit_code", "cmd": command,
                      "source_case": case.as_posix()})
    return {"schema_version": 1, "family": plan,
            "provenance": {"source_revision": revision, "source_csv": csv_path.as_posix(),
                           "source_case_count": count},
            "explicit_cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suites", type=Path)
    args = parser.parse_args()
    git = ["git", "-C", str(args.suites)]
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        parser.error("source test suites checkout must be clean")
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    for plan in PLANS:
        write_json(ROOT / "test_lists" / f"{plan}.json", export(args.suites, revision, plan))
        load_plan(plan)


if __name__ == "__main__":
    main()
