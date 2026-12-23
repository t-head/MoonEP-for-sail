#!/usr/bin/env python3
"""Export PCCL-style explicit cases from a clean MoonEP_test_suites checkout."""
import argparse
import csv
from pathlib import Path
import re
import shlex
import subprocess

from run_daily_cases import M890P_CASE_PLATFORM, PLANS, case_list_path, load_plan, write_json
from run_moonep_cases import CSV_FIELDS, inline_option_value, literal_assignments, safe_relative_path


def source_plan_csv(suites, plan, topology):
    platform = r"M?890P(?:_[A-Za-z0-9]+)*" if plan.startswith("m890p-") else "810E"
    pattern = re.compile(rf"perf_{platform}_{topology}_plan\.csv")
    matches = [path for path in (suites / "csv/perf").glob("perf_*_plan.csv") if pattern.fullmatch(path.name)]
    if len(matches) != 1:
        raise ValueError(f"expected one upstream CSV for {plan}, found {len(matches)}")
    return matches[0]


def public_case_identity(plan, topology, row, argv):
    platform = M890P_CASE_PLATFORM if plan.startswith("m890p-") else "810E"
    case_key = row["case ID"].rsplit("-", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{16}", case_key):
        raise ValueError(f"invalid upstream case ID for {plan}")
    case_id = f"perf-perf_{platform}-{topology}-{case_key}"
    if argv == ["python", "tests/run_all_tests.py"]:
        return case_id, f"test_ppu_MoonEP_{platform}_fun_test"
    benchmark = re.fullmatch(
        r"test_ppu_benchcomm_[A-Za-z0-9_]+_"
        r"(experts[0-9]+_hiddensize[0-9]+_ranks[0-9]+_nodes[0-9]+_topk[0-9]+_ratio[0-9]+p[0-9]+(?:_sms[0-9]+)?)",
        row["name"],
    )
    if argv[:1] != ["torchrun"] or not benchmark:
        raise ValueError(f"unexpected benchmark naming or command for {plan}")
    return case_id, f"test_ppu_benchcomm_{platform}_{benchmark[1]}"


def export(suites, revision, plan):
    _, nodes, _, count = PLANS[plan]
    topology = "single_node" if nodes == 1 else f"multi_nodes{nodes}"
    csv_path = source_plan_csv(suites, plan, topology)
    prefix = csv_path.stem.removesuffix("_plan")
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"unexpected header in {csv_path}")
        rows = list(reader)
    if len(rows) != count:
        raise ValueError(f"{csv_path}: expected {count} cases, found {len(rows)}")
    cases = []
    for source_row, row in enumerate(rows, start=1):
        case = safe_relative_path(row["case path"])
        if (row["suite"] != f"{prefix}_suite" or row["cwd"] != "../MoonEP_test_suites/v2"
                or shlex.split(row["cmd"]) != ["xtest", "case", case.as_posix()]):
            raise ValueError(f"unexpected xtest reference in {csv_path}: {row['name']}")
        values = literal_assignments((suites / "v2" / case).read_text(encoding="utf-8"))
        if values["case_name"] != row["name"] or values["work_root"] != "MoonEP":
            raise ValueError(f"case identity or work root mismatch: {case}")
        command = values["command"]
        argv = shlex.split(command)
        case_id, name = public_case_identity(plan, topology, row, argv)
        processes = (int(inline_option_value(argv, "--nproc_per_node"))
                     if argv[0] == "torchrun" else values["num_pernode"])
        cases.append({"id": case_id, "name": name, "nodes": nodes,
                      "processes_per_node": processes, "check": "exit_code", "cmd": command,
                      "source_row": source_row})
    return {"schema_version": 1, "family": plan,
            "provenance": {"source_revision": revision, "source_case_count": count},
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
        write_json(case_list_path(plan), export(args.suites, revision, plan))
        load_plan(plan)


if __name__ == "__main__":
    main()
