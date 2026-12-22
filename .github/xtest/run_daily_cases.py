#!/usr/bin/env python3
"""Run and reconcile the explicit, PCCL-style MoonEP hardware case lists."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

from run_moonep_cases import DAILY_ENV, sha256_file, terminate_process, write_json

ROOT = Path(__file__).resolve().parent
PLANS = {
    "m890p-single": ("perf_890P_SHM_single_node", 1, 8, 2),
    "m890p-nodes2": ("perf_890P_SHM_multi_nodes2", 2, 8, 1),
    "m890p-nodes4": ("perf_890P_SHM_multi_nodes4", 4, 8, 1),
    "m890p-nodes8": ("perf_890P_SHM_multi_nodes8", 8, 8, 1),
    "oam810e-single": ("perf_810E_single_node", 1, 16, 3),
}
M890P = "board-type=ZW-M890P,nic-type=cx8"
OAM810E = "board-type=OAM-810E,nic-type=eic"


def command_argv(case, nodes, rank, master_addr):
    ep = nodes * case["processes_per_node"]
    replacements = {
        "--nnodes=${NNODES}": f"--nnodes={nodes}",
        "--node_rank=${NODE_RANK}": f"--node_rank={rank}",
        "--master_addr=${MASTER_ADDR}": f"--master_addr={master_addr}",
        "${EP_SIZE}": str(ep),
    }
    argv = [replacements.get(arg, arg) for arg in shlex.split(case["cmd"])]
    if any("${" in arg for arg in argv):
        raise ValueError(f"unresolved placeholder in {case['name']}")
    return argv


def load_plan(plan):
    prefix, nodes, cards, count = PLANS[plan]
    path = ROOT / "test_lists" / f"{plan}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["explicit_cases"]
    provenance = data["provenance"]
    if (data["schema_version"], data["family"], len(cases), provenance["source_case_count"],
            provenance["source_csv"]) != (1, plan, count, count, f"csv/perf/{prefix}_plan.csv"):
        raise ValueError(f"case list metadata/count mismatch for {plan}")
    if not re.fullmatch(r"[a-f0-9]{40}", provenance["source_revision"]):
        raise ValueError(f"invalid source revision for {plan}")
    for key in ("id", "name", "source_case"):
        if len({case[key] for case in cases}) != count or any(not case[key] for case in cases):
            raise ValueError(f"missing or duplicate case {key} for {plan}")
    for case in cases:
        if case["nodes"] != nodes or case["check"] != "exit_code":
            raise ValueError(f"invalid topology or check for {case['name']}")
        procs = case["processes_per_node"]
        argv = command_argv(case, nodes, nodes - 1, "worker-0.example")
        if not 1 <= procs <= cards:
            raise ValueError(f"invalid process count for {case['name']}")
        if argv == ["python", "tests/run_all_tests.py"] and nodes == 1 and procs == 8:
            continue
        if (argv[:1] != ["torchrun"] or argv.count("-m") != 1
                or argv[argv.index("-m") + 1] != "benchmarks.bench_comm"
                or [arg for arg in argv if arg.startswith("--nproc_per_node=")] != [f"--nproc_per_node={procs}"]
                or argv[argv.index("--ep") + 1] != str(nodes * procs)):
            raise ValueError(f"invalid benchmark command for {case['name']}")
        if nodes > 1 and not {f"--nnodes={nodes}", f"--node_rank={nodes - 1}",
                              "--master_addr=worker-0.example"}.issubset(argv):
            raise ValueError(f"missing distributed arguments for {case['name']}")
    return cases, sha256_file(path)


def matrix(profile):
    plans = PLANS if profile == "full" else (profile,)
    include = []
    for plan in plans:
        load_plan(plan)
        _, nodes, cards, _ = PLANS[plan]
        include.append({"plan": plan, "cluster_nodes": nodes if nodes > 1 else 0,
                        "cards": cards, "selector": OAM810E if plan.startswith("oam810e-") else M890P})
    return {"include": include}


def execute(plan, cases, identity, source, output, timeout):
    _, nodes, cards, _ = PLANS[plan]
    rank = int(os.environ["NODE_RANK"])
    if (int(os.environ["NNODES"]), int(os.environ["NPROC_PER_NODE"])) != (nodes, cards) or not 0 <= rank < nodes:
        raise ValueError(f"cluster allocation does not match {plan}")
    master = os.environ["MASTER_ADDR"]
    if nodes > 1 and (not master or master in {"localhost", "127.0.0.1"}):
        raise ValueError("distributed case requires a remote rendezvous address")
    rank_output = output / f"node-{rank}"
    rank_output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, **DAILY_ENV}
    results = []
    with tempfile.TemporaryDirectory(prefix="moonep-daily-") as workdir:
        # Copy (not symlink): run_all_tests resolves its repository root from __file__.
        # The checkout must not shadow the installed wheel during the test imports.
        for directory in ("benchmarks", "tests"):
            shutil.copytree(source / directory, Path(workdir) / directory)
        for index, case in enumerate(cases, 1):
            argv = command_argv(case, nodes, rank, master)
            log = f"case-{index}.log"
            print(f"[{rank}] {case['name']}: {shlex.join(argv)}", flush=True)
            started = time.monotonic()
            with (rank_output / log).open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(argv, cwd=workdir, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    terminate_process(process)
                    code = 124
                except BaseException:
                    terminate_process(process)
                    raise
            results.append({"id": case["id"], "argv": argv, "return_code": code, "log": log,
                            "duration_seconds": round(time.monotonic() - started, 3)})
            write_json(rank_output / "result.json", {"build": identity, "node_rank": rank, "cases": results})
            print(f"[{rank}] {case['name']} exited {code}", flush=True)
    return int(any(result["return_code"] != 0 for result in results))


def reconcile(plan, cases, identity, output):
    _, nodes, _, _ = PLANS[plan]
    expected = [case["id"] for case in cases]
    for rank in range(nodes):
        rank_output = output / f"node-{rank}"
        result = json.loads((rank_output / "result.json").read_text(encoding="utf-8"))
        if result["build"] != identity or result["node_rank"] != rank:
            raise ValueError(f"build identity or rank mismatch on node {rank}")
        rows = result["cases"]
        if [row["id"] for row in rows] != expected:
            raise ValueError(f"incomplete case list on node {rank}")
        for index, row in enumerate(rows, 1):
            if row["return_code"] != 0 or not (rank_output / f"case-{index}.log").is_file():
                raise ValueError(f"failed or missing case {row['id']} on node {rank}")
    print(f"{plan}: {len(cases)} case(s) passed on all {nodes} node(s)")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("matrix", "run", "reconcile"))
    parser.add_argument("selection", choices=("full", *PLANS))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case-timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.mode == "matrix":
        print(json.dumps(matrix(args.selection), separators=(",", ":")))
        return 0
    if args.selection == "full" or args.output is None or args.case_timeout < 1:
        parser.error("run/reconcile requires one plan, an output directory and a positive timeout")
    cases, digest = load_plan(args.selection)
    identity = {"plan": args.selection, "case_list_sha256": digest, **{
        key: os.environ[key] for key in ("MOONEP_REVISION", "BUILD_VERSION", "EXPECTED_WHEEL_SHA256")
    }}
    if args.mode == "reconcile":
        return reconcile(args.selection, cases, identity, args.output)
    if args.source is None:
        parser.error("run requires --source")
    return execute(args.selection, cases, identity, args.source, args.output, args.case_timeout)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, IndexError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
