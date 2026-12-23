#!/usr/bin/env python3
"""Run and reconcile the explicit, PCCL-style MoonEP hardware case lists."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
from statistics import fmean
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
M890P_CASE_PLATFORM = "M890P_cx8"
# File stems are public names, separate from the stable workflow/NAS profile IDs.
PLANS = {
    "m890p-single": (f"{M890P_CASE_PLATFORM}-single", 1, 8, 2),
    "m890p-nodes2": (f"{M890P_CASE_PLATFORM}-nodes2", 2, 8, 1),
    "m890p-nodes4": (f"{M890P_CASE_PLATFORM}-nodes4", 4, 8, 1),
    "m890p-nodes8": (f"{M890P_CASE_PLATFORM}-nodes8", 8, 8, 1),
    "oam810e-single": ("oam810e-single", 1, 16, 3),
}
M890P = "board-type=ZW-M890P,nic-type=cx8"
OAM810E = "board-type=OAM-810E,nic-type=eic"
DAILY_ENV = {
    "NCCL_DEBUG_SUBSYS": "INIT,PROFILE",
    "NCCL_DEBUG": "TRACE",
    "NCCL_COMM_BLOCKING": "1",
    "PCCL_STATE_MONITOR_LEVEL": "2",
    "PCCL_STATE_MONITOR_TIMEOUT_MS": "300000",
    "PCCL_DEBUG_DUMP_DIR": "/ppusw/dump/ppu1.0/moonep/",
    "PPU_TEST_UPLOAD": "false",
}
# Map the benchmark CSV fields to the metric keys used by MoonEP_test_suites.
PERF_METRICS = {
    "plan_us": "planning_us",
    "d_fwd": "dispatch_fwd_us", "d_bwd": "dispatch_bwd_us",
    "e_fwd": "epilogue_fwd_us", "e_bwd": "epilogue_bwd_us",
    "cp_fwd": "combine_prologue_fwd_us", "cp_bwd": "combine_prologue_bwd_us",
    "c_fwd": "combine_fwd_us", "c_bwd": "combine_bwd_us",
    "pf": "prefetch_us", "gr": "grad_reduce_us",
    "DfGB/s": "dispatch_fwd_GBps", "DbGB/s": "dispatch_bwd_GBps",
    "CfGB/s": "combine_fwd_GBps", "CbGB/s": "combine_bwd_GBps",
    "EfTotGB": "epilogue_fwd_total_GBps", "EbTotGB": "epilogue_bwd_total_GBps",
    "CpFTot": "combine_prologue_fwd_total_GBps", "CpBTot": "combine_prologue_bwd_total_GBps",
    "PfGB/s": "prefetch_GBps", "GrGB/s": "grad_reduce_GBps",
}


def json_bytes(data, *, canonical=False):
    return (json.dumps(data, ensure_ascii=False, sort_keys=canonical, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_json(path, data):
    # One writer per node. Readers always see either the old prefix or the new one.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json_bytes(data))
            stream.close()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def selection(profile, artifact_id):
    if not re.fullmatch(r"[1-9][0-9]*", str(artifact_id)):
        raise ValueError("invalid wheel artifact ID")
    revision = os.environ["MOONEP_REVISION"]
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("invalid MoonEP source revision")
    plans = []
    for row in matrix(profile)["include"]:
        plan = row["plan"]
        cases, digest = load_plan(plan)
        plans.append({"plan": plan, "nodes": PLANS[plan][1], "cards": row["cards"],
                      "case_list_sha256": digest,
                      "cases": [{"id": case["id"], "name": case["name"],
                                 "processes_per_node": case["processes_per_node"],
                                 "benchmark": is_benchmark(case)} for case in cases]})
    return {"schema_version": 1, "repository": "t-head/moonep-for-sail", "source_revision": revision,
            "build_artifact_id": str(artifact_id), "profile": profile, "plans": plans}


def selection_digest(raw):
    # Match the PCCL case-group filename/length framing, with a single member.
    name = b"selection.json"
    return hashlib.sha256(len(name).to_bytes(4, "big") + name + len(raw).to_bytes(8, "big") + raw).hexdigest()


def verify_selection(path, raw):
    member = path / "selection.json"
    if (path.is_symlink() or not path.is_dir() or member.is_symlink() or not member.is_file()
            or member.stat().st_size != len(raw) or member.read_bytes() != raw):
        raise ValueError("staged MoonEP Case selection differs from the scheduled cases or build")


def stage_selection(profile, artifact_id, parent):
    parent.mkdir(parents=True, exist_ok=True)
    raw = json_bytes(selection(profile, artifact_id), canonical=True)
    digest = selection_digest(raw)
    output = parent / digest
    if not os.path.lexists(output):
        # Same filesystem as the destination, so no reader sees a half-written selection.
        with tempfile.TemporaryDirectory(prefix=".staging-", dir=parent) as name:
            staging = Path(name)
            member = staging / "selection.json"
            member.write_bytes(raw)
            member.chmod(0o644)
            staging.chmod(0o755)
            try:
                staging.rename(output)
            except OSError:
                if not os.path.lexists(output):
                    raise
    verify_selection(output, raw)
    return digest


def require_staged_plan(path, profile, artifact_id, plan):
    selected = selection(profile, artifact_id)
    raw = json_bytes(selected, canonical=True)
    if path.name != selection_digest(raw) or plan not in {row["plan"] for row in selected["plans"]}:
        raise ValueError("staged selection digest or scheduled plan differs")
    verify_selection(path, raw)


def terminate_process(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def is_benchmark(case):
    return shlex.split(case["cmd"])[0] == "torchrun"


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


def case_list_path(plan):
    return ROOT / "test_lists" / f"{PLANS[plan][0]}.json"


def load_plan(plan):
    _, nodes, cards, count = PLANS[plan]
    path = case_list_path(plan)
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["explicit_cases"]
    provenance = data["provenance"]
    if (data["schema_version"], data["family"], len(cases), provenance["source_case_count"]) != (1, plan, count, count):
        raise ValueError(f"case list metadata/count mismatch for {plan}")
    if not re.fullmatch(r"[a-f0-9]{40}", provenance["source_revision"]):
        raise ValueError(f"invalid source revision for {plan}")
    if any(type(case["source_row"]) is not int or case["source_row"] != row
           for row, case in enumerate(cases, start=1)):
        raise ValueError(f"invalid source row order for {plan}")
    for key in ("id", "name"):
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
    return cases, hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(profile):
    plans = PLANS if profile == "full" else (profile,)
    include = []
    for plan in plans:
        load_plan(plan)
        _, nodes, cards, _ = PLANS[plan]
        include.append({"plan": plan, "cluster_nodes": nodes if nodes > 1 else 0,
                        "cards": cards, "selector": OAM810E if plan.startswith("oam810e-") else M890P,
                        "rack_policy": "same" if nodes > 1 else ""})
    return {"include": include}


def execute(plan, cases, identity, source, output, timeout):
    _, nodes, cards, _ = PLANS[plan]
    rank = int(os.environ["NODE_RANK"])
    if (int(os.environ["NNODES"]), int(os.environ["NPROC_PER_NODE"])) != (nodes, cards) or not 0 <= rank < nodes:
        raise ValueError(f"cluster allocation does not match {plan}")
    master = os.environ["MASTER_ADDR"]
    if nodes > 1 and (not master or master in {"localhost", "127.0.0.1"}):
        raise ValueError("distributed case requires a remote rendezvous address")
    output = output.resolve()
    rank_output = output / f"node-{rank}"
    rank_output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, **DAILY_ENV}
    results = []
    journal = rank_output / "result.json"
    write_json(journal, {"build": identity, "node_rank": rank, "cases": results})
    with tempfile.TemporaryDirectory(prefix="moonep-daily-") as workdir:
        # Copy (not symlink): run_all_tests resolves its repository root from __file__.
        # The checkout must not shadow the installed wheel during the test imports.
        for directory in ("benchmarks", "tests"):
            shutil.copytree(source / directory, Path(workdir) / directory)
        for index, case in enumerate(cases, 1):
            argv = command_argv(case, nodes, rank, master)
            if is_benchmark(case):
                # bench_comm computes cross-rank values and writes its CSV only on global rank 0.
                argv.extend(["--out", str(output / "node-0" / f"case-{index}.csv")])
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
            write_json(journal, {"build": identity, "node_rank": rank, "cases": results})
            print(f"[{rank}] {case['name']} exited {code}", flush=True)
    return int(any(result["return_code"] != 0 for result in results))


def performance_metrics(path, total_ranks):
    values = {metric: [] for metric in PERF_METRICS}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not set(["ep", *PERF_METRICS.values()]).issubset(reader.fieldnames or ()):
            raise ValueError(f"missing benchmark CSV columns: {path}")
        for row in reader:
            if int(row["ep"]) != total_ranks:
                raise ValueError(f"benchmark CSV EP size does not match {total_ranks}: {path}")
            for metric, column in PERF_METRICS.items():
                value = float(row[column])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {column} in {path}")
                values[metric].append(value)
    if not values["plan_us"]:
        raise ValueError(f"no complete benchmark results in {path}")
    # Matches xtest's per-case mean across benchmark rows. Each row is already reduced
    # across all ranks by the benchmark; rank 0's table is not a rank-0-only measurement.
    return {metric: f"{fmean(rows):.2f}" for metric, rows in values.items()}


def reconcile(plan, cases, identity, output, summary=None):
    # References in the published JSON are relative to the NAS Results root,
    # not to the attempt root or to the upload-ready directory.
    if output.name != f"moonep-{plan}":
        raise ValueError(f"unexpected results directory for {plan}: {output}")
    plan_relpath = output.name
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
            if (type(row["return_code"]) is not int or row["return_code"] != 0
                    or row["log"] != f"case-{index}.log" or not (rank_output / row["log"]).is_file()):
                raise ValueError(f"failed or missing case {row['id']} on node {rank}")
    statistics = []
    for index, case in enumerate(cases, 1):
        total_ranks = nodes * case["processes_per_node"]
        csv_relpath = f"node-0/case-{index}.csv" if is_benchmark(case) else None
        metrics = performance_metrics(output / csv_relpath, total_ranks) if csv_relpath else {}
        statistics.append({
            "case_id": case["id"],
            "case_name": case["name"].removeprefix("test_ppu_"),
            "runtimeConfig": {"node_num": nodes, "ppu_num": total_ranks},
            "data": metrics,
            "metrics": metrics,
            "log_files": [f"{plan_relpath}/node-{rank}/case-{index}.log" for rank in range(nodes)],
            "benchmark_csv": f"{plan_relpath}/{csv_relpath}" if csv_relpath else None,
        })
    if summary is not None:
        write_json(summary, {"schema_version": 1, "status": "PASSED", "build": identity,
                             "result_statistics": statistics})
    print(f"{plan}: {len(cases)} case(s) passed on all {nodes} node(s)")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("matrix", "selection", "run", "reconcile"))
    parser.add_argument("selection", choices=("full", *PLANS))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path, help="write the NAS payload after reconciling every node")
    parser.add_argument("--stage-root", type=Path)
    parser.add_argument("--build-artifact-id")
    parser.add_argument("--selection-dir", type=Path)
    parser.add_argument("--hardware-profile", choices=("full", *PLANS))
    parser.add_argument("--case-timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.mode == "matrix":
        print(json.dumps(matrix(args.selection), separators=(",", ":")))
        return 0
    if args.mode == "selection":
        if args.stage_root is None or args.build_artifact_id is None:
            parser.error("selection requires --stage-root and --build-artifact-id")
        print(stage_selection(args.selection, args.build_artifact_id, args.stage_root))
        return 0
    if args.selection == "full" or args.output is None or args.case_timeout < 1:
        parser.error("run/reconcile requires one plan, an output directory and a positive timeout")
    if args.selection_dir is None or args.hardware_profile is None or args.build_artifact_id is None:
        parser.error("run/reconcile requires --selection-dir, --hardware-profile and --build-artifact-id")
    require_staged_plan(args.selection_dir, args.hardware_profile, args.build_artifact_id, args.selection)
    cases, digest = load_plan(args.selection)
    identity = {"plan": args.selection, "case_list_sha256": digest, **{
        key: os.environ[key] for key in ("MOONEP_REVISION", "BUILD_VERSION", "EXPECTED_WHEEL_SHA256")
    }}
    if args.mode == "reconcile":
        return reconcile(args.selection, cases, identity, args.output, args.summary)
    if args.source is None:
        parser.error("run requires --source")
    return execute(args.selection, cases, identity, args.source, args.output, args.case_timeout)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, IndexError, KeyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
