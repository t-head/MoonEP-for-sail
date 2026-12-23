import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from export_daily_cases import export
from run_daily_cases import (
    PERF_METRICS, PLANS, case_list_path, command_argv, execute, load_plan, matrix, performance_metrics, reconcile,
    require_staged_plan, selection, stage_selection,
)
from run_moonep_cases import CSV_FIELDS


def write_benchmark_csv(path, ep, *values):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ep", *PERF_METRICS.values()])
        for value in values:
            writer.writerow([ep, *([value] * len(PERF_METRICS))])


class DailyCasesTest(unittest.TestCase):
    def test_results_tree_is_initialized_for_cross_uid_publication(self):
        workflow = (Path(__file__).resolve().parents[1] / "workflows" / "moonep-daily.yml").read_text(encoding="utf-8")
        stage = workflow.split("  stage-selection:\n", 1)[1].split("  daily-hardware:\n", 1)[0]
        self.assertIn("    defaults:\n      run:\n        shell: bash\n", stage)
        self.assertIn("Initialize cross-UID results directories", stage)
        self.assertIn('mkdir -p "$RUN_ROOT/results/moonep-upload-ready"', stage)
        self.assertIn('chmod 1777 "$RUN_ROOT" "$RUN_ROOT/results" "$RUN_ROOT/results/moonep-upload-ready"', stage)

    def test_daily_storage_uses_the_runner_mount_and_explicit_worker_attempt_mount(self):
        workflow = (Path(__file__).resolve().parents[1] / "workflows" / "moonep-daily.yml").read_text(encoding="utf-8")
        attempt = "${{ github.run_id }}-${{ github.run_attempt }}"
        runner = f"/wl_nas/github/comm/{attempt}"
        worker = f"/mnt/wl_nas/github/comm/{attempt}"
        stage, hardware = workflow.split("  daily-hardware:\n", 1)
        self.assertNotIn("/wl_nas/devops/", workflow)
        self.assertIn(f"STAGE_ROOT: {runner}/cache/case-groups", stage)
        self.assertIn(f"SELECTION_DIR: {runner}/cache/case-groups/", hardware)
        self.assertIn(f"RESULT_NAS_ROOT: {runner}/results/moonep-", hardware)
        self.assertIn(f"UPLOAD_NAS_ROOT: {runner}/results/moonep-upload-ready", hardware)
        self.assertLess(stage.index("mountpoint -q /wl_nas"), stage.index("Publish content-addressed case selection"))
        self.assertLess(hardware.index("mountpoint -q /wl_nas"), hardware.index("Run JSON hardware cases"))
        self.assertIn(f"{runner}:{worker}:rw", hardware)
        self.assertIn(f"run_root='{worker}'", hardware)
        self.assertLess(hardware.index('mountpoint -q "$run_root"'), hardware.index("setup_daily_worker.sh"))
        self.assertIn(f"--selection-dir '{worker}/cache/case-groups/", hardware)
        self.assertIn(f"--output '{worker}/results/moonep-", hardware)

    def test_checkouts_use_the_workflow_event_commit(self):
        workflow = (Path(__file__).resolve().parents[1] / "workflows" / "moonep-daily.yml").read_text(encoding="utf-8")
        checkouts = workflow.split("uses: actions/checkout@")[1:]
        self.assertTrue(checkouts)
        for checkout in checkouts:
            checkout = checkout.split("\n      - ", 1)[0]
            self.assertIn("          ref: ${{ github.sha }}\n", checkout)
            self.assertIn("          persist-credentials: false\n", checkout)
            self.assertNotIn("          repository:", checkout)
        self.assertNotIn("needs.prepare.outputs.source_sha", workflow)
        self.assertNotIn("needs.prepare.outputs.source_repository", workflow)

    def test_m890p_json_files_and_case_identities_use_the_public_platform(self):
        profiles = ("single", "nodes2", "nodes4", "nodes8")
        names = case_list_path("m890p-single").parent.glob("*.json")
        self.assertEqual({path.name for path in names},
                         {f"M890P_cx8-{profile}.json" for profile in profiles} | {"oam810e-single.json"})
        for profile in profiles:
            cases, _ = load_plan(f"m890p-{profile}")
            for case in cases:
                self.assertRegex(case["name"], r"^test_ppu_(?:benchcomm|MoonEP)_M890P_cx8_")
                self.assertTrue(case["id"].startswith("perf-perf_M890P_cx8-"))

    def test_export_uses_public_names_without_publishing_upstream_labels(self):
        plan = "m890p-nodes2"
        cases, _ = load_plan(plan)
        expected = cases[0]
        prefix = "perf_890P_INTERNAL_LABEL_multi_nodes2"
        name = expected["name"].replace("M890P_cx8", "INTERNAL_LABEL")
        case = "test/cases/INTERNAL_LABEL/benchmark.py"
        with tempfile.TemporaryDirectory() as tmp:
            suites = Path(tmp)
            csv_path = suites / "csv/perf" / f"{prefix}_plan.csv"
            csv_path.parent.mkdir(parents=True)
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerow({"case ID": expected["id"].replace("M890P_cx8", "INTERNAL_LABEL"),
                                 "name": name, "suite": f"{prefix}_suite", "case path": case,
                                 "cmd": f"xtest case {case}", "cwd": "../MoonEP_test_suites/v2"})
            source = suites / "v2" / case
            source.parent.mkdir(parents=True)
            source.write_text(f"case_name = {name!r}\nwork_root = 'MoonEP'\ncommand = {expected['cmd']!r}\n",
                              encoding="utf-8")
            result = export(suites, "a" * 40, plan)
            self.assertEqual(result["explicit_cases"], cases)
            self.assertNotIn("INTERNAL_LABEL", json.dumps(result))
            (csv_path.parent / "perf_M890P_cx8_multi_nodes2_plan.csv").touch()
            with self.assertRaisesRegex(ValueError, "expected one upstream CSV"):
                export(suites, "a" * 40, plan)

    def test_full_and_individual_matrices(self):
        expected = [(0, 8, 2), (2, 8, 1), (4, 8, 1), (8, 8, 1), (0, 16, 3)]
        entries = matrix("full")["include"]
        self.assertEqual(list(PLANS), [entry["plan"] for entry in entries])
        for entry, (nodes, cards, count) in zip(entries, expected):
            plan = entry["plan"]
            self.assertEqual(matrix(plan), {"include": [entry]})
            self.assertEqual((entry["cluster_nodes"], entry["cards"]), (nodes, cards))
            self.assertEqual(entry["rack_policy"], "same" if nodes > 1 else "")
            self.assertEqual(len(load_plan(plan)[0]), count)
            self.assertIn("board-type=OAM-810E" if cards == 16 else "board-type=ZW-M890P", entry["selector"])

    def test_incremental_selection_and_staging(self):
        with patch.dict(os.environ, MOONEP_REVISION="a" * 40):
            selected = selection("full", 123)
            self.assertEqual(len(selected["plans"]), 5)
            self.assertEqual(sum(len(plan["cases"]) for plan in selected["plans"]), 8)
            self.assertEqual(selection("full", 123), selected)
            for row in selected["plans"]:
                cases, case_digest = load_plan(row["plan"])
                self.assertEqual([item["id"] for item in row["cases"]], [case["id"] for case in cases])
                self.assertEqual(row["case_list_sha256"], case_digest)
            with tempfile.TemporaryDirectory() as tmp:
                parent = Path(tmp)
                digest = stage_selection("full", 123, parent)
                member = parent / digest / "selection.json"
                raw = member.read_bytes()
                framed = b"\0\0\0\x0e" + b"selection.json" + len(raw).to_bytes(8, "big") + raw
                self.assertEqual(hashlib.sha256(framed).hexdigest(), digest)
                self.assertEqual(stage_selection("full", 123, parent), digest)
                self.assertEqual(json.loads(raw), selected)
                require_staged_plan(member.parent, "full", 123, "m890p-nodes8")
                with self.assertRaisesRegex(ValueError, "digest or scheduled plan"):
                    require_staged_plan(member.parent, "full", 124, "m890p-nodes8")
                single = stage_selection("m890p-single", 123, parent)
                with self.assertRaisesRegex(ValueError, "digest or scheduled plan"):
                    require_staged_plan(parent / single, "m890p-single", 123, "m890p-nodes8")
                member.write_bytes(b"{}")
                with self.assertRaisesRegex(ValueError, "staged MoonEP Case selection differs"):
                    stage_selection("full", 123, parent)
                self.assertFalse(list(parent.glob(".staging-*")))

    def test_journal_is_an_immutable_growing_prefix(self):
        plan = "m890p-single"
        cases, digest = load_plan(plan)
        build = {"case_list_sha256": digest, "EXPECTED_WHEEL_SHA256": "wheel"}
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source", Path(tmp) / "results"
            for directory in ("tests", "benchmarks"):
                (source / directory).mkdir(parents=True)
            journal = output / "node-0" / "result.json"
            observed = []

            def wait(**kwargs):
                observed.append(json.loads(journal.read_bytes())["cases"])
                return 0

            with patch.dict(os.environ, NNODES="1", NPROC_PER_NODE="8", MASTER_ADDR="127.0.0.1", NODE_RANK="0"), \
                 patch("run_daily_cases.subprocess.Popen") as launch:
                launch.return_value.wait.side_effect = wait
                self.assertEqual(execute(plan, cases, build, source, output, 1), 0)
                final = json.loads(journal.read_bytes())
                self.assertEqual(final["build"], build)
                self.assertEqual(observed, [[], final["cases"][:1]])
                self.assertEqual([row["id"] for row in final["cases"]], [case["id"] for case in cases])
                before = journal.read_bytes()
                with self.assertRaises(FileExistsError):
                    execute(plan, cases, build, source, output, 1)
                self.assertEqual(journal.read_bytes(), before)
                self.assertFalse(list(journal.parent.glob(".result.json.*")))

    def test_distributed_argv_is_rendered_per_node(self):
        for nodes in (2, 4, 8):
            cases, _ = load_plan(f"m890p-nodes{nodes}")
            for rank in range(nodes):
                argv = command_argv(cases[0], nodes, rank, "pod0.service")
                self.assertIn(f"--nnodes={nodes}", argv)
                self.assertIn(f"--node_rank={rank}", argv)
                self.assertIn("--master_addr=pod0.service", argv)
                self.assertEqual(argv[argv.index("--ep") + 1], str(8 * nodes))

    def test_810e_keeps_original_rank_counts(self):
        cases, _ = load_plan("oam810e-single")
        self.assertEqual([case["processes_per_node"] for case in cases], [16, 8, 8])
        self.assertEqual(command_argv(cases[-1], 1, 0, "127.0.0.1"), ["python", "tests/run_all_tests.py"])

    def test_performance_csv_rejects_partial_invalid_or_wrong_ep_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "benchmark.csv"
            for ep, values in [(16, []), (16, [""]), (16, [float("nan")]), (16, [-1]), (8, [10])]:
                with self.subTest(ep=ep, values=values):
                    write_benchmark_csv(path, ep, *values)
                    with self.assertRaises(ValueError):
                        performance_metrics(path, 16)

    def test_results_require_every_node_and_the_matching_build(self):
        plan = "m890p-nodes2"
        cases, digest = load_plan(plan)
        build = {"case_list_sha256": digest, "EXPECTED_WHEEL_SHA256": "wheel"}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            for directory in ("tests", "benchmarks"):
                (source / directory).mkdir(parents=True)
            attempt = Path(tmp) / "123-1"
            results = attempt / "results"
            output = results / f"moonep-{plan}"
            summary = results / "moonep-upload-ready" / f"{plan}.json"
            summary.parent.mkdir(parents=True)
            with patch.dict(os.environ, MOONEP_REVISION="a" * 40):
                groups = attempt / "cache" / "case-groups"
                groups = groups / stage_selection(plan, 123, groups)
            self.assertTrue((groups / "selection.json").is_file())
            self.assertFalse(groups.is_relative_to(results))
            self.assertFalse(results.is_relative_to(groups))
            env = {"NNODES": "2", "NPROC_PER_NODE": "8", "MASTER_ADDR": "pod0.service"}
            with patch.dict(os.environ, env), patch("run_daily_cases.subprocess.Popen") as launch:
                launch.return_value.wait.return_value = 0
                with patch.dict(os.environ, NODE_RANK="0"):
                    self.assertEqual(execute(plan, cases, build, source, output, 1), 0)
                # A valid global CSV alone cannot publish while worker-1 is missing.
                write_benchmark_csv(output / "node-0" / "case-1.csv", 16, 10, 20)
                with self.assertRaises(FileNotFoundError):
                    reconcile(plan, cases, build, output, summary)
                self.assertFalse(summary.exists())
                with patch.dict(os.environ, NODE_RANK="1"):
                    self.assertEqual(execute(plan, cases, build, source, output, 1), 0)
                # Ignore a worker-local value: the one global CSV already includes all ranks.
                write_benchmark_csv(output / "node-1" / "case-1.csv", 16, 50)
                self.assertEqual(reconcile(plan, cases, build, output, summary), 0)
                stats = json.loads(summary.read_text(encoding="utf-8"))["result_statistics"][0]
                self.assertTrue(stats["case_name"].startswith("benchcomm_M890P_cx8_"))
                self.assertTrue(stats["case_id"].startswith("perf-perf_M890P_cx8-"))
                self.assertEqual(stats["data"], dict.fromkeys(PERF_METRICS, "15.00"))
                self.assertEqual(stats["runtimeConfig"], {"node_num": 2, "ppu_num": 16})
                refs = [*stats["log_files"], stats["benchmark_csv"]]
                self.assertEqual(refs, [f"moonep-{plan}/node-{i}/case-1.log" for i in (0, 1)]
                                 + [f"moonep-{plan}/node-0/case-1.csv"])
                self.assertTrue(all((results / ref).is_file() for ref in refs))
                self.assertTrue(all(not (attempt / ref).exists() for ref in refs))
                with self.assertRaisesRegex(ValueError, "unexpected results directory"):
                    reconcile(plan, cases, build, results, summary)
                with self.assertRaisesRegex(ValueError, "build identity"):
                    reconcile(plan, cases, {**build, "EXPECTED_WHEEL_SHA256": "other"}, output)
                result_file = output / "node-1" / "result.json"
                result = json.loads(result_file.read_text(encoding="utf-8"))
                result["cases"][0]["return_code"] = 1
                result_file.write_text(json.dumps(result), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "failed or missing case"):
                    reconcile(plan, cases, build, output)


if __name__ == "__main__":
    unittest.main()
