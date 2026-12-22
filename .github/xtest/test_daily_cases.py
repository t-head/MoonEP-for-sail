import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run_daily_cases import PLANS, command_argv, execute, load_plan, matrix, reconcile


class DailyCasesTest(unittest.TestCase):
    def test_full_and_individual_matrices(self):
        expected = [(0, 8, 2), (2, 8, 1), (4, 8, 1), (8, 8, 1), (0, 16, 3)]
        entries = matrix("full")["include"]
        self.assertEqual(list(PLANS), [entry["plan"] for entry in entries])
        for entry, (nodes, cards, count) in zip(entries, expected):
            plan = entry["plan"]
            self.assertEqual(matrix(plan), {"include": [entry]})
            self.assertEqual((entry["cluster_nodes"], entry["cards"]), (nodes, cards))
            self.assertEqual(len(load_plan(plan)[0]), count)
            self.assertIn("board-type=OAM-810E" if cards == 16 else "board-type=ZW-M890P", entry["selector"])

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

    def test_results_require_every_node_and_the_matching_build(self):
        plan = "m890p-nodes2"
        cases, digest = load_plan(plan)
        build = {"case_list_sha256": digest, "EXPECTED_WHEEL_SHA256": "wheel"}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            for directory in ("tests", "benchmarks"):
                (source / directory).mkdir(parents=True)
            output = Path(tmp) / "results"
            env = {"NNODES": "2", "NPROC_PER_NODE": "8", "MASTER_ADDR": "pod0.service"}
            with patch.dict(os.environ, env), patch("run_daily_cases.subprocess.Popen") as launch:
                launch.return_value.wait.return_value = 0
                with patch.dict(os.environ, NODE_RANK="0"):
                    self.assertEqual(execute(plan, cases, build, source, output, 1), 0)
                with self.assertRaises(FileNotFoundError):
                    reconcile(plan, cases, build, output)
                with patch.dict(os.environ, NODE_RANK="1"):
                    self.assertEqual(execute(plan, cases, build, source, output, 1), 0)
                self.assertEqual(reconcile(plan, cases, build, output), 0)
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
