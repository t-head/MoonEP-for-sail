# MoonEP hardware profiles

Open **Actions → MoonEP Checkin → Run workflow** and choose a branch in this repository.
Ordinary pushes and `hardware_profile: checkin` keep the existing 890P single-node
check-in gate. Choose `full` to build and smoke-test the same SAIL wheel once, then
run all five JSON-backed hardware plans. You can also select a single plan to
validate one allocation without requesting the other four. Do not supply the
external-PR inputs with an extended profile.

| Profile | Nodes | PPUs per node | Cases |
| --- | ---: | ---: | ---: |
| `m890p-single` | 1 | 8 | 2 |
| `m890p-nodes2` | 2 | 8 | 1 |
| `m890p-nodes4` | 4 | 8 | 1 |
| `m890p-nodes8` | 8 | 8 | 1 |
| `oam810e-single` | 1 | 16 | 3 |

The 810E allocation runs the original 16-rank benchmark, 8-rank benchmark and
8-rank functional suite. Each worker verifies and installs the exact wheel from
the build job. The multi-node benchmarks launch `torchrun` on every node using the
node rank and rendezvous address from `cluster-run`. Each plan uploads its own
`moonep-<plan>-results` artifact with per-node logs, argv and exit codes. The job
fails if any expected result is missing, belongs to a different build, or failed.

## Refresh the case lists

Use a clean checkout of the desired `MoonEP_test_suites` revision. The exporter
reads the referenced Python files as syntax trees (no import or xtest execution)
and copies the literal `command` into each PCCL-style `explicit_cases` list.
Review the generated diff before committing. GitHub does not fetch the test suite.

```bash
python3 -S -B .github/xtest/export_daily_cases.py /path/to/MoonEP_test_suites
python3 -S -B .github/xtest/run_daily_cases.py matrix full
python3 -S -B -m unittest discover -s .github/xtest -p test_daily_cases.py
```
