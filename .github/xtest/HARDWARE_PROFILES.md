# MoonEP Daily hardware profiles

**Actions → MoonEP Daily → Run workflow** runs all five plans (`full`) or
one selected topology. After merge to the default branch, the schedule runs
`full` every day at 19:00 Beijing time (11:00 UTC). Before this workflow reaches
the default branch, pushes
that change Daily files on `ci/moonep-hardware-*` branches trigger `full`.
The separate MoonEP Checkin workflow does not run for changes limited to Daily
files. Daily builds and smoke-tests its own SAIL wheel with the check-in recipe;
it neither invokes Checkin nor uses artifacts from a Checkin run.

| Profile | Nodes | PPUs per node | Cases |
| --- | ---: | ---: | ---: |
| `m890p-single` | 1 | 8 | 2 |
| `m890p-nodes2` | 2 | 8 | 1 |
| `m890p-nodes4` | 4 | 8 | 1 |
| `m890p-nodes8` | 8 | 8 | 1 |
| `oam810e-single` | 1 | 16 | 3 |

Multi-node 890P jobs require every node in one ICN rack (`rack_policy: same`);
if a rack lacks capacity, the job waits rather than spilling to another rack.
The 810E plan preserves the 16-rank benchmark, 8-rank benchmark and 8-rank
functional suite on one node.

## NAS output

All paths are under `/wl_nas/github/comm/<run_id>-<run_attempt>/` on the CPU
runner and `/mnt/wl_nas/github/comm/<run_id>-<run_attempt>/` in worker pods.
The runner uses its platform-provided `/wl_nas` mount and creates the attempt
folder before staging. `cluster-run` explicitly mounts only that attempt folder
read-write in each worker. The runner and workers check their mounts before use.

The layout within each attempt is unchanged:

- `cache/case-groups/<groups_sha256>/selection.json`: published atomically by
  `stage-selection` after building and smoke-testing the wheel, before allocating
  PPUs. The immutable manifest binds the source revision, wheel artifact ID and
  ordered case lists (including their SHA-256). Workers and reconciliation both
  verify the staged selection. The stage logs `groups_sha256`.
- `results/moonep-<plan>/node-<rank>/case-<index>.log`: separate raw log for every node and case.
- `results/moonep-<plan>/node-<rank>/result.json`: starts with an empty case list and uses
  atomic replacement after each case. Already recorded cases remain unchanged;
  the journal includes the source, wheel and case-list identities.
- `results/moonep-<plan>/node-0/case-<index>.csv`: one benchmark table for the entire EP group.
  `bench_comm` performs cross-rank reductions and only global rank 0 writes the CSV.
- `results/moonep-upload-ready/<plan>.json`: atomic, per-plan upload payload, published only
  after all expected nodes and case exit codes are verified. The metric names and
  two-decimal mean across benchmark rows follow `MoonEP_test_suites`. Do not average
  the global table again across nodes. Functional cases carry empty metrics and
  their log paths. The `log_files` and `benchmark_csv` paths in each payload
  are relative to `results/` (for example `moonep-m890p-single/node-0/case-1.csv`).

Use separate, non-nested roots for PCCL v2 NAS binding:

- Groups template: `{run_id}-{run_attempt}/cache/case-groups/{groups_sha256}`
- Results template: `{run_id}-{run_attempt}/results`

Downstream NAS readers need to use the new `github/comm` root for this workflow.
This layout applies to new attempts; it does not move historical output. Use
**Re-run all jobs** for a new attempt, so it builds and stages the new attempt's
selection before hardware jobs start.

Raw logs and upload-ready performance data are kept on NAS. This workflow does
not upload worker logs to GitHub or submit the payload directly to QG/ES.

## Refresh the case lists

Use a clean checkout of the desired `MoonEP_test_suites` revision. The exporter
reads the referenced Python files as syntax trees without importing them, and
copies the literal commands into PCCL-style `explicit_cases` lists. The 890P
lists (`M890P_cx8-*.json`) use `M890P_cx8` in their Case names and IDs. The
exporter reconstructs public Case identities from the platform and benchmark
parameters rather than publishing upstream platform labels or file paths.
Provenance records the source revision and each 1-based data row in the source
plan selected by the hardware profile. Hardware profile IDs and NAS payload
filenames are unchanged. GitHub does not fetch the test suite. Daily only adds
`--out` to the runtime benchmark invocation.

```bash
python3 -S -B .github/xtest/export_daily_cases.py /path/to/MoonEP_test_suites
python3 -S -B .github/xtest/run_daily_cases.py matrix full
python3 -S -B -m unittest discover -s .github/xtest -p test_daily_cases.py
```
