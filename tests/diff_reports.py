#!/usr/bin/env python3
"""Diff two run_all_tests.py --json reports, case by case.

Comparing the summary counts alone is not enough: a case that silently stops
being collected, or one that flips from PASSED to SKIPPED, keeps the totals
looking healthy. This compares the per-case status sets.

Usage:
    python tests/diff_reports.py before.json after.json

Exit code is 0 only when the two reports describe exactly the same cases with
exactly the same statuses.
"""

import json
import sys

base = json.load(open(sys.argv[1]))
new = json.load(open(sys.argv[2]))


def flat(d):
    out = {}
    for f in d["files"]:
        out.update(f["cases"])
    return out


b, n = flat(base), flat(new)
print("baseline cases: %d   new cases: %d" % (len(b), len(n)))

only_b = sorted(set(b) - set(n))
only_n = sorted(set(n) - set(b))
changed = sorted(k for k in (set(b) & set(n)) if b[k] != n[k])

print("missing in new : %d" % len(only_b))
for k in only_b:
    print("   - %s (%s)" % (k, b[k]))
print("new-only       : %d" % len(only_n))
for k in only_n:
    print("   + %s (%s)" % (k, n[k]))
print("status changed : %d" % len(changed))
for k in changed:
    print("   ~ %s: %s -> %s" % (k, b[k], n[k]))

print()
print("baseline totals:", base["totals"])
print("new totals     :", new["totals"])
print()
clean = not (only_b or only_n or changed)
print("VERDICT:", "IDENTICAL - no regression" if clean else "DIFFERENCES FOUND")
print()
bt = {f["file"]: f["seconds"] for f in base["files"]}
print("per-file wall time (baseline -> new):")
for f in new["files"]:
    o = bt.get(f["file"], 0.0)
    print("  %-22s %6.1fs -> %6.1fs" % (f["file"], o, f["seconds"]))
sys.exit(0 if clean else 1)
