#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Summarize recorded measurements without hiding per-run variability."""
import csv
import json
from pathlib import Path
import statistics
import sys


def main():
    root = Path(sys.argv[1]).resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    records = []
    comparisons = []
    for filename in metadata["runs"]:
        run = json.loads((root / filename).read_text())
        assert run["returncode"] == 0 and run["correctness"]
        groups = {}
        for variant in ["cpu_1", "cpu_parallel", "unfused", "fused"]:
            samples = [s for s in run["samples"] if s["variant"] == variant]
            assert samples and all(s["correct"] for s in samples)
            row = {"P": run["config"]["parameters"], "B": run["config"]["batch"],
                   "variant": variant, "n": len(samples)}
            for key in samples[0]:
                if key.endswith("_ms"):
                    values = [s[key] for s in samples]
                    row[key + "_mean"] = statistics.mean(values)
                    row[key + "_median"] = statistics.median(values)
                    row[key + "_stdev"] = statistics.stdev(values) if len(values) > 1 else 0
                    row[key + "_min"] = min(values)
                    row[key + "_max"] = max(values)
            groups[variant] = row
            records.append(row)
        fused, unfused, cpu1, cpumt = [groups[k] for k in ["fused", "unfused", "cpu_1", "cpu_parallel"]]
        speedups = {"P": fused["P"], "B": fused["B"]}
        for metric in ["execution", "total"]:
            key = metric + "_ms_mean"
            speedups["fusion_" + metric] = unfused[key] / fused[key]
            speedups["cpu1_over_fused_" + metric] = cpu1[key] / fused[key]
            speedups["cpu_parallel_over_fused_" + metric] = cpumt[key] / fused[key]
        comparisons.append(speedups)
    for filename, rows in [("summary.csv", records), ("speedups.csv", comparisons)]:
        with (root / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "summary.json").write_text(json.dumps({"measurements": records, "speedups": comparisons}, indent=2) + "\n")
    print("\nMean timing summary (ms; execution includes synchronous launch overhead for PIM):")
    for r in records:
        print(f"P={r['P']} B={r['B']:4} {r['variant']:12} execution={r['execution_ms_mean']:10.3f} +/- {r['execution_ms_stdev']:.3f} total={r['total_ms_mean']:10.3f} +/- {r['total_ms_stdev']:.3f}")
    print("Speedups (>1 means fused is faster):")
    for row in comparisons:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
