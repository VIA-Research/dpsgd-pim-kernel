#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Optional standalone figures from summary.json (requires matplotlib)."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(sys.argv[1]).resolve()
    summary = json.loads((root / "summary.json").read_text())
    metadata = json.loads((root / "metadata.json").read_text())
    config = json.loads((root / metadata["runs"][0]).read_text())["config"]
    rows = summary["measurements"]
    batches = sorted({r["B"] for r in rows})
    variants = ["cpu_1", "cpu_parallel", "unfused", "fused"]
    labels = ["CPU 1 thread (SIMD)", f"CPU {config['cpu_threads']} threads (SIMD)", "PIM unfused", "PIM fused"]
    colors = ["#64748b", "#3b82f6", "#d97706", "#0f766e"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1))
    width = 0.19
    for ax, metric, title in zip(axes, ["execution", "total"],
                                 ["Execution: integer compute / PIM launches", "End-to-end: RNG through final output"]):
        for i, (variant, label, color) in enumerate(zip(variants, labels, colors)):
            selected = [next(r for r in rows if r["B"] == b and r["variant"] == variant) for b in batches]
            means = [r[f"{metric}_ms_mean"] for r in selected]
            errors = [r[f"{metric}_ms_stdev"] for r in selected]
            positions = [j + (i - 1.5) * width for j in range(len(batches))]
            ax.bar(positions, means, width, yerr=errors, capsize=2,
                   label=label, color=color, error_kw={"linewidth": 0.8})
        ax.set_xticks(range(len(batches)), [str(b) for b in batches])
        ax.set_xlabel("Batch size B")
        ax.set_ylabel("Time (ms, logarithmic scale)")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, .94))
    fig.suptitle(f"INT32 DP-SGD | P = {config['parameters']:,} | {config['dpus']} DPUs x {config['tasklets']} tasklets", y=1.0, fontsize=14)
    fig.text(.5, .025, f"Mean +/- sample standard deviation, {config['reps']} measured trials after warmup. PIM execution includes launch/synchronization.\n"
             "End-to-end includes fresh CPU RNG/quantization and all input/output transfers; excludes allocation, clipping and validation.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .12, 1, .84))
    for suffix in ["png", "svg"]:
        target = root / f"latency_comparison.{suffix}"
        fig.savefig(target, dpi=180, bbox_inches="tight")
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
