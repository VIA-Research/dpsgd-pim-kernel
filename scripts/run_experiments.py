#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run reproducible paired comparisons; keep raw output and every sample."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9), "Asia/Seoul")


def capture(command):
    return subprocess.run(command, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, default=163840)
    parser.add_argument("--batches", type=int, nargs="+", default=[32, 256, 4096])
    parser.add_argument("--dpus", type=int, default=512)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--backend", choices=["hw", "simulator"], default="hw",
                        help="use simulator for functional checks only")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "results" / f"benchmark_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", OMP_PROC_BIND="false")
    files = [p for folder in ("host", "dpu", "support") for p in (ROOT / folder).glob("*") if p.is_file()]
    files.append(ROOT / "Makefile")
    compiler_version = capture(["dpu-upmem-dpurte-clang", "--version"])
    metadata = {
        "started_kst": datetime.now(KST).isoformat(),
        "platform": platform.platform(), "cpu": capture(["lscpu"]),
        "gcc": capture(["gcc", "--version"]),
        "dpu_compiler": "\n".join(line for line in compiler_version.splitlines()
                                  if not line.startswith("InstalledDir:")),
        "environment": {k: env[k] for k in ["OMP_WAIT_POLICY", "OMP_PROC_BIND"]},
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "binary_sha256": {name: hashlib.sha256((ROOT / "bin" / name).read_bytes()).hexdigest() for name in ["dpsgd_host", "dpsgd_dpu"]},
        "runs": []}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for source in files:
        target = out / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in metadata["binary_sha256"]:
        target = out / "binary_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "bin" / name, target)
    print(f"Results: {out.resolve()}", flush=True)
    for b in args.batches:
        cmd = ["./bin/dpsgd_host", "-p", str(args.parameters), "-b", str(b),
               "-d", str(args.dpus), "--cpu-threads", str(args.cpu_threads),
               "-w", str(args.warmup), "-e", str(args.reps), "--seed", str(args.seed), "--backend", args.backend]
        prefix = f"p{args.parameters}_b{b}"
        result = {"command": cmd, "samples": []}
        with (out / f"{prefix}.log").open("w") as log:
            log.write("COMMAND " + json.dumps(cmd) + "\n")
            proc = subprocess.Popen(cmd, env=env, cwd=ROOT, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
                for tag in ["CONFIG", "VALIDATION", "DEVICE", "SAMPLE"]:
                    if line.startswith(tag + " "):
                        item = json.loads(line[len(tag) + 1:])
                        if tag == "SAMPLE":
                            result["samples"].append(item)
                        else:
                            result[tag.lower()] = item
                if line.startswith("PASS:"):
                    result["correctness"] = line.strip()
            result["returncode"] = proc.wait()
        (out / f"{prefix}.json").write_text(json.dumps(result, indent=2) + "\n")
        metadata["runs"].append(f"{prefix}.json")
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if result["returncode"] or "correctness" not in result:
            raise SystemExit(f"FAILED: {prefix}; see saved log")
        assert len(result["samples"]) == args.reps * 4
    subprocess.run([sys.executable, str(ROOT / "scripts/analyze.py"), str(out)], check=True)


if __name__ == "__main__":
    main()
