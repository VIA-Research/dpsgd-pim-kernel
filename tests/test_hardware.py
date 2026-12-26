#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Small inputs here test boundaries, not performance. All tasklets = 16."""
import argparse
import array
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, OMP_WAIT_POLICY="PASSIVE", OMP_PROC_BIND="false")
HOST = Path(os.environ.get("DPSGD_TEST_HOST", ROOT / "bin/dpsgd_host")).resolve()
RESULTS = []


def output_hash(values):
    result = 14695981039346656037
    for value in values:
        result = ((result ^ (value & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{result:016x}"


def run_case(backend, name, args, *, expected=None, error=None, variant=None, warmup=0, reps=1):
    cmd = [str(HOST), "--backend", backend, "--warmup", str(warmup), "--reps", str(reps),
           "--cpu-threads", "2", *map(str, args)]
    if variant:
        cmd.extend(["--variant", variant])
    proc = subprocess.run(cmd, text=True, capture_output=True, env=ENV, timeout=180)
    record = {"name": name, "command": cmd, "returncode": proc.returncode}
    if error:
        assert proc.returncode != 0, (name, "configuration should have been rejected")
        assert error in proc.stderr, (name, proc.stderr)
        assert "DEVICE " not in proc.stdout, (name, "invalid input must be rejected before DPU launch")
        record["rejection"] = proc.stderr.strip()
    else:
        assert proc.returncode == 0, (name, proc.stdout, proc.stderr)
        assert "PASS:" in proc.stdout, (name, proc.stdout)
        samples = [json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("SAMPLE ")]
        variants = {variant} if variant else {"cpu_1", "cpu_parallel", "unfused", "fused"}
        assert len(samples) == reps * len(variants) and all(s["correct"] for s in samples)
        for rep in range(reps):
            assert {s["variant"] for s in samples if s["rep"] == rep} == variants
        assert ("SPEEDUP " in proc.stdout) == (variant is None)
        if variant:
            assert all(s["gemv_ms"] == s["elementwise_ms"] == 0 for s in samples)
            assert f"MEAN {variant} " in proc.stdout and "intermediate checks passed" in proc.stdout
        validation = next(json.loads(line[11:]) for line in proc.stdout.splitlines() if line.startswith("VALIDATION "))
        if variant == "mul8":
            assert -128 <= validation["q_g_min"] <= validation["q_g_max"] <= 127
            assert 0 <= validation["q_r_min"] <= validation["q_r_max"] <= 255
        if expected is not None:
            assert validation["reference_hash"] == output_hash(expected), (name, validation, expected)
        record["validation"] = validation
        record["device"] = next(json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("DEVICE "))
    record["passed"] = True
    RESULTS.append(record)
    print(f"PASS {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["hw", "simulator"], default="hw")
    backend = parser.parse_args().backend
    partition_dpus = 512 if backend == "hw" else 7

    def run(name, args, **kwargs):
        run_case(backend, name, args, **kwargs)

    for name, p, b, dpus in [
        ("one-row-one-element", 1, 1, 1),
        ("odd-row-and-batch", 35, 3, 1),
        ("below-DMA-block", 73, 255, 3),
        ("exact-DMA-block", 73, 256, 3),
        ("above-DMA-block", 1031, 257, 3),
        ("multiple-blocks-odd-tail", 1003, 4097, 7),
        (f"{partition_dpus}-DPUs-with-empty-partitions", 17 if backend == "hw" else 3, 31, partition_dpus),
        (f"{partition_dpus}-DPUs-uneven-odd-partitions", 17003 if backend == "hw" else 71, 513, partition_dpus),
    ]:
        run(name, ["-p", p, "-b", b, "-d", dpus])
    run("cached-empty-partitions", ["-p", 3, "-b", 1, "-d", partition_dpus], variant="cached")
    run("cached-partial-block", ["-p", 1031, "-b", 257, "-d", 3, "--clip", 1],
        variant="cached", warmup=1, reps=2)
    run("cached-padded-limit", ["-p", 35, "-b", 4095, "-d", 2], variant="cached")
    run("reject-cached-above-limit", ["-p", 1, "-b", 4097, "-d", 1],
        variant="cached", error="cached requires padded batch <= 4096")
    run("mul8-empty-partitions", ["-p", 3, "-b", 1, "-d", partition_dpus, "--f", 7],
        variant="mul8")
    run("mul8-partial-block", ["-p", 1031, "-b", 257, "-d", 3, "--clip", 1],
        variant="mul8", warmup=1, reps=2)
    run("mul8-cache-limit", ["-p", 35, "-b", 4096, "-d", 2, "--f", 7], variant="mul8")
    run("reject-mul8-above-limit", ["-p", 1, "-b", 4097, "-d", 1],
        variant="mul8", error="mul8 requires padded batch <= 4096")
    run("reject-unknown-variant", ["-p", 1, "-b", 1, "-d", 1],
        variant="invalid", error="unknown variant")
    run("zero-norm-and-zero-noise", ["-p", 67, "-b", 7, "-d", 3, "--gradient-max", 0, "--sigma", 0], expected=[0] * 67)
    run("F-zero-Finv-zero", ["-p", 17, "-b", 1, "-d", 3, "--f", 0, "--f-inv", 0, "--gradient-max", 2, "--sigma", 0])
    run("alternate-scales", ["-p", 71, "-b", 19, "-d", 3, "--f", 12, "--f-inv", 12, "--sigma", .1])
    with tempfile.TemporaryDirectory(prefix="dpsgd-test-") as tmp:
        tmp = Path(tmp)

        def fixtures(g, r):
            gp, rp = tmp / "g.bin", tmp / "r.bin"
            gp.write_bytes(array.array("d", g).tobytes())
            rp.write_bytes(array.array("d", r).tobytes())
            return ["--gradients", gp, "--clipping", rp]

        # Exercise the eight-column loop and the 256-column DMA boundary.
        # Odd batches add one zero column, leaving tails of 0, 2, 4 or 6.
        # At F=7 the first and last real columns contribute 48 and 96.
        for batch in (7, 8, 9, 255, 256, 257, 259, 261):
            row = [.75] + [0] * (batch - 2) + [.75]
            paths = fixtures(row + [-g for g in row], [.5] * (batch - 1) + [1])
            expected = (144 + batch // 2) // batch
            run(f"mul8-unroll-B{batch}", ["-p", 2, "-b", batch, "-d", 1,
                "--f", 7, "--sigma", 0, *paths], variant="mul8", expected=[expected, -expected])

        # Each row selects one 256-element coefficient block. With F=8 and
        # B=4096 the exact output is the signed one-based block number.
        gradients, expected = [], []
        for row in range(33):
            block, sign = row % 16, (-1 if row % 2 else 1)
            gradients.extend(sign if j // 256 == block else 0 for j in range(4096))
            expected.append(sign * (block + 1))
        paths = fixtures(gradients, [(j // 256 + 1) / 16 for j in range(4096)])
        args = ["-p", 33, "-b", 4096, "-d", 1, "--sigma", 0, *paths]
        run("streaming-distinct-blocks", args, expected=expected)
        run("cached-distinct-blocks", args, expected=expected, variant="cached")

        # F=8. A coefficient of 255/256 exercises the unsigned high bit.
        # The first row rounds -127.5 to -128 before division by two.
        paths = fixtures([-.5, 0, 127/256, 0, 1/256, 0, -1/256, 0, 0, -.5], [255/256, 0])
        args = ["-p", 5, "-b", 2, "-d", 2, "--sigma", 0, *paths]
        for variant in ("cached", "mul8"):
            run(f"{variant}-byte-boundaries", args, variant=variant, expected=[-64, 64, 1, -1, 0])

        # Only the last real value in the last partition is out of range.
        # Check the rounded operands even when the product would be zero.
        for name, value, bounds in [("low", -128.5/256, "[-129,0]"), ("high", 127.5/256, "[0,128]")]:
            paths = fixtures([0] * 8 + [value], [.5, .5, 0])
            run(f"reject-mul8-gradient-{name}", ["-p", 3, "-b", 3, "-d", 2, *paths],
                variant="mul8", error=f"q_G={bounds} q_r=[0,128]")
        paths = fixtures([0] * 8 + [.375], [.5, .5, 1])
        args = ["-p", 3, "-b", 3, "-d", 2, "--sigma", 0, *paths]
        run("reject-mul8-coefficient-256", args, variant="mul8", error="q_r=[128,256]")
        run("cached-coefficient-256", args, variant="cached", expected=[0, 0, 32])
        paths = fixtures([3/256], [255/256])
        run("reject-mul8-reciprocal-overflow", ["-p", 1, "-b", 1, "-d", 1, "--sigma", 0,
            "--f-inv", 30, *paths], variant="mul8", error="reciprocal multiplication overflow")

        paths = fixtures([.5, 0, -.5, 0, 1.5, 0, -1.5, 0, 0, 0], [.5, .5])
        run("both-rescaling-ties-positive-negative", ["-p", 5, "-b", 2, "-d", 3, "--f", 1, "--sigma", 0, *paths], expected=[1, -1, 1, -1, 0])
        paths = fixtures([-32768, 32767, 0], [1])
        run("INT32-MIN-reciprocal-product", ["-p", 3, "-b", 1, "-d", 3, "--f", 0, "--sigma", 0, *paths], expected=[-32768, 32767, 0])
        paths = fixtures([.5, -.5, 1.5, -1.5], [1])
        run("input-quantization-ties", ["-p", 4, "-b", 1, "-d", 1, "--f", 0, "--sigma", 0, *paths], expected=[1, -1, 2, -2])
        below_half = float.fromhex("0x1.fffffffffffffp-2")
        paths = fixtures([below_half, -below_half, .5, -.5], [1])
        run("input-quantization-just-below-ties", ["-p", 4, "-b", 1, "-d", 1, "--f", 0, "--sigma", 0, *paths], expected=[0, 0, 1, -1])
        paths = fixtures([2**-30, -2**-30, 0], [.5])
        run("maximum-F-ties", ["-p", 3, "-b", 1, "-d", 1, "--f", 30, "--f-inv", 0, "--sigma", 0, *paths], expected=[1, -1, 0])
        paths = fixtures([1, -1, 0], [1])
        run("maximum-Finv", ["-p", 3, "-b", 1, "-d", 1, "--f", 0, "--f-inv", 30, "--sigma", 0, *paths], expected=[1, -1, 0])
        paths = fixtures([-2147483647], [1])
        run("reject-noise-addition-overflow", ["-p", 1, "-b", 1, "-d", 1, "--f", 0, "--f-inv", 0, "--clip", 1024, "--sigma", 1, *paths], error="noise addition overflow")
        paths = fixtures([32768, 0], [1])
        run("reject-reciprocal-overflow", ["-p", 2, "-b", 1, "-d", 1, "--f", 0, "--sigma", 0, *paths], error="reciprocal multiplication overflow")
        paths = fixtures([50000], [1])
        run("reject-product-overflow", ["-p", 1, "-b", 1, "-d", 1, "--f", 8, "--sigma", 0, *paths], error="GEMV product overflow")
        paths = fixtures([20000000] * 128, [1] * 128)
        run("reject-accumulation-overflow", ["-p", 1, "-b", 128, "-d", 1, "--f", 0, "--f-inv", 8, "--sigma", 0, *paths], error="absolute-sum bound")
        paths = fixtures([1e100], [1])
        run("reject-input-quantization-overflow", ["-p", 1, "-b", 1, "-d", 1, *paths], error="cannot be represented")
        paths = fixtures([0], [float("nan")])
        run("reject-invalid-clipping-factor", ["-p", 1, "-b", 1, "-d", 1, *paths], error="must be finite and in [0,1]")
    run("reject-zero-reciprocal", ["-p", 1, "-b", 257, "-d", 1, "--f-inv", 0], error="quantized reciprocal")
    run("reject-MRAM-overflow", ["-p", 1000000, "-b", 1000000, "-d", 1], error="MRAM limit")
    run("reject-layout-integer-overflow", ["-p", 2147483647, "-b", 2147483647, "-d", 1], error="MRAM limit")
    run("reject-zero-batch", ["-b", 0], error="must be in")
    run("reject-noise-overflow", ["-p", 17, "-b", 1, "-d", 1, "--sigma", 1e20], error="cannot be represented")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    filename = "correctness.json" if backend == "hw" else "correctness_simulator.json"
    (out / filename).write_text(json.dumps(RESULTS, indent=2) + "\n")
    print(f"PASS: {len(RESULTS)} {backend} and input-validation cases. DPU runs use 16 tasklets.")


if __name__ == "__main__":
    main()
