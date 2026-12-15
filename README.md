# DP-SGD aggregation on UPMEM

This benchmark compares fused and unfused kernels for the aggregation
stage of differentially private stochastic gradient descent (DP-SGD) on UPMEM.
Both kernels aggregate clipped gradients, add CPU-generated Gaussian noise, and
average over the mini-batch. The host verifies both variants element by element
against an independent integer CPU reference.

## Build and run

Run these commands from the repository root. The build requires Linux, GNU Make,
GCC with OpenMP, and the [UPMEM SDK](https://github.com/CMU-SAFARI/UPMEM). The
benchmark and test scripts use Python 3.8 or later. After installing the SDK,
source its `upmem_env.sh` in the terminal where you build and run the code.

```bash
make all
./bin/dpsgd_host --backend simulator --dpus 1 --parameters 64 --batch 17 --warmup 0 --reps 1
```

For a hardware run, set `--dpus` to match the devices available to you and
choose dimensions that fit in each DPU's memory.

```bash
OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false ./bin/dpsgd_host \
    --parameters 1024 --batch 256 --dpus 1 \
    --f 8 --f-inv 16 --clip 16 --sigma 1 --gradient-max 0.25 \
    --cpu-threads 8 --warmup 1 --reps 5 --seed 1
```

The backend defaults explicitly to `hw`, and the program verifies the actual
allocated DPU count. `--backend simulator` is available for functional debugging;
simulator timings are not hardware performance results. The DPU ELF is resolved
relative to the host executable, so the executable can be launched from another
working directory. `--dpu-binary FILE` overrides that location.

`--help` lists all options. Defaults are P=65536, B=256, 512 DPUs, F=8,
F_inv=16, C=16, sigma=1, gradient magnitude 0.25, seed=1, CPU threads=8,
warmup=1, repetitions=5. P/B, scales, C/sigma, seed, participating DPUs, CPU
threads, and repetitions are runtime options. **Tasklets are fixed to 16** in
both builds, including correctness tests. `make BLOCK_SIZE=512` changes the DMA
block size; supported values are powers of two from 8 to 1024 bytes. Larger
blocks would require a different WRAM budget at 16 tasklets.

`OMP_WAIT_POLICY=PASSIVE` prevents idle OpenMP workers from spinning while SDK
host threads perform transfers. `OMP_PROC_BIND=false` leaves thread affinity to
the OS. The CPU implementation runs with one thread and with the configured
OpenMP thread count.

## Data and exact arithmetic

By default the host generates real gradients uniformly in
`[-gradient_max, gradient_max]` using a reproducible SplitMix64 stream and
computes global L2 clipping factors across all P parameters. Zero norms use
r=1. Alternatively:

```bash
./bin/dpsgd_host -p P -b B --gradients G.bin --clipping r.bin [other options]
```

`G.bin` contains exactly P*B native float64 values in `[P][B]` row-major order;
`r.bin` contains exactly B native float64 values in [0,1]. On Linux x86-64 these
are little-endian IEEE float64. If `--clipping` is omitted, the harness computes
it from the real input. Input files and clipping calculations are setup, outside
the timed region. Standard-library Python can create files with
`array.array('d', values).tofile(...)`; NumPy `astype('<f8').tofile(...)` works too.

Noise is generated on the CPU with Box-Muller, standard deviation `sigma*C`,
then quantized. It is never scaled by `sigma*C` again on PIM. All four measured
variants regenerate exactly the same noise from the same seed for controlled
comparison. The benchmark does not reuse noise for actual training steps.

Both PIM variants compute:

```text
S = 2^F; R = 2^F_inv; q_inv_B = round(R/B)
acc   = sum_b(q_G[p,b] * q_r[b])
s     = round_div(acc, S)
out[p]= round_div((s + q_z[p]) * q_inv_B, R)
```

All quantization and divisions round to nearest, with ties away from zero.
F and F_inv must be in [0,30], and q_inv_B must be positive. The DPU rounding
helper uses unsigned magnitude, shifts, and remainder tests; it handles
INT32_MIN without signed negation overflow or an overflowing `value + half`.
All DPU arithmetic values/products/accumulators are INT32; there is no INT64
accumulator or floating-point kernel. Unsigned 32-bit types are used for
addresses, loop bounds, and safe rounding bit manipulation.

Before DPU allocation/launch the host checks stored values, every product,
each row's `sum(abs(product)) <= INT32_MAX`, the noise addition, and reciprocal
multiplication using wide arithmetic. This conservative absolute-sum bound
also proves that different SIMD reduction orders on the CPU are safe. Invalid
configurations are rejected, never wrapped or saturated. Padding/size arithmetic
is checked before allocation; layouts must fit in 63 MiB per DPU, reserving
1 MiB for program use, and the actual loaded MRAM heap base is checked too.

## Two PIM implementations

One DPU ELF contains three dispatched kernels, following the PrIM VA dispatch
pattern. The host selects `DPU_KERNEL` while DPUs are stopped:

* **Unfused:** launch GEMV, wait; select and launch elementwise ADD+scaling.
  The INT32 `q_s` is written to MRAM by GEMV and read from there by the second
  kernel. It never travels to the CPU between launches. No ELF reload occurs
  at this boundary.
* **Fused:** one launch computes GEMV, applies exactly the same rescaling, then
  noise addition/averaging. `s` stays local; only the final result is written.

Both paths call one shared, explicitly non-inlined dot-product routine, so the
compiled GEMV loop is identical as well as the source. This controls for
caller-specific inlining/register allocation when comparing the fusion
boundary. They use the same scales, row partitioning,
data layout, and 16-tasklet configuration. For a row pair, tasklet `t` starts at
`2*t` and advances by 32 rows. Each owns a complete 8-byte output word so two
tasklets never write the same DMA word. Odd final rows and batch dimensions are
zero-padded; idle DPUs/tasklets are supported. The elementwise kernel follows
PrIM VA's block-cyclic streaming pattern with an adaptive, 8-byte-aligned
block capped by BLOCK_SIZE. For short local vectors, smaller blocks let more
tasklets participate.

Each DPU has this MRAM heap layout (all offsets/lengths in bytes):

| Region | Size |
|---|---:|
| q_G | rows_pad * batch_pad * 4 |
| q_r | batch_pad * 4 |
| q_z | rows_pad * 4 |
| q_s | rows_pad * 4 |
| q_out | rows_pad * 4 |

`rows_per_dpu = ceil(P / N)`, `rows_pad = align_up(rows_per_dpu, 2)`, and
`batch_pad = align_up(B, 2)`. Host packing includes actual allocated padding
between DPU partitions, unlike merely increasing a transfer length. Each DPU
receives its own rows/noise and the full clipping vector. No cross-DPU reduction
is required. The fused variant keeps the same layout but does not access q_s.

**All DPU globals are shared among that DPU's tasklets.** Arguments and the
kernel selector are read-only during a launch; the barrier is explicitly shared.
Each tasklet has local accumulator/result variables and independently allocated
WRAM DMA caches. Only tasklet 0 calls `mem_reset`, before an all-tasklet barrier.
No shared mutable gradient accumulator exists. Both kernels allocate two
BLOCK_SIZE caches per tasklet. With 1024-byte blocks and 16 tasklets, these
buffers occupy 32 KiB of WRAM, in addition to stack and runtime storage.

## Correctness and diagnostics

`make unit` runs the rounding tests with GCC and UBSan. `make test-sim` adds
functional tests with the SDK simulator. `make test` runs the hardware suite,
including two cases that require 512 DPUs. Every test uses 16 tasklets per DPU.

```bash
make unit
make test-sim
```

On a system with hardware access, run the full suite and the host sanitizer check.

```bash
make test
make sanitize
OMP_WAIT_POLICY=PASSIVE OMP_PROC_BIND=false ASAN_OPTIONS=detect_leaks=1 \
  LSAN_OPTIONS=suppressions="$PWD/tests/sdk_lsan.supp" \
  ./bin/dpsgd_host_sanitize -p 1031 -b 257 -d 3 -w 1 -e 1
```

The independent CPU reference multiplies/accumulates in INT64 and rounds using
signed division/remainder, separately from the PIM bit-based implementation.
Every warmup and measured run compares every valid output bit-for-bit against
this reference, for both CPU baselines and both PIM variants. Thus all four
outputs are also identical to one another. The host poisons both device output
and q_s before each PIM trial, then verifies:

* unfused q_s equals the wide CPU intermediate after both kernels complete;
* fused leaves every byte of the q_s region unchanged;
* output matches the reference, preventing a previous trial's result from
  silently satisfying correctness if a kernel fails to write.

Sentinel transfers, reference computation, range validation, and checking are
outside performance timing. q_s is read back only after the entire unfused
pipeline completes, solely for this extra correctness check.

The test suite covers odd and small dimensions, DMA tails,
uneven and empty partitions including 512 DPUs, zero norms/noise, alternate and
maximum scales, positive/negative ties at both rescaling stages, input
quantization ties, INT32_MIN reciprocal products, and rejection of invalid
values, accumulation/product/addition overflow, zero reciprocal, and excessive
MRAM layouts. The rounding unit test runs random cases and boundary cases with
UBSan. The test runner writes its results to the local `results/` directory.

`tests/sdk_lsan.supp` limits LeakSanitizer suppression to the UPMEM SDK's
`dpu_properties_create` and `dpu_properties_add` allocation paths.

## Benchmark tools

```bash
python3 scripts/run_experiments.py --parameters 1024 --batches 32 256 \
    --dpus 1 --out results/local-run
python3 scripts/plot_results.py results/local-run  # optional: matplotlib
```

The runner saves logs and summaries under `results/`, which Git ignores. Use
`--backend simulator` to exercise the runner without UPMEM hardware.

The benchmark uses a fixed mini-batch and a reproducible experimental noise
seed. A production privacy guarantee requires separate analysis of quantization,
finite-precision noise, sensitivity, overflow, and privacy accounting.

## License and attribution

Project code and documentation use the [MIT license](LICENSE). The host transfer
and build structure and the DPU streaming patterns were adapted from
[PrIM GEMV and VA](https://github.com/CMU-SAFARI/prim-benchmarks). The original
copyright notice and MIT terms are in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).
The UPMEM SDK is a separately installed dependency.

## Acknowledgement

This research is funded by the generous support from the following organization:

- Institute of Information & Communications Technology Planning & Evaluation(IITP) grant funded by the Korea government(MSIT) (No.RS-2024-00438851, (SW Starlab) High-performance Privacy-preserving Machine Learning System and System Software) and (No. RS-2024-00457882, National AI Research Lab Project)
