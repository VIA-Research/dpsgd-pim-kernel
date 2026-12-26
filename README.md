# DP-SGD aggregation on UPMEM

This benchmark implements the aggregation stage of differentially private
stochastic gradient descent (DP-SGD) on UPMEM. The default comparison runs
two CPU baselines and the unfused and fused PIM kernels. Two optional kernels
share clipping coefficients across tasklets. All paths aggregate
clipped gradients, add CPU-generated Gaussian noise, and average over the
mini-batch. The host verifies each output against an independent integer
CPU reference.

## Build and run

Run these commands from the repository root. The build requires Linux, GNU Make,
GCC with OpenMP, and the [UPMEM SDK](https://github.com/CMU-SAFARI/UPMEM). The
benchmark and test scripts use Python 3.8 or later. After installing the SDK,
source its `upmem_env.sh` in the terminal where you build and run the code.

```bash
make all
./bin/dpsgd_host --backend simulator --dpus 1 --parameters 64 --batch 17 --warmup 0 --reps 1
```

Use `--variant cached` or `--variant mul8` to run one shared WRAM kernel with
CPU verification. Both require a padded batch size of at most 4,096.
The host checks the [operand ranges for mul8](#exact-byte-multiplication)
before allocating DPUs. Each run reports one sample per repetition and skips
comparison ratios. Omit the option for the default comparison.

```bash
./bin/dpsgd_host --backend simulator --variant cached --dpus 1 --parameters 64 --batch 257 --warmup 0 --reps 1
./bin/dpsgd_host --backend simulator --variant mul8 --dpus 1 --parameters 64 --batch 257 --clip 0.1 --warmup 0 --reps 1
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
the OS. The default comparison runs the CPU implementation with one thread
and with the configured OpenMP thread count.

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
then quantized. It is never scaled by `sigma*C` again on PIM. All measured
variants regenerate the same noise from the same seed for controlled
comparison. The benchmark does not reuse noise for actual training steps.

All PIM variants compute the same fixed-point aggregation.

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

## PIM implementations

One DPU ELF contains five kernel entry points, following the PrIM VA dispatch
pattern. The host selects `DPU_KERNEL` while DPUs are stopped.

* **Unfused** runs GEMV followed by elementwise addition and scaling.
  The INT32 `q_s` is written to MRAM by GEMV and read from there by the second
  kernel. It never travels to the CPU between launches. No ELF reload occurs
  at this boundary.
* **Fused** runs GEMV, rescaling, noise addition, and averaging in one launch.
  Each tasklet keeps `s` local and writes only the final result.
* **Cached** runs the same fused aggregation with a shared, read-only copy of
  the clipping coefficients in each DPU's WRAM. It uses the same INT32
  arithmetic, rounding rules, and MRAM layout.
* **Mul8** uses the same shared cache and a single DPU byte multiply for
  each eligible gradient and clipping coefficient pair.

### Exact byte multiplication

The host checks the quantized values of all real rows and columns during
validation. The `VALIDATION` record includes the minimum and maximum of
each operand. For `--variant mul8`, every value must satisfy both bounds.

| Operand | Inclusive range | DPU interpretation |
|---|---|---|
| Gradient `q_G` | −128 to 127 | Signed low byte |
| Clipping coefficient `q_r` | 0 to 255 | Unsigned low byte |

Within these bounds, [`mul_sl_ul`](dpu/mul8.h) computes the full product in
one instruction. The kernel keeps INT32 storage, transfers, accumulation,
noise addition and reciprocal multiplication. Both rounding steps and all
overflow checks remain unchanged.

The [`mul8` dot product](dpu/cached.h) processes eight columns per loop
iteration within each DMA block. Clang generates a separate loop for any
remaining columns. Blocks of 8 or 16 bytes hold fewer than eight INT32
elements, so those builds keep the scalar loop. Each tasklet rounds the
dot product only after accumulating the entire row.

The `--variant mul8` example above uses B=257. At the default block size,
the first DMA reads 256 columns. The second reads the last real column and
one zero column for alignment. Both fit in the remainder loop.

At F=8, a clipping coefficient of 1 quantizes to 256. In this case the host
rejects `mul8` and reports the observed ranges. Use `--variant cached` to
keep the same inputs and scale with full INT32 multiplication.

### Row assignment and memory layout

The two default PIM paths call one non-inlined dot-product routine, so the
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
is required. The fused, cached and mul8 kernels leave `q_s` untouched.

### Shared coefficient cache

**All DPU globals are shared among that DPU's tasklets.** On each `cached`
or `mul8` launch, tasklet 0 resets the heap and allocates one buffer of
`batch_pad * 4` bytes. The first barrier publishes its pointer to the other tasklets.
The [cooperative copy](dpu/cached.h) assigns disjoint DMA blocks to the
16 tasklets. Each block of `q_r` is read from MRAM once per DPU per launch.
All tasklets, including those without rows, reach a second barrier before
any tasklet uses the coefficients. The buffer stays read-only during the
dot products. Each tasklet has its own gradient buffer and accumulator.

At the default block size, either cached path uses up to 16 KiB for the
coefficient vector and 16 KiB for the 16 private gradient buffers. The
streaming kernels use two private blocks per tasklet, totaling 32 KiB.
These figures exclude stack and runtime storage.

## Correctness and diagnostics

`make unit` runs the rounding tests with GCC and UBSan. `make test-sim` adds
functional tests with the SDK simulator. `make test` runs the hardware suite,
including cases that require 512 DPUs. Both suites compare all 65,536
signed-byte × unsigned-byte products from a dedicated DPU test against CPU
multiplication. They also check range rejection and rounding in the full
aggregation kernel. Every DPU runs 16 tasklets.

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
Every warmup and measured run compares each valid output bit-for-bit against
this reference. The host fills both the device output and `q_s` with a sentinel
before each PIM trial and checks the following conditions.

* Unfused `q_s` equals the wide CPU intermediate after both kernels complete.
* Fused, cached and mul8 runs leave every byte of the `q_s` region unchanged.
* The output matches the reference for every valid element.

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

- Institute of Information & Communications Technology Planning & Evaluation(IITP) grant funded by the Korea government(MSIT) (No.RS-2024-00438851, (SW Starlab) High-performance Privacy-preserving Machine Learning System and System Software)
