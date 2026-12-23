/* SPDX-License-Identifier: MIT
 * Host allocation and rank-parallel transfer pattern adapted from PrIM
 * GEMV/VA. See THIRD_PARTY_LICENSES.txt.
 */
#define _POSIX_C_SOURCE 200809L
#include "host.h"

#include <dpu.h>
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *const names[VARIANTS] = {
    [CPU_SINGLE] = "cpu_1", [CPU_PARALLEL] = "cpu_parallel",
    [PIM_UNFUSED] = "unfused", [PIM_FUSED] = "fused",
    [PIM_CACHED] = "cached", [PIM_MUL8] = "mul8"
};
static const enum kernel_id fused_kernels[VARIANTS] = {
    [PIM_FUSED] = KERNEL_FUSED, [PIM_CACHED] = KERNEL_CACHED, [PIM_MUL8] = KERNEL_MUL8
};
static const int32_t sentinel = INT32_C(0x5a17b00b);

static void usage(const char *program)
{
    printf("Usage: %s [options]\n"
           "  -p, --parameters N    parameter rows P (default 65536)\n"
           "  -b, --batch N         batch size B (default 256)\n"
           "  -d, --dpus N          participating DPUs, 1..512 (default 512)\n"
           "      --f N             fixed-point fraction bits, 0..30 (default 8)\n"
           "      --f-inv N         reciprocal fraction bits, 0..30 (default 16)\n"
           "      --clip X          global L2 clipping threshold C (default 16)\n"
           "      --sigma X         Gaussian noise multiplier (default 1)\n"
           "      --gradient-max X  synthetic G is uniform [-X,X] (default .25)\n"
           "      --seed N          deterministic benchmark seed (default 1)\n"
           "      --cpu-threads N   parallel CPU baseline threads (default 8)\n"
           "  -w, --warmup N        warmup samples per variant (default 1)\n"
           "  -e, --reps N          measured samples per variant (default 5)\n"
           "      --gradients FILE  raw native float64 G[P][B], row-major\n"
           "      --clipping FILE   raw native float64 r[B]; otherwise compute on host\n"
           "      --dpu-binary FILE DPU ELF (default: next to host executable)\n"
           "      --backend NAME    hw (default) or simulator\n"
           "      --variant NAME    run only cached or mul8 (padded B <= %u)\n"
           "                        mul8 requires q_G in [-128,127] and q_r in [0,255]\n"
           "  -h, --help            show help\n"
           "Tasklets are fixed to 16. DMA block size is a Makefile option.\n",
           program, CACHE_LIMIT);
}

static uint64_t parse_uint(const char *s, uint64_t low, uint64_t high, const char *name)
{
    char *end;
    errno = 0;
    if (!*s || *s == '-') fail("invalid %s: %s", name, s);
    unsigned long long n = strtoull(s, &end, 10);
    if (errno || *end || n < low || n > high)
        fail("%s must be in [%" PRIu64 ",%" PRIu64 "]: %s", name, low, high, s);
    return n;
}

static double parse_real(const char *s, int strictly_positive, const char *name)
{
    char *end;
    errno = 0;
    double value = strtod(s, &end);
    if (!*s || *end || errno || !isfinite(value) || value < 0 || (strictly_positive && value == 0))
        fail("invalid nonnegative finite %s: %s", name, s);
    return value;
}

static config_t options(int argc, char **argv)
{
    config_t c = {.parameters = 65536, .batch = 256, .dpus = 512,
        .frac_bits = 8, .reciprocal_bits = 16, .warmup = 1, .reps = 5,
        .cpu_threads = 8, .seed = 1, .clip = 16, .sigma = 1,
        .gradient_max = .25, .backend = "hw"};
    enum { OPT_F = 256, OPT_FINV, OPT_CLIP, OPT_SIGMA, OPT_GMAX, OPT_SEED,
           OPT_THREADS, OPT_GRADIENTS, OPT_CLIPPING, OPT_BINARY, OPT_BACKEND, OPT_VARIANT };
    static const struct option opts[] = {
        {"parameters", required_argument, 0, 'p'}, {"batch", required_argument, 0, 'b'},
        {"dpus", required_argument, 0, 'd'}, {"warmup", required_argument, 0, 'w'},
        {"reps", required_argument, 0, 'e'}, {"help", no_argument, 0, 'h'},
        {"f", required_argument, 0, OPT_F}, {"f-inv", required_argument, 0, OPT_FINV},
        {"clip", required_argument, 0, OPT_CLIP}, {"sigma", required_argument, 0, OPT_SIGMA},
        {"gradient-max", required_argument, 0, OPT_GMAX}, {"seed", required_argument, 0, OPT_SEED},
        {"cpu-threads", required_argument, 0, OPT_THREADS},
        {"gradients", required_argument, 0, OPT_GRADIENTS},
        {"clipping", required_argument, 0, OPT_CLIPPING},
        {"dpu-binary", required_argument, 0, OPT_BINARY},
        {"variant", required_argument, 0, OPT_VARIANT},
        {"backend", required_argument, 0, OPT_BACKEND}, {0, 0, 0, 0}
    };
    int ch;
    while ((ch = getopt_long(argc, argv, "p:b:d:w:e:h", opts, NULL)) != -1) {
        switch (ch) {
        case 'p': c.parameters = parse_uint(optarg, 1, INT32_MAX, "P"); break;
        case 'b': c.batch = parse_uint(optarg, 1, INT32_MAX, "B"); break;
        case 'd': c.dpus = parse_uint(optarg, 1, 512, "DPUs"); break;
        case 'w': c.warmup = parse_uint(optarg, 0, 1000, "warmup"); break;
        case 'e': c.reps = parse_uint(optarg, 1, 10000, "repetitions"); break;
        case OPT_F: c.frac_bits = parse_uint(optarg, 0, 30, "F"); break;
        case OPT_FINV: c.reciprocal_bits = parse_uint(optarg, 0, 30, "F_inv"); break;
        case OPT_THREADS: c.cpu_threads = parse_uint(optarg, 1, 16, "CPU threads"); break;
        case OPT_SEED: c.seed = parse_uint(optarg, 0, UINT64_MAX, "seed"); break;
        case OPT_CLIP: c.clip = parse_real(optarg, 1, "C"); break;
        case OPT_SIGMA: c.sigma = parse_real(optarg, 0, "sigma"); break;
        case OPT_GMAX: c.gradient_max = parse_real(optarg, 0, "gradient magnitude"); break;
        case OPT_GRADIENTS: c.gradients_path = optarg; break;
        case OPT_CLIPPING: c.clipping_path = optarg; break;
        case OPT_BINARY: c.dpu_binary = optarg; break;
        case OPT_BACKEND: c.backend = optarg; break;
        case OPT_VARIANT:
            if (!strcmp(optarg, names[PIM_CACHED])) c.variant = PIM_CACHED;
            else if (!strcmp(optarg, names[PIM_MUL8])) c.variant = PIM_MUL8;
            else fail("unknown variant '%s' (expected cached or mul8)", optarg);
            break;
        case 'h': usage(argv[0]); exit(0);
        default: usage(argv[0]); exit(1);
        }
    }
    if (optind != argc) fail("unexpected positional argument: %s", argv[optind]);
    if (strcmp(c.backend, "hw") && strcmp(c.backend, "simulator"))
        fail("backend must be hw or simulator");
    if (c.variant != DEFAULT_COMPARISON && ((c.batch + 1u) & ~1u) > CACHE_LIMIT)
        fail("%s requires padded batch <= %u. Omit --variant for streaming.",
             names[c.variant], CACHE_LIMIT);
    if (!isfinite(c.clip * c.sigma)) fail("sigma*C must be finite");
    return c;
}

/* Each call prepares different host buffers but identical DPU offsets/size,
 * as in PrIM. Padding is zeroed and allocated, including for empty DPUs. */
static void vector_xfer(struct dpu_set_t set, int32_t *buffer, uint32_t rows_pad,
                        uint32_t offset, dpu_xfer_t direction)
{
    struct dpu_set_t dpu;
    uint32_t i;
    DPU_FOREACH(set, dpu, i)
        DPU_ASSERT(dpu_prepare_xfer(dpu, buffer + (size_t)i * rows_pad));
    DPU_ASSERT(dpu_push_xfer(set, direction, DPU_MRAM_HEAP_POINTER_NAME,
                             offset, (size_t)rows_pad * 4, DPU_XFER_DEFAULT));
}

static void transfer_inputs(struct dpu_set_t set, data_t *d)
{
    struct dpu_set_t dpu;
    uint32_t i;
    DPU_FOREACH(set, dpu, i)
        DPU_ASSERT(dpu_prepare_xfer(dpu, d->args + i));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, "DPU_INPUT_ARGUMENTS", 0,
                             sizeof(dpu_arguments_t), DPU_XFER_DEFAULT));
    size_t g_per_dpu = (size_t)d->rows_pad * d->batch_pad;
    DPU_FOREACH(set, dpu, i)
        DPU_ASSERT(dpu_prepare_xfer(dpu, d->q_g + i * g_per_dpu));
    DPU_ASSERT(dpu_push_xfer(set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0,
                             g_per_dpu * 4, DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_broadcast_to(set, DPU_MRAM_HEAP_POINTER_NAME, d->args[0].r_offset,
                                d->q_r, (size_t)d->batch_pad * 4, DPU_XFER_DEFAULT));
    vector_xfer(set, d->q_z, d->rows_pad, d->args[0].z_offset, DPU_XFER_TO_DPU);
}

static double select_kernel(struct dpu_set_t set, uint32_t kernel)
{
    double t = now_ms();
    DPU_ASSERT(dpu_broadcast_to(set, "DPU_KERNEL", 0, &kernel, sizeof(kernel), DPU_XFER_DEFAULT));
    return now_ms() - t;
}

static double launch(struct dpu_set_t set)
{
    double t = now_ms();
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    return now_ms() - t;
}

static void poison_pim(struct dpu_set_t set, data_t *d)
{
    for (size_t i = 0; i < d->vector_slots; ++i)
        d->intermediate[i] = sentinel;
    vector_xfer(set, d->intermediate, d->rows_pad, d->args[0].s_offset, DPU_XFER_TO_DPU);
    vector_xfer(set, d->intermediate, d->rows_pad, d->args[0].out_offset, DPU_XFER_TO_DPU);
}

static void verify_intermediate(struct dpu_set_t set, const config_t *c, data_t *d, enum variant v)
{
    /* AFTER both unfused launches; no intermediate round trip between them. */
    vector_xfer(set, d->intermediate, d->rows_pad, d->args[0].s_offset, DPU_XFER_FROM_DPU);
    if (v != PIM_UNFUSED) {
        for (size_t i = 0; i < d->vector_slots; ++i)
            if (d->intermediate[i] != sentinel)
                fail("%s kernel wrote to intermediate MRAM at slot %zu", names[v], i);
    } else {
        for (uint32_t p = 0; p < c->parameters; ++p)
            if (d->intermediate[row_slot(d, p)] != d->s_reference[p])
                fail("unfused intermediate mismatch at p=%u", p);
    }
}

static timing_t run_variant(struct dpu_set_t set, const config_t *c, data_t *d, enum variant v)
{
    timing_t m = {0};
    for (size_t i = 0; i < d->vector_slots; ++i) d->out[i] = sentinel;
    if (v >= PIM_UNFUSED) poison_pim(set, d);
    /* Direct wall-clock end-to-end boundary. Does not sum potentially
     * overlapping measurements. Allocation/load, clipping, validation and
     * sentinel instrumentation are deliberately outside this interval. */
    double begin = now_ms();
    data_prepare(c, d, &m);
    if (v <= CPU_PARALLEL) {
        double t = now_ms();
        cpu_compute(c, d, v == CPU_SINGLE ? 1 : c->cpu_threads);
        m.execution = now_ms() - t;
    } else {
        double t = now_ms();
        transfer_inputs(set, d);
        m.h2d = now_ms() - t;
        if (v == PIM_UNFUSED) {
            m.control += select_kernel(set, KERNEL_GEMV);
            m.gemv = launch(set);
            m.control += select_kernel(set, KERNEL_ELEMENTWISE);
            m.elementwise = launch(set);
            m.execution = m.gemv + m.elementwise;
        } else {
            m.control = select_kernel(set, fused_kernels[v]);
            m.execution = launch(set);
        }
        t = now_ms();
        vector_xfer(set, d->out, d->rows_pad, d->args[0].out_offset, DPU_XFER_FROM_DPU);
        m.d2h = now_ms() - t;
    }
    m.total = now_ms() - begin;
    check_output(c, d, names[v]);
    if (v >= PIM_UNFUSED) verify_intermediate(set, c, d, v);
    return m;
}

static void print_sample(unsigned rep, enum variant v, const timing_t *m)
{
    printf("SAMPLE {\"rep\":%u,\"variant\":\"%s\",\"rng_ms\":%.6f,"
           "\"quant_ms\":%.6f,\"h2d_ms\":%.6f,\"control_ms\":%.6f,"
           "\"gemv_ms\":%.6f,\"elementwise_ms\":%.6f,\"execution_ms\":%.6f,"
           "\"d2h_ms\":%.6f,\"total_ms\":%.6f,\"correct\":true}\n",
           rep, names[v], m->rng, m->quant, m->h2d, m->control, m->gemv,
           m->elementwise, m->execution, m->d2h, m->total);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    config_t c = options(argc, argv);
    char binary[PATH_MAX];
    if (!c.dpu_binary) {
        ssize_t n = readlink("/proc/self/exe", binary, sizeof(binary) - 1);
        if (n < 0 || (size_t)n >= sizeof(binary) - 1)
            fail("cannot resolve executable path; set --dpu-binary");
        binary[n] = 0;
        char *slash = strrchr(binary, '/');
        if (!slash || (size_t)(slash - binary) + sizeof("/dpsgd_dpu") > sizeof(binary))
            fail("DPU binary path too long");
        strcpy(slash, "/dpsgd_dpu");
        c.dpu_binary = binary;
    }
    omp_set_dynamic(0);
    data_t d;
    printf("Preparing P=%u B=%u, DPUs=%u, tasklets=16, F=%u F_inv=%u ...\n",
           c.parameters, c.batch, c.dpus, c.frac_bits, c.reciprocal_bits);
    data_create(&c, &d);
    data_validate(&c, &d);
    printf("CONFIG {\"parameters\":%u,\"batch\":%u,\"dpus\":%u,\"tasklets\":16,"
           "\"block_bytes\":%u,\"f\":%u,\"f_inv\":%u,\"q_inv_B\":%" PRId32 ","
           "\"clip\":%.17g,\"sigma\":%.17g,\"gradient_max\":%.17g,"
           "\"seed\":%" PRIu64 ",\"cpu_threads\":%u,\"warmup\":%u,\"reps\":%u,"
           "\"backend\":\"%s\",\"rows_per_dpu\":%u,\"rows_pad\":%u,\"batch_pad\":%u,"
           "\"mram_bytes_per_dpu\":%u,\"logical_saved_mram_bytes\":%" PRIu64 ","
           "\"gradient_file\":%s,\"clipping_file\":%s}\n",
           c.parameters, c.batch, c.dpus, BLOCK_SIZE, c.frac_bits, c.reciprocal_bits,
           d.reciprocal, c.clip, c.sigma, c.gradient_max, c.seed, c.cpu_threads,
           c.warmup, c.reps, c.backend, d.rows_per_dpu, d.rows_pad, d.batch_pad,
           d.mram_bytes, (uint64_t)c.parameters * 8,
           c.gradients_path ? "true" : "false", c.clipping_path ? "true" : "false");
    printf("VALIDATION {\"max_abs_sum\":%" PRId64 ",\"max_abs_noisy\":%" PRId64 ","
           "\"max_abs_reciprocal_product\":%" PRId64 ",\"q_g_min\":%" PRId32 ","
           "\"q_g_max\":%" PRId32 ",\"q_r_min\":%" PRId32 ","
           "\"q_r_max\":%" PRId32 ",\"zero_clipping_factors\":%u,\"nonzero_outputs\":%u,"
           "\"reference_hash\":\"%016" PRIx64 "\",\"creation_ms\":%.6f,\"validation_ms\":%.6f}\n",
           d.max_abs_sum, d.max_abs_noisy, d.max_abs_product, d.g_min, d.g_max, d.r_min, d.r_max,
           d.zero_factors, d.nonzero_outputs, d.reference_hash, d.creation_ms, d.validation_ms);

    struct dpu_set_t set;
    struct dpu_program_t *program;
    char profile[64];
    snprintf(profile, sizeof(profile), "backend=%s", c.backend);
    double allocation_start = now_ms();
    DPU_ASSERT(dpu_alloc(c.dpus, profile, &set));
    DPU_ASSERT(dpu_load(set, c.dpu_binary, &program));
    uint32_t allocated, ranks;
    DPU_ASSERT(dpu_get_nr_dpus(set, &allocated));
    DPU_ASSERT(dpu_get_nr_ranks(set, &ranks));
    if (allocated != c.dpus) fail("requested %u DPUs but allocated %u", c.dpus, allocated);
    struct dpu_symbol_t heap;
    DPU_ASSERT(dpu_get_symbol(program, DPU_MRAM_HEAP_POINTER_NAME, &heap));
    uint32_t heap_base = heap.address & UINT32_C(0x07ffffff);
    if ((uint64_t)heap_base + d.mram_bytes > 64u * 1024u * 1024u)
        fail("loaded program MRAM heap plus input layout exceeds 64 MiB");
    printf("DEVICE {\"allocated_dpus\":%u,\"ranks\":%u,\"heap_base\":%u,\"allocation_load_ms\":%.6f}\n",
           allocated, ranks, heap_base, now_ms() - allocation_start);

    enum variant active[] = {CPU_SINGLE, CPU_PARALLEL, PIM_UNFUSED, PIM_FUSED};
    unsigned count = sizeof(active) / sizeof(active[0]);
    if (c.variant != DEFAULT_COMPARISON) {
        active[0] = c.variant;
        count = 1;
    } else {
        /* Warm the OpenMP worker pool outside the CPU benchmark samples. */
        #pragma omp parallel num_threads(c.cpu_threads)
        {
            #pragma omp barrier
        }
    }
    double sum_exec[VARIANTS] = {0}, sum_total[VARIANTS] = {0};
    for (unsigned iteration = 0; iteration < c.warmup + c.reps; ++iteration) {
        /* Rotate the default comparison to avoid a fixed first/last timing bias. */
        for (unsigned j = 0; j < count; ++j) {
            enum variant v = active[(iteration + j) % count];
            timing_t m = run_variant(set, &c, &d, v);
            if (iteration >= c.warmup) {
                print_sample(iteration - c.warmup, v, &m);
                sum_exec[v] += m.execution;
                sum_total[v] += m.total;
            }
        }
        if (iteration < c.warmup)
            printf("Warmup %u/%u: %s and MRAM intermediate checks passed.\n",
                   iteration + 1, c.warmup,
                   c.variant == DEFAULT_COMPARISON ? "all four outputs" : names[c.variant]);
    }
    for (unsigned j = 0; j < count; ++j) {
        enum variant v = active[j];
        printf("MEAN %s execution_ms=%.6f total_ms=%.6f\n", names[v], sum_exec[v] / c.reps, sum_total[v] / c.reps);
    }
    if (c.variant != DEFAULT_COMPARISON) {
        printf("PASS: %s == wide_reference (all valid output elements, every run); intermediate checks passed.\n",
               names[c.variant]);
    } else {
        printf("SPEEDUP fusion_execution=%.6f fusion_total=%.6f cpu1_over_fused_execution=%.6f cpu_parallel_over_fused_execution=%.6f cpu1_over_fused_total=%.6f cpu_parallel_over_fused_total=%.6f\n",
               sum_exec[PIM_UNFUSED] / sum_exec[PIM_FUSED], sum_total[PIM_UNFUSED] / sum_total[PIM_FUSED],
               sum_exec[CPU_SINGLE] / sum_exec[PIM_FUSED], sum_exec[CPU_PARALLEL] / sum_exec[PIM_FUSED],
               sum_total[CPU_SINGLE] / sum_total[PIM_FUSED], sum_total[CPU_PARALLEL] / sum_total[PIM_FUSED]);
        puts("PASS: cpu_1 == cpu_parallel == unfused == fused == wide_reference (all valid output elements, every run); intermediate checks passed.");
    }
    DPU_ASSERT(dpu_free(set));
    data_free(&d);
    return 0;
}
