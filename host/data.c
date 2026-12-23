/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "host.h"
#include "fixed_point.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void fail(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    fputs("ERROR: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    exit(EXIT_FAILURE);
}

double now_ms(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        fail("clock_gettime: %s", strerror(errno));
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

void *checked_calloc(size_t count, size_t size)
{
    if (!count || !size || count > SIZE_MAX / size)
        fail("invalid/overflowing host allocation: %zu * %zu", count, size);
    void *p = calloc(count, size);
    if (!p)
        fail("cannot allocate %zu bytes", count * size);
    return p;
}

size_t row_slot(const data_t *d, uint32_t p)
{
    return (size_t)(p / d->rows_per_dpu) * d->rows_pad + p % d->rows_per_dpu;
}

/* SplitMix64: deterministic synthetic benchmark inputs, not a production
 * privacy RNG. Box-Muller noise is generated only on the host. */
static uint64_t random_u64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static double uniform(uint64_t *state)
{
    return (random_u64(state) >> 11) * 0x1.0p-53;
}

static void gaussian_noise(const config_t *c, data_t *d)
{
    uint64_t state = c->seed ^ UINT64_C(0xd1b54a32d192ed03);
    double stddev = c->sigma * c->clip;
    for (uint32_t p = 0; p < c->parameters; p += 2) {
        double radius = sqrt(-2.0 * log(1.0 - uniform(&state))) * stddev;
        double angle = 6.2831853071795864769 * uniform(&state);
        d->z[p] = radius * cos(angle);
        if (p + 1 < c->parameters)
            d->z[p + 1] = radius * sin(angle);
    }
}

static int32_t quantize_checked(double x, double scale, const char *name, size_t index)
{
    double q = round(x * scale); /* nearest, ties away from zero */
    if (!isfinite(q) || q < INT32_MIN || q > INT32_MAX)
        fail("%s[%zu] cannot be represented as INT32 at this scale", name, index);
    return (int32_t)q;
}

static inline int32_t quantize_prevalidated(double x, double scale)
{
    double scaled = x * scale;
    /* Adding 0.5 can round the floating-point predecessor of 0.5 up to
     * 1.0 before truncation. Handle the entire round-to-zero range first. */
    if (fabs(scaled) < 0.5)
        return 0;
    return (int32_t)(scaled + copysign(0.5, scaled));
}

static void load_doubles(const char *path, double *buffer, size_t count)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        fail("open %s: %s", path, strerror(errno));
    if (fread(buffer, sizeof(*buffer), count, f) != count || fgetc(f) != EOF || ferror(f))
        fail("%s must contain exactly %zu native float64 values", path, count);
    fclose(f);
}

void data_create(const config_t *c, data_t *d)
{
    double start = now_ms();
    memset(d, 0, sizeof(*d));
    /* Use wide host arithmetic before narrowing any layout calculation. */
    uint64_t local = ((uint64_t)c->parameters + c->dpus - 1) / c->dpus;
    uint64_t rows_pad = (local + 1) & ~UINT64_C(1);
    uint64_t batch_pad = ((uint64_t)c->batch + 1) & ~UINT64_C(1);
    const uint64_t mram_limit = 63u * 1024u * 1024u;
    if (rows_pad > mram_limit / 4 / batch_pad)
        fail("gradient matrix exceeds the 63 MiB per-DPU MRAM limit; increase DPUs or reduce P/B");
    uint64_t g_bytes = rows_pad * batch_pad * 4;
    uint64_t r_bytes = batch_pad * 4;
    uint64_t v_bytes = rows_pad * 4;
    uint64_t total = g_bytes + r_bytes + 3 * v_bytes;
    /* Reserve 1 MiB for any program/runtime MRAM allocation. The actual heap
     * base is additionally checked against the loaded ELF before transfers. */
    if (rows_pad > UINT32_MAX || batch_pad > UINT32_MAX || total > mram_limit)
        fail("MRAM layout requires %" PRIu64 " bytes per DPU (limit 63 MiB); increase DPUs or reduce P/B", total);
    d->rows_per_dpu = (uint32_t)local;
    d->rows_pad = (uint32_t)rows_pad;
    d->batch_pad = (uint32_t)batch_pad;
    d->mram_bytes = (uint32_t)total;
    d->vector_slots = (size_t)c->dpus * d->rows_pad;
    d->gradient_slots = d->vector_slots * d->batch_pad;
    uint64_t reciprocal = ((UINT64_C(1) << c->reciprocal_bits) + c->batch / 2) / c->batch;
    if (!reciprocal || reciprocal > INT32_MAX)
        fail("quantized reciprocal is zero or outside INT32; increase --f-inv or reduce --batch");
    d->reciprocal = (int32_t)reciprocal;
    size_t real_count = (size_t)c->parameters * c->batch;
    d->g = checked_calloc(real_count, sizeof(double));
    d->r = checked_calloc(c->batch, sizeof(double));
    d->z = checked_calloc(c->parameters, sizeof(double));
    d->q_g = checked_calloc(d->gradient_slots, sizeof(int32_t));
    d->q_r = checked_calloc(d->batch_pad, sizeof(int32_t));
    d->q_z = checked_calloc(d->vector_slots, sizeof(int32_t));
    d->out = checked_calloc(d->vector_slots, sizeof(int32_t));
    d->intermediate = checked_calloc(d->vector_slots, sizeof(int32_t));
    d->reference = checked_calloc(c->parameters, sizeof(int32_t));
    d->s_reference = checked_calloc(c->parameters, sizeof(int32_t));
    d->args = checked_calloc(c->dpus, sizeof(dpu_arguments_t));
    for (uint32_t i = 0; i < c->dpus; ++i) {
        uint64_t first = (uint64_t)i * local;
        uint32_t rows = first >= c->parameters ? 0 : (uint32_t)(c->parameters - first);
        if (rows > local)
            rows = (uint32_t)local;
        d->args[i] = (dpu_arguments_t){
            .batch_pad = d->batch_pad, .rows = rows, .rows_pad = d->rows_pad,
            .frac_bits = c->frac_bits, .reciprocal_bits = c->reciprocal_bits,
            .reciprocal = d->reciprocal, .r_offset = (uint32_t)g_bytes,
            .z_offset = (uint32_t)(g_bytes + r_bytes),
            .s_offset = (uint32_t)(g_bytes + r_bytes + v_bytes),
            .out_offset = (uint32_t)(g_bytes + r_bytes + 2 * v_bytes)
        };
    }
    if (c->gradients_path)
        load_doubles(c->gradients_path, d->g, real_count);
    uint64_t rng = c->seed;
    double scale = ldexp(1.0, c->frac_bits);
    /* Real input creation, clipping computation, and checked initial
     * quantization are setup/validation, outside all benchmark samples. */
    for (uint32_t p = 0; p < c->parameters; ++p) {
        size_t qrow = row_slot(d, p) * d->batch_pad;
        for (uint32_t b = 0; b < c->batch; ++b) {
            size_t idx = (size_t)p * c->batch + b;
            double g = c->gradients_path ? d->g[idx] : (2.0 * uniform(&rng) - 1.0) * c->gradient_max;
            d->g[idx] = g;
            d->q_g[qrow + b] = quantize_checked(g, scale, "G", idx);
            d->r[b] += g * g;
        }
    }
    if (c->clipping_path) {
        load_doubles(c->clipping_path, d->r, c->batch);
    } else {
        for (uint32_t b = 0; b < c->batch; ++b) {
            double norm = sqrt(d->r[b]);
            d->r[b] = norm == 0 ? 1.0 : fmin(1.0, c->clip / norm);
        }
    }
    d->r_min = INT32_MAX;
    for (uint32_t b = 0; b < c->batch; ++b) {
        if (!isfinite(d->r[b]) || d->r[b] < 0 || d->r[b] > 1)
            fail("clipping factor r[%u] must be finite and in [0,1]", b);
        d->q_r[b] = quantize_checked(d->r[b], scale, "r", b);
        if (d->q_r[b] < d->r_min) d->r_min = d->q_r[b];
        if (d->q_r[b] > d->r_max) d->r_max = d->q_r[b];
        if (!d->q_r[b]) ++d->zero_factors;
    }
    gaussian_noise(c, d);
    for (uint32_t p = 0; p < c->parameters; ++p)
        d->q_z[row_slot(d, p)] = quantize_checked(d->z[p], scale, "z", p);
    d->creation_ms = now_ms() - start;
}

void data_prepare(const config_t *c, data_t *d, timing_t *timing)
{
    double t = now_ms();
    /* Resetting to the same seed is intentional for paired benchmark trials.
     * It is never intended as noise reuse across private training steps. */
    gaussian_noise(c, d);
    timing->rng = now_ms() - t;
    t = now_ms();
    double scale = ldexp(1.0, c->frac_bits);
    /* Capture loop bounds: int32_t output stores can otherwise alias unsigned
     * config fields under C's aliasing rules, inhibiting vectorization. */
    const uint32_t batch = c->batch, parameters = c->parameters;
    for (uint32_t p = 0; p < parameters; ++p) {
        size_t qrow = row_slot(d, p) * d->batch_pad;
        const double *restrict real_row = d->g + (size_t)p * batch;
        int32_t *restrict quant_row = d->q_g + qrow;
        #pragma omp simd
        for (uint32_t b = 0; b < batch; ++b)
            quant_row[b] = quantize_prevalidated(real_row[b], scale);
        d->q_z[row_slot(d, p)] = quantize_prevalidated(d->z[p], scale);
    }
    #pragma omp simd
    for (uint32_t b = 0; b < batch; ++b)
        d->q_r[b] = quantize_prevalidated(d->r[b], scale);
    timing->quant = now_ms() - t;
}

/* Independent reference uses signed division/remainder, not the DPU's
 * unsigned-magnitude bit operations. Values here are already int32-bounded. */
int64_t round_reference(int64_t value, uint32_t bits)
{
    int64_t divisor = INT64_C(1) << bits;
    int64_t quotient = value / divisor;
    int64_t rem = value % divisor;
    if (bits && llabs(rem) >= divisor / 2)
        quotient += value < 0 ? -1 : 1;
    return quotient;
}

void data_validate(const config_t *c, data_t *d)
{
    double t = now_ms();
    uint64_t hash = UINT64_C(14695981039346656037);
    /* Inspect only real columns and rows. Padding is already zero. */
    int32_t g_min = INT32_MAX, g_max = INT32_MIN;
    for (uint32_t p = 0; p < c->parameters; ++p) {
        size_t slot = row_slot(d, p);
        const int32_t *row = d->q_g + slot * d->batch_pad;
        int64_t acc = 0, abs_sum = 0;
        for (uint32_t b = 0; b < c->batch; ++b) {
            if (row[b] < g_min) g_min = row[b];
            if (row[b] > g_max) g_max = row[b];
            int64_t product = (int64_t)row[b] * d->q_r[b];
            if (product < INT32_MIN || product > INT32_MAX)
                fail("INT32 GEMV product overflow at p=%u b=%u", p, b);
            abs_sum += llabs(product);
            if (abs_sum > INT32_MAX)
                fail("INT32 absolute-sum bound exceeded at p=%u b=%u; reduce F, B, or input magnitude", p, b);
            acc += product;
        }
        if (abs_sum > d->max_abs_sum) d->max_abs_sum = abs_sum;
        int64_t s = round_reference(acc, c->frac_bits);
        int64_t noisy = s + d->q_z[slot];
        if (noisy < INT32_MIN || noisy > INT32_MAX)
            fail("INT32 noise addition overflow at p=%u", p);
        int64_t product = noisy * d->reciprocal;
        if (product < INT32_MIN || product > INT32_MAX)
            fail("INT32 reciprocal multiplication overflow at p=%u; reduce --f-inv/F/noise", p);
        if (llabs(noisy) > d->max_abs_noisy) d->max_abs_noisy = llabs(noisy);
        if (llabs(product) > d->max_abs_product) d->max_abs_product = llabs(product);
        d->s_reference[p] = (int32_t)s;
        d->reference[p] = (int32_t)round_reference(product, c->reciprocal_bits);
        if (d->reference[p]) ++d->nonzero_outputs;
        hash ^= (uint32_t)d->reference[p];
        hash *= UINT64_C(1099511628211);
    }
    d->g_min = g_min;
    d->g_max = g_max;
    if (c->variant == PIM_MUL8 &&
        (g_min < INT8_MIN || g_max > INT8_MAX || d->r_min < 0 || d->r_max > UINT8_MAX))
        fail("mul8 requires q_G in [-128,127] and q_r in [0,255], got "
             "q_G=[%" PRId32 ",%" PRId32 "] q_r=[%" PRId32 ",%" PRId32 "]. "
             "Use --variant cached for full INT32 multiplication.",
             g_min, g_max, d->r_min, d->r_max);
    d->reference_hash = hash;
    d->validation_ms = now_ms() - t;
}

static inline void cpu_row(const config_t *c, data_t *d, uint32_t p)
{
    size_t slot = row_slot(d, p);
    const int32_t *restrict row = d->q_g + slot * d->batch_pad;
    const int32_t *restrict r = d->q_r;
    int32_t acc = 0;
    /* The absolute-sum check also proves SIMD/tree reduction orders safe. */
    #pragma omp simd reduction(+:acc)
    for (uint32_t b = 0; b < c->batch; ++b)
        acc += row[b] * r[b];
    int32_t s = round_shift_i32(acc, c->frac_bits);
    d->out[slot] = finish_i32(s, d->q_z[slot], d->reciprocal, c->reciprocal_bits);
}

void cpu_compute(const config_t *c, data_t *d, unsigned threads)
{
    if (threads == 1) {
        for (uint32_t p = 0; p < c->parameters; ++p)
            cpu_row(c, d, p);
    } else {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for (uint32_t p = 0; p < c->parameters; ++p)
            cpu_row(c, d, p);
    }
}

void check_output(const config_t *c, const data_t *d, const char *variant)
{
    for (uint32_t p = 0; p < c->parameters; ++p) {
        int32_t got = d->out[row_slot(d, p)];
        if (got != d->reference[p])
            fail("%s mismatch p=%u: got=%" PRId32 " expected=%" PRId32,
                 variant, p, got, d->reference[p]);
    }
}

void data_free(data_t *d)
{
    free(d->g); free(d->r); free(d->z); free(d->q_g); free(d->q_r);
    free(d->q_z); free(d->out); free(d->intermediate); free(d->reference);
    free(d->s_reference); free(d->args);
}
