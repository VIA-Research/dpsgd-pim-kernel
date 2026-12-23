/* SPDX-License-Identifier: MIT */
#ifndef DPSGD_HOST_H
#define DPSGD_HOST_H

#include <stddef.h>
#include <stdint.h>
#include "common.h"

enum variant {
    DEFAULT_COMPARISON, CPU_SINGLE, CPU_PARALLEL, PIM_UNFUSED, PIM_FUSED,
    PIM_CACHED, PIM_MUL8, VARIANTS
};

typedef struct {
    uint32_t parameters, batch, dpus, frac_bits, reciprocal_bits;
    unsigned warmup, reps, cpu_threads;
    uint64_t seed;
    double clip, sigma, gradient_max;
    const char *gradients_path, *clipping_path, *dpu_binary, *backend;
    enum variant variant;
} config_t;

typedef struct {
    double *g, *r, *z;
    int32_t *q_g, *q_r, *q_z, *out, *intermediate, *reference, *s_reference;
    dpu_arguments_t *args;
    uint32_t rows_per_dpu, rows_pad, batch_pad, mram_bytes;
    size_t vector_slots, gradient_slots;
    int32_t reciprocal;
    int64_t max_abs_sum, max_abs_noisy, max_abs_product;
    int32_t g_min, g_max, r_min, r_max;
    uint32_t zero_factors, nonzero_outputs;
    uint64_t reference_hash;
    double creation_ms, validation_ms;
} data_t;

typedef struct {
    double rng, quant, h2d, control, gemv, elementwise, execution, d2h, total;
} timing_t;

void fail(const char *format, ...) __attribute__((format(printf, 1, 2), noreturn));
double now_ms(void);
void *checked_calloc(size_t count, size_t size);
size_t row_slot(const data_t *d, uint32_t p);
void data_create(const config_t *c, data_t *d);
void data_prepare(const config_t *c, data_t *d, timing_t *timing);
void data_validate(const config_t *c, data_t *d);
void data_free(data_t *d);
void cpu_compute(const config_t *c, data_t *d, unsigned threads);
void check_output(const config_t *c, const data_t *d, const char *variant);
int64_t round_reference(int64_t value, uint32_t bits);

#endif
