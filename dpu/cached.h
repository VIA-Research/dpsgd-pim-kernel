/* SPDX-License-Identifier: MIT */
#ifndef DPSGD_CACHED_H
#define DPSGD_CACHED_H

#include "mul8.h"

/* One WRAM allocation per DPU. Only tasklet 0 publishes this pointer.
 * All tasklets participate in both barriers, including those with no rows. */
static int32_t *shared_r;

static void fill_shared_r(uint32_t tid)
{
    const uint32_t bytes = DPU_INPUT_ARGUMENTS.batch_pad * sizeof(int32_t);
    for (uint32_t pos = tid * BLOCK_SIZE; pos < bytes; pos += NR_TASKLETS * BLOCK_SIZE) {
        uint32_t length = bytes - pos;
        if (length > BLOCK_SIZE)
            length = BLOCK_SIZE;
        mram_read(at(DPU_INPUT_ARGUMENTS.r_offset + pos),
                  shared_r + pos / sizeof(int32_t), length);
    }
    barrier_wait(&heap_ready);
}

/* Each caller supplies a constant mode so the compiler specializes the loop.
 * The coefficient vector is read-only after the cooperative copy. */
static inline __attribute__((always_inline))
int32_t cached_dot_row(uint32_t row, int32_t *g_cache, const int32_t *coefficients,
                       enum kernel_id mode)
{
    const uint32_t row_bytes = DPU_INPUT_ARGUMENTS.batch_pad * sizeof(int32_t);
    int32_t acc = 0;
    for (uint32_t pos = 0; pos < row_bytes; pos += BLOCK_SIZE) {
        uint32_t length = row_bytes - pos;
        if (length > BLOCK_SIZE)
            length = BLOCK_SIZE;
        mram_read(at(row * row_bytes + pos), g_cache, length);
        const int32_t *r = coefficients + pos / sizeof(int32_t);
        const uint32_t count = length / sizeof(int32_t);
        if (mode == KERNEL_MUL8) {
            /* Eight INT32 elements need 32 bytes. Clang handles any tail. */
#if BLOCK_SIZE >= 32
            #pragma clang loop unroll_count(8)
#endif
            for (uint32_t j = 0; j < count; ++j)
                acc += mul8(g_cache[j], r[j]);
        } else {
            for (uint32_t j = 0; j < count; ++j)
                acc += g_cache[j] * r[j];
        }
    }
    return round_shift_i32(acc, DPU_INPUT_ARGUMENTS.frac_bits);
}

#endif
