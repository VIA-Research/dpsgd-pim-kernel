/* SPDX-License-Identifier: MIT
 * MRAM streaming, tasklet initialization, and kernel dispatch adapted from
 * PrIM GEMV/VA (SAFARI Research Group). See THIRD_PARTY_LICENSES.txt.
 */
#include <stdint.h>
#include <alloc.h>
#include <barrier.h>
#include <defs.h>
#include <mram.h>

#include "common.h"
#include "fixed_point.h"

/* These globals are SHARED by all 16 tasklets within this DPU. The host
 * changes them only while the DPU is stopped. Kernel inputs are read-only. */
__host dpu_arguments_t DPU_INPUT_ARGUMENTS;
__host uint32_t DPU_KERNEL;
BARRIER_INIT(heap_ready, NR_TASKLETS);

static inline __mram_ptr void *at(uint32_t byte_offset)
{
    return (__mram_ptr uint8_t *)DPU_MRAM_HEAP_POINTER + byte_offset;
}

#include "cached.h"

/* Keep the compiled streaming dot product identical in the two default
 * variants so their comparison isolates the fusion boundary. */
static __attribute__((noinline)) int32_t dot_row(uint32_t row, int32_t *g_cache, int32_t *r_cache)
{
    uint32_t row_bytes = DPU_INPUT_ARGUMENTS.batch_pad * sizeof(int32_t);
    uint32_t row_offset = row * row_bytes;
    int32_t acc = 0;
    for (uint32_t pos = 0; pos < row_bytes; pos += BLOCK_SIZE) {
        uint32_t length = row_bytes - pos;
        if (length > BLOCK_SIZE)
            length = BLOCK_SIZE;
        mram_read(at(row_offset + pos), g_cache, length);
        mram_read(at(DPU_INPUT_ARGUMENTS.r_offset + pos), r_cache, length);
        for (uint32_t j = 0; j < length / sizeof(int32_t); ++j)
            acc += g_cache[j] * r_cache[j];
    }
    return round_shift_i32(acc, DPU_INPUT_ARGUMENTS.frac_bits);
}

/* Each tasklet owns complete 8-byte output pairs. This remains race-free for
 * odd P_local and avoids neighboring tasklets updating the same DMA word.
 * Both GEMV paths call the identical dot_row implementation. */
static void gemv_kernel(uint32_t tid, int32_t *g_cache, int32_t *r_cache)
{
    __dma_aligned int32_t result[2];
    for (uint32_t row = 2 * tid; row < DPU_INPUT_ARGUMENTS.rows;
         row += 2 * NR_TASKLETS) {
        result[0] = dot_row(row, g_cache, r_cache);
        result[1] = row + 1 < DPU_INPUT_ARGUMENTS.rows
                  ? dot_row(row + 1, g_cache, r_cache) : 0;
        mram_write(result, at(DPU_INPUT_ARGUMENTS.s_offset + row * 4), 8);
    }
}

/* Specialize the coefficient source once for each fused entry point. */
static inline __attribute__((always_inline))
void fused_kernel(uint32_t tid, int32_t *g_cache, int32_t *r_cache, enum kernel_id mode)
{
    __dma_aligned int32_t noise[2];
    __dma_aligned int32_t result[2];
    for (uint32_t row = 2 * tid; row < DPU_INPUT_ARGUMENTS.rows;
         row += 2 * NR_TASKLETS) {
        mram_read(at(DPU_INPUT_ARGUMENTS.z_offset + row * 4), noise, 8);
        result[1] = 0;
        for (uint32_t j = 0; j < 2 && row + j < DPU_INPUT_ARGUMENTS.rows; ++j) {
            int32_t s = mode == KERNEL_FUSED
                      ? dot_row(row + j, g_cache, r_cache)
                      : cached_dot_row(row + j, g_cache, r_cache, mode);
            result[j] = finish_i32(s, noise[j], DPU_INPUT_ARGUMENTS.reciprocal,
                                   DPU_INPUT_ARGUMENTS.reciprocal_bits);
        }
        /* s never leaves this tasklet's local execution state. */
        mram_write(result, at(DPU_INPUT_ARGUMENTS.out_offset + row * 4), 8);
    }
}

/* PrIM VA-style block-cyclic streaming, with ADD and scaling in one kernel. */
static void elementwise_kernel(uint32_t tid, int32_t *s_cache, int32_t *z_cache)
{
    uint32_t bytes = ((DPU_INPUT_ARGUMENTS.rows + 1u) & ~1u) * 4;
    /* A short local vector must not leave most tasklets idle just because
     * the GEMV cache is large. Distribute 8-byte words across all tasklets,
     * keeping PrIM VA's block-cyclic scheme and BLOCK_SIZE as the DMA cap. */
    uint32_t chunk = (bytes / (NR_TASKLETS * 8)) * 8;
    if (chunk < 8) chunk = 8;
    if (chunk > BLOCK_SIZE) chunk = BLOCK_SIZE;
    for (uint32_t pos = tid * chunk; pos < bytes;
         pos += NR_TASKLETS * chunk) {
        uint32_t length = bytes - pos;
        if (length > chunk)
            length = chunk;
        mram_read(at(DPU_INPUT_ARGUMENTS.s_offset + pos), s_cache, length);
        mram_read(at(DPU_INPUT_ARGUMENTS.z_offset + pos), z_cache, length);
        for (uint32_t j = 0; j < length / 4; ++j) {
            if (pos / 4 + j < DPU_INPUT_ARGUMENTS.rows)
                s_cache[j] = finish_i32(s_cache[j], z_cache[j],
                                        DPU_INPUT_ARGUMENTS.reciprocal,
                                        DPU_INPUT_ARGUMENTS.reciprocal_bits);
            else
                s_cache[j] = 0;
        }
        mram_write(s_cache, at(DPU_INPUT_ARGUMENTS.out_offset + pos), length);
    }
}

int main(void)
{
    uint32_t tid = me();
    const uint32_t kernel = DPU_KERNEL;
    const int use_cache = kernel == KERNEL_CACHED || kernel == KERNEL_MUL8;
    if (use_cache && DPU_INPUT_ARGUMENTS.batch_pad > CACHE_LIMIT)
        return 1;
    if (tid == 0) {
        mem_reset();
        if (use_cache)
            shared_r = mem_alloc(DPU_INPUT_ARGUMENTS.batch_pad * sizeof(int32_t));
    }
    barrier_wait(&heap_ready);
    if (use_cache) {
        fill_shared_r(tid);
        int32_t *g_cache = mem_alloc(BLOCK_SIZE);
        if (kernel == KERNEL_MUL8)
            fused_kernel(tid, g_cache, shared_r, KERNEL_MUL8);
        else
            fused_kernel(tid, g_cache, shared_r, KERNEL_CACHED);
        return 0;
    }
    /* Streaming paths use two private blocks per tasklet. */
    int32_t *cache_a = mem_alloc(BLOCK_SIZE);
    int32_t *cache_b = mem_alloc(BLOCK_SIZE);
    switch (kernel) {
    case KERNEL_GEMV: gemv_kernel(tid, cache_a, cache_b); break;
    case KERNEL_ELEMENTWISE: elementwise_kernel(tid, cache_a, cache_b); break;
    case KERNEL_FUSED: fused_kernel(tid, cache_a, cache_b, KERNEL_FUSED); break;
    default: return 1;
    }
    return 0;
}
