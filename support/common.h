/* SPDX-License-Identifier: MIT */
#ifndef DPSGD_COMMON_H
#define DPSGD_COMMON_H

#include <stdint.h>

#ifndef NR_TASKLETS
#define NR_TASKLETS 16
#endif
#if NR_TASKLETS != 16
#error "This experiment fixes NR_TASKLETS to 16."
#endif
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 1024
#endif
/* Two buffers per tasklet, plus stacks and globals, must fit in WRAM. */
#if BLOCK_SIZE < 8 || BLOCK_SIZE > 1024 || (BLOCK_SIZE & (BLOCK_SIZE - 1))
#error "BLOCK_SIZE must be a power of two between 8 and 1024 bytes."
#endif

/* The cached path reserves at most 16 KiB for coefficients plus one
 * private DMA block per tasklet (at most another 16 KiB). */
#define CACHE_LIMIT 4096u
enum kernel_id {
    KERNEL_GEMV = 0, KERNEL_ELEMENTWISE = 1, KERNEL_FUSED = 2,
    KERNEL_CACHED = 3, KERNEL_MUL8 = 4
};

/* All offsets and transfer lengths are bytes; all rows have an even stride. */
typedef struct {
    uint32_t batch_pad;
    uint32_t rows;
    uint32_t rows_pad;
    uint32_t frac_bits;
    uint32_t reciprocal_bits;
    int32_t reciprocal;
    uint32_t r_offset;
    uint32_t z_offset;
    uint32_t s_offset;
    uint32_t out_offset;
} dpu_arguments_t;

#endif
