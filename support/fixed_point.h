/* SPDX-License-Identifier: MIT */
#ifndef DPSGD_FIXED_POINT_H
#define DPSGD_FIXED_POINT_H

#include <stdint.h>

/* Nearest, ties away from zero. bits is in [0, 30]. No signed overflow,
 * arithmetic right shift of negatives, INT64 operations, or floating point.
 * In particular, neither -INT32_MIN nor value + half is evaluated. */
static inline int32_t round_shift_i32(int32_t value, uint32_t bits)
{
    if (bits == 0)
        return value;
    uint32_t magnitude = value < 0 ? 0u - (uint32_t)value : (uint32_t)value;
    uint32_t whole = magnitude >> bits;
    uint32_t remainder = magnitude & ((1u << bits) - 1u);
    whole += remainder >= (1u << (bits - 1u));
    /* bits >= 1 guarantees that whole is representable as int32_t. */
    return value < 0 ? -(int32_t)whole : (int32_t)whole;
}

static inline int32_t finish_i32(int32_t s, int32_t noise,
                               int32_t reciprocal, uint32_t reciprocal_bits)
{
    /* The host validates BOTH addition and multiplication before launch. */
    int32_t noisy = s + noise;
    int32_t product = noisy * reciprocal;
    return round_shift_i32(product, reciprocal_bits);
}

#endif
