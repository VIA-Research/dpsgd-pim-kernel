/* SPDX-License-Identifier: MIT */
#ifndef DPSGD_MUL8_H
#define DPSGD_MUL8_H

#include <stdint.h>
#include <built_ins.h>

/* The host checks every quantized operand before launch. The signed low
 * byte of g and unsigned low byte of r then represent their full values. */
static inline int32_t mul8(int32_t g, int32_t r)
{
    int32_t product;
    __builtin_mul_sl_ul_rrr(product, g, r);
    return product;
}

#endif
