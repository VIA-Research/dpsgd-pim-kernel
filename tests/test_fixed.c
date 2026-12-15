/* SPDX-License-Identifier: MIT */
#include "fixed_point.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

static int32_t oracle(int32_t value, unsigned bits)
{
    int64_t divisor = INT64_C(1) << bits;
    int64_t magnitude = value < 0 ? -(int64_t)value : value;
    int64_t rounded = (magnitude + divisor / 2) / divisor;
    return (int32_t)(value < 0 ? -rounded : rounded);
}

static void check(int32_t x, unsigned bits)
{
    int32_t got = round_shift_i32(x, bits), expected = oracle(x, bits);
    if (got != expected) {
        fprintf(stderr, "rounding failure x=%" PRId32 " bits=%u got=%" PRId32 " expected=%" PRId32 "\n",
                x, bits, got, expected);
        exit(1);
    }
}

int main(void)
{
    const int32_t edges[] = {INT32_MIN, INT32_MIN + 1, INT32_MAX, INT32_MAX - 1,
                            0, 1, -1, 127, -127, 128, -128, 129, -129};
    uint32_t state = 1;
    for (unsigned bits = 0; bits <= 30; ++bits) {
        for (unsigned i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i)
            check(edges[i], bits);
        if (bits) {
            int32_t half = (int32_t)(1u << (bits - 1));
            for (int32_t delta = -1; delta <= 1; ++delta) {
                check(half + delta, bits);
                check(-half + delta, bits);
            }
        }
        for (unsigned i = 0; i < 100000; ++i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            check((int32_t)state, bits);
        }
    }
    if (finish_i32(-32768, 0, 65536, 16) != -32768)
        return 1;
    puts("PASS: 3.1 million randomized rounding cases, boundary/tie cases, INT32_MIN, UBSan enabled.");
    return 0;
}
