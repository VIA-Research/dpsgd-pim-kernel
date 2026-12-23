/* SPDX-License-Identifier: MIT */
#include <defs.h>
#include <mram.h>
#include "mul8.h"

__mram_noinit int32_t products[256][256];

int main(void)
{
    __dma_aligned int32_t partial[64];
    for (int row = me(); row < 256; row += NR_TASKLETS) {
        for (int base = 0; base < 256; base += 64) {
            for (int j = 0; j < 64; ++j)
                partial[j] = mul8(row - 128, base + j);
            mram_write(partial, &products[row][base], sizeof(partial));
        }
    }
    return 0;
}
