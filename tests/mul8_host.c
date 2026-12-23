/* SPDX-License-Identifier: MIT */
#include <dpu.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(int argc, char **argv)
{
    struct dpu_set_t set, dpu;
    static int32_t products[256][256];
    if (argc != 3 || (strcmp(argv[1], "hw") && strcmp(argv[1], "simulator"))) {
        fprintf(stderr, "Usage: %s hw|simulator DPU_BINARY\n", argv[0]);
        return 2;
    }
    const char *profile = !strcmp(argv[1], "hw") ? "backend=hw" : "backend=simulator";
    DPU_ASSERT(dpu_alloc(1, profile, &set));
    DPU_ASSERT(dpu_load(set, argv[2], NULL));
    DPU_ASSERT(dpu_launch(set, DPU_SYNCHRONOUS));
    DPU_FOREACH(set, dpu) {
        DPU_ASSERT(dpu_copy_from(dpu, "products", 0, products, sizeof(products)));
    }
    DPU_ASSERT(dpu_free(set));

    for (int g = -128; g <= 127; ++g) {
        for (int r = 0; r <= 255; ++r) {
            int32_t actual = products[g + 128][r];
            if (actual != g * r) {
                fprintf(stderr, "mul8(%d,%d) returned %d, expected %d\n", g, r, actual, g * r);
                return 1;
            }
        }
    }
    printf("PASS %s: all 65536 mul8 operand pairs.\n", argv[1]);
    return 0;
}
