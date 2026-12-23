# Build structure adapted from PrIM GEMV/VA. See THIRD_PARTY_LICENSES.txt.
CC := gcc
DPU_CC := dpu-upmem-dpurte-clang
DPU_PKG_CONFIG ?= dpu-pkg-config
BLOCK_SIZE ?= 1024
BIN := bin
COMMON := -I support -DNR_TASKLETS=16 -DBLOCK_SIZE=$(BLOCK_SIZE)
HOST_FLAGS := -std=c11 -O3 -march=native -g -Wall -Wextra -Werror -fopenmp
SDK_FLAGS = $(shell $(DPU_PKG_CONFIG) --cflags --libs dpu)
DPU_FLAGS := -O2 -g -Wall -Wextra -Werror
HEADERS := $(wildcard support/*.h host/*.h)
CONFIG := $(BIN)/.block_$(BLOCK_SIZE)

.PHONY: all clean unit test test-sim sanitize check-sdk
all: $(BIN)/dpsgd_host $(BIN)/dpsgd_dpu

check-sdk:
	@command -v $(DPU_CC) >/dev/null && $(DPU_PKG_CONFIG) --cflags --libs dpu >/dev/null || { \
		printf '%s\n' 'UPMEM SDK unavailable. Source its upmem_env.sh before building.' >&2; exit 1; }

$(BIN):
	mkdir -p $@

$(CONFIG): | $(BIN)
	rm -f $(BIN)/.block_*
	touch $@

$(BIN)/dpsgd_host: $(wildcard host/*.c) $(HEADERS) $(CONFIG) Makefile | check-sdk
	$(CC) $(COMMON) $(HOST_FLAGS) -o $@ $(wildcard host/*.c) $(SDK_FLAGS) -lm

$(BIN)/dpsgd_dpu: dpu/task.c $(wildcard dpu/*.h) $(HEADERS) $(CONFIG) Makefile | check-sdk
	$(DPU_CC) $(COMMON) $(DPU_FLAGS) -DSTACK_SIZE_DEFAULT=1024 -o $@ $<

$(BIN)/test_fixed: tests/test_fixed.c support/fixed_point.h | $(BIN)
	$(CC) -I support -std=c11 -O2 -g -Wall -Wextra -Werror -fsanitize=undefined -o $@ $<

unit: $(BIN)/test_fixed
	./$(BIN)/test_fixed

$(BIN)/mul8_dpu: tests/mul8_dpu.c dpu/mul8.h $(CONFIG) Makefile | check-sdk
	$(DPU_CC) $(COMMON) -I dpu $(DPU_FLAGS) -DSTACK_SIZE_DEFAULT=1024 -o $@ $<

$(BIN)/mul8_host: tests/mul8_host.c Makefile | $(BIN) check-sdk
	$(CC) $(HOST_FLAGS) -o $@ $< $(SDK_FLAGS)

test: all unit $(BIN)/mul8_host $(BIN)/mul8_dpu
	$(BIN)/mul8_host hw $(BIN)/mul8_dpu
	python3 tests/test_hardware.py

test-sim: all unit $(BIN)/mul8_host $(BIN)/mul8_dpu
	$(BIN)/mul8_host simulator $(BIN)/mul8_dpu
	python3 tests/test_hardware.py --backend simulator

sanitize: | $(BIN) check-sdk
	$(CC) $(COMMON) -std=c11 -O1 -g -Wall -Wextra -Werror -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -o $(BIN)/dpsgd_host_sanitize $(wildcard host/*.c) $(SDK_FLAGS) -lm

clean:
	rm -rf $(BIN)
