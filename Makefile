# Makefile for CUDA Batch Image Processing Pipeline
# Automatically detects the active NVIDIA GPU compute capability (or override
# with `make SM=75` / `SM=80` / `SM=89`).

NVCC ?= nvcc
CXX ?= g++

DETECTED_SM := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.')
SM ?= $(if $(DETECTED_SM),$(DETECTED_SM),75)

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -I.
NVCCFLAGS := -std=c++17 -O3 -arch=sm_$(SM) -I. -Xcompiler "-Wall -Wextra"

BUILD_DIR := build
BIN_DIR := bin
TARGET := $(BIN_DIR)/cuda_batch_processor

CC_SRCS := src/image_io.cc src/cpu_reference.cc src/main.cc
CU_SRCS := src/cuda_kernels.cu

CC_OBJS := $(patsubst src/%.cc,$(BUILD_DIR)/%.o,$(CC_SRCS))
CU_OBJS := $(patsubst src/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS))
OBJS := $(CC_OBJS) $(CU_OBJS)

HEADERS := include/common.h include/image_io.h include/cpu_reference.h include/cuda_kernels.cuh

.PHONY: all clean run verify format style-check info

all: $(TARGET)

info:
	@echo "NVCC:        $(NVCC)"
	@echo "CXX:         $(CXX)"
	@echo "Target SM:   sm_$(SM)"
	@echo "Binary:      $(TARGET)"

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: src/%.cc $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS) | $(BIN_DIR)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@

run: $(TARGET)
	./run.sh

verify: $(TARGET)
	./$(TARGET) --input-dir data/input --output-dir data/output --mode all --filter pipeline --streams 4 --verify

format:
	clang-format -i include/*.h include/*.cuh src/*.cc src/*.cu

style-check:
	clang-format --dry-run --Werror include/*.h include/*.cuh src/*.cc src/*.cu

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
