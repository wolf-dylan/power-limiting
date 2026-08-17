CUDA_HOME ?= /usr/local/cuda
NVCC := $(CUDA_HOME)/bin/nvcc
TARGET := workloads/gemm_workload
SOURCE := workloads/gemm_workload.cu

.PHONY: all clean check

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) -O3 -std=c++17 -lineinfo -Xcompiler=-Wall,-Wextra -o $@ $< -lcublas

check: $(TARGET)
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q gpu_power_test.py desktop workloads tests

clean:
	@echo "No automatic deletion is provided. Remove workloads/gemm_workload manually if needed."
