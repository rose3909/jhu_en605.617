NVCC ?= nvcc
CXX ?= g++
# T4 = sm_75; override ARCH=sm_80, sm_89, etc. or ARCH=native on supported toolkits.
ARCH ?= native
CPPFLAGS := -Iinclude
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo
HOST_SRC := src/main.cpp src/data_generator.cpp src/cpu_reference.cpp tests/test_similarity.cpp
HEADERS := $(wildcard include/*)
.PHONY: all test test-cpu benchmark clean check-deps
all: bin/entity_match
bin/entity_match: $(HOST_SRC) src/cuda_engine.cu $(HEADERS)
	mkdir -p bin
	$(NVCC) $(NVFLAGS) $(CPPFLAGS) $(HOST_SRC) src/cuda_engine.cu -o $@
bin/entity_match_cpu: $(HOST_SRC) src/gpu_stub.cpp $(HEADERS)
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $(HOST_SRC) src/gpu_stub.cpp -o $@
test: all
	./bin/entity_match --self-test
test-cpu: bin/entity_match_cpu
	./bin/entity_match_cpu --self-test-cpu
benchmark: all
	./scripts/benchmark.sh
check-deps:
	@command -v $(NVCC) >/dev/null || (echo 'CUDA toolkit (nvcc) is required'; exit 1)
	$(NVCC) --version
clean:
	rm -rf bin
