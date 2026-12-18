ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCC ?= nvcc
CXX_MPI ?= mpicxx
NVCCFLAGS ?= -O3 -std=c++11 --fmad=false
# Compile through the requested MPI host compiler; link through nvcc
# and explicitly include the host C++ runtime when HOST_COMP=mpicc.
all: mpi_cuda

mpi_cuda: mpi_cuda.cu common.hpp
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) mpi_cuda.cu -o $@ -lstdc++ -lm

clean:
	rm -f mpi_cuda sequential_timed openmp_timed mpi_timed hybrid_timed
.PHONY: all clean

CXX ?= g++
CPUFLAGS ?= -O2 -std=c++11 -ffp-contract=off
cpu: sequential_timed openmp_timed mpi_timed hybrid_timed
sequential_timed: cpu_bench.cpp common.hpp
	$(CXX) $(CPUFLAGS) cpu_bench.cpp -o $@
openmp_timed: cpu_bench.cpp common.hpp
	$(CXX) $(CPUFLAGS) -DUSE_OMP -fopenmp cpu_bench.cpp -o $@
mpi_timed: cpu_bench.cpp common.hpp
	$(CXX_MPI) $(CPUFLAGS) -DUSE_MPI cpu_bench.cpp -o $@
hybrid_timed: cpu_bench.cpp common.hpp
	$(CXX_MPI) $(CPUFLAGS) -DUSE_MPI -DUSE_OMP -fopenmp cpu_bench.cpp -o $@
.PHONY: cpu
