Variant 1.1 - MPI + CUDA
Build on Polus:
  module load OpenMPI/4.0.0
  make ARCH=sm_60 HOST_COMP=mpicc

CLI: ./mpi_cuda M N [fixed_steps=0] [delta=1e-10] [relative_tol=1e-10] [dump_prefix]
fixed_steps=0 solves until convergence. Positive fixed_steps is a performance
benchmark only and reports converged=0 if the stopping criteria are not met.
For a small grid, each rank can export its interior (i,j,w) values to
dump_prefix.rank<R>.csv. No large data export by default.

One MPI rank per physical GPU. MPI_COMM_TYPE_SHARED detects node-local rank;
CUDA_VISIBLE_DEVICES may expose only one GPU to a rank. PCI IDs are checked
for duplicate GPU assignments on each node.
Seven double arrays and small halo/reduction buffers are allocated on GPU.
Each rank prints GPU free/total/requested bytes. No cuBLAS, cuSPARSE, shared
memory, double atomicAdd, newer cooperative groups, or CUDA-aware MPI needed.
Warp-level register shuffle and global partial sums implement reductions.

Elapsed time excludes process launch and optional dump, includes initialization,
solve, true residual, and GPU memory release; timing fields are max over ranks.
The initialization and solve wall-time fields include kernel/transfer/communication
subcategories; they must not be added again when calculating totals. MPI
init and rank-0 finalize are reported separately. Kernel time includes launch
and synchronization. Copies and MPI exchanges are synchronous, not overlapped.

CPU benchmark/reference versions:
  make cpu
  ./sequential_timed 80 80 0 1e-10 1e-10 seq80
  OMP_NUM_THREADS=4 ./openmp_timed 80 80 0
The four executables are built from cpu_bench.cpp with conditional MPI/OpenMP
and timing instrumentation. Sequential is compiled without MPI or OpenMP.
They preserve the original discretization and Jacobi-PCG method. In ALL timed
versions (CPU and GPU), trivial full/empty cells use a fast exact geometry
test and dot products use double arithmetic consistently. This makes the
new timed baseline a separately identified version, not the unmodified original
program used for tables 1-3. The older code must also be retained and submitted.
