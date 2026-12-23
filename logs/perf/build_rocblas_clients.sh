#!/usr/bin/env bash
# Enable rocBLAS benchmark clients (rocblas-bench, rocblas-gemm-tune) in the existing gfx1103 build.
set -u
cd /work/build-gfx1103/build/rocBLAS || exit 1
cmake -DBUILD_CLIENTS_BENCHMARKS=ON . || { echo CMAKE_FAIL; exit 1; }
ninja -j6 rocblas-bench rocblas-gemm-tune || { echo NINJA_FAIL; exit 1; }
echo CLIENTS_OK
ls -la /work/build-gfx1103/build/rocBLAS/clients/staging/rocblas-bench /work/build-gfx1103/build/rocBLAS/clients/staging/rocblas-gemm-tune 2>/dev/null
