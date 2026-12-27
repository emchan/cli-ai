// int4 vs int8 packed GEMM shape sweep on gfx1103 (AMD 780M).
//
// Question: does int4 help when a GEMM is memory-bandwidth-bound (small M,
// weight-bytes dominate) vs compute-bound (large M, dot-issue-rate dominates)?
//
// Fair comparison: ONE kernel structure templated on dtype.
//   int4: 8 nibbles/i32 (KW=K/8), v_dot8_i32_iu4 via __builtin_amdgcn_sudot8
//   int8: 4 bytes/i32  (KW=K/4), v_dot4_i32_iu8 via __builtin_amdgcn_sudot4
// Layouts: X (M, KW) row-major (activations, packed along K);
//          W (KW, N) — n fastest — so consecutive threads read consecutive W
//          words (coalesced); C (M, N) int32.
// Each thread computes 4 outputs along N (4 independent dot chains -> hides dot
// latency). Split-K via grid.z + atomicAdd for small M (occupancy).
//
// Build: hipcc --offload-arch=gfx1103 -O2 int4_vs_int8_shapes.hip -o int4_vs_int8_shapes
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <algorithm>

#define CK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP ERR %s: %s (line %d)\n", hipGetErrorName(e), hipGetErrorString(e), __LINE__); exit(1);} } while(0)

template<int IS_I4>
__device__ __forceinline__ int dot_acc(int acc, int a, int b) {
    if (IS_I4) return __builtin_amdgcn_sudot8(0, a, 0, b, acc, 0);
    else        return __builtin_amdgcn_sudot4(0, a, 0, b, acc, 0);
}

template<int IS_I4>
__global__ void gemm_packed(const int* __restrict__ Xp, const int* __restrict__ Wp, int* __restrict__ Cp,
                             int M, int N, int N4, int KW, int kchunk) {
    long long item = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)M * N4;
    if (item >= total) return;
    int m  = (int)(item / N4);
    int n0 = (int)(item % N4) * 4;
    int k0 = blockIdx.z * kchunk;
    int k1 = min(k0 + kchunk, KW);
    const int* xr = Xp + (long long)m * KW;
    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (int kw = k0; kw < k1; kw++) {
        int xv = xr[kw];                                  // same address across warp -> broadcast
        int w0 = Wp[(long long)kw * N + n0 + 0];           // consecutive threads -> consecutive words
        int w1 = Wp[(long long)kw * N + n0 + 1];
        int w2 = Wp[(long long)kw * N + n0 + 2];
        int w3 = Wp[(long long)kw * N + n0 + 3];
        acc0 = dot_acc<IS_I4>(acc0, xv, w0);
        acc1 = dot_acc<IS_I4>(acc1, xv, w1);
        acc2 = dot_acc<IS_I4>(acc2, xv, w2);
        acc3 = dot_acc<IS_I4>(acc3, xv, w3);
    }
    if (gridDim.z > 1) {
        atomicAdd(&Cp[(long long)m * N + n0 + 0], acc0);
        atomicAdd(&Cp[(long long)m * N + n0 + 1], acc1);
        atomicAdd(&Cp[(long long)m * N + n0 + 2], acc2);
        atomicAdd(&Cp[(long long)m * N + n0 + 3], acc3);
    } else {
        Cp[(long long)m * N + n0 + 0] = acc0;
        Cp[(long long)m * N + n0 + 1] = acc1;
        Cp[(long long)m * N + n0 + 2] = acc2;
        Cp[(long long)m * N + n0 + 3] = acc3;
    }
}

static void fill_packed(std::vector<int>& v, size_t n) {
    v.resize(n);
    srand(99);
    for (size_t i = 0; i < n; i++) v[i] = (int)((uint32_t)rand() ^ ((uint32_t)rand() << 15));
}

struct Result { double ms; double tops; double gbps; };

template<int IS_I4>
static Result run_case(int M, int K, int N, int reps) {
    int bpw = IS_I4 ? 4 : 8;                 // bits per weight element
    int KW = K / (IS_I4 ? 8 : 4);            // i32 words per row along K
    int N4 = N / 4;
    std::vector<int> hX, hW;
    fill_packed(hX, (size_t)M * KW);
    fill_packed(hW, (size_t)KW * N);
    int *dX, *dW, *dC;
    CK(hipMalloc(&dX, (size_t)M * KW * 4));
    CK(hipMalloc(&dW, (size_t)KW * N * 4));
    CK(hipMalloc(&dC, (size_t)M * N * 4));
    CK(hipMemcpy(dX, hX.data(), (size_t)M * KW * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dW, hW.data(), (size_t)KW * N * 4, hipMemcpyHostToDevice));

    // split-K for occupancy at small M: target ~256K threads
    long long items = (long long)M * N4;
    int split = (int)std::max(1LL, std::min((long long)KW, (262144 + items - 1) / std::max(1LL, items)));
    int kchunk = (KW + split - 1) / split;
    split = (KW + kchunk - 1) / kchunk;      // recompute actual split

    int block = 256;
    int gridx = (int)((items + block - 1) / block);
    dim3 grid(gridx, 1, split);

    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    auto launch = [&]() {
        if (split > 1) CK(hipMemsetAsync(dC, 0, (size_t)M * N * 4));
        gemm_packed<IS_I4><<<grid, block>>>((const int*)dX, (const int*)dW, dC, M, N, N4, KW, kchunk);
    };
    launch(); CK(hipDeviceSynchronize());  // warmup (also compiles/loads)
    CK(hipEventRecord(e0));
    for (int r = 0; r < reps; r++) launch();
    CK(hipEventRecord(e1));
    CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    ms /= reps;

    double macs = 2.0 * M * K * N;             // ops counting MAC=2
    double bytes = (double)M * K * (bpw / 8.0)   // X
                 + (double)N * K * (bpw / 8.0)   // W
                 + (double)M * N * 4;             // C (int32)
    Result R{ (double)ms, macs / (ms / 1000.0) / 1e12, bytes / (ms / 1000.0) / 1e9 };
    hipEventDestroy(e0); hipEventDestroy(e1);
    hipFree(dX); hipFree(dW); hipFree(dC);
    return R;
}

int main() {
    printf("=== int4 (v_dot8_i32_iu4) vs int8 (v_dot4_i32_iu8) packed GEMM sweep, gfx1103 ===\n");
    printf("same kernel structure both dtypes; W=(KW,N) n-fastest; 4 outputs/thread; split-K for small M\n\n");
    struct Shape { int M, K, N; };
    std::vector<Shape> shapes = {
        {1, 3072, 3072}, {16, 3072, 3072}, {64, 3072, 3072}, {256, 3072, 3072},
        {1024, 3072, 3072}, {4096, 3072, 3072}, {17226, 3072, 3072}, {17962, 3072, 3072},
        {17226, 3072, 12288}, {17226, 12288, 3072},
        {1, 3072, 12288}, {64, 3072, 12288},
    };
    printf("%-8s %-7s %-7s %10s %10s %8s %10s %10s %8s\n",
           "M", "K", "N", "int4 ms", "int8 ms", "i8/i4", "int4 TOPS", "int8 TOPS", "i4 BW");
    for (auto& s : shapes) {
        int reps = (s.M >= 4096) ? 10 : 50;
        Result r4 = run_case<1>(s.M, s.K, s.N, reps);
        Result r8 = run_case<0>(s.M, s.K, s.N, reps);
        printf("%-8d %-7d %-7d %10.3f %10.3f %8.3f %10.2f %10.2f %8.1f\n",
               s.M, s.K, s.N, r4.ms, r8.ms, r8.ms / r4.ms, r4.tops, r8.tops, r4.gbps);
        fflush(stdout);
    }
    return 0;
}
