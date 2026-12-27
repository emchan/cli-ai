// Register-resident dot-instruction throughput probe on gfx1103 (AMD 780M):
// measures the issue rate of v_dot8_i32_iu4 (int4, 8 MACs/instr) vs
// v_dot4_i32_iu8 (int8, 4 MACs/instr) with independent accumulator chains.
// Build: hipcc --offload-arch=gfx1103 -O2 int4_throughput.hip -o int4_throughput
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <chrono>

#define CK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP ERR %s (line %d)\n", hipGetErrorString(e), __LINE__); exit(1);} } while(0)

#define NACC 8

// int4 chains: each thread keeps NACC independent (a,b) pairs, dots them NACC*iters times
__global__ void k_thr_i4(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ o, int iters) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int va[NACC], vb[NACC], acc[NACC];
#pragma unroll
    for (int j = 0; j < NACC; j++) { va[j] = a[tid * NACC + j]; vb[j] = b[tid * NACC + j]; acc[j] = 0; }
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int j = 0; j < NACC; j++) acc[j] = __builtin_amdgcn_sudot8(0, va[j], 0, vb[j], acc[j], 0);
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < NACC; j++) s += acc[j];
    o[tid] = s;
}

// int8 chains (control)
__global__ void k_thr_i8(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ o, int iters) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int va[NACC], vb[NACC], acc[NACC];
#pragma unroll
    for (int j = 0; j < NACC; j++) { va[j] = a[tid * NACC + j]; vb[j] = b[tid * NACC + j]; acc[j] = 0; }
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int j = 0; j < NACC; j++) acc[j] = __builtin_amdgcn_sudot4(0, va[j], 0, vb[j], acc[j], 0);
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < NACC; j++) s += acc[j];
    o[tid] = s;
}

// fp32 FMA chains (baseline VALU rate control)
__global__ void k_thr_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o, int iters) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float va[NACC], vb[NACC], acc[NACC];
#pragma unroll
    for (int j = 0; j < NACC; j++) { va[j] = a[tid * NACC + j]; vb[j] = b[tid * NACC + j]; acc[j] = 0.f; }
    for (int it = 0; it < iters; it++) {
#pragma unroll
        for (int j = 0; j < NACC; j++) acc[j] = __fmaf_rn(va[j], vb[j], acc[j]);
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < NACC; j++) s += acc[j];
    o[tid] = s;
}

static double bench(void (*launch)(const void*, int), const void* args, int iters, int reps) {
    // time via hipEvent
    hipEvent_t s0, s1;
    CK(hipEventCreate(&s0)); CK(hipEventCreate(&s1));
    launch(args, 3); // warmup
    CK(hipDeviceSynchronize());
    CK(hipEventRecord(s0));
    for (int r = 0; r < reps; r++) launch(args, iters);
    CK(hipEventRecord(s1));
    CK(hipEventSynchronize(s1));
    float ms = 0; CK(hipEventElapsedTime(&ms, s0, s1));
    hipEventDestroy(s0); hipEventDestroy(s1);
    return ms / reps;
}

struct LaunchArgs { const void* a; const void* b; void* o; int iters; };

static void launch_i4(const void* p, int iters) { const LaunchArgs* L = (const LaunchArgs*)p; k_thr_i4<<<4096, 256>>>((const int*)L->a, (const int*)L->b, (int*)L->o, iters); }
static void launch_i8(const void* p, int iters) { const LaunchArgs* L = (const LaunchArgs*)p; k_thr_i8<<<4096, 256>>>((const int*)L->a, (const int*)L->b, (int*)L->o, iters); }
static void launch_f32(const void* p, int iters) { const LaunchArgs* L = (const LaunchArgs*)p; k_thr_f32<<<4096, 256>>>((const float*)L->a, (const float*)L->b, (float*)L->o, iters); }

int main() {
    long long nthreads = 4096LL * 256;
    long long nelem = nthreads * NACC;
    std::vector<int> ha(nelem), hb(nelem);
    srand(7);
    for (long long i = 0; i < nelem; i++) { ha[i] = rand() - RAND_MAX/2; hb[i] = rand() - RAND_MAX/2; }
    int *da, *db, *d_o; float *dfa, *dfb, *dfo;
    CK(hipMalloc(&da, nelem*4)); CK(hipMalloc(&db, nelem*4)); CK(hipMalloc(&d_o, nelem*4));
    CK(hipMemcpy(da, ha.data(), nelem*4, hipMemcpyHostToDevice));
    CK(hipMemcpy(db, hb.data(), nelem*4, hipMemcpyHostToDevice));
    dfa = (float*)da; dfb = (float*)db; dfo = (float*)d_o;

    int iters = 2048, reps = 5;
    LaunchArgs L{da, db, d_o, iters};

    double t4 = bench(launch_i4, &L, iters, reps);
    double t8 = bench(launch_i8, &L, iters, reps);
    double tf = bench(launch_f32, &L, iters, reps);

    // ops: each sudot8 = 8 MACs = 16 ops; sudot4 = 4 MACs = 8 ops; fma = 2 ops
    double total_ops_i4 = (double)nthreads * NACC * iters * reps * 16;
    double total_ops_i8 = (double)nthreads * NACC * iters * reps * 8;
    double total_ops_f32 = (double)nthreads * NACC * iters * reps * 2;
    printf("=== register-resident dot throughput (gfx1103, 4096x256 threads, %d iters x %d reps) ===\n", iters, reps);
    printf("int4 v_dot8_i32_iu4:  %8.3f ms  -> %7.2f TOPS (counting MAC=2ops)\n", t4, total_ops_i4/(t4/1000)/1e12);
    printf("int8 v_dot4_i32_iu8:  %8.3f ms  -> %7.2f TOPS\n", t8, total_ops_i8/(t8/1000)/1e12);
    printf("fp32 FMA (control):    %8.3f ms  -> %7.2f TFLOPS\n", tf, total_ops_f32/(tf/1000)/1e12);
    printf("int4/int8 instruction-rate ratio: %.3f  (>1 = int4 instrs are faster per MAC)\n", t8/t4);
    return 0;
}
