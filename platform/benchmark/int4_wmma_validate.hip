// int4 WMMA validation on gfx1103 (AMD 780M): correctness + throughput of the
// hardware v_dot8_i32_iu4 instruction (8x int4 MACs/lane/cycle) reached via
// __builtin_amdgcn_sudot8, vs v_dot4_i32_iu8 (int8) via __builtin_amdgcn_sudot4.
//
// Empirical C-builtin signature: (CONST, runtime, CONST, runtime, runtime, CONST)
// hypothesis: (signA?, src0=a, signB?, src1=b, acc, clamp?) — validated here by
// comparing against CPU references under signed/unsigned nibble interpretations.
//
// Build: hipcc --offload-arch=gfx1103 -O2 int4_wmma_validate.hip -o int4_wmma_validate
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cmath>

#define CK(x) do { hipError_t e=(x); if(e!=hipSuccess){printf("HIP ERR %s: %s (line %d)\n", hipGetErrorName(e), hipGetErrorString(e), __LINE__); exit(1);} } while(0)

// ---- correctness kernels: one per (SA, SB, CL) flag combo ----
// flags passed as compile-time constants; data operands runtime.
#define KERNEL_IU4(SA, SB, CL) \
__global__ void k_iu4_##SA##SB##CL(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ o, int n) { \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) o[i] = __builtin_amdgcn_sudot8(SA, a[i], SB, b[i], 0, CL); \
}
KERNEL_IU4(0, 0, 0)
KERNEL_IU4(0, 0, 1)
KERNEL_IU4(0, 1, 0)
KERNEL_IU4(1, 0, 0)
KERNEL_IU4(1, 1, 0)
KERNEL_IU4(1, 1, 1)

#define KERNEL_IU8(SA, SB, CL) \
__global__ void k_iu8_##SA##SB##CL(const int* __restrict__ a, const int* __restrict__ b, int* __restrict__ o, int n) { \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < n) o[i] = __builtin_amdgcn_sudot4(SA, a[i], SB, b[i], 0, CL); \
}
KERNEL_IU8(0, 0, 0)
KERNEL_IU8(1, 1, 0)

// ---- CPU references are computed inline in main() per variant ----

typedef void (*kfn)(const int*, const int*, int*, int);


int main() {
    int n = 4096;
    srand(1234);
    std::vector<int> ha(n), hb(n);
    for (int i = 0; i < n; i++) {
        uint32_t av = 0, bv = 0;
        for (int j = 0; j < 8; j++) { av |= ((uint32_t)(rand() % 16)) << (j * 4); bv |= ((uint32_t)(rand() % 16)) << (j * 4); }
        ha[i] = (int)av; hb[i] = (int)bv;
    }
    std::vector<int> ho;

    printf("=== int4 (v_dot8_i32_iu4 / sudot8) correctness: flag combos vs CPU ref ===\n");
    struct { const char* tag; kfn fn; } variants[] = {
        {"iu4 SA0 SB0 CL0", k_iu4_000}, {"iu4 SA0 SB0 CL1", k_iu4_001},
        {"iu4 SA0 SB1 CL0", k_iu4_010}, {"iu4 SA1 SB0 CL0", k_iu4_100},
        {"iu4 SA1 SB1 CL0", k_iu4_110}, {"iu4 SA1 SB1 CL1", k_iu4_111},
    };
    for (auto& v : variants) {
        int *da, *db, *d_o;
        CK(hipMalloc(&da, n*4)); CK(hipMalloc(&db, n*4)); CK(hipMalloc(&d_o, n*4));
        CK(hipMemcpy(da, ha.data(), n*4, hipMemcpyHostToDevice));
        CK(hipMemcpy(db, hb.data(), n*4, hipMemcpyHostToDevice));
        CK(hipMemset(d_o, 0, n*4));
        v.fn<<<(n+255)/256, 256>>>(da, db, d_o, n);
        hipError_t e = hipDeviceSynchronize();
        if (e != hipSuccess) { printf("%s: RUNTIME ERR %s\n", v.tag, hipGetErrorString(e)); continue; }
        ho.resize(n);
        CK(hipMemcpy(ho.data(), d_o, n*4, hipMemcpyDeviceToHost));
        // CPU refs: signed-nibble and unsigned-nibble interpretations
        long long mism_s = 0, mism_u = 0;
        for (int i = 0; i < n; i++) {
            long long rs = 0, ru = 0;
            for (int j = 0; j < 8; j++) {
                int xe = (ha[i] >> (j*4)) & 0xF, ye = (hb[i] >> (j*4)) & 0xF;
                int xs = xe > 7 ? xe - 16 : xe, ys = ye > 7 ? ye - 16 : ye;
                rs += (long long)xs * ys;
                ru += (long long)xe * ye;
            }
            if (ho[i] != (int)rs) mism_s++;
            if (ho[i] != (int)ru) mism_u++;
        }
        printf("%s: mismatches vs signed-nibble ref = %lld/%d, vs unsigned-nibble ref = %lld/%d %s\n",
               v.tag, mism_s, n, mism_u, n, (mism_s == 0 || mism_u == 0) ? "<== MATCHES HW SEMANTICS" : "");
        hipFree(da); hipFree(db); hipFree(d_o);
    }

    printf("\n=== int8 (v_dot4_i32_iu8 / sudot4) correctness ===\n");
    struct { const char* tag; kfn fn; } variants8[] = {
        {"iu8 SA0 SB0 CL0", k_iu8_000}, {"iu8 SA1 SB1 CL0", k_iu8_110},
    };
    for (auto& v : variants8) {
        int *da, *db, *d_o;
        CK(hipMalloc(&da, n*4)); CK(hipMalloc(&db, n*4)); CK(hipMalloc(&d_o, n*4));
        CK(hipMemcpy(da, ha.data(), n*4, hipMemcpyHostToDevice));
        CK(hipMemcpy(db, hb.data(), n*4, hipMemcpyHostToDevice));
        CK(hipMemset(d_o, 0, n*4));
        v.fn<<<(n+255)/256, 256>>>(da, db, d_o, n);
        hipError_t e = hipDeviceSynchronize();
        if (e != hipSuccess) { printf("%s: RUNTIME ERR %s\n", v.tag, hipGetErrorString(e)); continue; }
        ho.resize(n);
        CK(hipMemcpy(ho.data(), d_o, n*4, hipMemcpyDeviceToHost));
        long long mism_s = 0, mism_u = 0;
        for (int i = 0; i < n; i++) {
            long long rs = 0, ru = 0;
            for (int j = 0; j < 4; j++) {
                int xe = (ha[i] >> (j*8)) & 0xFF, ye = (hb[i] >> (j*8)) & 0xFF;
                int xs = xe > 127 ? xe - 256 : xe, ys = ye > 127 ? ye - 256 : ye;
                rs += (long long)xs * ys;
                ru += (long long)xe * ye;
            }
            if (ho[i] != (int)rs) mism_s++;
            if (ho[i] != (int)ru) mism_u++;
        }
        printf("%s: mismatches vs signed-byte ref = %lld/%d, vs unsigned-byte ref = %lld/%d %s\n",
               v.tag, mism_s, n, mism_u, n, (mism_s == 0 || mism_u == 0) ? "<== MATCHES HW SEMANTICS" : "");
        hipFree(da); hipFree(db); hipFree(d_o);
    }
    return 0;
}
