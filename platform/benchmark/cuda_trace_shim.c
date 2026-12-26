/* cuda_trace_shim.c - LD_PRELOAD interposition logger for CUDA driver/runtime
 * entry points. Captures library calls WITHOUT ptrace, so it can run
 * simultaneously with strace on the same process (syscalls) - timestamps in
 * both streams are CLOCK_REALTIME wall clock and can be merged.
 *
 * NOTE: cudaLaunchKernel must use the 6-arg prototype below (sharedMem
 * before stream) - the 5-arg form forwards garbage stack args and crashes
 * in libcuda (verified under gdb + objdump of libtorch_cuda call sites,
 * 2026-12-26). cuLaunchKernel is also wrapped, but libcudart reaches the
 * driver API through its own function-pointer table, so PLT interposition
 * of cuLaunchKernel alone does not capture launches from libtorch.
 *
 * Build (in container, gcc available):
 *   gcc -shared -fPIC -O2 -o cuda_trace_shim.so cuda_trace_shim.c -ldl
 * Use:
 *   LD_PRELOAD=/path/cuda_trace_shim.so CUDA_TRACE_LOG=/path/cudalog.txt \
 *     python ...
 * Log format (one line per call, written after the real call returns):
 *   <HH:MM:SS.micro> tid=<tid> <func>(<args>) -> <rc> dur_us=<n>
 * Signatures are declared locally to avoid a CUDA headers dependency.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef void *cudaStream_t;
typedef void *CUstream;
typedef void *CUfunction;
typedef unsigned long long CUdeviceptr;
typedef int cudaError_t;
typedef int CUresult;

static int g_fd = -1;
static char g_buf[1024];

static long tid_now(void) { return (long)syscall(SYS_gettid); }

static void ts_now(char *out, size_t n) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tmv;
    localtime_r(&ts.tv_sec, &tmv);
    snprintf(out, n, "%02d:%02d:%02d.%06ld", tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
             (long)(ts.tv_nsec / 1000));
}

static uint64_t mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000);
}

__attribute__((constructor)) static void shim_init(void) {
    const char *path = getenv("CUDA_TRACE_LOG");
    if (!path || !*path) path = "/tmp/cuda_trace_shim.log";
    g_fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (g_fd < 0) g_fd = STDERR_FILENO;
}

static void emit(const char *func, const char *args, int rc, uint64_t t0) {
    char ts[32];
    ts_now(ts, sizeof ts);
    int n = snprintf(g_buf, sizeof g_buf, "%s tid=%ld %s(%s) -> %d dur_us=%llu\n",
                     ts, tid_now(), func, args,
                     rc, (unsigned long long)(mono_us() - t0));
    if (n > 0) {
        ssize_t w = write(g_fd, g_buf, (size_t)n < sizeof g_buf ? (size_t)n : sizeof g_buf - 1);
        (void)w;
    }
}

#define REAL(name)                                                             \
    static void *fn_##name;                                                    \
    if (!fn_##name) fn_##name = dlsym(RTLD_NEXT, #name);                       \
    if (!fn_##name) return -1000;

typedef struct { unsigned int x, y, z; } dim3_t;

/* 6-arg form: (func, grid, block, args, sharedMem, stream). Verified from
 * libtorch_cuda call sites (objdump): grid in rsi:rdx, block in rcx:r8,
 * args in r9, sharedMem+stream pushed on the stack. The 5-arg public-header
 * prototype mis-forwards stack args and crashes in libcuda. */
cudaError_t cudaLaunchKernel(const void *func, dim3_t grid, dim3_t block,
                             void **args, size_t sharedMem, cudaStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(cudaLaunchKernel);
    cudaError_t rc = ((cudaError_t (*)(const void *, dim3_t, dim3_t, void **, size_t, cudaStream_t))fn_cudaLaunchKernel)(
        func, grid, block, args, sharedMem, stream);
    char a[256];
    snprintf(a, sizeof a, "func=%p grid=%ux%ux%u block=%ux%ux%u sharedMem=%zu stream=%p",
             func, grid.x, grid.y, grid.z, block.x, block.y, block.z, sharedMem, stream);
    emit("cudaLaunchKernel", a, rc, t0);
    return rc;
}

CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
                        unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared, CUstream stream, void **args, void **extra) {
    uint64_t t0 = mono_us();
    REAL(cuLaunchKernel);
    CUresult rc = ((CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **))fn_cuLaunchKernel)(
        f, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
    char a[256];
    snprintf(a, sizeof a, "func=%p grid=%ux%ux%u block=%ux%ux%u shared=%u stream=%p",
             f, gx, gy, gz, bx, by, bz, shared, stream);
    emit("cuLaunchKernel", a, rc, t0);
    return rc;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t n, int kind, cudaStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(cudaMemcpyAsync);
    cudaError_t rc = ((cudaError_t (*)(void *, const void *, size_t, int, cudaStream_t))fn_cudaMemcpyAsync)(
        dst, src, n, kind, stream);
    char a[256];
    snprintf(a, sizeof a, "dst=%p src=%p bytes=%zu kind=%d stream=%p", dst, src, n, kind, stream);
    emit("cudaMemcpyAsync", a, rc, t0);
    return rc;
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t n, int kind) {
    uint64_t t0 = mono_us();
    REAL(cudaMemcpy);
    cudaError_t rc = ((cudaError_t (*)(void *, const void *, size_t, int))fn_cudaMemcpy)(dst, src, n, kind);
    char a[256];
    snprintf(a, sizeof a, "dst=%p src=%p bytes=%zu kind=%d", dst, src, n, kind);
    emit("cudaMemcpy", a, rc, t0);
    return rc;
}

cudaError_t cudaMalloc(void **ptr, size_t n) {
    uint64_t t0 = mono_us();
    REAL(cudaMalloc);
    cudaError_t rc = ((cudaError_t (*)(void **, size_t))fn_cudaMalloc)(ptr, n);
    char a[256];
    snprintf(a, sizeof a, "bytes=%zu ptr=%p", n, ptr ? *ptr : NULL);
    emit("cudaMalloc", a, rc, t0);
    return rc;
}

cudaError_t cudaFree(void *ptr) {
    uint64_t t0 = mono_us();
    REAL(cudaFree);
    cudaError_t rc = ((cudaError_t (*)(void *))fn_cudaFree)(ptr);
    char a[128];
    snprintf(a, sizeof a, "ptr=%p", ptr);
    emit("cudaFree", a, rc, t0);
    return rc;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(cudaStreamSynchronize);
    cudaError_t rc = ((cudaError_t (*)(cudaStream_t))fn_cudaStreamSynchronize)(stream);
    char a[128];
    snprintf(a, sizeof a, "stream=%p", stream);
    emit("cudaStreamSynchronize", a, rc, t0);
    return rc;
}

CUresult cuStreamSynchronize(CUstream stream) {
    uint64_t t0 = mono_us();
    REAL(cuStreamSynchronize);
    CUresult rc = ((CUresult (*)(CUstream))fn_cuStreamSynchronize)(stream);
    char a[128];
    snprintf(a, sizeof a, "stream=%p", stream);
    emit("cuStreamSynchronize", a, rc, t0);
    return rc;
}

CUresult cuMemcpyDtoHAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream stream) {
    uint64_t t0 = mono_us();
    REAL(cuMemcpyDtoHAsync);
    CUresult rc = ((CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream))fn_cuMemcpyDtoHAsync)(dst, src, n, stream);
    char a[256];
    snprintf(a, sizeof a, "dst=0x%llx src=0x%llx bytes=%zu stream=%p",
             (unsigned long long)dst, (unsigned long long)src, n, stream);
    emit("cuMemcpyDtoHAsync", a, rc, t0);
    return rc;
}

CUresult cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src, size_t n, CUstream stream) {
    uint64_t t0 = mono_us();
    REAL(cuMemcpyHtoDAsync);
    CUresult rc = ((CUresult (*)(CUdeviceptr, const void *, size_t, CUstream))fn_cuMemcpyHtoDAsync)(dst, src, n, stream);
    char a[256];
    snprintf(a, sizeof a, "dst=0x%llx src=%p bytes=%zu stream=%p",
             (unsigned long long)dst, src, n, stream);
    emit("cuMemcpyHtoDAsync", a, rc, t0);
    return rc;
}
