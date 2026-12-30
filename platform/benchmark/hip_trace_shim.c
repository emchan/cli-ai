/* hip_trace_shim.c - LD_PRELOAD interposition logger for the HIP runtime
 * entry points on ROCm (the AMD counterpart of cuda_trace_shim.c, which does
 * the same for CUDA on the RTX 3060 box). Captures library calls WITHOUT
 * ptrace, so it can run simultaneously with strace on the same process
 * (syscalls) - timestamps in both streams are CLOCK_REALTIME wall clock and
 * can be merged/correlated.
 *
 * ABI notes (verified against /opt/rocm/include/hip/hip_runtime_api.h and
 * empirically - see learnings/RTX3060.md "Shim ABI lesson" for the CUDA
 * analogue):
 *  - libtorch_hip.so imports the HIP runtime API with symbol version tags
 *    (@hip_4.2 ... @hip_6.4). Unversioned exports here interpose those
 *    references (same mechanism as classic malloc interposition).
 *  - hipLaunchKernel is wrapped with the 6-arg form (func, grid, block,
 *    args, sharedMem, stream): the header prototype has C++ default args
 *    (sharedMem=0, stream=0), which callers fill at the call site, so the
 *    ABI always carries 6 parameters - identical situation to CUDA's
 *    cudaLaunchKernel 5-arg-header/6-arg-callsite lesson.
 *  - dim3 is {uint32 x,y,z} in HIP (same layout as CUDA's dim3).
 *
 * Build (in container, gcc available):
 *   gcc -shared -fPIC -O2 -o hip_trace_shim.so hip_trace_shim.c -ldl
 * Use:
 *   LD_PRELOAD=/path/hip_trace_shim.so HIP_TRACE_LOG=/path/hip-libcalls.log \
 *     python ...
 * Log format (one line per call, written after the real call returns):
 *   <HH:MM:SS.micro> tid=<tid> <func>(<args>) -> <rc> dur_us=<n>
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

typedef void *hipStream_t;
typedef int hipError_t;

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
    const char *path = getenv("HIP_TRACE_LOG");
    if (!path || !*path) path = "/tmp/hip_trace_shim.log";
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

/* Resolution diagnostics: HIP_SHIM_DEBUG=1 logs to stderr. dlsym(RTLD_NEXT)
 * can fail against versioned-only exports; fall back to an explicit
 * dlopen("libamdhip64.so.7") handle in that case. */
static void *resolve_real(const char *name) {
    void *p = dlsym(RTLD_NEXT, name);
    if (p) return p;
    static void *h = NULL;
    if (!h) h = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_LOCAL);
    if (h) p = dlsym(h, name);
    if (!p && getenv("HIP_SHIM_DEBUG"))
        fprintf(stderr, "[hip_trace_shim] RESOLVE FAILED: %s (dlerr=%s)\n", name, dlerror());
    return p;
}

#define REAL(name)                                                             \
    static void *fn_##name;                                                    \
    if (!fn_##name) fn_##name = resolve_real(#name);                                \
    if (!fn_##name) return -1000;

typedef struct { unsigned int x, y, z; } dim3_t;

/* 6-arg form: (func, grid, block, args, sharedMem, stream). The header's C++
 * default args are filled by callers at the call site, so the ABI always
 * carries all six - same lesson as the CUDA shim. */
hipError_t hipLaunchKernel(const void *func, dim3_t grid, dim3_t block,
                           void **args, size_t sharedMem, hipStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(hipLaunchKernel);
    hipError_t rc = ((hipError_t (*)(const void *, dim3_t, dim3_t, void **, size_t, hipStream_t))fn_hipLaunchKernel)(
        func, grid, block, args, sharedMem, stream);
    char a[256];
    snprintf(a, sizeof a, "func=%p grid=%ux%ux%u block=%ux%ux%u sharedMem=%zu stream=%p",
             func, grid.x, grid.y, grid.z, block.x, block.y, block.z, sharedMem, stream);
    emit("hipLaunchKernel", a, rc, t0);
    return rc;
}

/* Driver-style module launch (mirrors the cuLaunchKernel wrap in the CUDA shim). */
hipError_t hipModuleLaunchKernel(void *f, unsigned int gx, unsigned int gy, unsigned int gz,
                                 unsigned int bx, unsigned int by, unsigned int bz,
                                 unsigned int shared, hipStream_t stream,
                                 void **args, void **extra) {
    uint64_t t0 = mono_us();
    REAL(hipModuleLaunchKernel);
    hipError_t rc = ((hipError_t (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, hipStream_t, void **, void **))fn_hipModuleLaunchKernel)(
        f, gx, gy, gz, bx, by, bz, shared, stream, args, extra);
    char a[256];
    snprintf(a, sizeof a, "func=%p grid=%ux%ux%u block=%ux%ux%u shared=%u stream=%p",
             f, gx, gy, gz, bx, by, bz, shared, stream);
    emit("hipModuleLaunchKernel", a, rc, t0);
    return rc;
}

hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, int kind, hipStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(hipMemcpyAsync);
    hipError_t rc = ((hipError_t (*)(void *, const void *, size_t, int, hipStream_t))fn_hipMemcpyAsync)(
        dst, src, n, kind, stream);
    char a[256];
    snprintf(a, sizeof a, "dst=%p src=%p bytes=%zu kind=%d stream=%p", dst, src, n, kind, stream);
    emit("hipMemcpyAsync", a, rc, t0);
    return rc;
}

hipError_t hipMemcpy(void *dst, const void *src, size_t n, int kind) {
    uint64_t t0 = mono_us();
    REAL(hipMemcpy);
    hipError_t rc = ((hipError_t (*)(void *, const void *, size_t, int))fn_hipMemcpy)(dst, src, n, kind);
    char a[256];
    snprintf(a, sizeof a, "dst=%p src=%p bytes=%zu kind=%d", dst, src, n, kind);
    emit("hipMemcpy", a, rc, t0);
    return rc;
}

hipError_t hipMemsetAsync(void *dst, int value, size_t n, hipStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(hipMemsetAsync);
    hipError_t rc = ((hipError_t (*)(void *, int, size_t, hipStream_t))fn_hipMemsetAsync)(dst, value, n, stream);
    char a[192];
    snprintf(a, sizeof a, "dst=%p bytes=%zu stream=%p", dst, n, stream);
    emit("hipMemsetAsync", a, rc, t0);
    return rc;
}

hipError_t hipMalloc(void **ptr, size_t n) {
    uint64_t t0 = mono_us();
    REAL(hipMalloc);
    hipError_t rc = ((hipError_t (*)(void **, size_t))fn_hipMalloc)(ptr, n);
    char a[192];
    snprintf(a, sizeof a, "bytes=%zu ptr=%p", n, ptr ? *ptr : NULL);
    emit("hipMalloc", a, rc, t0);
    return rc;
}

hipError_t hipFree(void *ptr) {
    uint64_t t0 = mono_us();
    REAL(hipFree);
    hipError_t rc = ((hipError_t (*)(void *))fn_hipFree)(ptr);
    char a[128];
    snprintf(a, sizeof a, "ptr=%p", ptr);
    emit("hipFree", a, rc, t0);
    return rc;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
    uint64_t t0 = mono_us();
    REAL(hipStreamSynchronize);
    hipError_t rc = ((hipError_t (*)(hipStream_t))fn_hipStreamSynchronize)(stream);
    char a[128];
    snprintf(a, sizeof a, "stream=%p", stream);
    emit("hipStreamSynchronize", a, rc, t0);
    return rc;
}