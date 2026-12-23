// Minimal copy-vs-map benchmark for gfx1103.
// Measures, at production sizes: (a) H2D hipMemcpy pageable vs pinned,
// (b) VMM map/unmap cycle (hipMemCreate/hipMemMap/hipMemUnmap/hipMemRelease),
// the two ways the stack moves/stages weight and activation data.
// Same source is compiled per ROCm stack so results are comparable.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e)); return 1; } } while (0)

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
  if (v.empty()) return -1;
  size_t n = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + n, v.end());
  return v[n];
}

// time a body REPS times, return median seconds
template <class F>
static double med(int reps, F &&f) {
  std::vector<double> t;
  t.reserve(reps);
  for (int i = 0; i < reps; i++) {
    double a = now_s();
    f();
    t.push_back(now_s() - a);
  }
  return median(t);
}

int main(int argc, char **argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 20;
  hipDeviceProp_t p;
  CHK(hipGetDeviceProperties(&p, 0));
  int rt = 0;
  hipRuntimeGetVersion(&rt);
  printf("device=%s hip_runtime_version=%d\n", p.name, rt);

  const size_t MB = 1ULL << 20;
  const size_t sizes[] = {19 * MB, 75 * MB, 512 * MB, 2048 * MB};

  for (size_t sz : sizes) {
    // ---- copy: pageable H2D ----
    void *src_pg = malloc(sz);
    memset(src_pg, 1, sz);
    void *dst = nullptr;
    CHK(hipMalloc(&dst, sz));
    double cp = med(reps, [&] { CHK(hipMemcpy(dst, src_pg, sz, hipMemcpyHostToDevice)); });
    printf("copy pageable  %6zu MB  %8.2f ms  %7.2f GB/s\n", sz / MB, cp * 1e3,
           sz / cp / 1e9);

    // ---- copy: pinned H2D ----
    void *src_pin = nullptr;
    CHK(hipHostMalloc(&src_pin, sz, hipHostMallocDefault));
    memcpy(src_pin, src_pg, sz);
    double cpp = med(reps, [&] { CHK(hipMemcpy(dst, src_pin, sz, hipMemcpyHostToDevice)); });
    printf("copy pinned    %6zu MB  %8.2f ms  %7.2f GB/s\n", sz / MB, cpp * 1e3,
           sz / cpp / 1e9);

    // ---- control: device-to-device copy, event-timed on the stream ----
    // (sync hipMemcpy D2D returns in ~2us on this stack without moving data in
    // the measurement window; async+event timing is the trustworthy path.)
    void *dst2 = nullptr;
    CHK(hipMalloc(&dst2, sz));
    hipStream_t st;
    CHK(hipStreamCreate(&st));
    hipEvent_t ev0, ev1;
    CHK(hipEventCreate(&ev0));
    CHK(hipEventCreate(&ev1));
    double d2d;
    {
      std::vector<double> ev;
      for (int i = 0; i < reps; i++) {
        CHK(hipEventRecord(ev0, st));
        CHK(hipMemcpyAsync(dst2, dst, sz, hipMemcpyDeviceToDevice, st));
        CHK(hipEventRecord(ev1, st));
        CHK(hipStreamSynchronize(st));
        float ms = 0;
        CHK(hipEventElapsedTime(&ms, ev0, ev1));
        ev.push_back(ms / 1e3);
      }
      d2d = median(ev);
    }
    printf("copy d2d       %6zu MB  %8.2f ms  %7.2f GB/s\n", sz / MB, d2d * 1e3,
           sz / d2d / 1e9);
    CHK(hipEventDestroy(ev0));
    CHK(hipEventDestroy(ev1));
    CHK(hipStreamDestroy(st));
    CHK(hipFree(dst2));

    // ---- map: VMM create+map then unmap+release (torch allocator pattern) ----
    hipMemGenericAllocationHandle_t h;
    hipMemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;
    double full = med(reps, [&] {
      CHK(hipMemCreate(&h, sz, &prop, 0));
      void *va = nullptr;
      CHK(hipMemAddressReserve(&va, sz, 4096, nullptr, 0));
      CHK(hipMemMap(va, sz, 0, h, 0));
      CHK(hipMemUnmap(va, sz));
      CHK(hipMemAddressFree(va, sz));
      CHK(hipMemRelease(h));
    });
    printf("vmm cycle      %6zu MB  %8.2f ms\n", sz / MB, full * 1e3);

    // ---- map only: steady-state remap into a held reservation ----
    {
      hipMemGenericAllocationHandle_t h2;
      CHK(hipMemCreate(&h2, sz, &prop, 0));
      void *va = nullptr;
      CHK(hipMemAddressReserve(&va, sz, 4096, nullptr, 0));
      CHK(hipMemMap(va, sz, 0, h2, 0));
      double m = med(reps, [&] {
        CHK(hipMemUnmap(va, sz));
        CHK(hipMemMap(va, sz, 0, h2, 0));
      });
      printf("vmm unmap+map  %6zu MB  %8.2f ms\n", sz / MB, m * 1e3);
      CHK(hipMemUnmap(va, sz));
      CHK(hipMemAddressFree(va, sz));
      CHK(hipMemRelease(h2));
    }

    free(src_pg);
    CHK(hipHostFree(src_pin));
    CHK(hipFree(dst));
    printf("\n");
  }
  return 0;
}
