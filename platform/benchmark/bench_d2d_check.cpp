// Diagnose the d2d control: does hipMemcpyAsync D2D actually move data?
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>

#define CHK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e)); return 1; } } while (0)

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
  const size_t sz = 64u << 20;  // 64 MB
  char *a = nullptr, *b = nullptr;
  CHK(hipMalloc(&a, sz));
  CHK(hipMalloc(&b, sz));
  CHK(hipMemset(a, 0xAB, sz));
  CHK(hipMemset(b, 0x00, sz));
  CHK(hipDeviceSynchronize());

  hipStream_t st;
  CHK(hipStreamCreate(&st));
  hipEvent_t e0, e1;
  CHK(hipEventCreate(&e0));
  CHK(hipEventCreate(&e1));

  double t0 = now_s();
  CHK(hipMemcpyAsync(b, a, sz, hipMemcpyDeviceToDevice, st));
  CHK(hipEventRecord(e0, st));
  CHK(hipStreamSynchronize(st));
  CHK(hipEventRecord(e1, st));
  CHK(hipStreamSynchronize(st));
  double wall = now_s() - t0;
  float gpu_ms = 0;
  CHK(hipEventElapsedTime(&gpu_ms, e0, e1));
  // NB: e0 recorded after memcpy enqueue, so gpu_ms measures only post-e0 work;
  // time the memcpy itself with events around it instead.
  printf("wall %.4f ms (async enqueue+sync), event_after %.3f ms\n", wall * 1e3, gpu_ms);

  // proper event timing around the copy
  CHK(hipEventRecord(e0, st));
  CHK(hipMemcpyAsync(b, a, sz, hipMemcpyDeviceToDevice, st));
  CHK(hipEventRecord(e1, st));
  CHK(hipStreamSynchronize(st));
  gpu_ms = 0;
  CHK(hipEventElapsedTime(&gpu_ms, e0, e1));
  printf("event-timed d2d 64 MB: %.3f ms -> %.1f GB/s\n", gpu_ms, sz / (gpu_ms / 1e3) / 1e9);

  // verify data actually moved
  char h[4] = {0, 0, 0, 0};
  CHK(hipMemcpy(h, b + sz / 2, 4, hipMemcpyDeviceToHost));
  printf("b[sz/2] = %02x %02x %02x %02x (expect ab ab ab ab)\n", h[0], h[1], h[2], h[3]);

  // host-side timing of the same copy (sync API)
  double t1 = now_s();
  CHK(hipMemcpy(b, a, sz, hipMemcpyDeviceToDevice));
  double w2 = now_s() - t1;
  printf("sync hipMemcpy d2d: %.4f ms -> %.1f GB/s\n", w2 * 1e3, sz / w2 / 1e9);
  CHK(hipMemcpy(h, b + sz / 2, 4, hipMemcpyDeviceToHost));
  printf("after sync: b[sz/2] = %02x (expect ab)\n", h[0]);
  return 0;
}
