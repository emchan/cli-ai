// Pageable H2D probe v2: reports wall vs CPU time (is the copy CPU-driven?)
// and includes a plain CPU memcpy reference for bandwidth context.
#include <hip/hip_runtime.h>
#include <sys/resource.h>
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
static double cpu_s() {
  struct rusage r;
  getrusage(RUSAGE_SELF, &r);
  return r.ru_utime.tv_sec + r.ru_utime.tv_usec / 1e6 + r.ru_stime.tv_sec +
         r.ru_stime.tv_usec / 1e6;
}

int main(int argc, char **argv) {
  size_t mb = argc > 1 ? atol(argv[1]) : 512;
  int reps = argc > 2 ? atoi(argv[2]) : 7;
  size_t sz = mb << 20;

  // CPU memcpy reference: malloc -> malloc
  void *a = malloc(sz), *b = malloc(sz);
  memset(a, 1, sz);
  double t0 = now_s();
  memcpy(b, a, sz);
  double cref = now_s() - t0;
  printf("CPU memcpy ref      %4zu MB: %8.2f ms -> %7.2f GB/s\n", mb,
         cref * 1e3, sz / cref / 1e9);

  // HIP pageable H2D with CPU-time accounting
  void *src = malloc(sz);
  memset(src, 1, sz);
  void *dst = nullptr;
  CHK(hipMalloc(&dst, sz));
  CHK(hipMemcpy(dst, src, sz, hipMemcpyHostToDevice));  // warmup
  double w0 = now_s(), c0 = cpu_s();
  std::vector<double> t;
  for (int i = 0; i < reps; i++) {
    double x = now_s();
    CHK(hipMemcpy(dst, src, sz, hipMemcpyHostToDevice));
    t.push_back(now_s() - x);
  }
  double wall = now_s() - w0, cpu = cpu_s() - c0;
  size_t n = t.size() / 2;
  std::nth_element(t.begin(), t.begin() + n, t.end());
  printf("pageable H2D        %4zu MB: %8.2f ms -> %7.2f GB/s  | "
         "loop wall %.3f s, loop CPU %.3f s (cpu/wall %.2f)\n",
         mb, t[n] * 1e3, sz / t[n] / 1e9, wall, cpu, wall > 0 ? cpu / wall : 0.0);
  return 0;
}
