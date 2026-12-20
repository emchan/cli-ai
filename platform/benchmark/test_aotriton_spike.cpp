// Direct-API correctness test for the gfx1103 D512 AOTriton spike build.
// Calls aotriton::v3::flash::attn_fwd directly (bypassing torch's SDPA
// dispatcher exclusions) at head_dim=512, masked (bias) and causal
// (windowed) variants, and compares against a CPU fp32 reference.
// Build (in container, spike lib installed to a test prefix first):
//   hipcc -std=c++17 -O2 -I<clone>/include -I<build>/include \
//     platform/benchmark/test_aotriton_spike.cpp -L<spike-lib-dir> -laotriton_v2 \
//     -Wl,-rpath,<spike-lib-dir> -o /tmp/aotriton_spike_test
// Run: LD_LIBRARY_PATH=<spike-lib-dir>:$LD_LIBRARY_PATH /tmp/aotriton_spike_test
#include <aotriton/flash.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace AOTRITON_NS;

static void check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::printf("HIP ERROR %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

int main() {
  const int B = 1, H = 1, S = 256, D = 512;
  const int N = B * H * S * D;
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<__half> hQ(N), hK(N), hV(N);
  for (int i = 0; i < N; i++) {
    hQ[i] = __float2half(nd(rng));
    hK[i] = __float2half(nd(rng));
    hV[i] = __float2half(nd(rng));
  }
  // Bias/mask: -inf where row < col//2 (block-causal-ish), else 0.
  std::vector<__half> hBias(S * S, __float2half(0.0f));
  for (int i = 0; i < S; i++)
    for (int j = 0; j < S; j++)
      if (j > i / 2) hBias[i * S + j] = __float2half(-INFINITY);

  __half *dQ, *dK, *dV, *dOut, *dBias;
  float* dL;
  check(hipMalloc(&dQ, N * 2), "malloc Q");
  check(hipMalloc(&dK, N * 2), "malloc K");
  check(hipMalloc(&dV, N * 2), "malloc V");
  check(hipMalloc(&dOut, N * 2), "malloc Out");
  check(hipMalloc(&dBias, S * S * 2), "malloc B");
  check(hipMalloc(&dL, B * H * S * 4), "malloc L");
  check(hipMemcpy(dQ, hQ.data(), N * 2, hipMemcpyHostToDevice), "cpy Q");
  check(hipMemcpy(dK, hK.data(), N * 2, hipMemcpyHostToDevice), "cpy K");
  check(hipMemcpy(dV, hV.data(), N * 2, hipMemcpyHostToDevice), "cpy V");
  check(hipMemcpy(dBias, hBias.data(), S * S * 2, hipMemcpyHostToDevice), "cpy B");
  check(hipMemset(dOut, 0, N * 2), "memset Out");

  auto T4 = [](void* p, int b, int h, int s, int d) {
    return TensorView<4>(reinterpret_cast<intptr_t>(p),
                         std::array<uint64_t, 4>{(uint64_t)b, (uint64_t)h, (uint64_t)s, (uint64_t)d},
                         std::array<uint64_t, 4>{(uint64_t)(h * s * d), (uint64_t)(s * d), (uint64_t)d, 1},
                         DType::kFloat16);
  };

  for (int variant = 0; variant < 2; variant++) {
    // variant 0: bias mask (BIAS_TYPE derived from B non-null), no causal
    // variant 1: causal windowed, no bias
    check(hipMemset(dOut, 0, N * 2), "memset Out");
    v3::flash::attn_fwd_params params;
    params.Q = T4(dQ, B, H, S, D);
    params.K = T4(dK, B, H, S, D);
    params.V = T4(dV, B, H, S, D);
    params.Out = T4(dOut, B, H, S, D);
    params.Sm_scale = 1.0f / std::sqrt((float)D);
    params.L = TensorView<2>(reinterpret_cast<intptr_t>(dL),
                             std::array<uint64_t, 2>{(uint64_t)(B * H), (uint64_t)S},
                             std::array<uint64_t, 2>{(uint64_t)S, 1}, DType::kFloat32);
    params.B = (variant == 0)
        ? TensorView<4>(reinterpret_cast<intptr_t>(dBias),
                        std::array<uint64_t, 4>{1, 1, (uint64_t)S, (uint64_t)S},
                        std::array<uint64_t, 4>{(uint64_t)(S * S), (uint64_t)(S * S), (uint64_t)S, 1},
                        DType::kFloat16)
        : TensorView<4>(0, std::array<uint64_t, 4>{0, 0, 0, 0},
                        std::array<uint64_t, 4>{0, 0, 0, 0}, DType::kFloat16);
    params.A = TensorView<2>(0, std::array<uint64_t, 2>{0, 0},
                             std::array<uint64_t, 2>{0, 0}, DType::kFloat16);
    params.Max_seqlen_q = S;
    params.Max_seqlen_k = S;
    params.dropout_p = 0.0f;
    params.philox_offset2 = 0;
    params.encoded_softmax = TensorView<4>(0, std::array<uint64_t, 4>{0, 0, 0, 0},
                                           std::array<uint64_t, 4>{0, 0, 0, 0}, DType::kFloat16);
    params.causal_type = (variant == 1) ? v3::flash::CausalType::WindowedAttention
                                        : v3::flash::CausalType::None;
    params.window_left = v3::flash::WindowValue::BottomRightAligned;
    params.window_right = v3::flash::WindowValue::BottomRightAligned;
    hipStream_t stream = 0;
    hipError_t err = v3::flash::attn_fwd(params, v3::flash::attn_fwd_params::kVersion, stream);
    if (err != hipSuccess) {
      std::printf("variant=%d attn_fwd FAILED: %s\n", variant, hipGetErrorString(err));
      continue;
    }
    check(hipStreamSynchronize(stream), "sync");
    std::vector<__half> hOut(N);
    check(hipMemcpy(hOut.data(), dOut, N * 2, hipMemcpyDeviceToHost), "cpy Out");

    // CPU fp32 reference
    double maxerr = 0, meanabs = 0;
    long nan = 0;
    float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> scores(S);
    for (int i = 0; i < S; i++) {
      float mx = -INFINITY;
      for (int j = 0; j < S; j++) {
        if (variant == 0 && j > i / 2) { scores[j] = -INFINITY; continue; }
        if (variant == 1 && j > i) { scores[j] = -INFINITY; continue; }
        double acc = 0;
        for (int d = 0; d < D; d++)
          acc += (double)__half2float(hQ[i * D + d]) * (double)__half2float(hK[j * D + d]);
        scores[j] = (float)(acc * scale);
        mx = fmaxf(mx, scores[j]);
      }
      double sum = 0;
      for (int j = 0; j < S; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
      for (int d = 0; d < D; d++) {
        double acc = 0;
        for (int j = 0; j < S; j++)
          if (scores[j] > 0) acc += (scores[j] / sum) * (double)__half2float(hV[j * D + d]);
        float got = __half2float(hOut[i * D + d]);
        if (std::isnan(got)) nan++;
        maxerr = std::fmax(maxerr, std::fabs((double)got - acc));
        meanabs += std::fabs(acc);
      }
    }
    std::printf("variant=%d (bias=%d causal=%d) nan=%ld maxerr=%.6g meanabs=%.6g\n",
                variant, variant == 0, variant == 1, nan, maxerr, meanabs / N);
  }
  std::printf("DONE\n");
  return 0;
}
