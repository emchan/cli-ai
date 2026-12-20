#!/usr/bin/env python3
"""Microbenchmark: GEMM with weights in (a) device memory, (b) hipHostMallocMapped
zero-copy host memory, (c) hipMallocManaged memory.

Shape matches the FramePack sampling hotspot: F.linear with
x (17226, 3072) bf16 @ W (3072, 3072) bf16, ROCm/gfx1103.
Run inside the cli-ai container (needs libamdhip64 + a C++ compiler
for the tiny tensor-wrapping extension):

  ./cli-ai-podman.sh bash -lc "cd /work && \
    LD_LIBRARY_PATH=/work/build-gfx1103/install-aotriton15/lib:/work/build-gfx1103/install/lib:/opt/rocm/lib \
    HSA_OVERRIDE_GFX_VERSION=11.0.3 \
    ./build-gfx1103/torch-venv/bin/python platform/benchmark/bench_mapped_gemm.py"
"""
import ctypes
import os
import statistics
import time

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

def _load_hip():
    import glob

    for cand in ("libamdhip64.so.1", "libamdhip64.so.7",
                 "/opt/rocm/lib/libamdhip64.so.7",
                 "/opt/rocm-7.2.0/lib/libamdhip64.so.7"):
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    hits = sorted(glob.glob("/opt/rocm*/lib/libamdhip64.so*"))
    if hits:
        return ctypes.CDLL(hits[0])
    raise OSError("libamdhip64 not found (looked in LD_LIBRARY_PATH and /opt/rocm*/lib)")


hip = _load_hip()
hip.hipHostMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]
hip.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint32]
hip.hipMallocManaged.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32]

HIP_HOST_MALLOC_MAPPED = 0x02

_PYTORCH_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "build-gfx1103", "src", "pytorch",
)
_ext = load_inline(
    name="mapped_tensor_wrap",
    cpp_sources=[
        """
        #include <torch/extension.h>
        torch::Tensor wrap_ptr(int64_t ptr, int64_t rows, int64_t cols) {
            auto deleter = [](void*) {};
            return torch::from_blob((void*)ptr, {rows, cols}, deleter,
                torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
        }
        """
    ],
    functions=["wrap_ptr"],
    extra_cflags=["-O3"],
    # Include roots for the source-tree torch layout (torch/all.h lives
    # under torch/csrc/api/include; generated headers under build/).
    extra_include_paths=[
        os.path.join(_PYTORCH_SRC, "torch", "csrc", "api", "include"),
        _PYTORCH_SRC,
        os.path.join(_PYTORCH_SRC, "build", "aten", "src"),
        os.path.join(_PYTORCH_SRC, "build"),
        os.path.join(_PYTORCH_SRC, "aten", "src"),
        os.path.join(_PYTORCH_SRC, "third_party", "pybind11", "include"),
    ],
)


def alloc_mapped(nbytes):
    host_ptr = ctypes.c_void_p()
    rc = hip.hipHostMalloc(ctypes.byref(host_ptr), nbytes, HIP_HOST_MALLOC_MAPPED)
    assert rc == 0, f"hipHostMalloc rc={rc}"
    dev_ptr = ctypes.c_void_p()
    rc = hip.hipHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, 0)
    assert rc == 0, f"hipHostGetDevicePointer rc={rc}"
    return host_ptr, dev_ptr


def alloc_managed(nbytes):
    ptr = ctypes.c_void_p()
    rc = hip.hipMallocManaged(ctypes.byref(ptr), nbytes, 0)
    assert rc == 0, f"hipMallocManaged rc={rc}"
    return ptr, ptr  # UVA: host ptr == device ptr


def bench(x, make_weights, label, iters=5):
    w = make_weights()
    torch.cuda.synchronize()
    ref = None
    times = []
    for i in range(iters + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y = F.linear(x, w)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i == 0:
            ref = y.clone()
        if i >= 2:
            times.append(dt)
    err = (y.float() - ref.float()).abs().max().item()
    print(f"{label}: median={statistics.median(times)*1e3:.1f}ms "
          f"min={min(times)*1e3:.1f}ms max={max(times)*1e3:.1f}ms "
          f"self_consistency_err={err:.4f}", flush=True)
    return statistics.median(times), ref


def main():
    torch.manual_seed(0)
    rows, cols = 3072, 3072
    nbytes = rows * cols * 2
    w_cpu = (torch.randn(rows, cols) * 0.02).to(torch.bfloat16)
    w_bytes = w_cpu.view(torch.int16).numpy().tobytes()

    def make_device():
        return w_cpu.to("cuda")

    def make_mapped():
        host_ptr, dev_ptr = alloc_mapped(nbytes)
        ctypes.memmove(host_ptr, w_bytes, nbytes)
        torch.cuda.synchronize()
        return _ext.wrap_ptr(dev_ptr.value, rows, cols)

    def make_managed():
        host_ptr, dev_ptr = alloc_managed(nbytes)
        ctypes.memmove(host_ptr, w_bytes, nbytes)
        torch.cuda.synchronize()
        return _ext.wrap_ptr(dev_ptr.value, rows, cols)

    x = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)
    t_dev, ref_dev = bench(x, make_device, "device")
    t_map, ref_map = bench(x, make_mapped, "mapped")
    cross = (ref_map.float() - ref_dev.float()).abs().max().item()
    print(f"cross-check mapped-vs-device max_abs_err={cross:.4f}", flush=True)
    print(f"RESULT device={t_dev*1e3:.1f}ms mapped={t_map*1e3:.1f}ms")
    print(f"RATIO mapped/device={t_map/t_dev:.2f}x")
    try:
        t_man, ref_man = bench(x, make_managed, "managed")
        cross_man = (ref_man.float() - ref_dev.float()).abs().max().item()
        print(f"cross-check managed-vs-device max_abs_err={cross_man:.4f}", flush=True)
        print(f"RESULT managed={t_man*1e3:.1f}ms")
        print(f"RATIO managed/device={t_man/t_dev:.2f}x")
    except Exception as e:
        print(f"managed: FAILED ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
