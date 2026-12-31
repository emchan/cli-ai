#!/usr/bin/env python3
"""Shape/operator smoke tests for Fooocus + FramePack + Stable Audio 3 CLIs.

Runs small synthetic tensors through the attention/math operators and shape
transforms the CLIs rely on. No model downloads, no GPU required.

Trace-derived shapes (logs / bridge traces):
  Fooocus:
    - VAE latent z: (1, 4, 64, 64) ("Working with z of shape (1, 4, 64, 64)")
    - SDXL image space (896,1152) -> latent /8
  FramePack (vattn bridge/log traces):
    - (1,32,351,128) mask=True   (Llama text encoder)
    - (1,12,77,64)   mask=True   (CLIP text encoder)
    - (1,16,729,72)  mask=False  (transformer self-attn)
    - (1,24,512,128) mask=True
    - (1,1,640,512)  mask=True
    - (1,1,320,512)  mask=True
    - full-demo large shape (1,24,17962,128) mask=False tested as scaled proxy
"""
import csv
import datetime
import os
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "packages"))

from vattention.attention_ref import sdpa_chunked, sdpa_math

try:
    import torch.nn.functional as F
except Exception:
    F = None

RESULTS = []
RESULTS_CSV = os.environ.get("TEST_OPERATORS_CSV", os.path.join(ROOT, "test_operators_results.csv"))
CURRENT_DEVICE = ""
CURRENT_DEVICE_NAME = ""


def _gpu_name(dev):
    name = ""
    try:
        if dev.type == "cuda":
            idx = dev.index if dev.index is not None else 0
            try:
                import subprocess
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", f"--id={idx}"],
                    text=True, stderr=subprocess.DEVNULL, timeout=5,
                ).strip()
                if out:
                    return out.splitlines()[0].strip()
            except Exception:
                pass
            try:
                return torch.cuda.get_device_name(idx)
            except Exception:
                pass
        if dev.type == "xpu":
            idx = dev.index if dev.index is not None else 0
            try:
                return torch.xpu.get_device_name(idx)
            except Exception:
                pass
    except Exception:
        pass
    try:
        import subprocess
        out = subprocess.check_output(["rocminfo"], text=True, stderr=subprocess.DEVNULL, timeout=10)
        for line in out.splitlines():
            if "Marketing Name" in line and ":" in line:
                nm = line.split(":", 1)[1].strip()
                if nm and nm != "N/A":
                    return nm
    except Exception:
        pass
    return name


def _record(name, status, max_err="", detail="", device=None, device_name=None):
    dev = device if device is not None else CURRENT_DEVICE
    dname = device_name if device_name is not None else CURRENT_DEVICE_NAME
    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "device": dev,
        "device_name": dname,
        "test": name,
        "status": status,
        "max_err": max_err,
        "detail": detail,
    }
    RESULTS.append(row)


def _write_csv():
    if not RESULTS:
        return
    os.makedirs(os.path.dirname(os.path.abspath(RESULTS_CSV)), exist_ok=True)
    # append if exists with same header
    exists = os.path.exists(RESULTS_CSV) and os.path.getsize(RESULTS_CSV) > 0
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(RESULTS[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(RESULTS)
    print(f"results csv: {RESULTS_CSV} ({len(RESULTS)} rows)")


def skip(name, reason=""):
    print(f"skip {name}: {reason}")
    _record(name, "SKIP", detail=str(reason))


def check(name, cond, msg=""):
    if not cond:
        _record(name, "FAIL", detail=msg)
        _write_csv()
        raise SystemExit(f"FAIL: {name}: {msg}")
    print(f"ok  {name}")
    _record(name, "PASS")


def check_close(name, a, b, tol=2e-4):
    err = float((a - b).abs().max().item())
    if err <= tol:
        print(f"ok  {name}")
        _record(name, "PASS", max_err=f"{err:.6g}")
        return err
    _record(name, "FAIL", max_err=f"{err:.6g}", detail=f"tol={tol}")
    _write_csv()
    raise SystemExit(f"FAIL: {name}: max_err={err} tol={tol}")


def test_fooocus_shapes():
    # From fooocus test log: "Working with z of shape (1, 4, 64, 64) = 16384 dimensions."
    z = torch.randn(1, 4, 64, 64)
    check("fooocus.vae.z.shape", z.shape == (1, 4, 64, 64))
    check("fooocus.vae.z.numel", z.numel() == 16384)
    h, w = 896, 1152
    check("fooocus.vae.latent_from_image_space", (1, 4, h // 8, w // 8) == (1, 4, 112, 144))

    cases = [
        # (B,H,L,S,D, mask, causal)
        (1, 8, 77, 77, 64, False, False),     # CLIP text
        (2, 8, 77, 77, 64, False, False),     # batched CLIP
        (1, 10, 4096, 4096, 64, False, False),# UNet self-attn (64x64 latent)
        (1, 10, 4096, 77, 64, False, False),  # UNet cross-attn to text
        (2, 20, 128, 128, 64, False, False),
    ]
    for (B, H, L, S, D, use_mask, causal) in cases:
        q = torch.randn(B, H, L, D, dtype=torch.float32)
        k = torch.randn(B, H, S, D, dtype=torch.float32)
        v = torch.randn(B, H, S, D, dtype=torch.float32)
        mask = torch.zeros(B, 1, L, S, dtype=torch.float32) if use_mask else None
        ref = sdpa_math(q, k, v, attn_mask=mask, is_causal=causal)
        out = sdpa_chunked(q, k, v, attn_mask=mask, is_causal=causal, q_chunk=256)
        check(f"fooocus.sdpa.shape B={B} H={H} L={L} S={S} D={D}", out.shape == (B, H, L, D))
        check_close(f"fooocus.sdpa.err B={B} H={H} L={L} S={S} D={D}", out, ref)

    # mask broadcast (B,1,L,S)
    B, H, L, S, D = 1, 8, 77, 77, 64
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, S, D)
    v = torch.randn(B, H, S, D)
    mask = torch.zeros(1, 1, L, S)
    mask[..., :, 40:] = -1e9
    ref = sdpa_math(q, k, v, attn_mask=mask)
    out = sdpa_chunked(q, k, v, attn_mask=mask, q_chunk=32)
    check_close("fooocus.sdpa.mask_broadcast", out, ref)


def test_framepack_shapes():
    # Real bridge/log trace shapes.
    cases = [
        (1, 32, 351, 351, 128, True, False),   # Llama text encoder
        (1, 12, 77, 77, 64, True, False),      # CLIP text encoder
        (1, 16, 729, 729, 72, False, False),   # transformer self-attn
        (1, 24, 512, 512, 128, True, False),   # masked transformer attn
        (1, 1, 640, 640, 512, True, False),    # large head-dim masked
        (1, 1, 320, 320, 512, True, False),    # large head-dim masked
        (1, 24, 256, 256, 128, False, False),  # proxy for full-demo (1,24,17962,128)
    ]
    for (B, H, L, S, D, use_mask, causal) in cases:
        q = torch.randn(B, H, L, D, dtype=torch.float32)
        k = torch.randn(B, H, S, D, dtype=torch.float32)
        v = torch.randn(B, H, S, D, dtype=torch.float32)
        mask = None
        if use_mask:
            mask = torch.zeros(B, 1, L, S, dtype=torch.float32)
            pad = max(1, S // 8)
            mask[..., :, -pad:] = float('-inf')
        ref = sdpa_math(q, k, v, attn_mask=mask, is_causal=causal)
        out = sdpa_chunked(q, k, v, attn_mask=mask, is_causal=causal, q_chunk=128)
        check(f"framepack.sdpa.shape B={B} H={H} L={L} D={D} mask={use_mask}", out.shape == (B, H, L, D))
        check_close(f"framepack.sdpa.err B={B} H={H} L={L} D={D} mask={use_mask}", out, ref)

    # FramePack latent/history shapes (from framepack-cli.py)
    height, width = 544, 704
    latent_window_size = 9
    check("framepack.latent.num_frames", latent_window_size * 4 - 3 == 33)
    history_latents = torch.zeros(size=(1, 16, 1 + 2 + 16, height // 8, width // 8), dtype=torch.float32)
    check("framepack.history_latents.shape", history_latents.shape == (1, 16, 19, 68, 88))
    total_latent_sections = int(max(round((5 * 30) / (latent_window_size * 4)), 1))
    check("framepack.total_latent_sections_5s", total_latent_sections == 4)

    indices = torch.arange(0, sum([1, 0, latent_window_size, 1, 2, 16])).unsqueeze(0)
    clean_latent_indices_pre, blank_indices, latent_indices, clean_latent_indices_post, clean_latent_2x_indices, clean_latent_4x_indices = indices.split([1, 0, latent_window_size, 1, 2, 16], dim=1)
    check("framepack.indices.pre", clean_latent_indices_pre.shape == (1, 1))
    check("framepack.indices.blank", blank_indices.shape == (1, 0))
    check("framepack.indices.latent", latent_indices.shape == (1, 9))
    check("framepack.indices.post", clean_latent_indices_post.shape == (1, 1))
    check("framepack.indices.2x", clean_latent_2x_indices.shape == (1, 2))
    check("framepack.indices.4x", clean_latent_4x_indices.shape == (1, 16))


def test_stable_audio_shapes():
    # Stable Audio 3 (packages/stable-audio-3/stable_audio_3) uses 1D audio tensors
    # shaped (B, C, T) and DiT patch/rearrange operators.

    # DiT patching: rearrange "b (t p) c -> b t (c p)" and inverse (models/dit.py)
    B, T, C, P = 2, 16, 8, 2
    x = torch.randn(B, T * P, C)
    patched = x.reshape(B, T, P, C).permute(0, 1, 3, 2).reshape(B, T, C * P)
    check("stable_audio.dit.patch.shape", patched.shape == (B, T, C * P))
    unpatched = patched.reshape(B, T, C, P).permute(0, 1, 3, 2).reshape(B, T * P, C)
    check_close("stable_audio.dit.unpatch.roundtrip", unpatched, x)

    # DiT output rearrange: (B, C*P, T) -> (B, C, T*P)
    y = torch.randn(B, C * P, T)
    y_unpatched = y.reshape(B, C, P, T).permute(0, 1, 3, 2).reshape(B, C, T * P)
    check("stable_audio.dit.output_unpatch.shape", y_unpatched.shape == (B, C, T * P))

    # Timestep embedding concat along channel dim: cat([x, t_embed[:,:,None].expand(-1,-1,T)], dim=1)
    io_channels = 64
    x = torch.randn(B, io_channels, T)
    t_embed = torch.randn(B, io_channels)
    x_cond = torch.cat([x, t_embed.unsqueeze(2).expand(-1, -1, x.shape[2])], dim=1)
    check("stable_audio.dit.timestep_concat.shape", x_cond.shape == (B, io_channels * 2, T))

    # Prepend conditioning mask shapes (B, T)
    prepend_length = 5
    prepend_mask = torch.ones((B, prepend_length), dtype=torch.bool)
    mask = torch.ones((B, T), dtype=torch.bool)
    full_mask = torch.cat([prepend_mask, mask], dim=1)
    check("stable_audio.dit.prepend_mask.shape", full_mask.shape == (B, prepend_length + T))

    # Autoencoder latent/audio shapes (B, C, T)
    sample_rate = 44100
    duration_s = 1.0
    audio = torch.randn(1, 2, int(sample_rate * duration_s))  # stereo waveform
    check("stable_audio.audio.shape", audio.shape == (1, 2, 44100))
    latent_dim = 64
    downsample = 2048  # representative
    latent_t = audio.shape[-1] // downsample
    latent = torch.randn(1, latent_dim, latent_t)
    check("stable_audio.latent.shape", latent.shape == (1, 64, 21))

    # Attention mask expansion (B, T) -> (B, 1, T) used in DiT
    m = torch.ones(B, T, dtype=torch.bool)
    m_exp = m.unsqueeze(1)
    check("stable_audio.mask.expand.shape", m_exp.shape == (B, 1, T))


def _torch_devices():
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            devs.append(torch.device(f"cuda:{i}"))
    # Intel XPU
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            n = torch.xpu.device_count() if hasattr(torch.xpu, "device_count") else 1
            for i in range(n):
                devs.append(torch.device(f"xpu:{i}"))
    except Exception:
        pass
    return devs


def test_attention_backends(device=None):
    # Test default PyTorch attention (SDPA) and Vulkan attention against math ref.
    torch.manual_seed(0)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    devname = str(dev)
    cases = [
        (1, 2, 64, 64, 32, False, False),
        (1, 4, 128, 128, 64, False, False),
        (1, 2, 32, 32, 32, True, False),   # causal
        (1, 2, 32, 48, 32, False, True),   # mask
    ]
    for (B, H, L, S, D, causal, use_mask) in cases:
        q = torch.randn(B, H, L, D, dtype=torch.float32, device=dev)
        k = torch.randn(B, H, S, D, dtype=torch.float32, device=dev)
        v = torch.randn(B, H, S, D, dtype=torch.float32, device=dev)
        mask = None
        if use_mask:
            mask = torch.zeros(B, 1, L, S, dtype=torch.float32, device=dev)
            mask[..., :, -8:] = float('-inf')
        ref = sdpa_math(q.cpu(), k.cpu(), v.cpu(), attn_mask=mask.cpu() if mask is not None else None, is_causal=causal)

        # Default PyTorch SDPA (uses default/backend-selected kernel)
        try:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            check(f"attn.sdpa_default.shape[{devname}] B={B} H={H} L={L} D={D}", tuple(out.shape) == tuple(ref.shape))
            check_close(f"attn.sdpa_default.err[{devname}] B={B} H={H} L={L} D={D}", out.detach().cpu().float(), ref, tol=2e-4)
        except Exception as e:
            skip(f"attn.sdpa_default[{devname}] B={B} H={H} L={L} D={D}", e)

        # Explicit SDPA math backend (when available)
        try:
            from torch.backends.cuda import sdp_kernel
            try:
                from torch.nn.attention import sdpa_kernel, SDPBackend
                with sdpa_kernel([SDPBackend.MATH]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            except Exception:
                with sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            check(f"attn.sdpa_math_backend.shape[{devname}] B={B} H={H} L={L} D={D}", tuple(out.shape) == tuple(ref.shape))
            check_close(f"attn.sdpa_math_backend.err[{devname}] B={B} H={H} L={L} D={D}", out.detach().cpu().float(), ref, tol=2e-4)
        except Exception:
            try:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
                check(f"attn.sdpa_math_fallback.shape[{devname}] B={B} H={H} L={L} D={D}", tuple(out.shape) == tuple(ref.shape))
                check_close(f"attn.sdpa_math_fallback.err[{devname}] B={B} H={H} L={L} D={D}", out.detach().cpu().float(), ref, tol=2e-4)
            except Exception as e2:
                skip(f"attn.sdpa_math_backend[{devname}] B={B} H={H} L={L} D={D}", e2)

        # Vulkan attention (runs on Vulkan device; result compared to ref)
        try:
            from vattention.vulkan_sdpa import sdpa_vulkan
            out = sdpa_vulkan(q, k, v, attn_mask=mask, is_causal=causal)
            out_t = out if isinstance(out, torch.Tensor) else torch.from_numpy(out)
            check(f"attn.vulkan.shape[{devname}] B={B} H={H} L={L} D={D}", tuple(out_t.shape) == tuple(ref.shape))
            check_close(f"attn.vulkan.err[{devname}] B={B} H={H} L={L} D={D}", out_t.detach().cpu().float(), ref, tol=2e-3)
        except Exception as e:
            skip(f"attn.vulkan[{devname}] B={B} H={H} L={L} D={D}", e)


def _classify_precision_path(kernel_name, dtype_label):
    """Classify the execution path from a profiler kernel name + dtype.

    Heuristic (documented so results are interpretable across vendors):
      * NVIDIA names containing tf32/mma/xmma/tensor/cutlass/cublas are
        tensor-core paths at the input bit width.
      * AMD names containing wmma/mfma are matrix-core (WMMA) paths;
        Tensile library GEMM names are matrix-core library kernels for
        16/8-bit inputs (RDNA3 WMMA has no FP32-input format, so pure
        FP32 GEMMs are necessarily vector/SIMT).
      * Anything else is reported as SIMT/vector at the input width.
    The raw kernel name is always recorded alongside the classification.
    """
    name = (kernel_name or "").lower()
    bits = {"fp32": 32, "tf32": 32, "bf16": 16, "fp16": 16, "int8": 8,
            "int8_wo": 8, "int4_wo": 4}.get(dtype_label, 0)
    if "tf32" in name:
        return "tensor-core tf32 (32-bit in, 10-bit mantissa)"
    if dtype_label == "fp32":
        return "simt/vector 32-bit (no FP32-input matrix format)"
    if any(m in name for m in ("wmma", "mfma", "mi16x16")):
        return f"matrix-core WMMA/MFMA {bits}-bit"
    if dtype_label == "int8" and any(m in name for m in ("imma", "int8", "s8", "i8")):
        return "tensor-core 8-bit"
    if any(m in name for m in ("mma", "xmma", "tensor", "cutlass", "cublas")):
        return f"tensor-core {bits}-bit"
    if "tensile" in name:
        return f"matrix-core library GEMM (Tensile) {bits}-bit"
    return f"simt/vector {bits}-bit (no matrix marker in kernel name)"


def _profile_top_kernel(fn, dev):
    """Run fn under torch.profiler; return (top_kernel_name, classification_hint)."""
    from torch.profiler import ProfilerActivity, profile

    if dev.type == "cuda":
        sync = torch.cuda.synchronize
    elif dev.type == "xpu" and hasattr(torch, "xpu"):
        sync = torch.xpu.synchronize
    else:
        sync = lambda: None
    acts = [ProfilerActivity.CPU]
    if dev.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    with profile(activities=acts, record_shapes=True, with_stack=False) as prof:
        for _ in range(3):
            fn()
        sync()
    # Prefer actual device kernels over aten::* operator aggregates
    # (operator events also carry device time via their children).
    cands = [e for e in prof.key_averages()
             if getattr(e, "self_device_time_total", 0) > 0
             and not e.key.startswith(("aten::", "torch::", "prim::"))]
    if not cands:
        cands = [e for e in prof.key_averages()
                 if getattr(e, "self_device_time_total", 0) > 0]
    if not cands:  # ROCm profiler may only fill CPU-side averages
        cands = [e for e in prof.key_averages() if getattr(e, "count", 0) > 0]
    if not cands:
        return "", ""
    cands.sort(key=lambda e: getattr(e, "self_device_time_total", 0), reverse=True)
    return cands[0].key, cands[0].key


def _device_info_detail(dev):
    parts = [f"name={_gpu_name(dev)}"]
    try:
        props = torch.cuda.get_device_properties(dev)
        arch = getattr(props, "gcnArchName", "") or f"SM{props.major}{props.minor}"
        parts.append(f"arch={arch}")
        parts.append(f"multiprocessors={props.multi_processor_count}")
        parts.append(f"total_mem={props.total_memory // 2**20}MiB")
    except Exception as e:
        parts.append(f"props_error={type(e).__name__}")
    parts.append(f"torch={torch.__version__}")
    parts.append(f"hip={getattr(torch.version, 'hip', None)}")
    try:
        parts.append(f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}")
    except Exception:
        pass
    return " ".join(parts)


def test_gemm_throughput(device=None):
    """Dense GEMM throughput (TFLOPS) with dummy GPU-resident weights.

    Weights/inputs are created directly on the device, so the timed
    loop measures math only - no host->device copies (unlike the
    FramePack DynamicSwap path). Intended for cross-GPU comparison
    (e.g. Radeon 780M WMMA vs RTX 3060 tensor cores) at identical
    shapes/precisions: run on each machine and compare the
    gemm.throughput rows (also written to the results CSV).

    Shapes: the FramePack production GEMM (17226x3072 @ 3072x3072)
    and a square 4096^3. Precisions: fp32 (TF32 off), bf16, fp16,
    tf32 (NVIDIA only; RDNA3 has no TF32 tensor path), int8 via
    torch._int_mm when available, and int8/int4 weight-only quantized
    Linear (torchao IntxWeightOnlyConfig, bf16 activations — the
    FramePack int4 deployment path; effective TFLOPS counts dense
    flops, timing includes dequantization) when torchao supports the
    device. Set TEST_OPERATORS_SKIP_GEMM=1 to skip,
    TEST_OPERATORS_GEMM_ITERS=N to override iteration counts.

    Profiling: for each precision, a short torch.profiler capture
    identifies the top GPU kernel and classifies the execution path
    (tensor-core TF32/8-bit, WMMA matrix-core 16-bit, library GEMM,
    or SIMT/vector - see _classify_precision_path; the raw kernel
    name is recorded alongside). One Chrome trace per device is
    exported next to the results CSV, named
    profile_<GPU type>_cuda<N>.json. Set
    TEST_OPERATORS_SKIP_PROFILE=1 to disable profiling/export.
    """
    import time as _time

    if os.environ.get("TEST_OPERATORS_SKIP_GEMM") == "1":
        skip("gemm.throughput", "TEST_OPERATORS_SKIP_GEMM=1")
        return
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cpu":
        skip("gemm.throughput[cpu]", "GPU-only benchmark")
        return
    devname = str(dev)
    is_rocm = getattr(torch.version, "hip", None) is not None
    iters = int(os.environ.get("TEST_OPERATORS_GEMM_ITERS", "20"))
    _shapes_env = os.environ.get("TEST_OPERATORS_GEMM_SHAPES", "")
    if _shapes_env:
        shapes = [tuple(int(v) for v in part.split("x")) for part in _shapes_env.split(",") if part.strip()]
    else:
        shapes = [(17226, 3072, 3072), (4096, 4096, 4096)]
    if dev.type == "cuda":
        sync = torch.cuda.synchronize
    elif dev.type == "xpu" and hasattr(torch, "xpu"):
        sync = torch.xpu.synchronize
    else:
        sync = lambda: None

    def bench_mm(a, b, n):
        with torch.no_grad():
            for _ in range(2):
                _ = torch.mm(a, b)
            sync()
            t0 = _time.perf_counter()
            for _ in range(n):
                _ = torch.mm(a, b)
            sync()
        return (_time.perf_counter() - t0) / n

    def record(dtype_label, m, n, k, secs, profile_fn=None):
        tflops = 2.0 * m * n * k / secs / 1e12
        name = f"gemm.throughput[{devname}] {dtype_label} {m}x{n}x{k}"
        path_detail = ""
        if profile_fn is not None and os.environ.get("TEST_OPERATORS_SKIP_PROFILE") != "1":
            try:
                kern, _ = _profile_top_kernel(profile_fn, dev)
                path_detail = f" path={_classify_precision_path(kern, dtype_label)} kernel={kern[:90]}"
            except Exception as e:
                path_detail = f" path=profile-unavailable({type(e).__name__})"
        print(f"ok  {name}: {tflops:.2f} TFLOPS ({secs*1e3:.1f}ms){path_detail}")
        _record(name, "PASS", max_err="", detail=f"{tflops:.2f} TFLOPS ({secs*1e3:.1f}ms){path_detail}")

    # Hardware summary row for cross-machine CSV comparison.
    _info = _device_info_detail(dev)
    print(f"ok  gemm.device_info[{devname}]: {_info}")
    _record(f"gemm.device_info[{devname}]", "PASS", detail=_info)

    # Export one Chrome trace per device, uniquely named after the GPU
    # type (sanitized) + device index, next to the results CSV.
    if dev.type == "cuda" and os.environ.get("TEST_OPERATORS_SKIP_PROFILE") != "1":
        try:
            from torch.profiler import ProfilerActivity, profile

            _san = "".join(ch if ch.isalnum() else "_" for ch in _gpu_name(dev)).strip("_")
            while "__" in _san:
                _san = _san.replace("__", "_")
            _trace_path = os.path.join(
                os.path.dirname(os.path.abspath(RESULTS_CSV)),
                f"profile_{_san or 'gpu'}_{devname.replace(':', '_')}.json",
            )
            _pa = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
            _pb = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as _prof:
                for _ in range(3):
                    _ = torch.mm(_pa, _pb)
                sync()
            _prof.export_chrome_trace(_trace_path)
            print(f"profile trace: {_trace_path}")
            _record(f"gemm.profile_trace[{devname}]", "PASS", detail=_trace_path)
            del _pa, _pb
        except Exception as e:
            skip(f"gemm.profile_trace[{devname}]", e)

    try:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    except Exception:
        prev_tf32 = None
    try:
        for (m, n, k) in shapes:
            # fp32 with TF32 disabled for a pure-FP32 number on NVIDIA.
            # XPU/Gen9: skip - oneDNN FP32 GEMM at prod shape does not
            # complete warmup in >10 min on UHD 630 (observed 2026-12-27).
            try:
                if dev.type == "xpu":
                    raise RuntimeError("fp32 GEMM pathological on Gen9 XPU (oneDNN ref path)")
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                except Exception:
                    pass
                a = torch.randn(m, k, device=dev, dtype=torch.float32)
                b = torch.randn(k, n, device=dev, dtype=torch.float32)
                record("fp32", m, n, k, bench_mm(a, b, max(3, iters // 4)), profile_fn=lambda: torch.mm(a, b))
                del a, b
            except Exception as e:
                skip(f"gemm.throughput[{devname}] fp32 {m}x{n}x{k}", e)
            # TF32 tensor cores: NVIDIA only (RDNA3 WMMA has no TF32 format).
            if dev.type == "cuda" and not is_rocm:
                try:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    a = torch.randn(m, k, device=dev, dtype=torch.float32)
                    b = torch.randn(k, n, device=dev, dtype=torch.float32)
                    record("tf32", m, n, k, bench_mm(a, b, max(3, iters // 2)), profile_fn=lambda: torch.mm(a, b))
                    del a, b
                except Exception as e:
                    skip(f"gemm.throughput[{devname}] tf32 {m}x{n}x{k}", e)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = False
            for label, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
                try:
                    a = torch.randn(m, k, device=dev, dtype=dt)
                    b = torch.randn(k, n, device=dev, dtype=dt)
                    record(label, m, n, k, bench_mm(a, b, iters), profile_fn=lambda: torch.mm(a, b))
                    del a, b
                except Exception as e:
                    skip(f"gemm.throughput[{devname}] {label} {m}x{n}x{k}", e)
            # int8 via torch._int_mm (int8 x int8 -> int32); layout/shape
            # restrictions vary by backend, hence skip-on-failure.
            try:
                a = torch.randint(-8, 8, (m, k), device=dev, dtype=torch.int8)
                b = torch.randint(-8, 8, (k, n), device=dev, dtype=torch.int8)
                with torch.no_grad():
                    for _ in range(2):
                        _ = torch._int_mm(a, b)
                    sync()
                    t0 = _time.perf_counter()
                    for _ in range(iters):
                        _ = torch._int_mm(a, b)
                    sync()
                record("int8", m, n, k, (_time.perf_counter() - t0) / iters, profile_fn=lambda: torch._int_mm(a, b))
                del a, b
            except Exception as e:
                skip(f"gemm.throughput[{devname}] int8 {m}x{n}x{k}", e)
            # int8/int4 weight-only quantized Linear (torchao): the actual
            # FramePack deployment path (quantized weights, bf16 compute,
            # dequantize inside the timed loop). Effective TFLOPS = dense
            # flops / time, so this is comparable to the bf16 row above.
            for label, wdt in [("int8_wo", torch.int8), ("int4_wo", torch.int4)]:
                try:
                    import copy as _copy
                    from torchao.quantization import IntxWeightOnlyConfig, quantize_ as _qz
                    qlin = _copy.deepcopy(torch.nn.Linear(k, n, bias=False)).eval().to(dev).to(torch.bfloat16)
                    _qz(qlin, IntxWeightOnlyConfig(weight_dtype=wdt))
                    qa = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
                    with torch.no_grad():
                        for _ in range(2):
                            _ = qlin(qa)
                        sync()
                        t0 = _time.perf_counter()
                        for _ in range(iters):
                            _ = qlin(qa)
                        sync()
                    record(label, m, n, k, (_time.perf_counter() - t0) / iters,
                           profile_fn=lambda ql=qlin, x=qa: ql(x))
                    del qlin, qa
                except Exception as e:
                    skip(f"gemm.throughput[{devname}] {label} {m}x{n}x{k}", e)
            sync()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if prev_tf32 is not None:
            try:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            except Exception:
                pass


def test_quantized_weights(device=None):
    # Quantized weight checks (int8, int4, nf4). Uses torchao when available.
    torch.manual_seed(0)
    dev = torch.device(device) if device is not None else torch.device('cpu')
    devname = str(dev)
    lin = torch.nn.Linear(64, 32, bias=False).eval()
    x = torch.randn(2, 64)
    lin_dev = lin.to(dev)
    x_dev = x.to(dev)
    with torch.no_grad():
        ref = lin_dev(x_dev).cpu()

    # int8 dynamic quantization (pure torch) as baseline
    try:
        import copy
        q = copy.deepcopy(lin)
        q = torch.ao.quantization.quantize_dynamic(q, {torch.nn.Linear}, dtype=torch.qint8)
        with torch.no_grad():
            # dynamic quant is CPU-only
            out = q(x.cpu()).cpu()
        check(f"quant.int8_dynamic.shape[{devname}]", out.shape == ref.shape)
        err = float((out - ref).abs().max().item())
        check(f"quant.int8_dynamic.err[{devname}]", err < 0.5, f"max_err={err}")
        print(f"ok  quant.int8_dynamic.max_err[{devname}]={err:.4f}")
    except Exception as e:
        skip(f"quant.int8_dynamic[{devname}]", e)

    # torchao weight-only quantization (used by framepack)
    try:
        from torchao.quantization import quantize_, IntxWeightOnlyConfig
    except Exception as e:
        IntxWeightOnlyConfig = None
        quantize_ = None
        skip(f"quant.torchao_intx[{devname}]", e)

    # int8/int4 weight-only (torchao when available, else manual)
    for name, bits in [("int8", 8), ("int4", 4)]:
        done = False
        if quantize_ is not None and IntxWeightOnlyConfig is not None:
            try:
                import copy
                dtype = torch.int8 if name == "int8" else torch.int4
                m = copy.deepcopy(lin).eval().to(dev)
                quantize_(m, IntxWeightOnlyConfig(weight_dtype=dtype))
                with torch.no_grad():
                    out = m(x_dev).cpu()
                check(f"quant.{name}_weight_only.shape[{devname}]", out.shape == ref.shape)
                err = float((out.float() - ref).abs().max().item())
                check(f"quant.{name}_weight_only.err[{devname}]", err < 1.0, f"max_err={err}")
                print(f"ok  quant.{name}_weight_only.max_err[{devname}]={err:.4f}")
                done = True
            except Exception as e:
                skip(f"quant.{name}_torchao[{devname}]", e)
        if not done:
            try:
                # manual symmetric per-row weight-only quantization
                w = lin_dev.weight.detach().float()
                qmax = (2 ** (bits - 1)) - 1
                scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
                wq = torch.round(w / scale).clamp(-qmax - 1, qmax) * scale
                out = F.linear(x_dev, wq).cpu()
                check(f"quant.{name}_weight_only.shape[{devname}]", out.shape == ref.shape)
                err = float((out - ref).abs().max().item())
                tol = 0.5 if bits == 8 else 1.5
                check(f"quant.{name}_weight_only.err[{devname}]", err < tol, f"max_err={err}")
                print(f"ok  quant.{name}_weight_only_manual.max_err[{devname}]={err:.4f}")
            except Exception as e:
                skip(f"quant.{name}_weight_only[{devname}]", e)

    # NF4 (torchao prototype, as used by framepack) - or manual NF4 weight check
    nf4_done = False
    try:
        from torchao.quantization import quantize_
        try:
            from torchao.prototype._nf4tensor_api import NF4WeightOnlyConfig
        except Exception:
            NF4WeightOnlyConfig = None
        if NF4WeightOnlyConfig is not None:
            import copy
            m = copy.deepcopy(lin).eval().to(dev)
            quantize_(m, NF4WeightOnlyConfig())
            with torch.no_grad():
                out = m(x_dev).cpu()
            check(f"quant.nf4.shape[{devname}]", out.shape == ref.shape)
            err = float((out.float() - ref).abs().max().item())
            check(f"quant.nf4.err[{devname}]", err < 1.5, f"max_err={err}")
            print(f"ok  quant.nf4.max_err[{devname}]={err:.4f}")
            nf4_done = True
    except Exception as e:
        skip(f"quant.nf4_torchao[{devname}]", e)
    if not nf4_done:
        try:
            # Manual NF4-style weight-only check (4-bit normal-float quant/dequant)
            w = lin_dev.weight.detach().float()
            nf4_levels = torch.tensor([
                -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
            ], dtype=torch.float32, device=dev)
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            wn = w / scale
            idx = (wn.unsqueeze(-1) - nf4_levels.view(1,1,-1)).abs().argmin(dim=-1)
            wq = nf4_levels[idx] * scale
            out = F.linear(x_dev, wq).cpu()
            check(f"quant.nf4_manual.shape[{devname}]", out.shape == ref.shape)
            err = float((out - ref).abs().max().item())
            check(f"quant.nf4_manual.err[{devname}]", err < 1.5, f"max_err={err}")
            print(f"ok  quant.nf4_manual.max_err[{devname}]={err:.4f}")
        except Exception as e:
            skip(f"quant.nf4[{devname}]", e)


def main():
    torch.manual_seed(0)
    global CURRENT_DEVICE, CURRENT_DEVICE_NAME
    CURRENT_DEVICE = "cpu"
    CURRENT_DEVICE_NAME = "CPU"
    test_fooocus_shapes()
    test_framepack_shapes()
    test_stable_audio_shapes()

    devices = _torch_devices()
    print(f"devices: {[str(d) for d in devices]}")
    for dev in devices:
        CURRENT_DEVICE = str(dev)
        CURRENT_DEVICE_NAME = _gpu_name(dev) if dev.type != "cpu" else "CPU"
        print(f"== device: {dev} ({CURRENT_DEVICE_NAME}) ==")
        test_attention_backends(dev)

    # GEMM throughput (GPU only): dummy resident weights, math only.
    for dev in devices:
        if dev.type == "cpu":
            continue
        CURRENT_DEVICE = str(dev)
        CURRENT_DEVICE_NAME = _gpu_name(dev)
        print(f"== GEMM throughput device: {dev} ({CURRENT_DEVICE_NAME}) ==")
        try:
            test_gemm_throughput(device=dev)
        except Exception as e:
            skip(f"gemm.throughput[{dev}]", e)

    # Quantized weights: test on CPU and on each GPU device where supported.
    for dev in devices:
        CURRENT_DEVICE = str(dev)
        CURRENT_DEVICE_NAME = _gpu_name(dev) if dev.type != "cpu" else "CPU"
        print(f"== quantized weights device: {dev} ({CURRENT_DEVICE_NAME}) ==")
        try:
            test_quantized_weights(device=dev)
        except TypeError:
            # backward compat if signature differs
            if str(dev) == 'cpu':
                test_quantized_weights()
            else:
                skip(f"quantized_weights[{dev}]", "unsupported signature")
        except Exception as e:
            skip(f"quantized_weights[{dev}]", e)
    CURRENT_DEVICE = ""
    CURRENT_DEVICE_NAME = ""
    _write_csv()
    print("shape/operator tests: PASS")


if __name__ == "__main__":
    main()
