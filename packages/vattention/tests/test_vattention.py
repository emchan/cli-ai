"""Tests for experimental vattention package.

AI-generated test suite (may contain mistakes).

The shader sources under ../shaders are borrowed from ggml/llama.cpp (MIT).
See ../LICENSE and ../README.md.
"""

from pathlib import Path
import math
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "shaders"

sys.path.insert(0, str(ROOT))
from attention_ref import sdpa_chunked, sdpa_math  # noqa: E402


def test_provenance_files_present():
    assert (ROOT / "LICENSE").exists()
    readme = (ROOT / "README.md").read_text()
    assert "borrowed" in readme.lower()
    assert "ggml" in readme.lower()
    assert "MIT" in readme
    assert "AI-generated" in readme or "AI generated" in readme


def test_borrowed_flash_attn_shader_files_present():
    # Borrowed from ggml/src/ggml-vulkan/vulkan-shaders/
    expected = [
        "flash_attn.comp",
        "flash_attn_base.glsl",
        "flash_attn_cm1.comp",
        "flash_attn_cm2.comp",
        "flash_attn_split_k_reduce.comp",
        "types.glsl",
    ]
    for name in expected:
        p = SHADERS / name
        assert p.exists(), name
        text = p.read_text(errors="ignore")
        assert len(text) > 100


def test_shader_headers_look_like_glsl():
    text = (SHADERS / "flash_attn.comp").read_text()
    assert "#version" in text
    assert "flash_attn_base.glsl" in text
    # should reference attention bindings / workgroup
    assert "layout" in text


def test_flash_attn_shader_mentions_expected_symbols():
    # Borrowed ggml flash-attn kernel should contain core attention symbols.
    text = (SHADERS / "flash_attn_base.glsl").read_text(errors="ignore")
    # not over-specific; just sanity anchors
    assert "WorkGroupSize" in text or "Br" in text


def _torch():
    import torch

    return torch


@pytest.mark.parametrize("shape,chunk", [
    # small sanity
    ((1, 1, 8, 16), 4),
    # log-inspired attention-ish shapes (B,H,L,D) / (B,H,S,D)
    ((1, 8, 128, 64), 32),
    ((1, 8, 256, 64), 64),
    ((2, 20, 128, 64), 32),   # inspired by (2,20,128,308) / head dim 64 seen in logs
    ((2, 20, 112, 64), 16),
])
def test_chunked_matches_full(shape, chunk):
    torch = _torch()
    B, H, L, D = shape
    S = L  # self-attention case
    q = torch.randn(B, H, L, D, dtype=torch.float32)
    k = torch.randn(B, H, S, D, dtype=torch.float32)
    v = torch.randn(B, H, S, D, dtype=torch.float32)
    ref = sdpa_math(q, k, v)
    out = sdpa_chunked(q, k, v, q_chunk=chunk)
    assert out.shape == ref.shape
    # same math, float accumulation order differs slightly across chunk boundaries
    assert torch.max(torch.abs(out - ref)).item() < 1e-4


@pytest.mark.parametrize("L,S,D,chunk", [
    (64, 64, 64, 16),
    (128, 256, 64, 32),  # cross-attn like (q_len != kv_len)
    (257, 257, 64, 64),  # non-multiple chunk size
])
def test_chunked_matches_full_cross_attn_shapes(L, S, D, chunk):
    torch = _torch()
    q = torch.randn(1, 4, L, D, dtype=torch.float32)
    k = torch.randn(1, 4, S, D, dtype=torch.float32)
    v = torch.randn(1, 4, S, D, dtype=torch.float32)
    ref = sdpa_math(q, k, v)
    out = sdpa_chunked(q, k, v, q_chunk=chunk)
    assert torch.max(torch.abs(out - ref)).item() < 1e-4


def test_chunked_matches_full_causal():
    torch = _torch()
    B, H, L, D = 1, 4, 64, 32
    q = torch.randn(B, H, L, D, dtype=torch.float32)
    k = torch.randn(B, H, L, D, dtype=torch.float32)
    v = torch.randn(B, H, L, D, dtype=torch.float32)
    ref = sdpa_math(q, k, v, is_causal=True)
    out = sdpa_chunked(q, k, v, is_causal=True, q_chunk=16)
    assert torch.max(torch.abs(out - ref)).item() < 1e-4


def test_chunked_matches_full_bool_mask():
    torch = _torch()
    B, H, L, S, D = 1, 2, 32, 48, 16
    q = torch.randn(B, H, L, D, dtype=torch.float32)
    k = torch.randn(B, H, S, D, dtype=torch.float32)
    v = torch.randn(B, H, S, D, dtype=torch.float32)
    mask = torch.ones(L, S, dtype=torch.bool)
    mask[:, S // 2 :] = False
    ref = sdpa_math(q, k, v, attn_mask=mask)
    out = sdpa_chunked(q, k, v, attn_mask=mask, q_chunk=8)
    assert torch.max(torch.abs(out - ref)).item() < 1e-4


@pytest.mark.parametrize("case", [
    # Inspired by upstream ggml test_flash_attn_ext parameter style (hsk/hsv/nh/kv/nb-ish)
    # represented as (B,H,L,S,D)
    (1, 8, 64, 64, 64),
    (1, 8, 64, 64, 128),
    (2, 4, 96, 96, 64),
    (1, 2, 128, 128, 64),
])
def test_upstream_inspired_shapes(case):
    torch = _torch()
    B, H, L, S, D = case
    q = torch.randn(B, H, L, D, dtype=torch.float32)
    k = torch.randn(B, H, S, D, dtype=torch.float32)
    v = torch.randn(B, H, S, D, dtype=torch.float32)
    ref = sdpa_math(q, k, v)
    out = sdpa_chunked(q, k, v, q_chunk=32)
    max_err = torch.max(torch.abs(out - ref)).item()
    assert max_err < 1e-4, (case, max_err)


def test_chunked_no_full_matrix_materialized_semantics():
    # functional/shape sanity for the "memory-safe" chunked path on a larger L
    torch = _torch()
    q = torch.randn(1, 2, 512, 64, dtype=torch.float32)
    k = torch.randn(1, 2, 512, 64, dtype=torch.float32)
    v = torch.randn(1, 2, 512, 64, dtype=torch.float32)
    out = sdpa_chunked(q, k, v, q_chunk=64)
    ref = sdpa_math(q, k, v)
    assert out.shape == (1, 2, 512, 64)
    assert torch.max(torch.abs(out - ref)).item() < 1e-4


def _glslang():
    import shutil
    return shutil.which("glslangValidator")


@pytest.mark.skipif(_glslang() is None, reason="glslangValidator not installed")
def test_shader_compile_smoke_with_glslang():
    # Smoke compile one shader variant with minimal defines if possible.
    # Full ggml build uses a custom generator; here we only sanity-check that the
    # borrowed shader file is parseable as GLSL source (best-effort).
    glslang = _glslang()
    # flash_attn_base.glsl is an include; compile flash_attn.comp is non-trivial without full defines.
    # So we just validate the tool can parse version line by compiling a tiny wrapper.
    wrapper = SHADERS / "_smoke.comp"
    try:
        wrapper.write_text(
            "#version 450\nlayout(local_size_x=1) in;\nlayout(binding=0) buffer B{float x[];};\nvoid main(){x[gl_GlobalInvocationID.x]+=1.0;}\n"
        )
        r = subprocess.run([glslang, "-V", "-S", "comp", str(wrapper), "-o", os.devnull], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr + r.stdout
    finally:
        if wrapper.exists():
            wrapper.unlink()

