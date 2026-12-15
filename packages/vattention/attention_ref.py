"""AI-generated reference attention helpers (may contain mistakes).

This is NOT the ggml shader implementation; it is a small Python reference used
for tests alongside the borrowed ggml Vulkan flash-attention shaders in shaders/.
"""

from __future__ import annotations

import math


def _import_torch():
    import torch

    return torch


def sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """Full (non-chunked) scaled dot-product attention reference.

    Shapes: query/key/value (..., L, D) / (..., S, D) -> (..., L, D)
    """
    torch = _import_torch()
    if dropout_p not in (0, 0.0):
        raise NotImplementedError("dropout_p not supported in reference")
    if scale is None:
        scale = 1.0 / math.sqrt(query.size(-1))
    attn = torch.matmul(query, key.transpose(-2, -1)) * scale
    if is_causal:
        L, S = query.size(-2), key.size(-2)
        causal = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(0)
        attn = attn.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        else:
            attn = attn + attn_mask
    attn = torch.softmax(attn.float(), dim=-1).to(query.dtype)
    return torch.matmul(attn, value)


def sdpa_chunked(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, q_chunk=128):
    """Chunked-over-query SDPA (numerically same as full reference).

    This mirrors the chunked fallback used for Gen9 XPU experiments: it avoids
    materializing the full Nq x Nk score matrix at once.
    """
    torch = _import_torch()
    if dropout_p not in (0, 0.0):
        raise NotImplementedError("dropout_p not supported in reference")
    if scale is None:
        scale = 1.0 / math.sqrt(query.size(-1))
    L = query.size(-2)
    if q_chunk <= 0 or q_chunk >= L:
        q_chunk = L
    outs = []
    for q_start in range(0, L, q_chunk):
        q_end = min(q_start + q_chunk, L)
        q = query[..., q_start:q_end, :]
        attn = torch.matmul(q, key.transpose(-2, -1)) * scale
        if is_causal:
            S = key.size(-2)
            q_idx = torch.arange(q_start, q_end, device=query.device).unsqueeze(-1)
            k_idx = torch.arange(S, device=query.device).unsqueeze(0)
            attn = attn.masked_fill(k_idx > q_idx, float("-inf"))
        if attn_mask is not None:
            m = attn_mask
            if m.dim() >= 2 and m.size(-2) == L:
                m = m[..., q_start:q_end, :]
            if m.dtype == torch.bool:
                attn = attn.masked_fill(~m, float("-inf"))
            else:
                attn = attn + m
        attn = torch.softmax(attn.float(), dim=-1).to(query.dtype)
        outs.append(torch.matmul(attn, value))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-2)
