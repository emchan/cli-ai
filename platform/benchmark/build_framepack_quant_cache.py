#!/usr/bin/env python3
"""Build FramePack's int4 quantized transformer cache on a low-RAM host.

The normal CLI load path first materializes the full bf16 transformer (~26 GiB)
and only then loads the mmap'd int4 cache, which cannot fit on the 31 GiB RTX
3060 host together with the text encoder. This helper builds the module skeleton
on the meta device, reads each linear weight from the safetensors shards one at
a time (mmap-backed), applies the same torchao IntxWeightOnlyConfig(int4)
handler the CLI uses, fills the remaining tensors, and writes the same cache
file that `framepack-cli.py` expects for `_quant_cache_path(bf16, "int4")`.

Run inside the container with the repo root as cwd:

  FRAMEPACK_CLI_SKIP_VENV=1 CLI_AI_RUNTIME_LOG=0 \
    /work/build-cuda/torch-venv/bin/python \
    platform/benchmark/build_framepack_quant_cache.py
"""
import gc
import glob
import importlib.util
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(REPO)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cli_module():
    os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
    os.environ.setdefault("CLI_AI_RUNTIME_LOG", "0")
    path = os.path.join(REPO, "packages", "framepack", "framepack-cli.py")
    spec = importlib.util.spec_from_file_location("framepack_cli_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="int4", choices=["int4", "int8", "packed"])
    args = ap.parse_args()
    cli = load_cli_module()
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    if not cli.TORCHAO_AVAILABLE:
        raise SystemExit("torchao not available in this interpreter")
    if torch.cuda.is_available():
        # Quantization is deliberately CPU-only, same as the CLI.
        pass

    cache_path = cli._quant_cache_path(torch.bfloat16, "int4packed" if args.mode == "packed" else args.mode)
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    log(f"cache target: {cache_path}")

    snapshot = snapshot_download(
        "lllyasviel/FramePackI2V_HY", local_files_only=True
    )
    log(f"snapshot: {snapshot}")
    index_path = os.path.join(snapshot, "diffusion_pytorch_model.safetensors.index.json")
    key_to_shard = {}
    if os.path.isfile(index_path):
        idx = json.load(open(index_path))
        for k, shard in idx.get("weight_map", {}).items():
            key_to_shard[k] = os.path.join(snapshot, shard)
    else:
        for shard in sorted(glob.glob(os.path.join(snapshot, "*.safetensors"))):
            with safe_open(shard, framework="pt", device="cpu") as f:
                for k in f.keys():
                    key_to_shard[k] = shard
    log(f"{len(key_to_shard)} tensors across {len(set(key_to_shard.values()))} shards")

    handles = {}

    def get_tensor(key):
        shard = key_to_shard.get(key)
        if shard is None:
            raise KeyError(f"{key} not found in FramePackI2V_HY shards")
        h = handles.get(shard)
        if h is None:
            h = safe_open(shard, framework="pt", device="cpu")
            handles[shard] = h
        return h.get_tensor(key)

    tcfg = cli.HunyuanVideoTransformer3DModelPacked.load_config(
        "lllyasviel/FramePackI2V_HY"
    )
    with torch.device("meta"):
        model = cli.HunyuanVideoTransformer3DModelPacked.from_config(tcfg)
    log("meta skeleton built")

    if args.mode == "packed":
        # Packed-int4 (Triton W4A16) skeleton: PackedInt4Linear modules with
        # meta buffers, populated directly from shards in the loop below.
        cli._replace_linears_with_packed(model)
        packed_mod = cli._load_w4a16_module()
        cfg = None
        handler = None
    else:
        cfg = cli._IntxCfg(weight_dtype=torch.int4) if args.mode == "int4" else cli._Int8Cfg()
        handler = cli._TORCHAO_HANDLER[type(cfg)]

    target_names = [
        name
        for name, mod in model.named_modules()
        if name and (isinstance(mod, cli.PackedInt4Linear) if args.mode == "packed" else cli._torchao_is_linear(mod))
    ]
    total = len(target_names)
    log(f"quantizing {total} linear modules")

    for idx, fqn in enumerate(target_names, 1):
        parts = fqn.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        mod = getattr(parent, attr)
        w = get_tensor(fqn + ".weight")
        bkey = fqn + ".bias"
        if args.mode == "packed":
            # mod is a meta PackedInt4Linear; fill its buffers from the shard
            # weight [N,K] -> quantize [K,N] grouped along K (gs128 symmetric).
            packed_q, p_scales, p_zeros = packed_mod.quantize_weight_int4_grouped(
                w.t().contiguous(), group_size=128, symmetric=True)
            mod.qweight = packed_q
            mod.scales = p_scales
            mod.zeros = p_zeros
            if bkey in key_to_shard:
                mod.bias = torch.nn.Parameter(get_tensor(bkey), requires_grad=False)
            new_mod = mod
        else:
            mod.weight = torch.nn.Parameter(w, requires_grad=False)
            if bkey in key_to_shard:
                mod.bias = torch.nn.Parameter(get_tensor(bkey), requires_grad=False)
            new_mod = handler(mod, cfg)
            setattr(parent, attr, new_mod)
        del mod, new_mod, parent, parts, attr, w
        if idx % 50 == 0 or idx == total:
            gc.collect()
            log(f"quantized {idx}/{total}")

    gc.collect()
    state = model.state_dict()
    missing = []
    out_state = {}
    for k, v in state.items():
        if v.is_meta:
            if k in key_to_shard:
                out_state[k] = get_tensor(k)
            else:
                missing.append(k)
                out_state[k] = v
        else:
            out_state[k] = v
    if missing:
        log(f"WARNING: {len(missing)} meta tensors not in shards: {missing[:5]}")
    extra = sorted(set(key_to_shard) - set(out_state))
    log(f"state dict keys={len(out_state)} missing={len(missing)} extra_in_shards={len(extra)}")
    if extra:
        log(f"extra keys (not loaded): {extra[:5]}{'...' if len(extra) > 5 else ''}")

    tmp = cache_path + ".tmp"
    log(f"saving {tmp} ...")
    torch.save(out_state, tmp)
    os.replace(tmp, cache_path)
    sz = os.path.getsize(cache_path)
    log(f"saved {cache_path} ({sz} bytes = {sz / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
