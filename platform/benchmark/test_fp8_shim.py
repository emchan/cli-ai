#!/usr/bin/env python3
"""Unit test for the fp8 shim in framepack-cli.py (arch detection + resolution).

Runs anywhere: resolves the CLI script relative to this file, so it works in
the prod container (/work/platform/benchmark/...) and on the host.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.environ.get(
    "FRAMEPACK_CLI_PATH",
    os.path.join(HERE, "..", "..", "packages", "framepack", "framepack-cli.py"),
)

spec = importlib.util.spec_from_file_location("framepack_cli_shim_test", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def check(name, got, want):
    status = "PASS" if got == want else "FAIL"
    print(f"[{status}] {name}: got={got!r} want={want!r}")
    return got == want

results = []

# 1. Real arch on this machine (gfx1103, no fp8) -> nf4
os.environ.pop("FRAMEPACK_FP8", None)
results.append(check("auto on gfx1103 -> nf4", mod._resolve_quant_mode(None), "nf4"))
results.append(check("explicit int4 wins", mod._resolve_quant_mode("int4"), "int4"))
results.append(check("explicit fp8 passthrough", mod._resolve_quant_mode("fp8"), "fp8"))

# 2. Monkeypatch arch to gfx1200 (Strix Point / RDNA4)
orig_detect = mod._detect_gpu_arch
mod._detect_gpu_arch = lambda: "gfx1200"
results.append(check("auto on gfx1200 -> fp8", mod._resolve_quant_mode(None), "fp8"))
os.environ["FRAMEPACK_FP8"] = "0"
results.append(check("FRAMEPACK_FP8=0 on gfx1200 -> nf4", mod._resolve_quant_mode(None), "nf4"))
os.environ["FRAMEPACK_FP8"] = "1"
results.append(check("FRAMEPACK_FP8=1 on gfx1200 -> fp8", mod._resolve_quant_mode(None), "fp8"))
os.environ["FRAMEPACK_FP8"] = "1"
mod._detect_gpu_arch = lambda: "gfx1103"
results.append(check("FRAMEPACK_FP8=1 on gfx1103 -> nf4 (graceful)", mod._resolve_quant_mode(None), "nf4"))

# 3. fp8-capable arch set sanity
results.append(check("gfx1201 in FP8_ARCHS", "gfx1201" in mod._FP8_ARCHS, True))
results.append(check("gfx942 in FP8_ARCHS", "gfx942" in mod._FP8_ARCHS, True))
results.append(check("gfx1103 NOT in FP8_ARCHS", "gfx1103" in mod._FP8_ARCHS, False))

# 4. torchao availability flag matches this environment
results.append(check("TORCHAO_AVAILABLE is bool", isinstance(mod.TORCHAO_AVAILABLE, bool), True))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)