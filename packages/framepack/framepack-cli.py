#!/usr/bin/env python3
"""FramePack command-line interface.

Usage:
    python framepack-cli.py "a dancing man" --input image.png
    python framepack-cli.py --prompt "a dancing man" -i image.png
    python framepack-cli.py "a dancing man"   # uses an image from the current folder
    python framepack-cli.py image.png "big waves crashing"   # image may come first

Relative image paths are resolved against the folder you run the command from,
not the folder containing this script. If --input is omitted, the most recently
modified image in that folder is used.

Generates a video with FramePack and saves it to the current folder as <prompt>-<seed>.mp4.
"""
import argparse
import datetime
import os
import re
import sys
import traceback
from contextlib import contextmanager

import math
import shutil
import subprocess
import glob
import tempfile
import hashlib
import threading
import time
import time

# Script/output root.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder the CLI was launched from. The script chdir()s to ROOT below, so keep
# this to resolve user-supplied relative image paths against the current folder.
INVOCATION_DIR = os.getcwd()

# ROCm / WSL2 environment must be set before any torch import/subprocess.
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.0")
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")


def is_tpu_backend():
    """Whether this interpreter sees PyTorch's native `tpu` accelerator.

    CLI_AI_BACKEND=tpu/native-tpu forces the TPU path; cuda/rocm/cpu forces the
    original CUDA path.
    """
    backend = os.environ.get("CLI_AI_BACKEND", "").lower()
    if backend in ("tpu", "native-tpu", "torch-tpu"):
        return True
    if backend in ("cuda", "rocm", "cpu", "nvidia"):
        return False
    try:
        import torch
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            accelerator = torch.accelerator.current_accelerator()
            return accelerator is not None and accelerator.type == "tpu"
    except Exception:
        pass
    return False


TPU_AVAILABLE = is_tpu_backend()
if TPU_AVAILABLE:
    # Use the pre-installed torch_tpu stack instead of building a CUDA venv.
    os.environ["FRAMEPACK_CLI_SKIP_VENV"] = "1"

# Set to torch.bfloat16 on TPU once torch has been imported below.
INFERENCE_DTYPE = None

# ---------------------------------------------------------------------------
# Self-bootstrapping environment (conda/Miniforge preferred; venv fallback).
# ---------------------------------------------------------------------------
FRAMEPACK_VENV_DIR = os.environ.get("FRAMEPACK_VENV", os.path.expanduser("~/cli-ai/framepack-cli-uv"))


def _find_fp311_site_packages():
    candidates = [
        "/home/ubuntu/miniconda3/envs/fp311/lib/python3.11/site-packages",
    ]
    for pattern in (
        "/opt/conda/envs/fp311/lib/python*/site-packages",
        "/root/miniconda3/envs/fp311/lib/python*/site-packages",
        "/home/*/.conda/envs/fp311/lib/python*/site-packages",
        "/home/*/*conda*/envs/fp311/lib/python*/site-packages",
        "/usr/local/miniconda3/envs/fp311/lib/python*/site-packages",
    ):
        candidates.extend(glob.glob(pattern))
    for cand in candidates:
        if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "torch", "__init__.py")):
            return cand
    return None


def _base_python():
    for name in ("python3.11", "python3", "python"):
        path = shutil.which(name)
        if path:
            return path
    return sys.executable


def _venv_python(prefix):
    return os.path.join(prefix, "bin", "python")


def _venv_site_packages(prefix):
    matches = glob.glob(os.path.join(prefix, "lib", "python*", "site-packages"))
    if not matches:
        matches = glob.glob(os.path.join(prefix, "Lib", "site-packages"))
    if not matches:
        raise RuntimeError("could not locate venv site-packages")
    return matches[0]


def _venv_ok(python):
    try:
        subprocess.run(
            [python, "-c", "import torch, diffusers, transformers; import sys; sys.exit(0 if getattr(torch.version, 'hip', None) else 1)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=300,
        )
        return True
    except Exception:
        return False


def _install_requirements(python):
    req_candidates = [
        os.path.join(SCRIPT_DIR, "requirements_rocm.txt"),
        os.path.join(SCRIPT_DIR, "requirements.txt"),
    ]
    for req in req_candidates:
        if os.path.exists(req):
            try:
                subprocess.run(
                    [python, "-m", "pip", "install", "-r", req,
                     "--extra-index-url", "https://download.pytorch.org/whl/rocm7.2"],
                    check=True,
                )
                # Ensure a ROCm build of torch/torchvision is present.
                try:
                    subprocess.run(
                        [python, "-c", "import torch,sys; sys.exit(0 if getattr(torch.version,'hip',None) else 1)"],
                        check=True,
                    )
                except Exception:
                    subprocess.run(
                        [python, "-m", "pip", "install", "--force-reinstall", "--no-deps",
                         "torch", "torchvision",
                         "--index-url", "https://download.pytorch.org/whl/rocm7.2"],
                        check=True,
                    )
            except Exception as e:
                print(f"pip install failed: {e}", flush=True)
            return


def _ensure_miniforge():
    conda_bin = shutil.which("conda")
    mamba_bin = shutil.which("mamba")
    micromamba_bin = shutil.which("micromamba")
    forge_bin = mamba_bin or conda_bin or micromamba_bin
    if forge_bin:
        return forge_bin, micromamba_bin
    miniforge_prefix = os.path.expanduser("~/miniforge3")
    miniforge_bin = os.path.join(miniforge_prefix, "bin", "conda")
    if os.path.exists(miniforge_bin):
        return miniforge_bin, None
    print("Miniforge/conda not found; downloading and installing Miniforge...", flush=True)
    try:
        installer = os.path.join("/tmp", "Miniforge3-Linux-x86_64.sh")
        if not os.path.exists(installer):
            subprocess.run(
                ["bash", "-lc",
                 "curl -L -o /tmp/Miniforge3-Linux-x86_64.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"],
                check=True,
            )
        subprocess.run(["bash", installer, "-b", "-p", miniforge_prefix], check=True)
        if os.path.exists(miniforge_bin):
            return miniforge_bin, None
    except Exception as e:
        print(f"Miniforge install failed: {e}", flush=True)
    return None, None


def ensure_framepack_venv():
    forge_bin, micromamba_bin = _ensure_miniforge()
    if forge_bin:
        parent = os.path.dirname(FRAMEPACK_VENV_DIR)
        if parent:
            os.makedirs(parent, exist_ok=True)
        py = _venv_python(FRAMEPACK_VENV_DIR)
        if not (os.path.exists(py) and _venv_ok(py)):
            if os.path.exists(FRAMEPACK_VENV_DIR):
                shutil.rmtree(FRAMEPACK_VENV_DIR)
            print(f"Creating conda env for FramePack at {FRAMEPACK_VENV_DIR} ...", flush=True)
            try:
                if micromamba_bin and "micromamba" in (micromamba_bin or ""):
                    subprocess.run([micromamba_bin, "create", "-y", "-p", FRAMEPACK_VENV_DIR, "python=3.11", "pip"], check=True)
                else:
                    subprocess.run([forge_bin, "create", "-y", "-p", FRAMEPACK_VENV_DIR, "python=3.11", "pip"], check=True)
            except Exception as e:
                print(f"conda env creation failed: {e}", flush=True)
        py = _venv_python(FRAMEPACK_VENV_DIR)
        if os.path.exists(py):
            if not _venv_ok(py):
                _install_requirements(py)
            return py
    # Fallback to venv
    python = _venv_python(FRAMEPACK_VENV_DIR)
    if not (os.path.exists(python) and _venv_ok(python)):
        if os.path.exists(FRAMEPACK_VENV_DIR):
            shutil.rmtree(FRAMEPACK_VENV_DIR)
        parent = os.path.dirname(FRAMEPACK_VENV_DIR)
        if parent:
            os.makedirs(parent, exist_ok=True)
        subprocess.run([_base_python(), "-m", "venv", FRAMEPACK_VENV_DIR], check=True)
        python = _venv_python(FRAMEPACK_VENV_DIR)
        try:
            site = _venv_site_packages(FRAMEPACK_VENV_DIR)
            fp_site = _find_fp311_site_packages()
            if fp_site is not None:
                with open(os.path.join(site, "fp311.pth"), "w") as f:
                    f.write(fp_site + "\n")
        except Exception:
            pass
        if not _venv_ok(python):
            _install_requirements(python)
    return python


# Bootstrap when the current interpreter does not already provide the deps.
if os.environ.get("FRAMEPACK_CLI_SKIP_VENV") != "1":
    try:
        import torch  # noqa: F401
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
        if not getattr(torch.version, "hip", None):
            raise RuntimeError("not a ROCm build")

        _framepack_deps_present = True
    except Exception:
        _framepack_deps_present = False
    if not _framepack_deps_present:
        _framepack_venv_python = ensure_framepack_venv()
        if os.path.abspath(sys.executable) != os.path.abspath(_framepack_venv_python):
            os.environ.setdefault("FRAMEPACK_CLI_BOOTSTRAPPED", "1")
            os.execv(_framepack_venv_python, [_framepack_venv_python] + sys.argv)


def ensure_tpu_requirements():
    """Install the TPU-safe FramePack extras into the torch_tpu interpreter."""
    import importlib

    modules = (
        "torch", "torchvision", "diffusers", "transformers", "accelerate",
        "safetensors", "einops", "sentencepiece", "scipy", "requests",
        "torchsde", "PIL", "cv2", "av",
    )
    missing = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if not missing:
        return
    print(f"Installing TPU-safe FramePack dependencies (missing: {', '.join(missing)}) ...", flush=True)
    req = os.path.join(SCRIPT_DIR, "requirements_tpu.txt")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "-r", req],
            check=True,
        )
    except Exception as e:
        print(f"Warning: pip install failed: {e}", flush=True)


if TPU_AVAILABLE and os.environ.get("FRAMEPACK_TPU_SKIP_PIP_INSTALL") != "1":
    ensure_tpu_requirements()

# Script/output root.
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# FramePack source (diffusers_helper, ...) is not vendored; fetch on demand.
# The TPU patch gets a separate cache dir so a CUDA checkout is never patched.
SOURCE_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "framepack-src")
SOURCE_REPO = "https://github.com/lllyasviel/FramePack"
SOURCE_DIR = "FramePack-TPU" if TPU_AVAILABLE else "FramePack"
TPU_PATCH = os.path.join(SCRIPT_DIR, "framepack_tpu_patch.diff")


def ensure_framepack_source():
    candidates = [os.path.join(SOURCE_CACHE, SOURCE_DIR)]
    if not TPU_AVAILABLE:
        candidates = [ROOT, "/tmp/FramePack"] + candidates
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, "diffusers_helper")):
            return cand
    dest = os.path.join(SOURCE_CACHE, SOURCE_DIR)
    os.makedirs(SOURCE_CACHE, exist_ok=True)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    print("Downloading FramePack source dependencies ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", SOURCE_REPO, dest],
        check=True,
    )
    return dest


def apply_tpu_patch(source_root):
    """Apply the local TPU backend patch to diffusers_helper (idempotent)."""
    if not os.path.isfile(TPU_PATCH):
        raise RuntimeError(f"FramePack TPU patch not found: {TPU_PATCH}")
    marker = os.path.join(source_root, "diffusers_helper", "memory.py")
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8", errors="replace") as handle:
            if "tpu_available = _detect_tpu()" in handle.read():
                return  # already patched
    check = subprocess.run(
        ["git", "apply", "--check", TPU_PATCH], cwd=source_root,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            "FramePack TPU patch does not apply to the cached source.\n"
            + check.stderr.strip()
        )
    print("Applying FramePack TPU patch ...", flush=True)
    subprocess.run(["git", "apply", TPU_PATCH], cwd=source_root, check=True)


SOURCE_ROOT = ensure_framepack_source()
if TPU_AVAILABLE:
    apply_tpu_patch(SOURCE_ROOT)
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

# Store Hugging Face downloads under ~/cli-ai/hf_downloads (home folder).
HF_DOWNLOADS = os.path.expanduser("~/cli-ai/hf_downloads")
os.makedirs(HF_DOWNLOADS, exist_ok=True)
os.environ.setdefault("HF_HOME", HF_DOWNLOADS)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_DOWNLOADS, "hub"))

import numpy as np
import torch
if TPU_AVAILABLE:
    INFERENCE_DTYPE = torch.bfloat16
else:
    INFERENCE_DTYPE = None  # keep each model's current dtype on CUDA
import torchvision.io

# Optional torchao quantization.
try:
    from torchao.quantization import quantize_ as _torchao_quantize
    from torchao.quantization import Float8WeightOnlyConfig as _Float8Cfg
    from torchao.quantization import Int8WeightOnlyConfig as _Int8Cfg
    from torchao.quantization import IntxWeightOnlyConfig as _IntxCfg
    from torchao.quantization.quant_api import _is_linear as _torchao_is_linear
    from torchao.quantization.transform_module import _QUANTIZE_CONFIG_HANDLER as _TORCHAO_HANDLER
    try:
        from torchao.prototype._nf4tensor_api import NF4WeightOnlyConfig as _NF4_WEIGHT_ONLY_CONFIG
    except Exception:
        _NF4_WEIGHT_ONLY_CONFIG = None
    TORCHAO_AVAILABLE = True
except Exception:
    TORCHAO_AVAILABLE = False
    _torchao_is_linear = None
    _TORCHAO_HANDLER = None
    _NF4_WEIGHT_ONLY_CONFIG = None

# FramePack's dit_common imports `LayerNorm` from diffusers.models.normalization,
# which was removed in diffusers >= 0.35. The upstream class is the same as
# torch.nn.LayerNorm, so restore the alias for newer TPU images.
try:
    import diffusers.models.normalization as _diffusers_norm
    if not hasattr(_diffusers_norm, "LayerNorm"):
        _diffusers_norm.LayerNorm = torch.nn.LayerNorm
except Exception:
    pass
from PIL import Image

from diffusers import AutoencoderKLHunyuanVideo
from transformers import LlamaModel, CLIPTextModel, LlamaTokenizerFast, CLIPTokenizer
from diffusers_helper.hunyuan import encode_prompt_conds, vae_decode, vae_encode, vae_decode_fake
from diffusers_helper.utils import save_bcthw_as_mp4, crop_or_pad_yield_mask, soft_append_bcthw, resize_and_center_crop, state_dict_weighted_merge, state_dict_offset_merge, generate_timestamp
from diffusers_helper.models.hunyuan_video_packed import HunyuanVideoTransformer3DModelPacked
from diffusers_helper.pipelines.k_diffusion_hunyuan import sample_hunyuan
from diffusers_helper.memory import cpu, gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation, offload_model_from_device_for_memory_preservation, fake_diffusers_current_device, DynamicSwapInstaller, unload_complete_models, load_model_as_complete
from transformers import SiglipImageProcessor, SiglipVisionModel
from diffusers_helper.clip_vision import hf_clip_vision_encode
from diffusers_helper.bucket_tools import find_nearest_bucket


def sanitize_filename(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9._-]", "", text)
    if not text:
        text = "prompt"
    return text[:80]


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def _save_bcthw_as_mp4(x, output_filename, fps=30, crf=16):
    """Save a BCTHW video tensor, falling back to ffmpeg on newer torchvision.

    torchvision >= 0.29 no longer exposes ``io.write_video``, which upstream
    FramePack still calls. Keep using the upstream helper when it is available
    and otherwise write raw RGB frames straight to ffmpeg via a pipe.
    """
    if hasattr(torchvision.io, "write_video"):
        return save_bcthw_as_mp4(x, output_filename, fps=fps, crf=crf)

    os.makedirs(os.path.dirname(os.path.abspath(output_filename)), exist_ok=True)
    x = torch.clamp(x.float(), -1.0, 1.0) * 127.5 + 127.5
    x = x.detach().cpu().to(torch.uint8)

    b, _c, t, h, w = x.shape
    per_row = b
    for p in (6, 5, 4, 3, 2):
        if b % p == 0:
            per_row = p
            break
    rows = b // per_row

    # (rows, per_row, c, t, h, w) -> (t, rows*h, per_row*w, c)
    frames = x.reshape(rows, per_row, x.shape[1], t, h, w)
    frames = frames.permute(3, 0, 4, 1, 5, 2).reshape(t, rows * h, per_row * w, x.shape[1])
    frames = frames.contiguous().numpy()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to save videos with this torchvision version")

    out_h, out_w = frames.shape[1], frames.shape[2]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "pipe:0",
        "-an", "-c:v", "libx264", "-crf", str(int(crf)),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt", "yuv420p",
        output_filename,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        proc.stdin.write(frames.tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")
    except Exception:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait()
        raise
    return output_filename


def resolve_input_path(path):
    """Resolve an input image path against the folder the CLI was run from.

    Absolute paths are used as-is. Relative paths are checked in the invocation
    directory first, then in the script directory for backwards compatibility
    with images placed next to framepack-cli.py.
    """
    path = os.path.expandvars(os.path.expanduser(path))
    if os.path.isabs(path):
        return os.path.abspath(path)

    in_current = os.path.abspath(os.path.join(INVOCATION_DIR, path))
    if os.path.exists(in_current):
        return in_current

    in_root = os.path.abspath(os.path.join(ROOT, path))
    if os.path.exists(in_root):
        return in_root

    return in_current


def looks_like_image_argument(value):
    """Whether a positional token refers to an input image rather than prompt text."""
    if not value:
        return False
    expanded = os.path.expandvars(os.path.expanduser(value))
    if os.path.splitext(expanded)[1].lower() in IMAGE_EXTENSIONS:
        return True
    return os.path.isfile(resolve_input_path(value))


def find_image_in_current_folder():
    """Return the most recently modified image in the invocation folder, if any."""
    try:
        names = os.listdir(INVOCATION_DIR)
    except OSError:
        return None
    images = [
        os.path.join(INVOCATION_DIR, name)
        for name in names
        if name.lower().endswith(IMAGE_EXTENSIONS)
        and os.path.isfile(os.path.join(INVOCATION_DIR, name))
    ]
    if not images:
        return None
    return max(images, key=os.path.getmtime)


# Output to the folder the CLI was launched from, not the script folder.
outputs_folder = INVOCATION_DIR
os.makedirs(outputs_folder, exist_ok=True)


def _keep_output_capture_on_swapped_model(model):
    """Keep hidden-state capture working after DynamicSwapInstaller.

    DynamicSwapInstaller replaces a module's class with a generated subclass.
    transformers >= 5 looks output hooks up by the exact class string, so the
    generated name makes `output_hidden_states=True` silently return None.
    Give the generated class the original identity; the override stays valid
    on older transformers versions too.
    """
    swapped_cls = type(model)
    if not swapped_cls.__name__.startswith("DynamicSwap_"):
        return
    original_cls = swapped_cls.__bases__[0]
    swapped_cls.__name__ = original_cls.__name__
    swapped_cls.__qualname__ = original_cls.__qualname__
    swapped_cls.__module__ = original_cls.__module__


_BEST_SDPA_BACKEND = None


def _benchmark_sdpa_backends():
    """Benchmark PyTorch SDPA backends and return the fastest working one."""
    global _BEST_SDPA_BACKEND
    if _BEST_SDPA_BACKEND is not None:
        return _BEST_SDPA_BACKEND
    if not torch.cuda.is_available():
        return None

    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    # Small, representative attention workload.
    B, H, S, D = 1, 8, 256, 64
    q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
    v = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)

    best_backend = None
    best_time = None
    for backend in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(backend):
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(5):
                    _ = F.scaled_dot_product_attention(q, k, v)
                torch.cuda.synchronize()
                elapsed = (time.time() - t0) / 5.0
            if best_time is None or elapsed < best_time:
                best_time = elapsed
                best_backend = backend
            print(f"SDPA benchmark: {backend.name} = {elapsed * 1000:.2f} ms", flush=True)
        except Exception as e:
            print(f"SDPA benchmark: {backend.name} failed: {str(e)[:120]}", flush=True)

    _BEST_SDPA_BACKEND = best_backend
    if best_backend is not None:
        print(f"Selected SDPA backend: {best_backend.name}", flush=True)
    else:
        print("No SDPA backend benchmarked successfully; using default.", flush=True)
    return best_backend


@contextmanager
def _memory_efficient_attention_on_older_gpus():
    """Benchmark PyTorch SDPA backends and use the fastest one.

    This replaces the older fixed memory-efficient fallback. On this ROCm iGPU,
    the benchmark may select memory-efficient attention even when flash is
    available, because the flash path is not the fastest implementation.
    """
    best_backend = _benchmark_sdpa_backends()
    if best_backend is None or not torch.cuda.is_available():
        yield
        return

    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel

    original_sdpa = F.scaled_dot_product_attention

    def sdpa(query, key, value, *args, **kwargs):
        if query.is_cuda and query.dtype in (torch.float16, torch.bfloat16):
            with sdpa_kernel(best_backend):
                return original_sdpa(query, key, value, *args, **kwargs)
        return original_sdpa(query, key, value, *args, **kwargs)

    F.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original_sdpa


def _quantize_transformer_memory_efficient(
    transformer, cfg, completed_fqns=None, checkpoint_path=None
):
    if not TORCHAO_AVAILABLE:
        return list(completed_fqns or [])

    handler = _TORCHAO_HANDLER[type(cfg)]
    target_names = [name for name, mod in transformer.named_modules() if name and _torchao_is_linear(mod)]
    total = len(target_names)

    completed = list(completed_fqns or [])
    completed_set = set(completed)

    for idx, fqn in enumerate(target_names, 1):
        if fqn in completed_set:
            if idx % 50 == 0 or idx == total:
                print(f"  already quantized {idx}/{total} linear modules", flush=True)
            continue

        parts = fqn.split(".")
        parent = transformer
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        mod = getattr(parent, attr)
        old_weight = getattr(mod, "weight", None)
        if isinstance(old_weight, torch.nn.Parameter):
            old_weight = old_weight.detach()

        new_mod = handler(mod, cfg)
        setattr(parent, attr, new_mod)

        # Drop references to the original (unquantized) tensor as soon as the
        # quantized replacement is in place so it can be collected promptly.
        if old_weight is not None:
            del old_weight
        del mod, new_mod, parent, parts, attr
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        completed.append(fqn)
        completed_set.add(fqn)

        # Periodically checkpoint the partial quantized state so a crash can
        # resume from the last completed module instead of starting over.
        if checkpoint_path is not None and (len(completed) % 50 == 0 or idx == total):
            try:
                _tmp_checkpoint = checkpoint_path + ".tmp"
                torch.save(
                    {"completed": completed, "state_dict": transformer.state_dict()},
                    _tmp_checkpoint,
                )
                os.replace(_tmp_checkpoint, checkpoint_path)
                print(
                    f"  checkpoint saved: {len(completed)}/{total} linear modules",
                    flush=True,
                )
            except Exception as e:
                print(f"  Warning: could not save quantization checkpoint: {e}", flush=True)
                try:
                    if os.path.exists(_tmp_checkpoint):
                        os.remove(_tmp_checkpoint)
                except OSError:
                    pass

        if idx % 50 == 0 or idx == total:
            print(f"  quantized {idx}/{total} linear modules", flush=True)

    return completed


def _quant_cache_path(transformer_dtype, quant_mode="int4"):
    """Path for the cached, quantized transformer in the temp folder."""
    key = "|".join([
        "lllyasviel/FramePackI2V_HY",
        str(transformer_dtype),
        f"{quant_mode}-weight-only",
        torch.__version__,
    ])
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return os.path.join(QUANT_CACHE_DIR, f"transformer-{quant_mode}-{digest}.pt")


QUANT_CACHE_DIR = os.environ.get(
    "FRAMEPACK_QUANT_CACHE",
    os.path.join(INVOCATION_DIR, "framepack-quant-cache"),
)
os.makedirs(QUANT_CACHE_DIR, exist_ok=True)


EXECUTION_LOG = os.environ.get(
    "FRAMEPACK_EXECUTION_LOG",
    os.path.join(INVOCATION_DIR, "framepack-execution.log"),
)
OOM_TRACE_LOG = os.environ.get(
    "FRAMEPACK_OOM_TRACE_LOG",
    os.path.join(INVOCATION_DIR, "framepack-oom-trace.log"),
)
FORCE_VAE_CPU = False


def memory_summary():
    parts = []
    try:
        import psutil
        vm = psutil.virtual_memory()
        parts.append(f"RAM {vm.used / (1024 ** 3):.1f}/{vm.total / (1024 ** 3):.1f}GB")
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            parts.append(
                f"GPU {torch.cuda.memory_allocated() / (1024 ** 3):.1f}/"
                f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.1f}GB"
            )
    except Exception:
        pass
    return " | ".join(parts)


def log_execution(message):
    try:
        os.makedirs(os.path.dirname(EXECUTION_LOG), exist_ok=True)
        with open(EXECUTION_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{datetime.datetime.now().isoformat()} {message} [{memory_summary()}]\n")
    except Exception:
        pass


def log_oom_trace(context):
    try:
        os.makedirs(os.path.dirname(OOM_TRACE_LOG), exist_ok=True)
        lines = [f"{datetime.datetime.now().isoformat()} OOM TRACE: {context}"]
        try:
            import gc
            from collections import Counter
            counts = Counter(type(obj).__name__ for obj in gc.get_objects())
            lines.append("Top object counts:")
            for name, count in counts.most_common(15):
                lines.append(f"  {name}: {count}")
        except Exception as e:
            lines.append(f"gc trace failed: {e}")
        try:
            import torch
            if torch.cuda.is_available():
                lines.append("CUDA memory summary:")
                lines.append(torch.cuda.memory_summary())
        except Exception as e:
            lines.append(f"torch memory summary failed: {e}")
        try:
            import tracemalloc
            if tracemalloc.is_tracing():
                snap = tracemalloc.take_snapshot()
                lines.append("Top allocations:")
                for stat in snap.statistics("lineno")[:15]:
                    lines.append(f"  {stat.traceback.format()[-1]}: {stat.size / (1024 ** 2):.1f} MB")
        except Exception as e:
            lines.append(f"tracemalloc failed: {e}")
        with open(OOM_TRACE_LOG, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n\n")
    except Exception:
        pass


def repeated_gpu_crashes(threshold=2):
    try:
        with open(EXECUTION_LOG, encoding="utf-8") as handle:
            lines = handle.readlines()[-100:]
        return sum("GPU_CRASH" in line for line in lines) >= threshold
    except Exception:
        return False


_STATUS_STAGE = "idle"
_STATUS_STOP = threading.Event()
_STATUS_THREAD = None


def set_status_stage(stage):
    global _STATUS_STAGE
    _STATUS_STAGE = str(stage)


def _query_gpu_utilization():
    """Best-effort iGPU utilization via Windows performance counters from WSL."""
    try:
        result = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "(Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | "
                "Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        value = result.stdout.strip()
        if value:
            return float(value)
    except Exception:
        pass
    return None


def _query_gpu_total_vram_gb():
    """Best-effort dedicated GPU VRAM via Windows (not shared system memory)."""
    try:
        result = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty AdapterRAM)",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        value = result.stdout.strip()
        if value:
            return float(value) / (1024 ** 3)
    except Exception:
        pass
    return None


def _status_bar_loop(interval=5):
    try:
        import psutil
    except Exception:
        return
    _last_status_log = time.time()
    while not _STATUS_STOP.is_set():
        try:
            cpu = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            mem_used_gb = vm.used / (1024 ** 3)
            mem_total_gb = vm.total / (1024 ** 3)
            gpu_str = "n/a"
            try:
                import torch
                if torch.cuda.is_available():
                    alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                    total = _query_gpu_total_vram_gb()
                    if total is None:
                        total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                    gpu_str = f"{alloc:.1f}/{total:.1f}GB"
            except Exception:
                pass
            gpu_util = _query_gpu_utilization()
            if gpu_util is not None:
                gpu_str = f"util {gpu_util:.0f}% | VRAM {gpu_str}"
            else:
                gpu_str = f"VRAM {gpu_str}"
            stage = _STATUS_STAGE[:24]
            line = (
                f"\r\033[2K[STATUS] {stage} | CPU {cpu:4.1f}% | "
                f"RAM {mem_used_gb:.1f}/{mem_total_gb:.1f}GB | GPU {gpu_str}   "
            )
            sys.stderr.write(line)
            sys.stderr.flush()
            if time.time() - _last_status_log >= 30:
                log_execution(f"STATUS: stage={_STATUS_STAGE}")
                _last_status_log = time.time()
        except Exception:
            pass
        _STATUS_STOP.wait(interval)
    try:
        sys.stderr.write("\n")
        sys.stderr.flush()
    except Exception:
        pass


def start_status_bar():
    global _STATUS_THREAD
    if _STATUS_THREAD is not None:
        return
    _STATUS_STOP.clear()
    _STATUS_THREAD = threading.Thread(target=_status_bar_loop, daemon=True, name="status-bar")
    _STATUS_THREAD.start()


def stop_status_bar():
    global _STATUS_THREAD
    _STATUS_STOP.set()
    if _STATUS_THREAD is not None:
        _STATUS_THREAD.join(timeout=3)
    _STATUS_THREAD = None


def load_models(quant_mode=None):
    global free_mem_gb, high_vram
    global text_encoder, text_encoder_2, tokenizer, tokenizer_2, vae
    global feature_extractor, image_encoder, transformer

    if quant_mode is None:
        quant_mode = "nf4"
    quant_mode = str(quant_mode).lower()
    global free_mem_gb, high_vram
    global text_encoder, text_encoder_2, tokenizer, tokenizer_2, vae
    global feature_extractor, image_encoder, transformer

    set_status_stage("Loading models")
    log_execution("STAGE: Loading models")
    free_mem_gb = get_cuda_free_memory_gb(gpu)
    high_vram = free_mem_gb > 60

    print(f"Free VRAM {free_mem_gb} GB")
    print(f"High-VRAM Mode: {high_vram}")

    dtype = INFERENCE_DTYPE or torch.float16
    transformer_dtype = INFERENCE_DTYPE or torch.bfloat16
    text_encoder = LlamaModel.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="text_encoder", torch_dtype=dtype, low_cpu_mem_usage=True).cpu()
    text_encoder_2 = CLIPTextModel.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="text_encoder_2", torch_dtype=dtype, low_cpu_mem_usage=True).cpu()
    tokenizer = LlamaTokenizerFast.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="tokenizer_2")
    vae = AutoencoderKLHunyuanVideo.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="vae", torch_dtype=dtype, low_cpu_mem_usage=True).cpu()

    feature_extractor = SiglipImageProcessor.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="feature_extractor")
    image_encoder = SiglipVisionModel.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="image_encoder", torch_dtype=dtype, low_cpu_mem_usage=True).cpu()

    _quant_cache_hit = False
    _quant_cache_file = (
        _quant_cache_path(transformer_dtype, quant_mode)
        if (TORCHAO_AVAILABLE and quant_mode != "none")
        else None
    )

    # Recover caches interrupted while being written.
    if _quant_cache_file is not None:
        for _cache_path in (_quant_cache_file, _quant_cache_file + ".partial.pt"):
            _cache_tmp = _cache_path + ".tmp"
            if not os.path.isfile(_cache_path) and os.path.isfile(_cache_tmp):
                try:
                    os.replace(_cache_tmp, _cache_path)
                    print(f"Recovered interrupted cache file: {_cache_path}", flush=True)
                except Exception as e:
                    print(f"Could not recover {_cache_tmp}: {e}", flush=True)

    transformer = HunyuanVideoTransformer3DModelPacked.from_pretrained(
        "lllyasviel/FramePackI2V_HY",
        torch_dtype=transformer_dtype,
        low_cpu_mem_usage=True,
    ).cpu()

    # A cached quantized state dict can replace the transformer weights without
    # requantizing. It is memory-mapped, so the quantized tensors are paged in
    # lazily instead of being copied into RAM up front.
    if TORCHAO_AVAILABLE and _quant_cache_file is not None and os.path.isfile(_quant_cache_file):
        try:
            set_status_stage("Loading quantized cache")
            log_execution("STAGE: Loading quantized cache")
            print(f"Loading quantized transformer weights from temp cache: {_quant_cache_file}", flush=True)
            cached_state_dict = torch.load(
                _quant_cache_file,
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
            transformer.load_state_dict(cached_state_dict, assign=True)
            _quant_cache_hit = True
            print("Quantized transformer cache loaded with mmap.", flush=True)
            del cached_state_dict
        except Exception as e:
            print(f"Quantized transformer cache could not be loaded ({e}); rebuilding.", flush=True)
            try:
                os.remove(_quant_cache_file)
            except OSError:
                pass

    vae.eval()
    text_encoder.eval()
    text_encoder_2.eval()
    image_encoder.eval()
    transformer.eval()

    if not high_vram:
        vae.enable_slicing()
        vae.enable_tiling()

    transformer.high_quality_fp32_output_for_inference = False
    print("transformer.high_quality_fp32_output_for_inference = False")

    if not _quant_cache_hit:
        transformer.to(dtype=transformer_dtype)
    vae.to(dtype=dtype)
    image_encoder.to(dtype=dtype)
    text_encoder.to(dtype=dtype)
    text_encoder_2.to(dtype=dtype)

    # Quantize transformer to int4 (weight-only) to reduce memory on iGPU.
    # On a cache hit the quantized transformer was already loaded from the temp
    # folder above; otherwise quantize in memory and precompute the result to
    # the temp folder so later runs can mmap it instead of requantizing.
    if TORCHAO_AVAILABLE and not _quant_cache_hit and quant_mode != "none":
        set_status_stage("Quantizing transformer")
        log_execution("STAGE: Quantizing transformer")
        print(f"Quantizing transformer to {quant_mode} (weight-only) ...", flush=True)

        _partial_cache_file = (
            _quant_cache_file + ".partial.pt" if _quant_cache_file is not None else None
        )
        _completed_fqns = []

        # Resume from a partial quantization checkpoint if one exists.
        if _partial_cache_file is not None and os.path.isfile(_partial_cache_file):
            try:
                print(f"Loading partial quantization checkpoint: {_partial_cache_file}", flush=True)
                _partial_ckpt = torch.load(
                    _partial_cache_file,
                    map_location="cpu",
                    weights_only=False,
                    mmap=True,
                )
                transformer.load_state_dict(_partial_ckpt["state_dict"], assign=True)
                _completed_fqns = list(_partial_ckpt.get("completed", []))
                print(
                    f"Resuming quantization from checkpoint: {len(_completed_fqns)} modules already done.",
                    flush=True,
                )
                del _partial_ckpt
            except Exception as e:
                print(f"Partial quantization checkpoint could not be loaded ({e}); starting over.", flush=True)
                try:
                    os.remove(_partial_cache_file)
                except OSError:
                    pass
                _completed_fqns = []

        def _make_quant_cfg(mode):
            mode = mode.lower()
            if mode == "nf4":
                if _NF4_WEIGHT_ONLY_CONFIG is None:
                    raise RuntimeError("NF4WeightOnlyConfig is not available in this torchao build")
                return _NF4_WEIGHT_ONLY_CONFIG()
            if mode == "int4":
                return _IntxCfg(weight_dtype=torch.int4)
            if mode == "int3":
                return _IntxCfg(weight_dtype=torch.int3)
            raise ValueError(f"Unknown quantization mode: {mode}")

        _quant_cfg = _make_quant_cfg(quant_mode)
        _completed_fqns = _quantize_transformer_memory_efficient(
            transformer,
            _quant_cfg,
            completed_fqns=_completed_fqns,
            checkpoint_path=_partial_cache_file,
        )
        print("Transformer quantization done.", flush=True)

        if _quant_cache_file is not None:
            try:
                print(f"Saving quantized transformer to temp cache: {_quant_cache_file}", flush=True)
                _tmp_cache = _quant_cache_file + ".tmp"
                torch.save(transformer.state_dict(), _tmp_cache)
                os.replace(_tmp_cache, _quant_cache_file)
                print("Quantized transformer cache saved.", flush=True)

                # The full cache now supersedes any partial checkpoint.
                if _partial_cache_file is not None:
                    for _path in (_partial_cache_file, _partial_cache_file + ".tmp"):
                        try:
                            if os.path.exists(_path):
                                os.remove(_path)
                        except OSError:
                            pass

                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"Warning: could not save quantized transformer cache: {e}", flush=True)
                try:
                    if os.path.exists(_tmp_cache):
                        os.remove(_tmp_cache)
                except OSError:
                    pass

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    image_encoder.requires_grad_(False)
    transformer.requires_grad_(False)

    if not high_vram:
        # Keep the largest models on CPU and swap individual layers onto the
        # accelerator. The TPU only has ~16 GiB HBM, so we cannot keep the
        # transformer, text encoders, VAE and image encoder resident together.
        DynamicSwapInstaller.install_model(transformer, device=gpu)
        DynamicSwapInstaller.install_model(text_encoder, device=gpu)
        _keep_output_capture_on_swapped_model(text_encoder)
        if not TPU_AVAILABLE:
            text_encoder_2.to(gpu)
            image_encoder.to(gpu)
            vae.to(gpu)
    else:
        text_encoder.to(gpu)
        text_encoder_2.to(gpu)
        image_encoder.to(gpu)
        vae.to(gpu)
        transformer.to(gpu)


def run_generation(
    input_image,
    prompt,
    output_path,
    n_prompt="",
    seed=31337,
    total_second_length=5,
    latent_window_size=9,
    steps=25,
    cfg=1.0,
    gs=10.0,
    rs=0.0,
    gpu_memory_preservation=6.0,
    use_teacache=True,
    mp4_crf=16,
    checkpoint_path=None,
):
    global vae
    vae_force_cpu = FORCE_VAE_CPU
    vae_decode_on_cpu = False
    if vae_force_cpu:
        print("Repeated GPU crashes detected in execution log; forcing VAE to CPU.", flush=True)
    total_latent_sections = (total_second_length * 30) / (latent_window_size * 4)
    total_latent_sections = int(max(round(total_latent_sections), 1))

    dynamic_swap = not high_vram
    try:
        if dynamic_swap:
            unload_complete_models(text_encoder, text_encoder_2, image_encoder, vae, transformer)

        rnd = torch.Generator("cpu").manual_seed(seed)
        num_frames = latent_window_size * 4 - 3
        latent_paddings = list(reversed(range(total_latent_sections)))
        if total_latent_sections > 4:
            latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]

        _ckpt_state = {}
        _completed_sections = 0
        if checkpoint_path and os.path.isfile(checkpoint_path):
            try:
                _loaded_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
                _ckpt_state.update(_loaded_ckpt)
                if _ckpt_state.get("latent_paddings") not in (None, latent_paddings):
                    print("Generation checkpoint does not match this run; starting over.", flush=True)
                    try:
                        os.remove(checkpoint_path)
                    except OSError:
                        pass
                    _ckpt_state = {}
                else:
                    _completed_sections = int(_ckpt_state.get("completed", 0))
                    if _ckpt_state.get("rng_state") is not None:
                        rnd.set_state(_ckpt_state["rng_state"])
                    print(f"Resuming generation from checkpoint: stage={_ckpt_state.get('stage')}, {_completed_sections}/{len(latent_paddings)} sections.", flush=True)
            except Exception as e:
                print(f"Generation checkpoint could not be loaded ({e}); starting over.", flush=True)
                try:
                    os.remove(checkpoint_path)
                except OSError:
                    pass
                _ckpt_state = {}
            finally:
                try:
                    del _loaded_ckpt
                except Exception:
                    pass

        def _save_generation_checkpoint(stage):
            _ckpt_state["stage"] = stage
            _ckpt_state["latent_paddings"] = latent_paddings
            _ckpt_state["completed"] = _completed_sections
            try:
                _ckpt_state["history_latents"] = history_latents
            except NameError:
                pass
            try:
                _ckpt_state["history_pixels"] = history_pixels
            except NameError:
                pass
            try:
                _ckpt_state["total_generated_latent_frames"] = total_generated_latent_frames
            except NameError:
                pass
            _ckpt_state["rng_state"] = rnd.get_state()
            if checkpoint_path:
                try:
                    _tmp_gen_ckpt = checkpoint_path + ".tmp"
                    torch.save(dict(_ckpt_state), _tmp_gen_ckpt)
                    os.replace(_tmp_gen_ckpt, checkpoint_path)
                    print(f"Generation checkpoint saved: stage={stage}.", flush=True)
                except Exception as e:
                    print(f"Warning: could not save generation checkpoint: {e}", flush=True)
                    try:
                        if os.path.exists(_tmp_gen_ckpt):
                            os.remove(_tmp_gen_ckpt)
                    except OSError:
                        pass

        set_status_stage("Text encoding")
        log_execution("STAGE: Text encoding")
        # Text encoding
        print("Text encoding ...")
        if dynamic_swap:
            fake_diffusers_current_device(text_encoder, gpu)
            load_model_as_complete(text_encoder_2, target_device=gpu)

        if "llama_vec" in _ckpt_state:
            llama_vec = _ckpt_state["llama_vec"]
            clip_l_pooler = _ckpt_state["clip_l_pooler"]
            llama_vec_n = _ckpt_state["llama_vec_n"]
            clip_l_pooler_n = _ckpt_state["clip_l_pooler_n"]
            llama_attention_mask = _ckpt_state["llama_attention_mask"]
            llama_vec_n = _ckpt_state.get("llama_vec_n", llama_vec_n)
            llama_attention_mask_n = _ckpt_state["llama_attention_mask_n"]
            print("Resuming: text encoding restored from checkpoint.", flush=True)
        else:
            llama_vec, clip_l_pooler = encode_prompt_conds(prompt, text_encoder, text_encoder_2, tokenizer, tokenizer_2)

            if cfg == 1:
                llama_vec_n, clip_l_pooler_n = torch.zeros_like(llama_vec), torch.zeros_like(clip_l_pooler)
            else:
                llama_vec_n, clip_l_pooler_n = encode_prompt_conds(n_prompt, text_encoder, text_encoder_2, tokenizer, tokenizer_2)

            llama_vec, llama_attention_mask = crop_or_pad_yield_mask(llama_vec, length=512)
            llama_vec_n, llama_attention_mask_n = crop_or_pad_yield_mask(llama_vec_n, length=512)
            _ckpt_state.update({
                "llama_vec": llama_vec,
                "clip_l_pooler": clip_l_pooler,
                "llama_vec_n": llama_vec_n,
                "clip_l_pooler_n": clip_l_pooler_n,
                "llama_attention_mask": llama_attention_mask,
                "llama_attention_mask_n": llama_attention_mask_n,
            })
            _save_generation_checkpoint("text_encoding")

        set_status_stage("Image processing")
        log_execution("STAGE: Image processing")
        # Processing input image
        print("Image processing ...")
        if "height" in _ckpt_state:
            height = _ckpt_state["height"]
            width = _ckpt_state["width"]
            input_image_np = _ckpt_state["input_image_np"]
            input_image_pt = _ckpt_state["input_image_pt"]
            print("Resuming: image processing restored from checkpoint.", flush=True)
        else:
            H, W, C = input_image.shape
            height, width = find_nearest_bucket(H, W, resolution=640)
            input_image_np = resize_and_center_crop(input_image, target_width=width, target_height=height)

            input_image_pt = torch.from_numpy(input_image_np).float() / 127.5 - 1
            input_image_pt = input_image_pt.permute(2, 0, 1)[None, :, None]
            _ckpt_state.update({
                "height": height,
                "width": width,
                "input_image_np": input_image_np,
                "input_image_pt": input_image_pt,
            })
            _save_generation_checkpoint("image_processing")

        set_status_stage("VAE encoding")
        log_execution("STAGE: VAE encoding")
        # VAE encoding
        print("VAE encoding ...")
        if "start_latent" in _ckpt_state:
            start_latent = _ckpt_state["start_latent"]
            print("Resuming: VAE encoding restored from checkpoint.", flush=True)
        else:
            try:
                if dynamic_swap and not vae_force_cpu:
                    load_model_as_complete(vae, target_device=gpu)
                start_latent = vae_encode(input_image_pt, vae)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                print("VAE encode OOM on GPU; falling back to CPU.", flush=True)
                log_execution("GPU_CRASH: VAE encode OOM; falling back to CPU")
                log_oom_trace("VAE encode")
                vae_force_cpu = True
                try:
                    vae = vae.to("cpu")
                except Exception:
                    pass
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                start_latent = vae_encode(input_image_pt, vae)
            _ckpt_state["start_latent"] = start_latent
            _save_generation_checkpoint("vae_encoding")

        set_status_stage("CLIP Vision encoding")
        log_execution("STAGE: CLIP Vision encoding")
        # CLIP Vision
        print("CLIP Vision encoding ...")
        if dynamic_swap:
            load_model_as_complete(image_encoder, target_device=gpu)

        if "image_encoder_last_hidden_state" in _ckpt_state:
            image_encoder_last_hidden_state = _ckpt_state["image_encoder_last_hidden_state"]
            print("Resuming: CLIP Vision restored from checkpoint.", flush=True)
        else:
            image_encoder_output = hf_clip_vision_encode(input_image_np, feature_extractor, image_encoder)
            image_encoder_last_hidden_state = image_encoder_output.last_hidden_state
            _ckpt_state["image_encoder_last_hidden_state"] = image_encoder_last_hidden_state
            _save_generation_checkpoint("clip_vision")

        # Dtype/device
        llama_vec = llama_vec.to(device=gpu, dtype=transformer.dtype)
        llama_vec_n = llama_vec_n.to(device=gpu, dtype=transformer.dtype)
        llama_attention_mask = llama_attention_mask.to(device=gpu)
        llama_attention_mask_n = llama_attention_mask_n.to(device=gpu)
        clip_l_pooler = clip_l_pooler.to(device=gpu, dtype=transformer.dtype)
        clip_l_pooler_n = clip_l_pooler_n.to(device=gpu, dtype=transformer.dtype)
        image_encoder_last_hidden_state = image_encoder_last_hidden_state.to(device=gpu, dtype=transformer.dtype)

        # Text and image encoders are no longer needed after their outputs are
        # materialized; unload them to free memory for sampling/VAE work.
        if dynamic_swap:
            unload_complete_models(text_encoder, text_encoder_2, image_encoder)
        else:
            text_encoder.to("cpu")
            text_encoder_2.to("cpu")
            image_encoder.to("cpu")
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        set_status_stage("Sampling")
        log_execution("STAGE: Sampling")
        # Sampling
        print("Start sampling ...")
        rnd = torch.Generator("cpu").manual_seed(seed)
        num_frames = latent_window_size * 4 - 3

        latent_paddings = list(reversed(range(total_latent_sections)))
        if total_latent_sections > 4:
            latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]

        _history_capacity = total_latent_sections * latent_window_size + (1 + 2 + 16) + 8
        _history_buffer = torch.zeros(
            size=(1, 16, _history_capacity, height // 8, width // 8),
            dtype=torch.float32,
        ).cpu()
        _history_len = 1 + 2 + 16
        history_latents = _history_buffer[:, :, :_history_len]
        history_pixels = None
        total_generated_latent_frames = 0
        _completed_sections = 0

        # Resume from a generation checkpoint if one exists.
        if checkpoint_path and os.path.isfile(checkpoint_path):
            try:
                _gen_ckpt = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=False,
                    mmap=True,
                )
                if _gen_ckpt.get("latent_paddings") == latent_paddings:
                    _completed_sections = int(_gen_ckpt.get("completed", 0))
                    _loaded_history = _gen_ckpt["history_latents"]
                    _history_len = int(_loaded_history.shape[2])
                    if _history_len > _history_buffer.shape[2]:
                        _extra = torch.zeros(
                            size=(1, 16, _history_len - _history_buffer.shape[2], height // 8, width // 8),
                            dtype=torch.float32,
                        ).cpu()
                        _history_buffer = torch.cat([_history_buffer, _extra], dim=2)
                    _history_buffer[:, :, :_history_len].copy_(_loaded_history)
                    history_latents = _history_buffer[:, :, :_history_len]
                    history_pixels = _gen_ckpt["history_pixels"]
                    total_generated_latent_frames = int(_gen_ckpt.get("total_generated_latent_frames", 0))
                    if _gen_ckpt.get("rng_state") is not None:
                        rnd.set_state(_gen_ckpt["rng_state"])
                    print(
                        f"Resuming generation from checkpoint: {_completed_sections}/{len(latent_paddings)} sections done.",
                        flush=True,
                    )
                else:
                    print("Generation checkpoint does not match this run; starting over.", flush=True)
                del _gen_ckpt
            except Exception as e:
                print(f"Generation checkpoint could not be loaded ({e}); starting over.", flush=True)
                try:
                    os.remove(checkpoint_path)
                except OSError:
                    pass

        for section_index, latent_padding in enumerate(latent_paddings):
            if section_index < _completed_sections:
                continue
            is_last_section = latent_padding == 0
            latent_padding_size = latent_padding * latent_window_size

            set_status_stage(f"Sampling section {section_index + 1}/{len(latent_paddings)}")
            log_execution(f"STAGE: Sampling section {section_index + 1}/{len(latent_paddings)}")
            print(f"latent_padding_size = {latent_padding_size}, is_last_section = {is_last_section}")

            indices = torch.arange(0, sum([1, latent_padding_size, latent_window_size, 1, 2, 16])).unsqueeze(0)
            clean_latent_indices_pre, blank_indices, latent_indices, clean_latent_indices_post, clean_latent_2x_indices, clean_latent_4x_indices = indices.split([1, latent_padding_size, latent_window_size, 1, 2, 16], dim=1)
            clean_latent_indices = torch.cat([clean_latent_indices_pre, clean_latent_indices_post], dim=1)

            clean_latents_pre = start_latent.to(history_latents)
            clean_latents_post, clean_latents_2x, clean_latents_4x = history_latents[:, :, :1 + 2 + 16, :, :].split([1, 2, 16], dim=2)
            clean_latents = torch.cat([clean_latents_pre, clean_latents_post], dim=2)

            if dynamic_swap:
                unload_complete_models()
                move_model_to_device_with_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)

            if use_teacache:
                transformer.initialize_teacache(enable_teacache=True, num_steps=steps)
            else:
                transformer.initialize_teacache(enable_teacache=False)

            def callback(d):
                current_step = d["i"] + 1
                percentage = int(100.0 * current_step / steps)
                print(f"\rSampling {current_step}/{steps} ({percentage}%)", end="", flush=True)
                return

            _samp_activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                _samp_activities.append(torch.profiler.ProfilerActivity.CUDA)
            _samp_trace_counter = 0

            def _samp_trace_ready(prof):
                nonlocal _samp_trace_counter
                _samp_trace_counter += 1
                _path = os.path.join(INVOCATION_DIR, f"sampling_step{_samp_trace_counter}_profile_{int(time.time() * 1000)}.json")
                prof.export_chrome_trace(_path)
                print(f"Sampling profile flushed: {_path}", flush=True)

            _samp_prof = torch.profiler.profile(
                activities=_samp_activities,
                schedule=torch.profiler.schedule(wait=0, warmup=0, active=1, repeat=steps + 1),
                on_trace_ready=_samp_trace_ready,
                record_shapes=True,
            )
            _samp_prof.start()

            def callback(d):
                current_step = d["i"] + 1
                percentage = int(100.0 * current_step / steps)
                print(f"\rSampling {current_step}/{steps} ({percentage}%)", end="", flush=True)
                _samp_prof.step()
                return

            generated_latents = sample_hunyuan(
                        transformer=transformer,
                    sampler="unipc",
                    width=width,
                    height=height,
                    frames=num_frames,
                    real_guidance_scale=cfg,
                    distilled_guidance_scale=gs,
                    guidance_rescale=rs,
                    num_inference_steps=steps,
                    generator=rnd,
                    prompt_embeds=llama_vec,
                    prompt_embeds_mask=llama_attention_mask,
                    prompt_poolers=clip_l_pooler,
                    negative_prompt_embeds=llama_vec_n,
                    negative_prompt_embeds_mask=llama_attention_mask_n,
                    negative_prompt_poolers=clip_l_pooler_n,
                    device=gpu,
                    dtype=INFERENCE_DTYPE or torch.bfloat16,
                    image_embeddings=image_encoder_last_hidden_state,
                    latent_indices=latent_indices,
                    clean_latents=clean_latents,
                    clean_latent_indices=clean_latent_indices,
                    clean_latents_2x=clean_latents_2x,
                    clean_latent_2x_indices=clean_latent_2x_indices,
                    clean_latents_4x=clean_latents_4x,
                    clean_latent_4x_indices=clean_latent_4x_indices,
                    callback=callback,
            )
            _samp_prof.stop()
            print("Sampling profiler (top CPU ops):", flush=True)
            print(_samp_prof.key_averages().table(sort_by="cpu_time_total", row_limit=10), flush=True)
            _samp_trace_path = os.path.join(INVOCATION_DIR, f"sampling_profile_{int(time.time() * 1000)}.json")
            _samp_prof.export_chrome_trace(_samp_trace_path)
            print(f"Sampling profile saved: {_samp_trace_path}", flush=True)
            print()

            if is_last_section:
                generated_latents = torch.cat([start_latent.to(generated_latents), generated_latents], dim=2)

            _generated_frames = int(generated_latents.shape[2])
            total_generated_latent_frames += _generated_frames
            # Prepend generated latents without allocating a new history tensor.
            if _history_len > 0:
                _history_buffer[:, :, _generated_frames:_generated_frames + _history_len].copy_(
                    _history_buffer[:, :, :_history_len]
                )
            _history_buffer[:, :, :_generated_frames] = generated_latents.to(_history_buffer)
            _history_len += _generated_frames
            history_latents = _history_buffer[:, :, :_history_len]

            if dynamic_swap:
                offload_model_from_device_for_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=8)
                if not vae_force_cpu and not vae_decode_on_cpu:
                    load_model_as_complete(vae, target_device=gpu)

            set_status_stage(f"VAE decoding section {section_index + 1}/{len(latent_paddings)}")
            log_execution(f"STAGE: VAE decoding section {section_index + 1}/{len(latent_paddings)}")
            if vae_decode_on_cpu:
                try:
                    vae = vae.to("cpu")
                except Exception:
                    pass
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            real_history_latents = history_latents[:, :, :total_generated_latent_frames, :, :]

            _vae_prof_activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                _vae_prof_activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=_vae_prof_activities, record_shapes=True) as _vae_prof:
                if history_pixels is None:
                    try:
                        history_pixels = vae_decode(real_history_latents, vae).cpu()
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower():
                            raise
                        print("VAE decode OOM on GPU; falling back to CPU.", flush=True)
                        log_execution("GPU_CRASH: VAE decode OOM; falling back to CPU")
                        log_oom_trace("VAE decode")
                        vae_force_cpu = True
                        try:
                            vae = vae.to("cpu")
                        except Exception:
                            pass
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        history_pixels = vae_decode(real_history_latents, vae).cpu()
                else:
                    section_latent_frames = (latent_window_size * 2 + 1) if is_last_section else (latent_window_size * 2)
                    overlapped_frames = latent_window_size * 4 - 3

                    try:
                        current_pixels = vae_decode(real_history_latents[:, :, :section_latent_frames], vae).cpu()
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower():
                            raise
                        print("VAE decode OOM on GPU; falling back to CPU.", flush=True)
                        log_execution("GPU_CRASH: VAE decode OOM; falling back to CPU")
                        log_oom_trace("VAE decode")
                        vae_force_cpu = True
                        try:
                            vae = vae.to("cpu")
                        except Exception:
                            pass
                        import gc
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        current_pixels = vae_decode(real_history_latents[:, :, :section_latent_frames], vae).cpu()
                    history_pixels = soft_append_bcthw(current_pixels, history_pixels, overlapped_frames)
            print("VAE decode profiler (top CPU ops):", flush=True)
            print(_vae_prof.key_averages().table(sort_by="cpu_time_total", row_limit=10), flush=True)
            _vae_trace_path = os.path.join(INVOCATION_DIR, f"vae_decode_profile_{int(time.time() * 1000)}.json")
            _vae_prof.export_chrome_trace(_vae_trace_path)
            print(f"VAE profile saved: {_vae_trace_path}", flush=True)

            if dynamic_swap:
                unload_complete_models()

            set_status_stage("Saving video")
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            _save_bcthw_as_mp4(history_pixels, output_path, fps=30, crf=mp4_crf)
            print(f"Saved {output_path} (latent frames: {total_generated_latent_frames})")

            # Persist a resumable checkpoint after each completed section.
            _completed_sections = section_index + 1
            if checkpoint_path:
                try:
                    _tmp_gen_ckpt = checkpoint_path + ".tmp"
                    torch.save(
                        {
                            "completed": section_index + 1,
                            "latent_paddings": latent_paddings,
                            "history_latents": history_latents,
                            "history_pixels": history_pixels,
                            "total_generated_latent_frames": total_generated_latent_frames,
                            "rng_state": rnd.get_state(),
                        },
                        _tmp_gen_ckpt,
                    )
                    os.replace(_tmp_gen_ckpt, checkpoint_path)
                    print(
                        f"Generation checkpoint saved: {section_index + 1}/{len(latent_paddings)} sections.",
                        flush=True,
                    )
                except Exception as e:
                    print(f"Warning: could not save generation checkpoint: {e}", flush=True)
                    try:
                        if os.path.exists(_tmp_gen_ckpt):
                            os.remove(_tmp_gen_ckpt)
                    except OSError:
                        pass

            if is_last_section:
                break

        # Generation completed successfully; remove any resumable checkpoint.
        if checkpoint_path:
            for _p in (checkpoint_path, checkpoint_path + ".tmp"):
                try:
                    if os.path.exists(_p):
                        os.remove(_p)
                except OSError:
                    pass
    except Exception as e:
        traceback.print_exc()
        message = str(e)
        if "out of memory" in message.lower() or "hip" in message.lower():
            log_execution(f"GPU_CRASH: {type(e).__name__}: {message[:300]}")
            log_oom_trace(f"run_generation: {type(e).__name__}")
        else:
            log_execution(f"ERROR: {type(e).__name__}: {message[:300]}")
        if dynamic_swap:
            unload_complete_models(text_encoder, text_encoder_2, image_encoder, vae, transformer)
        raise
    finally:
        if dynamic_swap:
            try:
                unload_complete_models(text_encoder, text_encoder_2, image_encoder, vae, transformer)
            except Exception:
                pass

    return output_path


def main():
    parser = argparse.ArgumentParser(description="FramePack CLI")
    parser.add_argument(
        "positional", nargs="*", metavar="ARG",
        help="Prompt text and/or input image path. The image may be given here "
             "in either order instead of with --input/-i.",
    )
    parser.add_argument("--prompt", dest="prompt_opt", default=None, help="Text prompt (alternative to positional).")
    parser.add_argument(
        "--input", "-i", default=None,
        help="Input image path (absolute or relative to the current folder). "
             "If omitted, the most recent image in the current folder is used.",
    )
    parser.add_argument("--negative", default="", help="Negative prompt.")
    parser.add_argument("--output", default=None, help="Explicit output file path.")
    parser.add_argument("--seed", type=int, default=31337, help="Random seed.")
    parser.add_argument("--seconds", type=float, default=5.0, help="Total video length in seconds.")
    parser.add_argument("--steps", type=int, default=25, help="Number of inference steps.")
    parser.add_argument("--latent-window-size", type=int, default=9, help="Latent window size.")
    parser.add_argument("--cfg", type=float, default=1.0, help="CFG scale.")
    parser.add_argument("--gs", type=float, default=10.0, help="Distilled CFG scale.")
    parser.add_argument("--rs", type=float, default=0.0, help="CFG re-scale.")
    parser.add_argument("--gpu-memory-preservation", type=float, default=12.0, help="GPU memory preservation (GB).")
    parser.add_argument("--teacache", action="store_true", default=True, help="Use TeaCache.")
    parser.add_argument("--no-teacache", dest="teacache", action="store_false", help="Disable TeaCache.")
    parser.add_argument("--crf", type=int, default=16, help="MP4 CRF (lower = better quality).")
    parser.add_argument(
        "--quantization", "--quant", dest="quantization", default="nf4",
        choices=["nf4", "int4", "int3", "none"],
        help="Transformer weight quantization mode. Default: nf4.",
    )
    args = parser.parse_args()

    # Accept the image either as a positional argument (in either order relative
    # to the prompt) or via --input/-i, as in:
    #   framepack-cli.py image.png "big waves crashing"
    #   framepack-cli.py "big waves crashing" image.png
    image_args = [a for a in args.positional if looks_like_image_argument(a)]
    prompt_args = [a for a in args.positional if not looks_like_image_argument(a)]

    input_arg = args.input
    if input_arg is not None and image_args:
        parser.error(
            f"input image given twice: {image_args[0]!r} as a positional argument "
            "and --input/-i; use one or the other"
        )
    if len(image_args) > 1:
        parser.error("more than one input image given: " + ", ".join(image_args))
    if image_args:
        input_arg = image_args[0]

    prompt_from_positionals = " ".join(prompt_args).strip()
    if args.prompt_opt is not None:
        if prompt_from_positionals:
            parser.error("prompt given twice: pass it either positionally or with --prompt, not both")
        prompt = args.prompt_opt
    else:
        prompt = prompt_from_positionals

    if not prompt:
        parser.error("a prompt is required")

    if input_arg:
        input_path = resolve_input_path(input_arg)
    else:
        input_path = find_image_in_current_folder()
        if input_path:
            print(f"No --input given; using image from current folder: {input_path}")

    if not input_path or not os.path.isfile(input_path):
        if input_arg:
            parser.error(f"input image not found: {input_arg} (resolved to {input_path})")
        parser.error(
            "no input image found: pass --input/-i or place an image in the "
            f"current folder ({INVOCATION_DIR})"
        )

    input_image = np.array(Image.open(input_path).convert("RGB"))

    global FORCE_VAE_CPU
    FORCE_VAE_CPU = repeated_gpu_crashes()
    if FORCE_VAE_CPU:
        print("Repeated GPU crashes detected in execution log; forcing VAE to CPU.", flush=True)
    log_execution(f"START pid={os.getpid()} args={' '.join(sys.argv[1:])}")

    load_models(args.quantization)

    if args.output:
        output_path = args.output
        if not os.path.isabs(output_path):
            output_path = os.path.abspath(os.path.join(INVOCATION_DIR, output_path))
    else:
        output_path = os.path.join(outputs_folder, f"{sanitize_filename(prompt)}-{args.seed}.mp4")

    # Ensure the destination directory exists.
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print(f"Output: {output_path}")

    # Resumable generation checkpoint on disk.
    _gen_checkpoint_dir = os.path.join(INVOCATION_DIR, "framepack-gen-checkpoints")
    os.makedirs(_gen_checkpoint_dir, exist_ok=True)
    _gen_checkpoint_key = hashlib.sha256(
        f"{output_path}|{prompt}|{args.seed}|{args.seconds}|{args.steps}|{args.latent_window_size}".encode("utf-8")
    ).hexdigest()[:16]
    checkpoint_path = os.path.join(_gen_checkpoint_dir, f"generation-{_gen_checkpoint_key}.ckpt.pt")
    print(f"Generation checkpoint: {checkpoint_path}", flush=True)

    with _memory_efficient_attention_on_older_gpus():
        for _attempt in range(3):
            try:
                run_generation(
                    input_image=input_image,
                    prompt=prompt,
                    output_path=output_path,
                    n_prompt=args.negative,
                    seed=args.seed,
                    total_second_length=args.seconds,
                    latent_window_size=args.latent_window_size,
                    steps=args.steps,
                    cfg=args.cfg,
                    gs=args.gs,
                    rs=args.rs,
                    gpu_memory_preservation=args.gpu_memory_preservation,
                    use_teacache=args.teacache,
                    mp4_crf=args.crf,
                    checkpoint_path=checkpoint_path,
                )
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and _attempt < 2:
                    print("Out of memory during generation; cleaning up and resuming from checkpoint.", flush=True)
                    log_oom_trace("main OOM retry")
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
    log_execution("END success")
    print(f"Done: {output_path}")


if __name__ == "__main__":
    import signal
    import tracemalloc
    tracemalloc.start(25)

    def _force_exit(signum, frame):
        try:
            stop_status_bar()
        except Exception:
            pass
        os._exit(1)

    signal.signal(signal.SIGINT, _force_exit)
    signal.signal(signal.SIGTERM, _force_exit)
    start_status_bar()
    try:
        main()
    except Exception as e:
        log_execution(f"END error: {type(e).__name__}: {e}")
        raise
    finally:
        stop_status_bar()
