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

# Reduce CUDA memory fragmentation; must be set before torch initializes CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# FRAMEPACK_COMPILE_HOT=1: expose the bundled Triton wheel BEFORE torch (or
# torch._inductor) is imported. torch/_inductor/runtime/hints.py picks its
# AttrsDescriptor strategy at import time; adding triton-rocm to sys.path
# later leaves it in the "triton unavailable" namedtuple fallback, and
# inductor then generates kernel sources that reference AttrsDescriptor
# without importing it (NameError at load).
if os.environ.get("FRAMEPACK_COMPILE_HOT", "0") == "1":
    for _cand in (os.path.join(os.getcwd(), "triton-rocm"), "/work/triton-rocm"):
        if os.path.isdir(os.path.join(_cand, "triton")):
            if _cand not in sys.path:
                sys.path.insert(0, _cand)
            _pp = os.environ.get("PYTHONPATH", "")
            if _cand not in _pp.split(os.pathsep):
                os.environ["PYTHONPATH"] = _cand + (os.pathsep + _pp if _pp else "")
            break

# Optional runtime tracing for diffing CUDA vs ROCm runs.
try:
    _pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _pkg_root not in sys.path:
        sys.path.insert(0, _pkg_root)
    from trace_runtime import install_trace_from_env as _install_trace_from_env
    _install_trace_from_env()
except Exception:
    pass

# Structured runtime log: logs/APP-DATE-HOST-HW.log, sampled every 10 seconds.
try:
    _log_pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _log_pkg_root not in sys.path:
        sys.path.insert(0, _log_pkg_root)
    from runtime_log import install_runtime_log as _install_runtime_log
    from runtime_log import log_event as _runtime_event
    from runtime_log import set_stage as _runtime_stage
    from runtime_log import current_log_path as _runtime_log_path
    from runtime_log import shutdown as _runtime_shutdown
except Exception:
    _install_runtime_log = None
    _runtime_event = None
    _runtime_stage = None
    _runtime_log_path = None
    _runtime_shutdown = None

# Script/output root.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder the CLI was launched from. The script chdir()s to ROOT below, so keep
# this to resolve user-supplied relative image paths against the current folder.
INVOCATION_DIR = os.getcwd()

if _install_runtime_log:
    _install_runtime_log("framepack", INVOCATION_DIR)

def detect_backend():
    """Pick the accelerator backend whose PyTorch build should be installed.

    CLI_AI_BACKEND=tpu/native-tpu, cuda/nvidia, rocm or cpu forces a choice.
    Otherwise use the hardware tools first (so an NVIDIA box never gets ROCm
    wheels and vice versa), then the current torch build as a fallback.
    """
    override = os.environ.get("CLI_AI_BACKEND", "").lower()
    if override in ("tpu", "native-tpu", "torch-tpu"):
        return "tpu"
    if override in ("cuda", "nvidia"):
        return "cuda"
    if override == "rocm":
        return "rocm"
    if override in ("xpu", "intel"):
        return "xpu"
    if override == "cpu":
        return "cpu"
    if shutil.which("nvidia-smi"):
        return "cuda"
    if shutil.which("rocm-smi") or os.path.exists("/dev/kfd"):
        return "rocm"
    try:
        import torch
        if hasattr(torch, "accelerator") and torch.accelerator.is_available():
            accelerator = torch.accelerator.current_accelerator()
            if accelerator is not None and accelerator.type == "tpu":
                return "tpu"
        if getattr(torch.version, "hip", None):
            return "rocm"
        if getattr(torch.version, "cuda", None):
            return "cuda"
    except Exception:
        pass
    # PyPI's default Linux torch wheel is a CUDA build.
    return "cuda"


BACKEND = detect_backend()
TPU_AVAILABLE = BACKEND == "tpu"
ROCM_AVAILABLE = BACKEND == "rocm"
# Keep the choice stable across the os.execv() re-launch into the dedicated env.
os.environ["CLI_AI_BACKEND"] = BACKEND

if ROCM_AVAILABLE:
    # ROCm / WSL2 environment must be set before any torch import/subprocess.
    # gfx1103 (Radeon 780M/Phoenix) is not shipped in this ROCm torch's rocBLAS
    # kernels; gfx1102 is the closest available target and works for basic ops.
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

    # PyTorch TunableOp: default-ON when a retained tuning CSV exists (confirmed
    # ~10.6% end-to-end on gfx1103; see learnings/OPTIMIZATIONS.md §4.2). The CSV
    # keys on exact problem IDs (dtype/transpose/M/N/K); non-matching shapes fall
    # back to default kernel selection, so a stale CSV after a resolution/shape
    # change is harmless — re-tune to refresh. The retained CSV is machine/arch-
    # specific: do not share it across different GPU archs (re-tune there instead).
    #   FRAMEPACK_TUNABLEOP unset / on  -> use the retained CSV if present, else off
    #   FRAMEPACK_TUNABLEOP=tune        -> tuning mode: build/append the CSV for this
    #                                      machine's shapes (one-time ~53 min/recipe)
    #   FRAMEPACK_TUNABLEOP=off          -> force off
    #   FRAMEPACK_TUNABLEOP_CSV=path     -> override the CSV location
    def _tunableop_csv_path():
        override = os.environ.get("FRAMEPACK_TUNABLEOP_CSV", "").strip()
        if override:
            return os.path.abspath(os.path.expanduser(override))
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(repo_root, "logs", "perf", "tunableop-cache", "tunableop.csv")

    # NOTE: PyTorch's TunableOp rewrites PYTORCH_TUNABLEOP_FILENAME via ATen
    # TuningContext::SetFilename: with no '%d' token it inserts the device
    # ordinal before the final '.' — in this build WITHOUT a dash (verified
    # empirically 2026-12-30: base form tunableop.csv resolves to
    # tunableop0.csv, which does not exist -> TunableOp is a silent no-op;
    # the bench's _resolve() documents the same behavior). The CLI therefore
    # sets the '%d'-token form (tunableop-%d.csv -> tunableop-0.csv, the
    # retained CSV name), making the resolved name deterministic across
    # builds; the existence check below accepts any resolved spelling.
    def _resolve_tunableop_csv(base):
        # Return the on-disk CSV PyTorch will actually read for device 0, or None.
        stem, ext = os.path.splitext(base)
        for cand in (base, f"{stem}-0{ext}", f"{stem}0{ext}"):
            if os.path.exists(cand):
                return cand
        return None

    _top_mode = os.environ.get("FRAMEPACK_TUNABLEOP", "").strip().lower()
    if _top_mode not in ("0", "off", "false", "no"):
        _top_csv = _tunableop_csv_path()
        _top_tuning = 1 if _top_mode == "tune" else 0
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = str(_top_tuning)
        # '%d'-token form: ATen substitutes the device ordinal for the token,
        # so the resolved name is the retained tunableop-0.csv on every build
        # (base form is build-specific: tunableop0.csv here, tunableop-0.csv
        # on some upstreams — see NOTE above; empirically verified 2026-12-30).
        _tstem, _tdot, _text = _top_csv.rpartition(".")
        os.environ["PYTORCH_TUNABLEOP_FILENAME"] = (
            f"{_tstem}-%d.{_text}" if _tdot else _top_csv
        )
        if _top_tuning:
            os.makedirs(os.path.dirname(_top_csv), exist_ok=True)
            os.environ.setdefault("PYTORCH_TUNABLEOP_VERBOSE", "1")
            print(f"[tunableop] tuning mode: building/appending {_top_csv} (one-time per recipe)", flush=True)
        else:
            _top_resolved = _resolve_tunableop_csv(_top_csv)
            if _top_resolved:
                os.environ.setdefault("PYTORCH_TUNABLEOP_VERBOSE", "0")
                print(f"[tunableop] enabled (inference, retained CSV: {_top_resolved})", flush=True)
            else:
                # Explicitly requested but nothing retained: TunableOp stays idle
                # (enabled with an empty lookup table). Build one with =tune.
                os.environ.pop("PYTORCH_TUNABLEOP_ENABLED", None)
                print(f"[tunableop] no retained CSV at {_top_csv}; disabled "
                      "(run with FRAMEPACK_TUNABLEOP=tune to build one)", flush=True)

if TPU_AVAILABLE:
    # Use the pre-installed torch_tpu stack instead of building a CUDA venv.
    os.environ["FRAMEPACK_CLI_SKIP_VENV"] = "1"

TEST_MODE = "--test" in sys.argv
if TEST_MODE:
    # Test mode constructs random dummy model tensors; no model downloads.
    # Keep the normal venv bootstrap so the test runs in an env that has the
    # dependencies (diffusers/transformers/torch) installed.
    os.environ["FRAMEPACK_TPU_SKIP_PIP_INSTALL"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

TORCH_INDEX_URL = {
    "cuda": "https://download.pytorch.org/whl/cu128",
    "rocm": "https://download.pytorch.org/whl/rocm7.2",
    "cpu": "https://download.pytorch.org/whl/cpu",
    "xpu": "https://download.pytorch.org/whl/xpu",
}.get(BACKEND)

ATTENTION_CHOICES = ("auto", "sdpa", "xformers", "flash", "sage")

# pip package name -> import probe used to verify the kernel is importable in
# the interpreter FramePack will actually run in.
ATTENTION_PACKAGES = {
    "sage": ("sageattention==1.0.6", "from sageattention import sageattn"),
    "flash": ("flash-attn", "from flash_attn import flash_attn_func"),
    "xformers": ("xformers", "from xformers.ops import memory_efficient_attention"),
}


def _requested_attention_from_argv(argv):
    """Read --attention/--attention-backend before argparse runs."""
    for i, arg in enumerate(argv):
        if arg in ("--attention-backend", "--attention") and i + 1 < len(argv):
            return argv[i + 1].lower()
        for prefix in ("--attention-backend=", "--attention="):
            if arg.startswith(prefix):
                return arg.split("=", 1)[1].lower()
    return os.environ.get("FRAMEPACK_ATTENTION_BACKEND", "").lower() or None


def _attention_import_ok(python, probe):
    try:
        subprocess.run(
            [python, "-c", probe], check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120,
        )
        return True
    except Exception:
        return False


def _torch_cuda_index_url(python):
    """Return the PyTorch wheel index matching the running torch CUDA build."""
    try:
        cuda = subprocess.check_output(
            [python, "-c", "import torch; print(torch.version.cuda or '')"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None
    if not cuda:
        return None
    return f"https://download.pytorch.org/whl/cu{cuda.replace('.', '')}"


def _install_mslk_for_xformers():
    """xFormers 0.0.36+ needs mslk, which lives on the PyTorch CUDA index."""
    index = _torch_cuda_index_url(sys.executable)
    if not index:
        return False
    print(
        f"FramePack attention: installing 'mslk' required by xFormers from {index} ...",
        flush=True,
    )
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "--no-deps",
             "mslk", "--index-url", index],
            check=True,
        )
    except Exception as exc:
        print(
            f"FramePack attention: could not install 'mslk' ({exc}); "
            f"install it with: {sys.executable} -m pip install -U mslk "
            f"--index-url {index}",
            flush=True,
        )
        return False
    return True


def _ensure_requested_attention_backend():
    """Install an explicitly requested CUDA kernel into the runtime env.

    FramePack may run in its own bootstrap environment; packages installed in
    some other interpreter are not visible after the os.execv() relaunch. When
    the user explicitly asks for a kernel, install that package into the
    interpreter that will load FramePack so upstream auto-detection can find
    it. This never runs for 'auto'/'sdpa', in --test mode, or when
    FRAMEPACK_SKIP_ATTENTION_INSTALL=1 is set.
    """
    if BACKEND != "cuda":
        return
    requested = _requested_attention_from_argv(sys.argv)
    if requested not in ATTENTION_PACKAGES:
        return
    if TEST_MODE or os.environ.get("FRAMEPACK_SKIP_ATTENTION_INSTALL") == "1":
        return
    package, probe = ATTENTION_PACKAGES[requested]
    if _attention_import_ok(sys.executable, probe):
        return
    print(
        f"FramePack attention: installing optional '{package}' into "
        f"{sys.executable} ...",
        flush=True,
    )
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-deps", package],
            check=True,
        )
    except Exception as exc:
        print(
            f"FramePack attention: could not install '{package}' ({exc}); "
            f"install it manually with: {sys.executable} -m pip install {package}",
            flush=True,
        )
        return
    if not _attention_import_ok(sys.executable, probe) and requested == "xformers":
        # xformers.ops.memory_efficient_attention imports only when its mslk
        # runtime is present; plain PyPI does not provide it.
        _install_mslk_for_xformers()
    if _attention_import_ok(sys.executable, probe):
        print(f"FramePack attention: installed '{package}'.", flush=True)
    else:
        print(
            f"FramePack attention: '{package}' installed but still not "
            "importable; using PyTorch SDPA.",
            flush=True,
        )


def _torch_check_args(python):
    """Probe command that checks the selected torch build in `python`."""
    imports = "import torch, torchvision, diffusers, transformers; "
    if BACKEND == "cuda":
        probe = imports + "assert torch.version.cuda"
    elif BACKEND == "rocm":
        probe = imports + "assert getattr(torch.version, 'hip', None)"
    elif BACKEND == "xpu":
        probe = imports + "assert torch.xpu.is_available()"
    else:
        probe = imports
    return [python, "-c", probe]


def _ensure_torch_build(python):
    """Install a torch/torchvision build matching BACKEND when needed."""
    if BACKEND == "tpu":
        return
    try:
        subprocess.run(
            _torch_check_args(python), check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return
    except Exception:
        pass
    print(f"Installing {BACKEND} PyTorch build into {python} ...", flush=True)
    # No --no-deps: torch's matching CUDA runtime libraries must be installed
    # too, otherwise a previously installed (different) CUDA stack is left in
    # place and `import torch` fails on missing libcudart/libcublasLt.
    subprocess.run(
        [python, "-m", "pip", "install", "--force-reinstall",
         "torch", "torchvision", "--index-url", TORCH_INDEX_URL],
        check=True,
    )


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
            _torch_check_args(python),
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
                     "--extra-index-url", TORCH_INDEX_URL],
                    check=True,
                )
                _ensure_torch_build(python)
                # The torch reinstall can upgrade numpy past the pin in
                # requirements.txt (1.26.x), breaking compiled extensions
                # (scipy/diffusers: "numpy.dtype size changed"). Restore it.
                try:
                    subprocess.run(
                        [python, "-m", "pip", "install", "--quiet", "numpy==1.26.2"],
                        check=True,
                    )
                except Exception:
                    pass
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
        subprocess.run(
            _torch_check_args(sys.executable), check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _framepack_deps_present = True
    except Exception:
        _framepack_deps_present = False
    if not _framepack_deps_present:
        _framepack_venv_python = ensure_framepack_venv()
        if os.path.abspath(sys.executable) != os.path.abspath(_framepack_venv_python):
            os.environ.setdefault("FRAMEPACK_CLI_BOOTSTRAPPED", "1")
            try:
                if _runtime_shutdown:
                    _runtime_shutdown()  # finish the gzip member before execv
            except Exception:
                pass
            os.execv(_framepack_venv_python, [_framepack_venv_python] + sys.argv)

# Run in the final interpreter (after any venv relaunch) so an explicitly
# requested backend lands where FramePack's imports will see it.
_ensure_requested_attention_backend()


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
CHUNKED_ATTN_PATCH = os.path.join(SCRIPT_DIR, "framepack_chunked_attn_patch.diff")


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


def apply_chunked_attn_patch(source_root):
    """Apply the optional chunked-attention patch (idempotent).

    Enabled by FRAMEPACK_ATTENTION_CHUNKED (see _chunked_attn_wanted in the
    patch): 1/auto chunks only when full attention won't fit in free VRAM,
    force always chunks.
    """
    if not os.path.isfile(CHUNKED_ATTN_PATCH):
        raise RuntimeError(f"FramePack chunked attention patch not found: {CHUNKED_ATTN_PATCH}")
    marker = os.path.join(source_root, "diffusers_helper", "models", "hunyuan_video_packed.py")
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8", errors="replace") as handle:
            if "chunked_attn" in handle.read():
                return  # already patched
    check = subprocess.run(
        ["git", "apply", "--check", CHUNKED_ATTN_PATCH], cwd=source_root,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            "FramePack chunked attention patch does not apply to the cached source.\n"
            + check.stderr.strip()
        )
    print("Applying FramePack chunked attention patch ...", flush=True)
    subprocess.run(["git", "apply", CHUNKED_ATTN_PATCH], cwd=source_root, check=True)


SOURCE_ROOT = ensure_framepack_source()
if TPU_AVAILABLE:
    apply_tpu_patch(SOURCE_ROOT)
if os.environ.get("FRAMEPACK_ATTENTION_CHUNKED", "").strip().lower() not in ("", "0", "false", "off", "no"):
    apply_chunked_attn_patch(SOURCE_ROOT)
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

# Store Hugging Face downloads in the current folder.
HF_DOWNLOADS = os.path.join(INVOCATION_DIR, "hf_downloads")
os.makedirs(HF_DOWNLOADS, exist_ok=True)
os.environ.setdefault("HF_HOME", HF_DOWNLOADS)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_DOWNLOADS, "hub"))

import numpy as np
import torch
if os.environ.get("FRAMEPACK_DETERMINISM_WARN") == "1":
    torch.use_deterministic_algorithms(True, warn_only=True)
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
    _Float8Cfg = None

# --- fp8 shim: arch detection -------------------------------------------
# torch's _scaled_mm fp8 GEMM gate (aten/src/ATen/native/hip/
# ScaledBlasDeviceUtils.cpp, scaled_mm_arch_allowed) whitelists, on ROCm:
#   gfx942 (CDNA3/MI300), gfx1200+gfx1201 (RDNA4/Strix Point, ROCm>=6.3),
#   gfx950 (CDNA4/MI350, ROCm>=6.5), gfx1250 (ROCm>=7.14).
# RDNA3 (gfx1100/gfx1101/gfx1102/gfx1103 = 780M/Phoenix) has NO fp8 matrix
# instructions in silicon (AMD precision-support: RDNA3 matrix-core fp8 = unsupported),
# so fp8 GEMM is impossible there regardless of software. This shim detects the
# arch and only enables fp8 on hardware that actually has it.
def _detect_gpu_arch():
    """GPU arch string on ROCm (e.g. 'gfx1103', 'gfx1200'); '' if unknown."""
    try:
        import torch
        if torch.cuda.is_available():
            return str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "")
    except Exception:
        pass
    return ""

_FP8_ARCHS = frozenset({"gfx1200", "gfx1201", "gfx942", "gfx950", "gfx1250"})

def _fp8_gemm_capable():
    """True iff the current GPU arch has hardware fp8 matrix support."""
    return _detect_gpu_arch() in _FP8_ARCHS

def _resolve_quant_mode(quant_mode):
    """Resolve the transformer quantization mode, auto-enabling fp8 on capable GPUs.

    Explicit --quantization values always win. When unset, fp8 is chosen
    automatically on architectures with hardware fp8 matrix support (RDNA4
    gfx1200/gfx1201, CDNA3 gfx942, CDNA4 gfx950, gfx1250); elsewhere nf4.
    Env override: FRAMEPACK_FP8=1 forces fp8 (when capable), FRAMEPACK_FP8=0
    forces nf4 (disables auto-fp8).
    """
    if quant_mode is not None:
        return str(quant_mode).lower()
    force = os.environ.get("FRAMEPACK_FP8", "").strip().lower()
    arch = _detect_gpu_arch()
    if force == "1":
        if _fp8_gemm_capable():
            return "fp8"
        print(f"[fp8-shim] FRAMEPACK_FP8=1 but arch {arch or 'unknown'} has no fp8 "
              "matrix support; using nf4", flush=True)
        return "nf4"
    if force == "0":
        return "nf4"
    if _fp8_gemm_capable():
        print(f"[fp8-shim] arch {_detect_gpu_arch()} has hardware fp8 matrix support; "
              "using fp8 weight quantization (override: --quantization int4/nf4 or "
              "FRAMEPACK_FP8=0)", flush=True)
        return "fp8"
    return "nf4"


# --- Packed int4 (W4A16) linear ------------------------------------------------
# Fused Triton dequant-GEMM for int4 weight-only transformer linears
# (vendored bassrehab/triton-kernels kernel, MIT; see
# platform/benchmark/triton_w4a16.py). Weights are stored packed int32
# ([K//8, N], 8 nibbles per int32 along K) with per-group bf16 scales/zeros
# and dequantized in-register inside the GEMM, so packed weights can stay
# resident on the GPU (~6.5 GB for the full transformer) instead of being
# re-streamed as bf16 (host transpose cache) or unpacked int8 storage
# (torchao Intx) on every forward. Selected with --quantization int4packed.
_W4A16_MOD = None


def _load_w4a16_module():
    global _W4A16_MOD
    if _W4A16_MOD is not None:
        return _W4A16_MOD
    import importlib.util
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(repo_root, "platform", "benchmark", "triton_w4a16.py")
    if not os.path.isfile(path):
        raise RuntimeError(f"Packed-int4 Triton kernel not found at {path}")
    spec = importlib.util.spec_from_file_location("triton_w4a16", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules.setdefault("triton_w4a16", mod)
    _W4A16_MOD = mod
    return mod


class _PackedW4A16Fn(torch.autograd.Function):
    """Opaque boundary for torch.compile: dynamo/inductor trace around this
    call instead of into the Triton kernel module (which it cannot import)."""

    @staticmethod
    def forward(ctx, x, qweight, scales, zeros, group_size):
        return _load_w4a16_module().w4a16_gemm(x, qweight, scales, zeros, group_size)

    @staticmethod
    def backward(ctx, grad_out):
        return None, None, None, None, None


class PackedInt4Linear(torch.nn.Module):
    """nn.Linear replacement: y = x @ dequant(qweight) + bias, dequant fused
    into the Triton GEMM (weights cross memory at 4 bits). Buffers (not
    parameters) hold the packed weights so DynamicSwap-style parameter
    swapping does not apply; forward() re-homes buffers to the activation
    device if a preservation/offload pass moved them to CPU."""

    def __init__(self, in_features, out_features, bias=True, group_size=128):
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(f"PackedInt4Linear requires in_features % group_size == 0, got {in_features} % {group_size}")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.zeros(in_features // 8, out_features, dtype=torch.int32))
        self.register_buffer("scales", torch.ones(in_features // group_size, out_features, dtype=torch.bfloat16))
        self.register_buffer("zeros", torch.full((in_features // group_size, out_features), 8.0, dtype=torch.bfloat16))
        self.bias = torch.nn.Parameter(torch.zeros(out_features)) if bias else None

    @classmethod
    def from_linear(cls, lin, group_size=128):
        w4 = _load_w4a16_module()
        packed, scales, zeros = w4.quantize_weight_int4_grouped(
            lin.weight.detach().t().contiguous(), group_size=group_size, symmetric=True)
        dev = lin.weight.device
        new = cls(lin.in_features, lin.out_features, bias=lin.bias is not None, group_size=group_size)
        new.qweight = packed.to(dev)
        new.scales = scales.to(dev)
        new.zeros = zeros.to(dev)
        if lin.bias is not None:
            new.bias = torch.nn.Parameter(lin.bias.detach().clone())
        return new

    def forward(self, x):
        if self.qweight.device != x.device:
            self.qweight = self.qweight.to(x.device)
            self.scales = self.scales.to(x.device)
            self.zeros = self.zeros.to(x.device)
        in_dtype = x.dtype
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        y = _PackedW4A16Fn.apply(x2, self.qweight, self.scales, self.zeros, self.group_size)
        y = y.view(*shape[:-1], self.out_features)
        if self.bias is not None:
            y = y + self.bias.to(dtype=y.dtype)
        return y.to(in_dtype)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, group={self.group_size}, bias={self.bias is not None}"


def _replace_linears_with_packed(model, from_weights=False, group_size=128):
    """Replace every nn.Linear in model with PackedInt4Linear. With
    from_weights=True the packed buffers are populated from the existing
    (bf16) weights; otherwise empty (meta) buffers for cache loading."""
    replacements = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                replacements.append((parent, name, child))
    for parent, name, child in replacements:
        if from_weights:
            new = PackedInt4Linear.from_linear(child, group_size=group_size)
        else:
            new = PackedInt4Linear(child.in_features, child.out_features,
                                   bias=child.bias is not None, group_size=group_size)
            new = new.to(child.weight.device if child.weight is not None else "cpu")
        setattr(parent, name, new)
    return model


def _uninstall_packed_swap(model):
    """Undo DynamicSwapInstaller wrapping on PackedInt4Linear modules so
    their buffers are not re-copied host->GPU on every attribute access."""
    for m in model.modules():
        if isinstance(m, PackedInt4Linear):
            try:
                DynamicSwapInstaller._uninstall_module(m)
            except Exception:
                pass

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
if BACKEND == "cpu":
    # diffusers_helper.memory calls torch.cuda.current_device() at import time.
    # With a CPU-only torch build that raises; stub it so `gpu` becomes cpu.
    _orig_current_device = torch.cuda.current_device
    torch.cuda.current_device = lambda: 0
    try:
        from diffusers_helper.memory import cpu, gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation, offload_model_from_device_for_memory_preservation, fake_diffusers_current_device, DynamicSwapInstaller, unload_complete_models, load_model_as_complete
        gpu = cpu
    finally:
        torch.cuda.current_device = _orig_current_device
elif BACKEND == "xpu":
    # Without oneDNN verbose logging, sampling consistently stalls after the
    # first step at a queue sync in this runtime; verbose exec logging
    # serializes primitive completion and lets it progress. Empirical
    # workaround for the XPU smoke test (override with ONEDNN_VERBOSE=0).
    os.environ.setdefault("ONEDNN_VERBOSE", "1")

    # Fused SDPA fails on this Gen9 iGPU (oneDNN ZE_RESULT_ERROR_INVALID_GROUP_
    # SIZE_DIMENSION in fp16, hang in fp32). Replace it with a plain-torch
    # matmul + softmax version with the same signature (verified against the
    # fp32 reference on XPU: max abs error ~1e-3 in fp16).
    import math as _math
    import torch.nn.functional as _F

    def _sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        scale = scale if scale is not None else 1.0 / _math.sqrt(query.size(-1))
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

    _F.scaled_dot_product_attention = _sdpa_math

    # oneDNN's Conv3d hangs/aborts on this iGPU at the VAE's 128->128 causal
    # convolutions (544x704). Implement HunyuanVideoCausalConv3d via Conv2d
    # temporal decomposition, which runs correctly on XPU. This only applies
    # to XPU tensors in the generic stride/dilation/groups=1 case.
    try:
        from diffusers.models.autoencoders.autoencoder_kl_hunyuan_video import HunyuanVideoCausalConv3d as _CausalConv3d
        _causal_orig_forward = _CausalConv3d.forward

        def _causal_conv3d_forward(self, hidden_states):
            if hidden_states.device.type != "xpu":
                return _causal_orig_forward(self, hidden_states)
            conv = self.conv
            if conv.groups != 1 or conv.stride != (1, 1, 1) or conv.dilation != (1, 1, 1):
                return _causal_orig_forward(self, hidden_states)
            padded = _F.pad(hidden_states, self.time_causal_padding, mode=self.pad_mode)
            B, C, T, H, W = padded.shape
            kt, kh, kw = conv.kernel_size
            tout = T - kt + 1
            if tout <= 0:
                return _causal_orig_forward(self, hidden_states)
            pad2d = (conv.padding[1], conv.padding[2])
            if hidden_states.shape[2] == 1 and self.pad_mode == "replicate":
                # Every temporal tap sees the same replicated frame.
                inp = padded[:, :, 0, :, :]
                y = _F.conv2d(inp, conv.weight.sum(dim=2), bias=conv.bias, padding=pad2d)
                return y.unsqueeze(2)
            out = None
            for k in range(kt):
                inp = padded[:, :, k:k + tout, :, :].permute(0, 2, 1, 3, 4).reshape(B * tout, C, H, W)
                # oneDNN's direct conv kernel hangs/aborts on this iGPU for
                # large frame batches (batch 9 at 512ch/130x130 never returns;
                # batch 1 and 5 are fine). Chunk frames to <=4 per call.
                chunks = []
                for _s in range(0, B * tout, 4):
                    chunks.append(_F.conv2d(
                        inp[_s:_s + 4], conv.weight[:, :, k],
                        bias=conv.bias if k == 0 else None, padding=pad2d))
                y = torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
                y = y.reshape(B, tout, y.shape[1], y.shape[2], y.shape[3]).permute(0, 2, 1, 3, 4)
                out = y if out is None else out + y
            return out

        _CausalConv3d.forward = _causal_conv3d_forward
        print("FramePack XPU: causal Conv3d via Conv2d patch active", flush=True)
    except Exception as _patch_exc:
        print(f"FramePack XPU: causal Conv3d patch failed ({_patch_exc})", flush=True)

    # diffusers_helper.memory is CUDA-only (torch.cuda.* at import and in its
    # helpers). Import it with the same stub as CPU, then point `gpu` at the
    # Intel XPU and route the memory helpers through torch.xpu.
    _orig_current_device = torch.cuda.current_device
    torch.cuda.current_device = lambda: 0
    try:
        import diffusers_helper.memory as _dh_memory
    finally:
        torch.cuda.current_device = _orig_current_device
    cpu = _dh_memory.cpu
    gpu = torch.device("xpu:0")

    def get_cuda_free_memory_gb(device=None):
        device = device or gpu
        stats = torch.xpu.memory_stats(device)
        active = stats.get("active_bytes.all.current", 0)
        reserved = stats.get("reserved_bytes.all.current", 0)
        total = torch.xpu.get_device_properties(device).total_memory
        free = total - torch.xpu.memory_reserved(device) + (reserved - active)
        return max(free, 0) / (1024 ** 3)

    def move_model_to_device_with_memory_preservation(model, target_device, preserved_memory_gb=0):
        for m in model.modules():
            if get_cuda_free_memory_gb(target_device) <= preserved_memory_gb:
                torch.xpu.empty_cache()
                return
            if hasattr(m, "weight"):
                m.to(device=target_device)
        model.to(device=target_device)
        torch.xpu.empty_cache()

    def offload_model_from_device_for_memory_preservation(model, target_device, preserved_memory_gb=0):
        for m in model.modules():
            if get_cuda_free_memory_gb(target_device) >= preserved_memory_gb:
                torch.xpu.empty_cache()
                return
            if hasattr(m, "weight"):
                m.to(device=cpu)
        model.to(device=cpu)
        torch.xpu.empty_cache()

    fake_diffusers_current_device = _dh_memory.fake_diffusers_current_device
    DynamicSwapInstaller = _dh_memory.DynamicSwapInstaller
    unload_complete_models = _dh_memory.unload_complete_models
    load_model_as_complete = _dh_memory.load_model_as_complete
else:
    from diffusers_helper.memory import cpu, gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation, offload_model_from_device_for_memory_preservation, fake_diffusers_current_device, DynamicSwapInstaller, unload_complete_models, load_model_as_complete
from transformers import SiglipImageProcessor, SiglipVisionModel

# DynamicSwap GPU-copy cache (ROCm/CUDA, opt-in): upstream hacked_get_attr
# copies every parameter host->GPU on EVERY access and discards the copy.
# Cache the moved tensor per module instead (weights are frozen at
# inference, so a cached copy stays valid); caches are cleared at the
# existing offload/unload points in run_generation. Microbench
# (platform/benchmark/bench_dynamic_swap.py) measured only ~2% at the production
# GEMM shape for ~2x peak GPU memory of the accessed weights, so this is
# OFF by default; enable with FRAMEPACK_DYNAMIC_SWAP_CACHE=1.
_DYNAMIC_SWAP_CACHE = (
    os.environ.get("FRAMEPACK_DYNAMIC_SWAP_CACHE", "0") == "1"
    and BACKEND != "cpu"
)


def _clear_dynamic_swap_caches(*models):
    try:
        _wt_cache_clear()
    except Exception:
        pass
    for _m in models:
        if _m is None:
            continue
        try:
            for _sub in _m.modules():
                _cache = _sub.__dict__.get("_ds_cache")
                if _cache:
                    _cache.clear()
        except Exception:
            pass


if _DYNAMIC_SWAP_CACHE:
    def _ds_install_module_cached(module, **kwargs):
        original_class = module.__class__
        module.__dict__['forge_backup_original_class'] = original_class

        def hacked_get_attr(self, name: str):
            cache = self.__dict__.setdefault('_ds_cache', {})
            if name in cache:
                moved = cache[name]
                _params = self.__dict__.get('_parameters', {})
                if name in _params and _params[name] is not None \
                        and _params[name].__class__ is torch.nn.Parameter:
                    return torch.nn.Parameter(moved, requires_grad=_params[name].requires_grad)
                return moved
            if '_parameters' in self.__dict__:
                _parameters = self.__dict__['_parameters']
                if name in _parameters:
                    p = _parameters[name]
                    if p is None:
                        return None
                    moved = p.to(**kwargs)
                    cache[name] = moved
                    if p.__class__ is torch.nn.Parameter:
                        return torch.nn.Parameter(moved, requires_grad=p.requires_grad)
                    return moved
            if '_buffers' in self.__dict__:
                _buffers = self.__dict__['_buffers']
                if name in _buffers:
                    moved = _buffers[name].to(**kwargs)
                    cache[name] = moved
                    return moved
            return super(original_class, self).__getattr__(name)

        module.__class__ = type('DynamicSwap_' + original_class.__name__, (original_class,), {
            '__getattr__': hacked_get_attr,
        })
        return

    DynamicSwapInstaller._install_module = staticmethod(_ds_install_module_cached)
    print("FramePack DynamicSwap: GPU-copy cache enabled", flush=True)


# Transposed-weight Linear forward (ROCm/CUDA): F.linear's TN GEMM at the
# production shape (17226x3072 @ 3072x3072 bf16) measures ~65ms, while
# torch.mm(x, w.t().contiguous()) measures ~52ms cached / ~58ms with the
# transpose materialized per call (platform/benchmark/bench_gemm_shapes.py); the
# transposed-view form is no faster, so the win is the contiguous NN
# layout kernel selection. Per-call transpose retains nothing between
# calls. Disable with FRAMEPACK_LINEAR_TRANSPOSE=0.
_LINEAR_TRANSPOSE = (
    os.environ.get("FRAMEPACK_LINEAR_TRANSPOSE", "1") == "1"
    and BACKEND != "cpu"
)
_transpose_cls_cache = {}
# Optional retained transposed-weight cache (MiB budget, 0 = per-call
# transpose like the default). Cached form measured ~51.5ms vs ~58-61ms
# per-call at the square production shape; retention costs GPU memory
# (budgeted LRU, cleared at the dynamic-swap offload points).
_WT_CACHE_MB = int(os.environ.get("FRAMEPACK_LINEAR_TRANSPOSE_CACHE_MB", "0") or 0)
_wt_cache = {}
_wt_cache_bytes = [0]
# Optional HOST-side cache of dequantized, pre-transposed square weights
# (MiB budget, default 0 = off). Avoids the per-call GPU dequantize + transpose
# copy (~7-11 ms x ~293 calls/step): each forward copies the already-transposed
# bf16 weight CPU->GPU (18.9 MB at ~25 GB/s = 0.76 ms measured) instead. Costs
# host RAM only (~5.5 GiB for all square weights), no GPU memory (unlike the
# GPU cache above, which slowed steps 38% via memory pressure). Persists across
# sections; never cleared at offload points.
_WT_HOST_CACHE_MB = int(os.environ.get("FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB", "0") or 0)
_wt_host_cache = {}
_wt_host_bytes = [0]


def _wt_cache_clear():
    _wt_cache.clear()
    _wt_cache_bytes[0] = 0


def _install_linear_transpose(model):
    if not _LINEAR_TRANSPOSE:
        return
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        # Per-call transpose only wins for square GEMMs at production
        # shapes (17226x3072@3072x3072: ~58-61ms vs ~65ms). Non-square
        # MLP GEMMs are SLOWER transposed per-call (up 394 vs 276ms,
        # down 308 vs 254ms; platform/benchmark/bench_gemm_shapes.py follow-up
        # measurements), so leave them on the original forward.
        if module.in_features != module.out_features:
            continue
        orig = module.__class__
        if getattr(orig, "_ft_forward", None) is not None and orig.__dict__.get("_ft_forward") is not None:
            continue
        cls = _transpose_cls_cache.get(orig)
        if cls is None:
            def _ft_forward(self, x):
                key = id(self)
                wt = _wt_cache.get(key) if _WT_CACHE_MB > 0 else None
                if wt is not None:
                    _wt_cache[key] = _wt_cache.pop(key)
                elif _WT_HOST_CACHE_MB > 0:
                    _wh = _wt_host_cache.get(key)
                    if _wh is not None and _wh.dtype == x.dtype:
                        wt = _wh.to(device=x.device)
                if wt is None:
                    w = self.weight
                    try:
                        wbf = w.dequantize()
                    except Exception:
                        wbf = w
                    if wbf.dtype != x.dtype:
                        wbf = wbf.to(x.dtype)
                    wt = wbf.t().contiguous()
                    if _WT_CACHE_MB > 0:
                        _nbytes = wt.numel() * wt.element_size()
                        _budget = _WT_CACHE_MB * 1024 * 1024
                        if _nbytes <= _budget:
                            while _wt_cache and _wt_cache_bytes[0] + _nbytes > _budget:
                                _old_key, _old_wt = next(iter(_wt_cache.items()))
                                del _wt_cache[_old_key]
                                _wt_cache_bytes[0] -= _old_wt.numel() * _old_wt.element_size()
                            _wt_cache[key] = wt
                            _wt_cache_bytes[0] += _nbytes
                    if _WT_HOST_CACHE_MB > 0 and key not in _wt_host_cache:
                        _nbytes = wt.numel() * wt.element_size()
                        if _wt_host_bytes[0] + _nbytes <= _WT_HOST_CACHE_MB * 1024 * 1024:
                            try:
                                _wt_host_cache[key] = wt.detach().to("cpu")
                                _wt_host_bytes[0] += _nbytes
                            except Exception:
                                pass
                y = torch.matmul(x, wt)
                if self.bias is not None:
                    y = y + self.bias
                return y

            _ft_forward._ft = True
            cls = type("TransposedLinear_" + orig.__name__, (orig,), {"forward": _ft_forward, "_ft_forward": _ft_forward})
            _transpose_cls_cache[orig] = cls
        module.__class__ = cls
from diffusers_helper.clip_vision import hf_clip_vision_encode
from diffusers_helper.bucket_tools import find_nearest_bucket

if TEST_MODE:
    # Test mode uses random weights but keeps real model shapes/dtypes and real
    # encode/decode/attention paths so GPU failures reproduce.
    pass


def configure_attention_backend(requested):
    """Select one of FramePack's optional CUDA attention kernels.

    Upstream auto-detects SageAttention, FlashAttention and xFormers at import
    time and prefers them in that order. Keep that as the default, but let the
    CLI force a backend (or plain PyTorch SDPA) without editing upstream code.
    CUDA-only for optional kernels; ROCm can still force safe PyTorch SDPA math.
    """
    requested = (requested or "auto").lower()
    if BACKEND != "cuda":
        if requested not in ("auto", "sdpa"):
            print(
                f"Attention backend '{requested}' is only supported on CUDA; "
                f"keeping the existing {BACKEND} attention path.",
                flush=True,
            )
            return
        if ROCM_AVAILABLE:
            # Math SDPA materializes the full (seq x seq) attention matrix and
            # OOMs at FramePack sequence lengths (~17k tokens). Use the
            # memory-efficient (AOTriton) backend, which bounds memory; math
            # stays enabled as a fallback for unsupported shapes.
            # Experimental (FlyDSL JIT) AOTriton kernels are DISABLED by
            # default: on gfx1103 they deterministically compute garbage
            # for masked seq=5120/head_dim=512 shapes (meanabs 65 vs
            # correct 0.80; 100% NaN downstream in tiled VAE decode).
            # Root cause (2026-12-12): no BLOCK_DMODEL=512 kernel exists
            # on gfx11, and torch ignored attn_fwd errors, returning
            # uninitialized output. Now patched (gfx11 guard + error
            # checks): exp=1 D>256 raises cleanly, D<=256 correct.
            # NOTE: with experimental=0 the dispatcher never selects
            # mem-efficient for tested shapes (profiler: MATH kernels
            # only; explicit EFFICIENT_ATTENTION forcing reports "No
            # available kernel"), so exp=0 "correctness" is math
            # fallback, not prebuilt AOT kernels running.
            # Set TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 to opt in.
            try:
                os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(True)
                print("FramePack attention: PyTorch SDPA mem-efficient+AOTriton (ROCm)", flush=True)
            except Exception:
                pass
            # AOTriton SDPA can fail its internal workspace allocation in the
            # long-lived sampling process (fragmented allocator state). Fall
            # back to chunked math SDPA for long sequences, which bounds the
            # scores allocation per chunk and avoids AOTriton entirely.
            try:
                import torch.nn.functional as _F

                _orig_sdpa = _F.scaled_dot_product_attention

                # Optional SDPA route debugging (off by default; debug runs
                # only). FRAMEPACK_SDPA_DEBUG=1 logs every call's shape and
                # the route taken (orig/math-forced/manual) plus output
                # NaN/maxabs stats. FRAMEPACK_SDPA_DEBUG_REF=1 additionally
                # recomputes a MATH reference on the FIRST call per shape
                # for orig-routed calls (the AOTriton/mem-efficient path)
                # and logs maxerr vs that reference, pinpointing the first
                # garbage-producing shape. Use with
                # FRAMEPACK_SDPA_MASKED_MATH=0 to exercise AOTriton on
                # masked/causal/small shapes. Debug logging syncs the GPU
                # per logged call; never enable during a real generation.
                _sdpa_debug = os.environ.get("FRAMEPACK_SDPA_DEBUG", "0") == "1"
                _sdpa_debug_ref = os.environ.get("FRAMEPACK_SDPA_DEBUG_REF", "0") == "1"
                _sdpa_seen_shapes = set()
                _sdpa_call_count = [0]

                def _sdpa_dbg(route, query, key, value, args, kwargs, out):
                    if not _sdpa_debug:
                        return out
                    _sdpa_call_count[0] += 1
                    _mask = kwargs.get("attn_mask", args[0] if len(args) > 0 else None)
                    _causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                    _key = (
                        tuple(query.shape), tuple(key.shape), tuple(value.shape),
                        str(query.dtype), _mask is not None, bool(_causal),
                    )
                    _first = _key not in _sdpa_seen_shapes
                    _sdpa_seen_shapes.add(_key)
                    try:
                        _o = out.float()
                        _nan = int(torch.isnan(_o).sum().item())
                        _maxabs = float(_o.abs().max().item()) if _o.numel() else 0.0
                    except Exception:
                        _nan, _maxabs = -1, -1.0
                    _msg = (
                        f"[sdpa-debug #{_sdpa_call_count[0]}] route={route} "
                        f"q={tuple(query.shape)} k={tuple(key.shape)} "
                        f"dtype={query.dtype} mask={_mask is not None} "
                        f"causal={bool(_causal)} first={_first} nan={_nan} maxabs={_maxabs:.4g}"
                    )
                    if _sdpa_debug_ref and route == "orig" and _first:
                        try:
                            from torch.nn.attention import SDPBackend as _B2
                            from torch.nn.attention import sdpa_kernel as _sk2

                            with _sk2([_B2.MATH]):
                                _ref = _orig_sdpa(query, key, value, *args, **kwargs)
                            _msg += f" referr_max={float((out.float() - _ref.float()).abs().max().item()):.4g}"
                        except Exception as _e:
                            _msg += f" referr=EXC:{_e}"
                    print(_msg, flush=True)
                    return out

                def _sdpa_dbg_pre(route, query, key, value, args, kwargs):
                    # Log before dispatch so a call that RAISES (e.g. the
                    # loud AOTriton error) is still attributable to a shape.
                    if not _sdpa_debug:
                        return
                    _mask = kwargs.get("attn_mask", args[0] if len(args) > 0 else None)
                    _causal = kwargs.get("is_causal", args[2] if len(args) > 2 else False)
                    print(
                        f"[sdpa-debug-pre] route={route} q={tuple(query.shape)} "
                        f"k={tuple(key.shape)} dtype={query.dtype} "
                        f"mask={_mask is not None} causal={bool(_causal)}",
                        flush=True,
                    )

                def _chunked_sdpa(query, key, value, *args, **kwargs):
                    if os.environ.get("FRAMEPACK_CHUNKED_SDPA", "1") == "0":
                        _sdpa_dbg_pre("orig", query, key, value, args, kwargs)
                        return _sdpa_dbg("orig", query, key, value, args, kwargs, _orig_sdpa(query, key, value, *args, **kwargs))
                    # Masked/causal attention must NOT go through the
                    # mem-efficient (AOTriton) backend on this ROCm build:
                    # its first call per shape returns garbage (observed:
                    # meanabs 65 vs correct 0.80, and 100% NaN through the
                    # VAE decoder mid-block attention), which the tiled VAE
                    # decode then spreads into pure-black 64px tiles after
                    # the uint8 cast in the mp4 writer. Force the math
                    # backend for masked calls (and small unmasked ones,
                    # where math scores are cheap). Disable with
                    # FRAMEPACK_SDPA_MASKED_MATH=0.
                    _attn_mask = kwargs.get("attn_mask")
                    _is_causal = kwargs.get("is_causal", False)
                    if os.environ.get("FRAMEPACK_SDPA_MASKED_MATH", "1") != "0" and query.is_cuda and (
                        _attn_mask is not None or _is_causal or query.shape[-2] <= 2048
                    ):
                        _scale = kwargs.get("scale") or (1.0 / (query.shape[-1] ** 0.5))
                        _heads_ok = query.shape[-3] == key.shape[-3]
                        if (
                            _attn_mask is not None
                            and _attn_mask.is_floating_point()
                            and not _is_causal
                            and _heads_ok
                            and not kwargs.get("dropout_p", 0)
                            and query.shape[-2] > 8192
                        ):
                            # Long masked attention (e.g. untiled VAE):
                            # query-chunked masked math, bounded memory.
                            _outs = []
                            for _s in range(0, query.shape[-2], 512):
                                _qc = query[..., _s : _s + 512, :]
                                _scores = torch.matmul(_qc, key.transpose(-1, -2)).float() * _scale
                                if _attn_mask.dim() == 2:
                                    _m = _attn_mask[_s : _s + 512, :]
                                elif _attn_mask.dim() == 3:
                                    _m = _attn_mask[:, _s : _s + 512, :]
                                else:
                                    _m = _attn_mask[..., _s : _s + 512, :]
                                _scores = _scores + _m.float()
                                _attn = torch.softmax(_scores, dim=-1).to(query.dtype)
                                _outs.append(torch.matmul(_attn, value))
                            return _sdpa_dbg("manual-long-masked", query, key, value, args, kwargs, torch.cat(_outs, dim=-2))
                        try:
                            from torch.nn.attention import SDPBackend as _SDPBackend
                            from torch.nn.attention import sdpa_kernel as _sdpa_kernel

                            with _sdpa_kernel([_SDPBackend.MATH]):
                                _out = _orig_sdpa(query, key, value, *args, **kwargs)
                            return _sdpa_dbg("math-forced", query, key, value, args, kwargs, _out)
                        except Exception:
                            _sdpa_dbg_pre("orig", query, key, value, args, kwargs)
                            return _sdpa_dbg("orig", query, key, value, args, kwargs, _orig_sdpa(query, key, value, *args, **kwargs))
                    if (
                        _attn_mask is not None
                        or _is_causal
                        or not query.is_cuda
                        or query.shape[-2] <= 2048
                    ):
                        _sdpa_dbg_pre("orig", query, key, value, args, kwargs)
                        return _sdpa_dbg("orig", query, key, value, args, kwargs, _orig_sdpa(query, key, value, *args, **kwargs))
                    if os.environ.get("FRAMEPACK_FLASH_LONGSEQ", "0") == "1":
                        # Long unmasked attention via the dispatcher (fused
                        # flash/efficient kernels) instead of manual chunked
                        # math: measured ~6-8x faster at S4096/H24/D128
                        # (flash 25.8ms vs manual-1024 203ms). Masked/causal
                        # and D>256 shapes still take the safe routes above.
                        # Pipeline q/k/v arrive as transposed (non-contiguous)
                        # views; the fused kernel is ~5x slower on those strides
                        # (S17962 H24 D128: 3065 ms strided vs 581 ms contiguous,
                        # bit-identical output), so make them contiguous first.
                        _sdpa_dbg_pre("flash-longseq", query, key, value, args, kwargs)
                        return _sdpa_dbg("flash-longseq", query, key, value, args, kwargs, _orig_sdpa(query.contiguous(), key.contiguous(), value.contiguous(), *args, **kwargs))
                    scale = kwargs.get("scale", 1.0 / (query.shape[-1] ** 0.5))
                    outs = []
                    for _s in range(0, query.shape[-2], 512):
                        _qc = query[..., _s : _s + 512, :]
                        _scores = torch.matmul(_qc, key.transpose(-1, -2)).float() * scale
                        _attn = torch.softmax(_scores, dim=-1).to(query.dtype)
                        outs.append(torch.matmul(_attn, value))
                    return _sdpa_dbg("manual-chunked", query, key, value, args, kwargs, torch.cat(outs, dim=-2))

                _F.scaled_dot_product_attention = _chunked_sdpa
                print("FramePack attention: chunked SDPA for long sequences (ROCm)", flush=True)
            except Exception:
                pass
            # rocSOLVER fatbin kernels (used by torch.linalg.solve via LU)
            # fail fatbin registration for gfx1103 under the container HIP
            # runtime and segfault inside libamdhip64 during sgetrf; this
            # torch build also lacks LAPACK, so CPU torch.linalg.solve is
            # unavailable too. UniPC only solves tiny (<=3x3) systems, so
            # route small CUDA solves to a pure-Python Gauss-Jordan solver
            # (computed in float64, cast back to the promoted dtype).
            # Disable with FRAMEPACK_SOLVE_CPU=0. Never falls back to the
            # GPU solver for small systems (that path segfaults).
            try:
                _orig_solve = torch.linalg.solve

                def _tiny_solve(A, B):
                    result_dtype = torch.promote_types(A.dtype, B.dtype)
                    vec_form = B.dim() == A.dim() - 1
                    n, k = A.shape[-1], (1 if vec_form else B.shape[-1])
                    a_list = A.detach().double().cpu().tolist()
                    b_list = B.detach().double().cpu().tolist()
                    lead = A.shape[:-2]

                    # Normalize to a list of matrices / rhs-matrices.
                    def _collect(x, inner_dims):
                        if inner_dims == 0:
                            return [x]
                        out = []
                        for sub in x:
                            out.extend(_collect(sub, inner_dims - 1))
                        return out

                    mats = _collect(a_list, len(lead))
                    rhs = _collect(b_list, len(lead))
                    sols = []
                    for mat, rhs_mat in zip(mats, rhs):
                        if vec_form:
                            rhs_mat = [[v] for v in rhs_mat]
                        aug = [list(map(float, mat[i])) + list(map(float, rhs_mat[i])) for i in range(n)]
                        for col in range(n):
                            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
                            if abs(aug[piv][col]) < 1e-300:
                                raise torch.linalg.LinAlgError("Singular matrix")
                            aug[col], aug[piv] = aug[piv], aug[col]
                            pv = aug[col][col]
                            aug[col] = [v / pv for v in aug[col]]
                            for r in range(n):
                                if r != col and aug[r][col] != 0.0:
                                    factor = aug[r][col]
                                    aug[r] = [rv - factor * cv for rv, cv in zip(aug[r], aug[col])]
                        sol = [row[n:] for row in aug]
                        sols.append([row[0] for row in sol] if vec_form else sol)

                    def _unflatten(items, dims):
                        if not dims:
                            return items[0]
                        step = 1
                        for d in dims[1:]:
                            step *= d
                        return [_unflatten(items[i * step:(i + 1) * step], dims[1:]) for i in range(dims[0])]

                    out = torch.tensor(_unflatten(sols, lead), dtype=result_dtype, device=A.device)
                    return out

                def _solve_with_cpu_fallback(A, B, *args, **kwargs):
                    if os.environ.get("FRAMEPACK_SOLVE_CPU", "1") == "0":
                        return _orig_solve(A, B, *args, **kwargs)
                    if (
                        isinstance(A, torch.Tensor)
                        and isinstance(B, torch.Tensor)
                        and A.is_cuda
                        and A.dim() >= 2
                        and A.shape[-1] <= 16
                        and A.shape[-2] <= 16
                        and A.numel() <= 4096
                    ):
                        return _tiny_solve(A, B)
                    return _orig_solve(A, B, *args, **kwargs)

                torch.linalg.solve = _solve_with_cpu_fallback
                print("FramePack: tiny linalg.solve via CPU Gauss-Jordan (ROCm rocSOLVER workaround)", flush=True)
            except Exception:
                pass
            # MIOpen's heuristic conv3d solver for large VAE decoder shapes
            # (e.g. 256ch, 17x256x256, fp16) runs at ~30 GFLOPS (139 s for a
            # single conv) because the no-workspace fallback is a direct
            # kernel; benchmark/NORMAL find modes time out trying candidates.
            # Decompose 3x3x3-style conv3d into per-temporal-tap conv2d calls
            # (MIOpen 2D solvers run at TFLOPS here; mathematically identical,
            # only summation order differs). Measured: 139 s -> 0.7 s.
            # Gated to CUDA, groups=1, dilation=1, temporal stride=1, Cin>=64.
            # Disable with FRAMEPACK_CONV3D_DECOMPOSE=0.
            try:
                import torch.nn.functional as _F3

                _orig_conv3d = _F3.conv3d

                def _triple(v):
                    return (v, v, v) if isinstance(v, int) else tuple(v)

                def _conv3d_decomp(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
                    if (
                        os.environ.get("FRAMEPACK_CONV3D_DECOMPOSE", "1") == "0"
                        or not isinstance(input, torch.Tensor)
                        or not input.is_cuda
                        or weight.dim() != 5
                        or groups != 1
                        or _triple(dilation) != (1, 1, 1)
                        or _triple(stride)[0] != 1
                        or weight.shape[1] < 64
                    ):
                        return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
                    pt, ph, pw = _triple(padding)
                    st = _triple(stride)
                    x = input
                    if pt or ph or pw:
                        x = _F3.pad(x, (pw, pw, ph, ph, pt, pt))
                    kd = weight.shape[2]
                    t_out = x.shape[2] - kd + 1
                    n, cin, _, h, wdt = x.shape
                    cout = weight.shape[0]
                    acc = None
                    for k in range(kd):
                        xs = x[:, :, k:k + t_out].permute(0, 2, 1, 3, 4).reshape(n * t_out, cin, h, wdt)
                        o2 = _F3.conv2d(xs, weight[:, :, k], bias=None, stride=st[1:], padding=0)
                        o5 = o2.reshape(n, t_out, cout, o2.shape[2], o2.shape[3]).permute(0, 2, 1, 3, 4)
                        acc = o5 if acc is None else acc + o5
                    if bias is not None:
                        acc = acc + bias.view(1, -1, 1, 1, 1)
                    return acc.contiguous()

                _F3.conv3d = _conv3d_decomp
                print("FramePack: conv3d via temporal-tap conv2d decomposition (ROCm MIOpen workaround)", flush=True)
            except Exception:
                pass
        return

    import diffusers_helper.models.hunyuan_video_packed as hv

    devices = {
        "sage": getattr(hv, "sageattn", None) is not None,
        "flash": getattr(hv, "flash_attn_func", None) is not None,
        "xformers": getattr(hv, "xformers_attn_func", None) is not None,
    }

    def describe():
        return ", ".join(name for name, available in devices.items() if available) or "PyTorch SDPA"

    if requested == "auto":
        print(f"FramePack attention: auto ({describe()})", flush=True)
        return

    if requested == "sdpa":
        hv.sageattn = None
        hv.sageattn_varlen = None
        hv.flash_attn_func = None
        hv.flash_attn_varlen_func = None
        hv.xformers_attn_func = None
        print("FramePack attention: PyTorch SDPA (forced)", flush=True)
        return

    if not devices.get(requested, False):
        package = ATTENTION_PACKAGES.get(requested, (requested,))[0]
        print(
            f"FramePack attention: {requested} requested but not installed; "
            f"using auto fallback ({describe()}).\n"
            f"  Install it into FramePack's environment with: "
            f"{sys.executable} -m pip install {package}",
            flush=True,
        )
        return

    if requested == "xformers":
        hv.sageattn = None
        hv.sageattn_varlen = None
        hv.flash_attn_func = None
        hv.flash_attn_varlen_func = None
    elif requested == "flash":
        hv.sageattn = None
        hv.sageattn_varlen = None
    # SageAttention is already first in upstream's dispatch order.

    print(f"FramePack attention: {requested} (forced)", flush=True)


def _enable_compile_hot():
    """FRAMEPACK_COMPILE_HOT=1: compile only the three hot elementwise leaves
    (rope, RMSNorm, AdaLN) with inductor, instead of the whole model forward.

    Measured at seq=17226/H=24/C=128 bf16 (microbench): rope 42.3->3.4 ms
    (~4.7 s/step over 120 calls), RMSNorm 29.9->3.4 ms (~3.2 s/step over 120
    big calls), AdaLN ~10.6->6.6 ms (~0.5 s/step). The whole-model
    torch.compile was net 0% (fragmented graphs / recompile guards); the
    leaf functions have no graph breaks and fuse into single Triton kernels.
    Outputs differ from eager by <=1 ULP in a small fraction of elements.
    Default off.
    """
    if os.environ.get("FRAMEPACK_COMPILE_HOT", "0") != "1" or BACKEND == "cpu":
        return
    try:
        try:
            import triton  # noqa: F401
        except Exception:
            for _cand in (os.path.join(INVOCATION_DIR, "triton-rocm"), "/work/triton-rocm"):
                if os.path.isdir(os.path.join(_cand, "triton")) and _cand not in sys.path:
                    sys.path.insert(0, _cand)
                    # Inductor compiles in subprocess workers that only inherit
                    # the environment, not runtime sys.path edits.
                    _pp = os.environ.get("PYTHONPATH", "")
                    if _cand not in _pp.split(os.pathsep):
                        os.environ["PYTHONPATH"] = (
                            _cand + (os.pathsep + _pp if _pp else ""))
            import triton  # noqa: F401
        # Some import earlier in the process already called the @functools.cache
        # helpers while triton was not yet importable; clear the cached False.
        try:
            from torch.utils import _triton as _tut
            for _n in ("has_triton_package", "get_triton_version"):
                _f = getattr(_tut, _n, None)
                if _f is not None and hasattr(_f, "cache_clear"):
                    _f.cache_clear()
        except Exception:
            pass
        import torch._dynamo.config as _dc
        _dc.suppress_errors = True
        for _attr in ("cache_size_limit", "recompile_limit"):
            if hasattr(_dc, _attr):
                setattr(_dc, _attr, 64)
        if hasattr(_dc, "accumulated_cache_size_limit"):
            _dc.accumulated_cache_size_limit = 512
        import diffusers_helper.models.hunyuan_video_packed as _hv
        from diffusers.models.normalization import RMSNorm as _RMSNorm

        _hv.apply_rotary_emb_transposed = torch.compile(
            _hv.apply_rotary_emb_transposed, backend="inductor")

        def _rms_pure(hidden_states, weight, eps):
            input_dtype = hidden_states.dtype
            variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + eps)
            if weight is None:
                return hidden_states.to(input_dtype)
            return hidden_states.to(input_dtype) * weight.to(input_dtype)

        _rms_compiled = torch.compile(_rms_pure, backend="inductor")

        def _rms_forward(self, hidden_states):
            w = self.weight
            if w is None:
                input_dtype = hidden_states.dtype
                variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
                return (hidden_states * torch.rsqrt(variance + self.eps)).to(input_dtype)
            return _rms_compiled(hidden_states, w, self.eps)

        _RMSNorm.forward = _rms_forward
        for _cls in (_hv.AdaLayerNormZero, _hv.AdaLayerNormZeroSingle):
            _cls.forward = torch.compile(_cls.forward, backend="inductor")
        print("FramePack compile-hot: rope + RMSNorm + AdaLN compiled (inductor)", flush=True)
    except Exception as _e:
        print(f"FramePack compile-hot disabled ({type(_e).__name__}: {_e})", flush=True)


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

    out_h, out_w = frames.shape[1], frames.shape[2]
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        # PyAV bundles its own FFmpeg libraries; use it when the CLI is absent.
        try:
            import av
        except ImportError:
            raise RuntimeError("ffmpeg is required to save videos with this torchvision version")
        pad_h, pad_w = out_h + (out_h % 2), out_w + (out_w % 2)
        if (pad_h, pad_w) != (out_h, out_w):
            frames = np.pad(frames, ((0, 0), (0, pad_h - out_h), (0, pad_w - out_w), (0, 0)))
        container = av.open(output_filename, mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = pad_w
        stream.height = pad_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf))}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        return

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


@contextmanager
def _memory_efficient_attention_on_older_gpus():
    """Avoid the O(n^2) SDPA fallback on GPUs without bf16 flash support.

    FramePack's attention kernels call `F.scaled_dot_product_attention` with
    bfloat16 tensors. On pre-Ampere GPUs (e.g. T4) PyTorch has no efficient
    bf16 kernel and falls back to materializing the full attention matrix.
    Running that call in fp16 through the memory-efficient kernel keeps VRAM
    usage bounded; newer GPUs keep their native flash/cudnn kernels.
    """
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 0)):
        yield
        return

    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    original_sdpa = F.scaled_dot_product_attention

    def sdpa(query, key, value, *args, **kwargs):
        if query.is_cuda and query.dtype == torch.bfloat16:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                result = original_sdpa(query.half(), key.half(), value.half(), *args, **kwargs)
            return result.to(torch.bfloat16)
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
        mod.to("cpu")  # quantize on CPU first (see load_models)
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


EXECUTION_LOG = (
    os.environ.get("FRAMEPACK_EXECUTION_LOG")
    or (_runtime_log_path() if _runtime_log_path else None)
    or os.path.join(INVOCATION_DIR, "framepack-execution.log")
)
FORCE_VAE_CPU = False


def memory_summary():
    parts = []
    try:
        import psutil
        vm = psutil.virtual_memory()
        parts.append(f"RAM {vm.used / (1024 ** 3):.1f}/{vm.total / (1024 ** 3):.1f}GB")
        sm = psutil.swap_memory()
        parts.append(f"SWAP {sm.used / (1024 ** 3):.1f}/{sm.total / (1024 ** 3):.1f}GB")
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
        if _runtime_event:
            _runtime_event("event", message)
            return
    except Exception:
        pass
    try:
        if str(EXECUTION_LOG).endswith(".gz"):
            return
        os.makedirs(os.path.dirname(EXECUTION_LOG), exist_ok=True)
        with open(EXECUTION_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{datetime.datetime.now().isoformat()} {message} [{memory_summary()}]\n")
    except Exception:
        pass


def repeated_gpu_crashes(threshold=2):
    try:
        if str(EXECUTION_LOG).endswith(".gz"):
            import gzip
            handle = gzip.open(EXECUTION_LOG, "rt", encoding="utf-8", errors="replace")
        else:
            handle = open(EXECUTION_LOG, encoding="utf-8")
        with handle:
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
    try:
        if _runtime_stage:
            _runtime_stage(_STATUS_STAGE)
    except Exception:
        pass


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
    is_tty = bool(getattr(sys.stderr, "isatty", lambda: False)())
    while not _STATUS_STOP.is_set():
        try:
            if is_tty:
                cpu = psutil.cpu_percent(interval=None)
                vm = psutil.virtual_memory()
                mem_used_gb = vm.used / (1024 ** 3)
                mem_total_gb = vm.total / (1024 ** 3)
                sm = psutil.swap_memory()
                swap_used_gb = sm.used / (1024 ** 3)
                swap_total_gb = sm.total / (1024 ** 3)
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
                line = (
                    f"\r\033[2K[STATUS] stage={_STATUS_STAGE} | CPU {cpu:5.1f}% | "
                    f"RAM {mem_used_gb:.1f}/{mem_total_gb:.1f}GB | "
                    f"SWAP {swap_used_gb:.1f}/{swap_total_gb:.1f}GB | GPU {gpu_str}"
                )
                sys.stderr.write(line)
                sys.stderr.flush()
        except Exception:
            pass
        _STATUS_STOP.wait(interval)
    try:
        if is_tty:
            sys.stderr.write("\r\033[2K")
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


def _load_dummy_framepack_models(quant_mode=None):
    """Construct FramePack models with random weights but REAL shapes/dtypes/paths.

    This matches the real run (configs, tokenizer/processor, VAE encode/decode,
    CLIP vision encode, transformer forward, attention backend, device placement)
    and differs only by using random initialized weights (no checkpoint download).
    """
    global free_mem_gb, high_vram
    global text_encoder, text_encoder_2, tokenizer, tokenizer_2, vae
    global feature_extractor, image_encoder, transformer

    def _randomize(module):
        with torch.no_grad():
            for parameter in module.parameters():
                if parameter.is_floating_point() or parameter.is_complex():
                    torch.nn.init.normal_(parameter, mean=0.0, std=0.02)
                else:
                    parameter.zero_()
        return module

    set_status_stage("Loading models")
    log_execution("STAGE: Loading models (test mode: real shapes/dtypes, random weights)")
    if gpu.type == "cuda":
        free_mem_gb = get_cuda_free_memory_gb(gpu)
    else:
        try:
            import psutil
            free_mem_gb = psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            free_mem_gb = 0
    high_vram = BACKEND != "cpu" and free_mem_gb > 60
    print(f"Free VRAM {free_mem_gb} GB")
    print(f"High-VRAM Mode: {high_vram}")

    dtype = INFERENCE_DTYPE or torch.float16
    transformer_dtype = INFERENCE_DTYPE or torch.bfloat16

    # The real-shape model set is ~20B params (~40 GB in fp16, far more while
    # constructed in fp32). Low-memory hosts keep the architecture and all
    # cross-model dimensions but use fewer layers/smaller MLPs.
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        available_gb = 0.0
    lightweight = BACKEND == "cpu" or available_gb < 64
    if lightweight:
        print(f"Low-memory host ({available_gb:.1f} GB available); using compact dummy models.", flush=True)

    # Real configs/shapes from the actual FramePack/HunyuanVideo models.
    # Use local cached configs when available; no pretrained weights are loaded.
    from transformers import LlamaConfig, CLIPTextConfig, SiglipVisionConfig, AutoConfig
    from diffusers import AutoencoderKLHunyuanVideo as _VAE

    def _cfg(model_id, subfolder=None, cls=None):
        # Prefer local cache/offline.
        try:
            if cls is not None:
                return cls.from_pretrained(model_id, subfolder=subfolder, local_files_only=True)
            return AutoConfig.from_pretrained(model_id, subfolder=subfolder, local_files_only=True)
        except Exception:
            if cls is not None:
                return cls.from_pretrained(model_id, subfolder=subfolder)
            return AutoConfig.from_pretrained(model_id, subfolder=subfolder)

    try:
        llama_cfg = _cfg("hunyuanvideo-community/HunyuanVideo", "text_encoder", LlamaConfig)
    except Exception:
        # Same architecture as the real HunyuanVideo text encoder.
        llama_cfg = LlamaConfig(
            vocab_size=128320, hidden_size=4096, intermediate_size=14336,
            num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
            max_position_embeddings=8192)
    if lightweight:
        llama_cfg.num_hidden_layers = 2
        llama_cfg.intermediate_size = 11008
    text_encoder = LlamaModel(llama_cfg).cpu()
    _randomize(text_encoder)

    try:
        clip_cfg = _cfg("hunyuanvideo-community/HunyuanVideo", "text_encoder_2", CLIPTextConfig)
    except Exception:
        # Fallback: real HunyuanVideo CLIP-L/long config shape.
        clip_cfg = CLIPTextConfig(
            hidden_size=768, intermediate_size=3072, num_attention_heads=12,
            num_hidden_layers=12, projection_dim=768, vocab_size=49408,
            max_position_embeddings=77)
    if lightweight:
        clip_cfg.num_hidden_layers = 1
    text_encoder_2 = CLIPTextModel(clip_cfg).cpu()
    _randomize(text_encoder_2)

    # Tokenizers: real if cached, else dummy with matching shapes.
    try:
        tokenizer = LlamaTokenizerFast.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="tokenizer", local_files_only=True)
    except Exception:
        from transformers.tokenization_utils_base import BatchEncoding
        class _DummyLlamaTokenizer:
            def __call__(self, texts, padding=None, max_length=None, truncation=None, return_tensors=None, return_attention_mask=None, **kwargs):
                batch = len(texts); length = int(max_length or 256)
                return BatchEncoding({"input_ids": torch.zeros((batch,length),dtype=torch.long), "attention_mask": torch.ones((batch,length),dtype=torch.long)})
        tokenizer = _DummyLlamaTokenizer()
    try:
        tokenizer_2 = CLIPTokenizer.from_pretrained("hunyuanvideo-community/HunyuanVideo", subfolder="tokenizer_2", local_files_only=True)
    except Exception:
        from transformers.tokenization_utils_base import BatchEncoding
        class _DummyCLIPTokenizer:
            def __call__(self, texts, padding=None, max_length=None, truncation=None, return_tensors=None, **kwargs):
                batch = len(texts); length = int(max_length or 77)
                return BatchEncoding({"input_ids": torch.zeros((batch,length),dtype=torch.long), "attention_mask": torch.ones((batch,length),dtype=torch.long)})
        tokenizer_2 = _DummyCLIPTokenizer()

    # On XPU the full-size VAE decoder through the Conv2d decomposition takes
    # hours (thousands of ~1-2 s oneDNN primitives). Shrink its channels/layers
    # for the XPU smoke test; latent_channels stays 16 so tensor shapes match.
    if BACKEND == "xpu":
        _vae_channels, _vae_layers = (64, 128, 256, 256), 1
    else:
        _vae_channels, _vae_layers = (128, 256, 512, 512), 2

    def _shrink_vae_cfg(cfg):
        cfg = dict(cfg)
        cfg["block_out_channels"] = list(_vae_channels)
        cfg["layers_per_block"] = _vae_layers
        return cfg

    try:
        vae_cfg = _VAE.load_config("hunyuanvideo-community/HunyuanVideo", subfolder="vae", local_files_only=True)
        vae = _VAE.from_config(_shrink_vae_cfg(vae_cfg) if BACKEND == "xpu" else vae_cfg).cpu()
    except Exception:
        try:
            vae_cfg = _VAE.load_config("hunyuanvideo-community/HunyuanVideo", subfolder="vae")
            vae = _VAE.from_config(_shrink_vae_cfg(vae_cfg) if BACKEND == "xpu" else vae_cfg).cpu()
        except Exception:
            # Fallback matches HunyuanVideo VAE shape.
            vae = _VAE(
                in_channels=3, out_channels=3, latent_channels=16,
                block_out_channels=_vae_channels, layers_per_block=_vae_layers,
                scaling_factor=0.476986, spatial_compression_ratio=8,
                temporal_compression_ratio=4,
            ).cpu()
    vae = vae.to(dtype=dtype)
    _randomize(vae)

    # CLIP vision (flux_redux_bfl) - real shape config.
    try:
        feature_extractor = SiglipImageProcessor.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="feature_extractor", local_files_only=True)
    except Exception:
        try:
            feature_extractor = SiglipImageProcessor.from_pretrained("lllyasviel/flux_redux_bfl", subfolder="feature_extractor")
        except Exception:
            feature_extractor = SiglipImageProcessor(size={"height": 384, "width": 384}, crop_size={"height": 384, "width": 384})
    try:
        siglip_cfg = _cfg("lllyasviel/flux_redux_bfl", "image_encoder", SiglipVisionConfig)
    except Exception:
        # Real flux_redux_bfl / siglip-so400m-patch14-384 shape.
        siglip_cfg = SiglipVisionConfig(hidden_size=1152, intermediate_size=4304, num_hidden_layers=27,
            num_attention_heads=16, image_size=384, patch_size=14, num_channels=3)
    if lightweight:
        siglip_cfg.num_hidden_layers = 1
    image_encoder = SiglipVisionModel(siglip_cfg).cpu()
    _randomize(image_encoder)

    # Real transformer config from local cache (exact FramePack model shape).
    if lightweight:
        transformer = HunyuanVideoTransformer3DModelPacked(
            num_attention_heads=1, attention_head_dim=128,
            num_layers=1, num_single_layers=1, num_refiner_layers=1,
            text_embed_dim=llama_cfg.hidden_size,
            pooled_projection_dim=clip_cfg.projection_dim,
            rope_axes_dim=(16, 56, 56), has_image_proj=True,
            image_proj_dim=siglip_cfg.hidden_size, has_clean_x_embedder=True,
        ).cpu()
    else:
        try:
            tcfg = HunyuanVideoTransformer3DModelPacked.load_config("lllyasviel/FramePackI2V_HY", local_files_only=True)
            transformer = HunyuanVideoTransformer3DModelPacked.from_config(tcfg).cpu()
        except Exception:
            transformer = HunyuanVideoTransformer3DModelPacked(
                in_channels=16, out_channels=16, num_attention_heads=24, attention_head_dim=128,
                num_layers=20, num_single_layers=40, num_refiner_layers=2, mlp_ratio=4.0,
                patch_size=2, patch_size_t=1, qk_norm="rms_norm", guidance_embeds=True,
                text_embed_dim=4096, pooled_projection_dim=768, rope_theta=256.0,
                rope_axes_dim=(16,56,56), has_image_proj=True, image_proj_dim=1152,
                has_clean_x_embedder=True,
            ).cpu()
    transformer.to(dtype=transformer_dtype)
    _randomize(transformer)

    vae.eval()
    text_encoder.eval()
    text_encoder_2.eval()
    image_encoder.eval()
    transformer.eval()

    if not high_vram and BACKEND != "cpu" and os.environ.get("FRAMEPACK_VAE_TILING", "1") != "0":
        vae.enable_slicing()
        vae.enable_tiling()

    transformer.high_quality_fp32_output_for_inference = False
    print("transformer.high_quality_fp32_output_for_inference = False")

    transformer.to(dtype=transformer_dtype)
    vae.to(dtype=dtype)
    image_encoder.to(dtype=dtype)
    text_encoder.to(dtype=dtype)
    text_encoder_2.to(dtype=dtype)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    image_encoder.requires_grad_(False)
    transformer.requires_grad_(False)

    if not high_vram and BACKEND != "cpu":
        # Same as real path for low-vram GPU execution.
        DynamicSwapInstaller.install_model(transformer, device=gpu)
        _install_linear_transpose(transformer)
        DynamicSwapInstaller.install_model(text_encoder, device=gpu)
        _keep_output_capture_on_swapped_model(text_encoder)
    else:
        # High-VRAM or CPU: keep models in place (real path moves selectively).
        pass


def load_models(quant_mode=None):
    global free_mem_gb, high_vram
    global text_encoder, text_encoder_2, tokenizer, tokenizer_2, vae
    global feature_extractor, image_encoder, transformer

    quant_mode = _resolve_quant_mode(quant_mode)

    if quant_mode == "fp8" and not TORCHAO_AVAILABLE:
        raise RuntimeError(
            "fp8 quantization requested (auto-detected or --quantization fp8) but "
            "torchao is not installed. On fp8-capable GPUs (RDNA4/Strix Point, "
            "CDNA3+) install torchao to enable fp8 weight quantization, or use "
            "--quantization int4/nf4."
        )

    if TEST_MODE:
        _load_dummy_framepack_models(quant_mode)
        return

    set_status_stage("Loading models")
    log_execution("STAGE: Loading models")
    if gpu.type == "cuda":
        free_mem_gb = get_cuda_free_memory_gb(gpu)
    else:
        # CPU mode: report system RAM and keep low-vram/offload behavior off.
        try:
            import psutil
            free_mem_gb = psutil.virtual_memory().available / (1024 ** 3)
        except Exception:
            free_mem_gb = 0
    high_vram = BACKEND != "cpu" and free_mem_gb > 60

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
        if ((TORCHAO_AVAILABLE or quant_mode == "int4packed") and quant_mode != "none")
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

    if os.environ.get("FRAMEPACK_QUANT_CACHE_ONLY") == "1" and _quant_cache_file is not None and os.path.isfile(_quant_cache_file):
        # Low-RAM hosts (e.g. the 31 GiB RTX 3060 box): the full bf16
        # transformer (~26 GiB) alone would not fit alongside the text
        # encoder, so build the module skeleton on the meta device and let
        # the mmap'd quantized cache load below populate every tensor.
        print("FRAMEPACK_QUANT_CACHE_ONLY=1: skipping full bf16 transformer load; using quantized cache skeleton", flush=True)
        _tcfg = HunyuanVideoTransformer3DModelPacked.load_config("lllyasviel/FramePackI2V_HY")
        with torch.device("meta"):
            transformer = HunyuanVideoTransformer3DModelPacked.from_config(_tcfg)
        if quant_mode == "int4packed":
            _replace_linears_with_packed(transformer)
    else:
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

    if not high_vram and BACKEND != "cpu" and os.environ.get("FRAMEPACK_VAE_TILING", "1") != "0":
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
    if quant_mode == "int4packed" and not _quant_cache_hit:
        # Packed-int4 path (Triton W4A16): convert linears in place from the
        # resident bf16 weights; no torchao handler / partial checkpoint.
        transformer.to("cpu")
        set_status_stage("Quantizing transformer (packed int4)")
        log_execution("STAGE: Quantizing transformer (packed int4)")
        print("Converting transformer linears to packed int4 (Triton W4A16) on CPU ...", flush=True)
        _replace_linears_with_packed(transformer, from_weights=True)
        print("Packed int4 conversion done.", flush=True)
        if _quant_cache_file is not None:
            try:
                _tmp_cache = _quant_cache_file + ".tmp"
                torch.save(transformer.state_dict(), _tmp_cache)
                os.replace(_tmp_cache, _quant_cache_file)
                print("Quantized transformer cache saved.", flush=True)
            except Exception as e:
                print(f"Warning: could not save quantized transformer cache: {e}", flush=True)
    elif TORCHAO_AVAILABLE and not _quant_cache_hit and quant_mode != "none":
        # Quantize on CPU first: the transformer weights are host-resident at
        # this point, and torchao weight-only quantization on the accelerator
        # (notably XPU) is slow/fragile. Placement on the GPU happens later
        # via DynamicSwap / .to(gpu).
        transformer.to("cpu")
        set_status_stage("Quantizing transformer")
        log_execution("STAGE: Quantizing transformer")
        print(f"Quantizing transformer to {quant_mode} (weight-only) on CPU ...", flush=True)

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
            if mode == "int4packed":
                raise RuntimeError("int4packed is handled by PackedInt4Linear conversion, not a torchao config")
            if mode == "int8":
                return _Int8Cfg()
            if mode == "int4":
                return _IntxCfg(weight_dtype=torch.int4)
            if mode == "int3":
                return _IntxCfg(weight_dtype=torch.int3)
            if mode == "fp8":
                # fp8 shim: weight-only float8 (E4M3) quantization. On RDNA4/
                # CDNA3+ this halves weight storage vs bf16; whether the GEMM
                # itself runs in fp8 (vs dequant-to-bf16) depends on the
                # torchao/ROCm build -- verify on-target with bench_fp8_gemm.py.
                if _Float8Cfg is None:
                    raise RuntimeError(
                        "fp8 quantization requested but torchao Float8WeightOnlyConfig "
                        "is not available (torchao missing?). Install torchao or use "
                        "--quantization int4/nf4."
                    )
                return _Float8Cfg()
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
        if quant_mode == "int4packed":
            # Packed modules are small enough to stay resident; exclude them
            # from per-access DynamicSwap copying and place them on the GPU.
            _uninstall_packed_swap(transformer)
            for _m in transformer.modules():
                if isinstance(_m, PackedInt4Linear):
                    _m.to(gpu)
            print("PackedInt4Linear modules excluded from DynamicSwap (resident on GPU).", flush=True)
        _install_linear_transpose(transformer)
        DynamicSwapInstaller.install_model(text_encoder, device=gpu)
        _keep_output_capture_on_swapped_model(text_encoder)
        # Do not force text_encoder_2 / image_encoder / vae onto the GPU here:
        # in low-VRAM mode they are loaded on demand with load_model_as_complete
        # and released with unload_complete_models, and an up-front .to(gpu)
        # OOMs on machines with very little free VRAM (e.g. a shared GPU).
    else:
        text_encoder.to(gpu)
        text_encoder_2.to(gpu)
        image_encoder.to(gpu)
        vae.to(gpu)
        transformer.to(gpu)


def _start_memstats_sampler():
    """Env-gated (FRAMEPACK_MEMSTATS_LOG=1) periodic allocator sampler.

    Prints cumulative allocated/freed bytes, current/peak allocated and
    reserved bytes, segment and block counts from
    torch.cuda.memory_stats every FRAMEPACK_MEMSTATS_INTERVAL seconds
    (default 10). On a wedge (poisoned context spin), the last printed
    snapshot before the hang is the allocation state at failure; the
    daemon thread dies with the process when the trial kills it.
    Note: memory_stats exposes cumulative *bytes* and current block
    counts, not cumulative allocation/deallocation counts.
    """
    if os.environ.get("FRAMEPACK_MEMSTATS_LOG") != "1" or BACKEND == "cpu":
        return None
    import threading
    import time as _time

    _interval = float(os.environ.get("FRAMEPACK_MEMSTATS_INTERVAL", "10"))
    _stop = threading.Event()

    def _run():
        # Snapshot immediately (t=0), then every interval: a wedge in
        # the first seconds (the pres8 trial wedged at ~11 s during
        # text encoding with zero snapshots) must still leave an
        # allocation record.
        while True:
            try:
                _s = torch.cuda.memory_stats(gpu)
                print(
                    "[memstats] "
                    f"t={_time.strftime('%H:%M:%S')} "
                    f"allocated={_s.get('allocated_bytes.all.current', 0)} "
                    f"peak={_s.get('allocated_bytes.all.peak', 0)} "
                    f"reserved={_s.get('reserved_bytes.all.current', 0)} "
                    f"cum_alloc_bytes={_s.get('allocated_bytes.all.allocated', 0)} "
                    f"cum_freed_bytes={_s.get('allocated_bytes.all.freed', 0)} "
                    # NOTE: block.* and num_allocs/num_frees keys are
                    # ABSENT on this ROCm build (probed 2026-12-15);
                    # -1 = absent, distinct from a real 0. Segment
                    # counters read 0 under expandable_segments (the
                    # CLI default) even with live allocations - also
                    # probed; use reserved/allocated bytes there.
                    f"segments={_s.get('segment.all.current', -1)} "
                    f"blocks={_s.get('block.all.current', -1)}",
                    flush=True,
                )
            except Exception:
                pass
            if _stop.wait(_interval):
                break

    _thread = threading.Thread(target=_run, daemon=True)
    _thread.start()
    return _stop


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
    _start_memstats_sampler()
    global vae, text_encoder, text_encoder_2, image_encoder
    vae_force_cpu = FORCE_VAE_CPU
    # VAE decoding prefers GPU; the CUDA-OOM handler below falls back to CPU.
    # FRAMEPACK_VAE_CPU=1 forces CPU decode (slower, but avoids GPU conv
    # allocation failures in the decoder on unified-memory APUs).
    vae_decode_on_cpu = os.environ.get("FRAMEPACK_VAE_CPU") == "1"
    # FRAMEPACK_VAE_RESIDENT=1: keep the VAE (~492MiB fp16) on GPU
    # between sections instead of unload-after-decode + reload-next-
    # section (two bulk moves/section). Default off; tiling unchanged.
    _vae_resident = os.environ.get("FRAMEPACK_VAE_RESIDENT", "0") == "1"
    _vae_kept_on_gpu = False
    if _vae_resident:
        print("[vae-resident] FRAMEPACK_VAE_RESIDENT=1: VAE stays on GPU between sections", flush=True)
    if vae_force_cpu:
        print("Repeated GPU crashes detected in execution log; forcing VAE to CPU.", flush=True)
    total_latent_sections = (total_second_length * 30) / (latent_window_size * 4)
    total_latent_sections = int(max(round(total_latent_sections), 1))

    dynamic_swap = not high_vram
    # End-of-run HSA hang mitigation (see learnings/OPTIMIZATIONS.md, bug
    # "end-of-run HSA copy hang"): the intermittent libhsa-runtime64 busy-spin
    # hangs the process in the finally-block unload_complete_models ->
    # Module.to(cpu) copies after the mp4 is saved. At successful completion the
    # process is about to exit and the driver reclaims all GPU memory on process
    # teardown, so that exit-time unload is redundant work; skip it by default
    # (FRAMEPACK_EOR_SKIP_UNLOAD=0 restores the old behavior). On exceptions
    # _gen_ok stays False and the cleanup still runs (needed for the OOM retry
    # loop in main()).
    _gen_ok = False
    _eor_skip_unload = os.environ.get("FRAMEPACK_EOR_SKIP_UNLOAD", "1") == "1"
    try:
        if dynamic_swap:
            # Filter None: some encoders are optional and an OOM here must not
            # mask the original error with AttributeError (exposed by the
            # FRAMEPACK_DYNAMIC_SWAP_CACHE=1 OOM, 2026-12-23).
            unload_complete_models(
                *[m for m in (text_encoder, text_encoder_2, image_encoder, vae, transformer) if m is not None]
            )

        rnd = torch.Generator("cpu").manual_seed(seed)
        num_frames = latent_window_size * 4 - 3
        latent_paddings = list(reversed(range(total_latent_sections)))
        if total_latent_sections > 4:
            latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]

        _ckpt_state = {}
        _completed_sections = 0

        # Allocation-order logging for reload-ordering experiments (see
        # learnings/GFX1103.md fragmentation notes): enable with
        # FRAMEPACK_ALLOC_ORDER_LOG=1 to trace the sequence of GPU
        # materializations (encoders freed, conds to GPU, history
        # restore, transformer load) so load-order variants can be
        # compared in logs and matched against step-0 outcomes.
        _alloc_seq = [0]

        def _alloc_order(event, tensor=None):
            if os.environ.get("FRAMEPACK_ALLOC_ORDER_LOG", "0") in ("0", ""):
                return
            _alloc_seq[0] += 1
            _detail = ""
            if isinstance(tensor, torch.Tensor):
                _detail = (
                    f" shape={tuple(tensor.shape)} dtype={tensor.dtype}"
                    f" device={tensor.device} numel={tensor.numel()}"
                )
            _line = f"ALLOC_ORDER #{_alloc_seq[0]} {event}{_detail}"
            print(f"[alloc-order] {_line}", flush=True)
            try:
                log_execution(_line)
            except Exception:
                pass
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
            # On very low-VRAM machines, nudging the first swapped weight onto
            # the GPU can OOM; the DynamicSwap loader already moves layers on
            # demand, so this hint is best-effort.
            try:
                fake_diffusers_current_device(text_encoder, gpu)
            except (torch.OutOfMemoryError, RuntimeError):
                torch.cuda.empty_cache()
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

        # Free text/image encoders (no longer needed) so unified-memory APUs
        # have RAM/GTT headroom for sampling allocations. VAE is kept for decode.
        if dynamic_swap:
            try:
                unload_complete_models(text_encoder, text_encoder_2, image_encoder)
                _clear_dynamic_swap_caches(text_encoder, text_encoder_2, image_encoder)
            except Exception:
                pass
            globals()["text_encoder"] = None
            globals()["text_encoder_2"] = None
            globals()["image_encoder"] = None
            text_encoder = text_encoder_2 = image_encoder = None
            import gc as _gc

            _gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _alloc_order("encoders_freed")

        # Release cached allocator segments between transformer blocks:
        # DynamicSwap's per-access weight copies fragment the caching
        # allocator over a long sampling run until GEMM/SDPA workspace
        # allocations start failing (observed on gfx1103/APU).
        # FRAMEPACK_EMPTY_CACHE=0 disables the per-block hooks entirely
        # (post-fix A/B gate; default keeps today's behavior).
        if (
            dynamic_swap
            and BACKEND != "cpu"
            and os.environ.get("FRAMEPACK_EMPTY_CACHE", "1") != "0"
        ):
            try:
                def _empty_cache_hook(_mod, _args, _out):
                    if torch.cuda.is_available():
                        if os.environ.get("FRAMEPACK_EMPTY_CACHE_MODE") == "release":
                            try:
                                torch.cuda.memory._release_cached_blocks()
                            except Exception:
                                torch.cuda.empty_cache()
                        else:
                            torch.cuda.empty_cache()

                for _blk in list(getattr(transformer, "transformer_blocks", [])) + list(
                    getattr(transformer, "single_transformer_blocks", [])
                ):
                    _blk.register_forward_hook(_empty_cache_hook)
            except Exception:
                pass

        # Dtype + device (checkpoint-resumed tensors are loaded on CPU).
        # Allocation order matters near the GTT cap: these conds are
        # long-lived but small, while the transformer load that follows
        # needs large segments. Experiment: largest-first (transformer
        # load before this block) vs current order; compare outcomes
        # with FRAMEPACK_ALLOC_ORDER_LOG=1 traces (see GFX1103.md).
        # FRAMEPACK_LOAD_ORDER=transformer_first defers this block until
        # after the per-section transformer preservation load.
        _conds_on_gpu = [False]

        def _move_conds_to_gpu():
            nonlocal llama_vec, llama_vec_n, clip_l_pooler, clip_l_pooler_n
            nonlocal llama_attention_mask, llama_attention_mask_n
            nonlocal image_encoder_last_hidden_state
            _alloc_order("conds_to_gpu_begin")
            llama_vec = llama_vec.to(device=gpu, dtype=transformer.dtype)
            _alloc_order("llama_vec_to_gpu", llama_vec)
            llama_vec_n = llama_vec_n.to(device=gpu, dtype=transformer.dtype)
            _alloc_order("llama_vec_n_to_gpu", llama_vec_n)
            clip_l_pooler = clip_l_pooler.to(device=gpu, dtype=transformer.dtype)
            _alloc_order("clip_l_pooler_to_gpu", clip_l_pooler)
            clip_l_pooler_n = clip_l_pooler_n.to(device=gpu, dtype=transformer.dtype)
            _alloc_order("clip_l_pooler_n_to_gpu", clip_l_pooler_n)
            llama_attention_mask = llama_attention_mask.to(device=gpu)
            _alloc_order("llama_attention_mask_to_gpu", llama_attention_mask)
            llama_attention_mask_n = llama_attention_mask_n.to(device=gpu)
            _alloc_order("llama_attention_mask_n_to_gpu", llama_attention_mask_n)
            image_encoder_last_hidden_state = image_encoder_last_hidden_state.to(device=gpu, dtype=transformer.dtype)
            _alloc_order("image_encoder_last_hidden_state_to_gpu", image_encoder_last_hidden_state)
            _alloc_order("conds_to_gpu_end")
            _conds_on_gpu[0] = True

        if os.environ.get("FRAMEPACK_LOAD_ORDER") == "transformer_first":
            _alloc_order("conds_deferred_until_after_transformer_load")
        else:
            _move_conds_to_gpu()

        set_status_stage("Sampling")
        log_execution("STAGE: Sampling")
        # Sampling
        print("Start sampling ...")
        rnd = torch.Generator("cpu").manual_seed(seed)
        num_frames = latent_window_size * 4 - 3

        latent_paddings = list(reversed(range(total_latent_sections)))
        if total_latent_sections > 4:
            latent_paddings = [3] + [2] * (total_latent_sections - 3) + [1, 0]

        history_latents = torch.zeros(size=(1, 16, 1 + 2 + 16, height // 8, width // 8), dtype=torch.float32).cpu()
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
                    history_latents = _gen_ckpt["history_latents"]
                    history_pixels = _gen_ckpt["history_pixels"]
                    total_generated_latent_frames = int(_gen_ckpt.get("total_generated_latent_frames", 0))
                    _alloc_order("history_restored", history_latents)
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
            _alloc_order("clean_latents_pre_to_gpu", clean_latents_pre)
            clean_latents_post, clean_latents_2x, clean_latents_4x = history_latents[:, :, :1 + 2 + 16, :, :].split([1, 2, 16], dim=2)
            clean_latents = torch.cat([clean_latents_pre, clean_latents_post], dim=2)

            if dynamic_swap:
                if _vae_resident and _vae_kept_on_gpu:
                    # Keep the resident VAE on GPU; unload only encoders.
                    unload_complete_models(*[m for m in (text_encoder, text_encoder_2, image_encoder) if m is not None])
                else:
                    unload_complete_models()
                move_model_to_device_with_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)
                _alloc_order("transformer_preservation_load_done")
            if os.environ.get("FRAMEPACK_LOAD_ORDER") == "transformer_first" and not _conds_on_gpu[0]:
                _move_conds_to_gpu()

            if use_teacache:
                transformer.initialize_teacache(enable_teacache=True, num_steps=steps, rel_l1_thresh=float(os.environ.get("FRAMEPACK_TEACACHE_THRESH", "0.15")))
            else:
                transformer.initialize_teacache(enable_teacache=False)

            _step_prof = None
            if os.environ.get("FRAMEPACK_PROFILE") == "1":
                from torch.profiler import profile, ProfilerActivity
                _step_prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            _mod_timing_on = os.environ.get("FRAMEPACK_MODULE_TIMING") == "1"
            _mod_events = {}
            _mod_handles = []

            def _install_module_timing(model):
                def hook(name, mod):
                    def pre(m, inp):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        m._mt_start = ev

                    def post(m, inp, out):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        _mod_events.setdefault(name, []).append((m._mt_start, ev))
                    _mod_handles.append(mod.register_forward_pre_hook(pre))
                    _mod_handles.append(mod.register_forward_hook(post))
                _mod_obj = {}
                for i, blk in enumerate(model.transformer_blocks):
                    p = f"double{i:02d}"
                    _mod_obj[p] = blk
                    _mod_obj[f"{p}.attn"] = blk.attn
                    _mod_obj[f"{p}.ff"] = blk.ff
                    _mod_obj[f"{p}.norm1"] = blk.norm1
                    _mod_obj["double.qkv"] = blk.attn.to_q
                    _mod_obj["double.qkv_k"] = blk.attn.to_k
                    _mod_obj["double.qkv_v"] = blk.attn.to_v
                    _mod_obj["double.add_qkv"] = blk.attn.add_q_proj
                    _mod_obj["double.to_out"] = blk.attn.to_out[0]
                    _mod_obj["double.to_add_out"] = blk.attn.to_add_out
                for i, blk in enumerate(model.single_transformer_blocks):
                    p = f"single{i:02d}"
                    _mod_obj[p] = blk
                    _mod_obj[f"{p}.attn"] = blk.attn
                    _mod_obj[f"{p}.norm"] = blk.norm
                    _mod_obj[f"{p}.proj_mlp"] = blk.proj_mlp
                    _mod_obj[f"{p}.proj_out"] = blk.proj_out
                    _mod_obj["single.qkv"] = blk.attn.to_q
                    _mod_obj["single.qkv_k"] = blk.attn.to_k
                    _mod_obj["single.qkv_v"] = blk.attn.to_v
                for name, mod in _mod_obj.items():
                    hook(name, mod)

            def _report_module_timing():
                torch.cuda.synchronize()
                totals = {}
                for name, pairs in _mod_events.items():
                    totals[name] = (sum(s.elapsed_time(e) for s, e in pairs), len(pairs))
                blocks = sum(v[0] for k, v in totals.items() if "." not in k)
                print(f"\n=== module GPU timing (CUDA events), sampling step 2; blocks total {blocks/1000:.2f} s ===", flush=True)
                for name in sorted(totals):
                    ms, n = totals[name]
                    print(f"{name:22s} calls={n:4d} total_ms={ms:10.1f} share_of_blocks={100*ms/max(blocks,1e-9):5.1f}%", flush=True)
                for h in _mod_handles:
                    h.remove()
                _mod_handles.clear()
                _mod_events.clear()

            def callback(d):
                nonlocal _step_prof
                current_step = d["i"] + 1
                percentage = int(100.0 * current_step / steps)
                print(f"\rSampling {current_step}/{steps} ({percentage}%)", end="", flush=True)
                if _step_prof is not None and current_step == 1:
                    _step_prof.start()
                if _step_prof is not None and current_step == 2:
                    _step_prof.stop()
                    print("\n=== profile: sampling step 2 ===", flush=True)
                    print(_step_prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70), flush=True)
                    _step_prof.export_chrome_trace(os.path.join(
                        os.path.dirname(os.path.abspath(output_path)),
                        f"step2-trace-sec{section_index + 1}.json"))
                    _step_prof = None
                if _mod_timing_on and current_step == 1:
                    _install_module_timing(transformer)
                if _mod_timing_on and current_step == 2:
                    _report_module_timing()
                return

            _alloc_order("sample_hunyuan_begin")
            # FRAMEPACK_TORCH_COMPILE=1: wrap the transformer forward with
            # torch.compile for the sampling loop only (micro-bench at
            # production shapes: 5% faster with the AOTriton experimental
            # flag; fullgraph capture works on a bare block). Restored right
            # after so offload/teacache logic sees the original module.
            _fwd_orig = None
            if os.environ.get("FRAMEPACK_TORCH_COMPILE") == "1":
                import torch._dynamo.config as _dycfg
                import torch._dynamo.utils as _dyutil
                # Fall back to eager per-frame if the backend errors (e.g. the
                # inductor sympy ModularIndexing bug) instead of killing the run.
                if os.environ.get("FRAMEPACK_COMPILE_SUPPRESS", "1") == "1":
                    _dycfg.suppress_errors = True
                # DynamicSwap's hacked_get_attr wraps every weight access in
                # torch.nn.Parameter(...); with the default True this graph-
                # breaks at every weight (hundreds per step) and fragments the
                # compiled graph. False lets dynamo trace through it.
                if os.environ.get("FRAMEPACK_COMPILE_PARAM_CTOR", "1") == "1":
                    _dycfg.graph_break_on_nn_param_ctor = False
                _fwd_orig = transformer.forward
                _compiled = torch.compile(
                    _fwd_orig, backend="inductor",
                    fullgraph=os.environ.get("FRAMEPACK_COMPILE_FULLGRAPH") == "1")
                import inspect as _insp
                _of = getattr(_fwd_orig, "__func__", _fwd_orig)
                _ofile = getattr(getattr(_of, "__code__", None), "co_filename", "?")
                print("FramePack: compile obj=" + type(_compiled).__name__
                      + f" is_orig={_compiled is _fwd_orig}"
                      + f" orig_file={_ofile}"
                      + f" suppress_errors={_dycfg.suppress_errors}"
                      + f" param_ctor_break={_dycfg.graph_break_on_nn_param_ctor}",
                      flush=True)
                _fwd_calls = {"n": 0}

                def _fwd_traced(*_a, **_k):
                    _fwd_calls["n"] += 1
                    _out = _compiled(*_a, **_k)
                    if _fwd_calls["n"] == 1:
                        from torch._dynamo import eval_frame as _ef
                        try:
                            from torch._C._dynamo.eval_frame import \
                                get_eval_frame_callback as _gefcb
                            _cb = _gefcb()
                        except Exception as _e:
                            _cb = f"n/a ({_e})"
                        print("FramePack: compiled forward CALLED; dynamo "
                              f"disable={_dycfg.disable} stance={_ef._stance.stance} "
                              f"nested={_ef._is_eager_on_nested_compile()} "
                              f"callback={_cb!r} "
                              f"counters={dict(_dyutil.counters)}", flush=True)
                    return _out

                transformer.forward = _fwd_traced
                print("FramePack: transformer.forward compiled (inductor); "
                      f"dynamo disable={_dycfg.disable}; wrapper="
                      f"{type(transformer.forward).__name__}", flush=True)
                import atexit as _ae
                _ae.register(lambda: print(
                    f"FramePack: compiled forward calls={_fwd_calls['n']} "
                    f"counters={dict(_dyutil.counters)}", flush=True))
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
            if _fwd_orig is not None:
                transformer.forward = _fwd_orig
                print("FramePack: transformer.forward restored", flush=True)
            print()

            if is_last_section:
                generated_latents = torch.cat([start_latent.to(generated_latents), generated_latents], dim=2)

            total_generated_latent_frames += int(generated_latents.shape[2])
            history_latents = torch.cat([generated_latents.to(history_latents), history_latents], dim=2)

            if dynamic_swap:
                offload_model_from_device_for_memory_preservation(transformer, target_device=gpu, preserved_memory_gb=8)
                _clear_dynamic_swap_caches(transformer)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if not vae_force_cpu and not vae_decode_on_cpu:
                    if _vae_resident and _vae_kept_on_gpu:
                        print("[vae-resident] VAE already on GPU; skipping per-section reload", flush=True)
                    else:
                        load_model_as_complete(vae, target_device=gpu)
                        if _vae_resident:
                            _vae_kept_on_gpu = True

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

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if history_pixels is None:
                try:
                    history_pixels = vae_decode(real_history_latents.contiguous(), vae).cpu()
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    print("VAE decode OOM on GPU; falling back to CPU.", flush=True)
                    log_execution("GPU_CRASH: VAE decode OOM; falling back to CPU")
                    vae_force_cpu = True
                    _vae_kept_on_gpu = False
                    try:
                        vae = vae.to("cpu")
                    except Exception:
                        pass
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    history_pixels = vae_decode(real_history_latents.contiguous(), vae).cpu()
            else:
                section_latent_frames = (latent_window_size * 2 + 1) if is_last_section else (latent_window_size * 2)
                overlapped_frames = latent_window_size * 4 - 3

                try:
                    current_pixels = vae_decode(real_history_latents[:, :, :section_latent_frames].contiguous(), vae).cpu()
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    print("VAE decode OOM on GPU; falling back to CPU.", flush=True)
                    log_execution("GPU_CRASH: VAE decode OOM; falling back to CPU")
                    vae_force_cpu = True
                    _vae_kept_on_gpu = False
                    try:
                        vae = vae.to("cpu")
                    except Exception:
                        pass
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    current_pixels = vae_decode(real_history_latents[:, :, :section_latent_frames].contiguous(), vae).cpu()
                history_pixels = soft_append_bcthw(current_pixels, history_pixels, overlapped_frames)

            if dynamic_swap:
                if _vae_resident and _vae_kept_on_gpu and not vae_force_cpu:
                    pass  # keep VAE resident on GPU for next section
                else:
                    unload_complete_models()
                    _vae_kept_on_gpu = False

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
        _gen_ok = True
    except Exception as e:
        traceback.print_exc()
        message = str(e)
        if "out of memory" in message.lower() or "hip" in message.lower():
            log_execution(f"GPU_CRASH: {type(e).__name__}: {message[:300]}")
        else:
            log_execution(f"ERROR: {type(e).__name__}: {message[:300]}")
        if dynamic_swap:
            try:
                unload_complete_models(
                    *[m for m in (text_encoder, text_encoder_2, image_encoder, vae, transformer) if m is not None]
                )
            except Exception:
                pass
        raise
    finally:
        # See _gen_ok/_eor_skip_unload above: on successful completion the
        # process exits immediately afterwards and the driver reclaims all GPU
        # memory, so the exit-time unload (multi-GB Module.to(cpu) copies — the
        # site of the intermittent end-of-run libhsa-runtime64 busy-spin hang)
        # is skipped by default. Exception paths still clean up (OOM retry).
        if dynamic_swap:
            if _gen_ok and _eor_skip_unload:
                print("FramePack: generation OK; skipped exit-time unload "
                      "(FRAMEPACK_EOR_SKIP_UNLOAD, end-of-run HSA hang mitigation)", flush=True)
            else:
                try:
                    unload_complete_models(
                        *[m for m in (text_encoder, text_encoder_2, image_encoder, vae, transformer) if m is not None]
                    )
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
        "--quantization", "--quant", dest="quantization", default=None,
        choices=["nf4", "int8", "int4", "int4packed", "int3", "fp8", "none"],
        help="Transformer weight quantization mode. Default: auto — fp8 on GPUs "
             "with hardware fp8 matrix support (RDNA4/CDNA3+), else nf4. "
             "FRAMEPACK_FP8=1/0 overrides auto-detection.",
    )
    parser.add_argument(
        "--attention-backend", "--attention", dest="attention_backend",
        choices=ATTENTION_CHOICES, default="auto",
        help="CUDA-only attention kernel. 'auto' prefers SageAttention, then "
             "FlashAttention, then xFormers, then PyTorch SDPA when installed. "
             "Ignored on ROCm/TPU/CPU. Default: auto.",
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Run the same pipeline with dummy random tensors and no model downloads.",
    )
    args = parser.parse_args()

    # fp8 shim diagnostic: show the detected GPU arch so fp8 availability is
    # verifiable on any machine (esp. Strix Point / RDNA4 = gfx1200/gfx1201).
    _arch = _detect_gpu_arch()
    if _arch:
        print(f"[fp8-shim] GPU arch: {_arch}"
              f"{' (fp8-capable)' if _arch in _FP8_ARCHS else ' (no fp8 matrix support)'}"
              f", torchao: {'available' if TORCHAO_AVAILABLE else 'missing'}",
              flush=True)

    if BACKEND == "xpu" and TEST_MODE:
        # Pipeline smoke test on the Intel iGPU: cap steps/length so it
        # finishes (full 25-step x 5 s sampling + VAE decode takes hours).
        args.steps = min(args.steps, 2)
        args.seconds = min(args.seconds, 1.0)
        print(f"FramePack XPU test: steps={args.steps} seconds={args.seconds}", flush=True)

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
    # Start VAE encoding on GPU; `vae_force_cpu` is flipped only after an OOM
    # fallback inside run_generation, rather than pre-forcing CPU up front.
    FORCE_VAE_CPU = False
    log_execution(f"START pid={os.getpid()} args={' '.join(sys.argv[1:])}")

    configure_attention_backend(args.attention_backend)
    _enable_compile_hot()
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
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    continue
                raise
    log_execution("END success")
    print(f"Done: {output_path}")


if __name__ == "__main__":
    start_status_bar()
    try:
        main()
    except Exception as e:
        log_execution(f"END error: {type(e).__name__}: {e}")
        raise
    finally:
        stop_status_bar()
