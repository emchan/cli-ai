#!/usr/bin/env python3
"""Fooocus command-line interface.

Usage:
    python fooocus-cli.py "a cute cat" [--negative "..."] [--seed N]

Generates an image with Fooocus and saves it to outputs/<prompt>-<seed>.png.
"""
import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys

# Reduce CUDA memory fragmentation; must be set before torch initializes CUDA.
# This is a low-VRAM tool, and low VRAM is exactly when fragmentation hurts.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    from runtime_log import shutdown as _runtime_shutdown
except Exception:
    _install_runtime_log = None
    _runtime_event = None
    _runtime_stage = None
    _runtime_shutdown = None

# Script/output root.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder the CLI was launched from. The script chdir()s to the upstream Fooocus
# source below, so keep this to resolve --output against the caller's folder.
INVOCATION_DIR = os.getcwd()

if _install_runtime_log:
    _install_runtime_log("fooocus", INVOCATION_DIR)


def _set_stage(name):
    try:
        if _runtime_stage:
            _runtime_stage(name)
    except Exception:
        pass


def _close_runtime_log():
    """Finish the gzip member before os.execv() replaces this process."""
    try:
        if _runtime_shutdown:
            _runtime_shutdown()
    except Exception:
        pass


def _log_end(message, **fields):
    try:
        if _runtime_event:
            _runtime_event("END", message, **fields)
    except Exception:
        pass
    # main() exits with os._exit(), which skips atexit; finish the log here so
    # the gzip stream gets its trailer.
    try:
        if _runtime_shutdown:
            _runtime_shutdown()
    except Exception:
        pass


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
_set_stage(f"backend {BACKEND}")
TPU_AVAILABLE = BACKEND == "tpu"
ROCM_AVAILABLE = BACKEND == "rocm"
# Keep the choice stable across the os.execv() re-launch into the dedicated env.
os.environ["CLI_AI_BACKEND"] = BACKEND

ATTENTION_CHOICES = ("auto", "sdpa", "xformers", "flash", "sage", "vattention", "vattention-vulkan")

TORCH_INDEX_URL = {
    "cuda": "https://download.pytorch.org/whl/cu128",
    "rocm": "https://download.pytorch.org/whl/rocm7.2",
    "cpu": "https://download.pytorch.org/whl/cpu",
    "xpu": "https://download.pytorch.org/whl/xpu",
}.get(BACKEND)


def _requirements_file():
    """Pick the requirements set that matches the detected backend."""
    names = {
        "cuda": ("requirements_cli_nvidia.txt", "requirements_original.txt"),
        "rocm": ("requirements_rocm.txt",),
        "cpu": ("requirements_rocm.txt",),
        # TPU uses requirements_tpu.txt via ensure_tpu_requirements().
        "tpu": (),
        "xpu": ("requirements_xpu.txt", "requirements_rocm.txt"),
    }.get(BACKEND, ("requirements_rocm.txt",))
    for name in names:
        path = os.path.join(SCRIPT_DIR, name)
        if os.path.exists(path):
            return path
    return None

if TPU_AVAILABLE:
    # The TPU VM already ships a working torch/torch_tpu stack. Do not create
    # a CUDA/ROCm venv or install the CUDA-era Fooocus requirements over it.
    os.environ["FOOOCUS_NO_VENV"] = "1"
    os.environ["FOOOCUS_SKIP_PIP_INSTALL"] = "1"

# Ensure a dedicated env exists for this CLI (prefer Miniforge/conda/mamba).
VENV_DIR = os.path.expanduser("~/cli-ai/fooocus-cli")


def _torch_check_args(python):
    """Probe command that checks the torch build inside `python`."""
    if BACKEND == "cuda":
        probe = "import torch, torchvision; assert torch.version.cuda"
    elif BACKEND == "rocm":
        probe = "import torch, torchvision; assert getattr(torch.version, 'hip', None)"
    elif BACKEND == "xpu":
        probe = "import torch, torchvision; assert torch.xpu.is_available()"
    else:
        probe = "import torch, torchvision"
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


if os.environ.get("FOOOCUS_NO_VENV") == "1":
    pass
else:
    conda_bin = shutil.which("conda")
    mamba_bin = shutil.which("mamba")
    micromamba_bin = shutil.which("micromamba")
    forge_bin = mamba_bin or conda_bin or micromamba_bin

    def _env_python(prefix):
        return os.path.join(prefix, "bin", "python")

    # Auto-install Miniforge if no conda/mamba tool is available.
    if not forge_bin:
        miniforge_prefix = os.path.expanduser("~/miniforge3")
        miniforge_bin = os.path.join(miniforge_prefix, "bin", "conda")
        if os.path.exists(miniforge_bin):
            forge_bin = miniforge_bin
        else:
            print("Miniforge/conda not found; downloading and installing Miniforge...", flush=True)
            try:
                installer = os.path.join("/tmp", "Miniforge3-Linux-x86_64.sh")
                if not os.path.exists(installer):
                    subprocess.run(
                        ["bash", "-lc",
                         "curl -L -o /tmp/Miniforge3-Linux-x86_64.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"],
                        check=True,
                    )
                subprocess.run(
                    ["bash", installer, "-b", "-p", miniforge_prefix],
                    check=True,
                )
                if os.path.exists(miniforge_bin):
                    forge_bin = miniforge_bin
                else:
                    print("Miniforge install finished but conda not found at expected path.", flush=True)
            except Exception as e:
                print(f"Miniforge install failed: {e}", flush=True)

    if forge_bin and not os.path.abspath(sys.prefix).startswith(os.path.abspath(VENV_DIR)):
        os.makedirs(os.path.dirname(VENV_DIR), exist_ok=True)
        env_py = _env_python(VENV_DIR)
        if not os.path.exists(env_py):
            print(f"Creating conda env (miniforge/conda) at {VENV_DIR} ...", flush=True)
            try:
                if micromamba_bin and "micromamba" in (micromamba_bin or ""):
                    subprocess.run(
                        [micromamba_bin, "create", "-y", "-p", VENV_DIR, "python=3.10", "pip"],
                        check=True,
                    )
                else:
                    subprocess.run(
                        [forge_bin, "create", "-y", "-p", VENV_DIR, "python=3.10", "pip"],
                        check=True,
                    )
            except Exception as e:
                print(f"conda/mamba env creation failed: {e}", flush=True)
                os.environ["FOOOCUS_NO_VENV"] = "1"
        if os.environ.get("FOOOCUS_NO_VENV") != "1" and os.path.exists(env_py):
            req = _requirements_file()
            if req and os.environ.get("FOOOCUS_SKIP_PIP_INSTALL") != "1":
                print("Installing requirements into conda env ...", flush=True)
                try:
                    # Install dependencies from the selected backend's index.
                    subprocess.run(
                        [env_py, "-m", "pip", "install", "-r", req,
                         "--extra-index-url", TORCH_INDEX_URL],
                        check=True,
                    )
                    _ensure_torch_build(env_py)
                except Exception as e:
                    print(f"pip install in conda env failed: {e}", flush=True)
            _close_runtime_log()
            os.execv(env_py, [env_py] + sys.argv)

    if os.environ.get("FOOOCUS_NO_VENV") != "1":
        # Fallback to venv if no conda/mamba found.
        if not os.path.abspath(sys.prefix).startswith(os.path.abspath(VENV_DIR)):
            os.makedirs(os.path.dirname(VENV_DIR), exist_ok=True)
            venv_python = os.path.join(VENV_DIR, "bin", "python")
            if not os.path.exists(venv_python):
                print(f"Creating venv at {VENV_DIR} ...", flush=True)
                venv_ok = False
                try:
                    subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)
                    venv_ok = True
                except Exception as e:
                    print(f"venv creation failed: {e}", flush=True)
                if not venv_ok:
                    try:
                        subprocess.run(["virtualenv", "-p", sys.executable, VENV_DIR], check=True)
                        venv_ok = True
                    except Exception as e:
                        print(f"virtualenv fallback failed: {e}", flush=True)
                if not venv_ok:
                    print("Warning: could not create venv. Continuing in current Python.", flush=True)
                    os.environ["FOOOCUS_NO_VENV"] = "1"
            if os.environ.get("FOOOCUS_NO_VENV") != "1" and os.path.exists(venv_python):
                pip = os.path.join(VENV_DIR, "bin", "pip")
                req = _requirements_file()
                if req:
                    print("Installing requirements into venv ...", flush=True)
                    subprocess.run(
                        [pip, "install", "-r", req,
                         "--extra-index-url", TORCH_INDEX_URL],
                        check=True,
                    )
                # Ensure the selected backend's torch/torchvision is present.
                _ensure_torch_build(venv_python)
                _close_runtime_log()
                os.execv(venv_python, [venv_python] + sys.argv)

# If venv was skipped/unavailable, optionally install requirements into current env.
if os.environ.get("FOOOCUS_NO_VENV") == "1":
    req = _requirements_file()
    if req and os.environ.get("FOOOCUS_SKIP_PIP_INSTALL") != "1":
        try:
            import importlib.util
            missing = False
            for mod in ("supervision", "gradio", "torch"):
                if importlib.util.find_spec(mod) is None:
                    missing = True
                    break
            if missing:
                print("Installing requirements into current Python (FOOOCUS_NO_VENV=1) ...", flush=True)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-r", req,
                     "--extra-index-url", TORCH_INDEX_URL],
                    check=True,
                )
            # Ensure the selected backend's torch/torchvision is present.
            _ensure_torch_build(sys.executable)
        except Exception as e:
            print(f"Warning: could not auto-install requirements in current env: {e}", flush=True)


def ensure_tpu_requirements():
    """Install the TPU-safe dependency set, mirroring fooocus-tpu.sh.

    Fooocus's pinned requirements are CUDA-era and would replace NumPy/torch
    in the TPU image. Only install the small set the real pipeline needs and
    skip it entirely when everything is already present. See
    requirements_tpu.txt and the Google_TPU write-up in portpilot.
    """
    import importlib.metadata as md

    pinned = {
        "torchsde": "0.2.6",
        "gradio": "3.41.2",
        "gradio-client": "0.5.0",
        "fastapi": "0.104.1",
        "starlette": "0.27.0",
        "pydantic": "2.9.2",
        "websockets": "11.0.3",
    }
    required = [
        "trampoline", "timm", "supervision", "rembg", "onnxruntime",
        "opencv-python-headless", "ffmpy", "pydub", "semantic-version",
        "orjson", "importlib-resources",
    ]

    def missing():
        for name, version in pinned.items():
            try:
                if md.version(name) != version:
                    return True
            except md.PackageNotFoundError:
                return True
        for name in required:
            try:
                md.version(name)
            except md.PackageNotFoundError:
                return True
        return False

    if not missing():
        return

    print("Installing TPU-safe Fooocus dependencies ...", flush=True)
    pip = [sys.executable, "-m", "pip", "install", "--quiet"]
    commands = [
        pip + ["torchsde==0.2.6", "trampoline"],
        pip + ["--no-deps", "opencv-python-headless"],
        pip + ["supervision", "timm", "pycocotools", "addict",
               "segment-anything", "groundingdino-py", "onnxruntime", "rembg"],
        pip + ["--no-deps", "gradio==3.41.2", "gradio-client==0.5.0"],
        pip + ["fastapi==0.104.1", "starlette==0.27.0", "pydantic==2.9.2",
               "websockets==11.0.3"],
        pip + ["ffmpy", "pydub", "semantic-version", "orjson", "importlib-resources"],
    ]
    for cmd in commands:
        try:
            subprocess.run(cmd, check=True)
        except Exception as e:
            print(f"Warning: pip install failed ({e}); continuing.", flush=True)


TEST_MODE = "--test" in sys.argv
if TEST_MODE:
    _set_stage("test mode")
    # No dependency installation and no model downloads in test mode.
    os.environ["FOOOCUS_SKIP_PIP_INSTALL"] = "1"
    os.environ["FOOOCUS_TPU_SKIP_PIP_INSTALL"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

if TPU_AVAILABLE and not TEST_MODE and os.environ.get("FOOOCUS_TPU_SKIP_PIP_INSTALL") != "1":
    ensure_tpu_requirements()

# Parse our own CLI arguments *before* importing Fooocus, because Fooocus parses
# sys.argv during import.
_parser = argparse.ArgumentParser(description="Fooocus CLI")
_parser.add_argument("prompt", nargs="?", help="Text prompt to generate an image from.")
_parser.add_argument("--prompt", dest="prompt_opt", default=None, help="Text prompt (alternative to positional).")
_parser.add_argument("--negative", default=None, help="Negative prompt.")
_parser.add_argument("--seed", type=int, default=None, help="Seed for generation.")
_parser.add_argument(
    "--output", default=None,
    help="Explicit output file path (relative paths are resolved against the folder you run this from).",
)
_parser.add_argument(
    "--attention-backend", "--attention", dest="attention_backend",
    choices=ATTENTION_CHOICES, default="auto",
    help="CUDA-only attention kernel. 'auto' uses xFormers when installed, "
         "otherwise Fooocus's PyTorch SDPA path. FlashAttention and "
         "SageAttention are applied to UNet/CLIP cross-attention where their "
         "shape/hardware constraints allow. Ignored on ROCm/TPU/CPU. "
         "Default: auto.",
)
_parser.add_argument(
    "--test", action="store_true",
    help="Run the same pipeline with dummy random tensors and no model downloads.",
)
CLI_ARGS = _parser.parse_args()

# Prevent Fooocus's argument parser from choking on our positional prompt.
if ROCM_AVAILABLE:
    # ROCm / WSL2: make the Radeon 780M usable.
    # gfx1103 (Radeon 780M/Phoenix) is not shipped in this ROCm torch's rocBLAS
    # kernels; gfx1102 is the closest available target and works for basic ops.
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.2")
    os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

# Keep Fooocus from parsing our positional prompt. On CUDA, leave Fooocus's
# attention auto-detection intact for 'auto'/'xformers'; force SDPA for the
# explicit sdpa/flash/sage paths (the latter two patch Fooocus's dispatch after
# import). ROCm and TPU keep their existing fallback policy.
requested_attention = CLI_ARGS.attention_backend
if BACKEND == "cuda":
    if requested_attention in ("sdpa", "flash", "sage", "vattention", "vattention-vulkan"):
        fooocus_flags = ["--disable-xformers", "--attention-pytorch"]
    else:
        fooocus_flags = []
elif TPU_AVAILABLE:
    fooocus_flags = ["--disable-xformers", "--attention-pytorch", "--always-normal-vram"]
elif BACKEND == "xpu":
    # torch.xpu.optimize is IPEX-only; keep Fooocus on plain torch ops. Fused
    # SDPA fails on this Gen9 iGPU (oneDNN ZE_RESULT_ERROR_INVALID_GROUP_SIZE_
    # DIMENSION in fp16, hang in fp32), so use split attention (plain matmul +
    # softmax) instead of --attention-pytorch.
    fooocus_flags = ["--disable-xformers", "--attention-split", "--disable-ipex-hijack"]
else:
    fooocus_flags = ["--disable-xformers"]
if BACKEND != "cuda" and requested_attention not in ("auto", "vattention", "vattention-vulkan"):
    print(
        f"Attention backend '{requested_attention}' is only supported on CUDA; "
        f"keeping the existing {BACKEND} attention path.",
        flush=True,
    )
sys.argv = [sys.argv[0]] + fooocus_flags

# Fooocus source is not vendored; fetch on demand. The TPU port is verified
# against the v2.5.5 tag and gets its own cache dir so CUDA/ROCm checkouts are
# never patched by accident.
SOURCE_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "fooocus-src")
SOURCE_REPO = "https://github.com/lllyasviel/Fooocus.git"
SOURCE_DIR = "Fooocus-TPU" if TPU_AVAILABLE else "Fooocus"
TPU_TAG = "v2.5.5"
TPU_PATCH = os.path.join(SCRIPT_DIR, "fooocus_tpu_patch.diff")


def ensure_fooocus_source():
    candidates = [os.path.join(SOURCE_CACHE, SOURCE_DIR)]
    if not TPU_AVAILABLE:
        candidates.insert(0, "/tmp/fooocus-src")
    for cand in candidates:
        if os.path.isdir(os.path.join(cand, "modules")):
            return cand
    dest = os.path.join(SOURCE_CACHE, SOURCE_DIR)
    os.makedirs(SOURCE_CACHE, exist_ok=True)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    print("Downloading Fooocus source dependencies ...")
    clone = ["git", "clone", "--depth", "1"]
    if TPU_AVAILABLE:
        clone += ["--branch", TPU_TAG]
    subprocess.run(clone + [SOURCE_REPO, dest], check=True)
    return dest


def apply_tpu_patch(source_root):
    """Apply the portpilot Google_TPU patch (idempotent) to Fooocus v2.5.5."""
    if not os.path.isfile(TPU_PATCH):
        raise RuntimeError(f"Fooocus TPU patch not found: {TPU_PATCH}")

    marker = os.path.join(source_root, "ldm_patched", "modules", "model_management.py")
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8", errors="replace") as handle:
            if "def is_tpu()" in handle.read():
                return  # already patched

    check = subprocess.run(
        ["git", "apply", "--check", TPU_PATCH], cwd=source_root,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            "Fooocus TPU patch does not apply to the cached source. "
            f"Expected upstream tag {TPU_TAG}.\n{check.stderr.strip()}"
        )
    print(f"Applying Fooocus TPU patch ({TPU_TAG}) ...", flush=True)
    subprocess.run(["git", "apply", TPU_PATCH], cwd=source_root, check=True)


SOURCE_ROOT = ensure_fooocus_source()
if TPU_AVAILABLE:
    apply_tpu_patch(SOURCE_ROOT)
os.chdir(SOURCE_ROOT)
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Keep generated images in <script_dir>/outputs.
os.environ.setdefault("path_outputs", os.path.join(SCRIPT_DIR, "outputs"))

# Store Hugging Face downloads in the current folder.
HF_DOWNLOADS = os.path.join(INVOCATION_DIR, "hf_downloads")
os.makedirs(HF_DOWNLOADS, exist_ok=True)
os.environ.setdefault("HF_HOME", HF_DOWNLOADS)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_DOWNLOADS, "hub"))

def configure_numpy_compat():
    """Restore NumPy 1.x aliases used by Gradio 3.41 (NumPy 2 removed them)."""
    import numpy as np

    for name, value in (("bool8", np.bool_), ("float_", np.float64)):
        if not hasattr(np, name):
            setattr(np, name, value)
    if not hasattr(np, "obj2sctype"):
        np.obj2sctype = lambda obj: np.dtype(obj).type


if TPU_AVAILABLE:
    configure_numpy_compat()

# Prevent Fooocus from launching the Gradio web server on import.
import gradio as gr

gr.Blocks.launch = lambda self, *a, **k: None

# Fooocus enables its Intel XPU path only if `intel_extension_for_pytorch`
# imports. IPEX 2.8 is pinned to torch 2.8, while torch 2.9's XPU support
# (torch.xpu.optimize etc.) is built in. Register a marker module on the XPU
# backend so that gate passes; real IPEX-specific calls are not used.
if BACKEND == "xpu" and "intel_extension_for_pytorch" not in sys.modules:
    import importlib.util as _ilu
    import types as _types
    if _ilu.find_spec("intel_extension_for_pytorch") is None:
        _ipex_marker = _types.ModuleType("intel_extension_for_pytorch")
        _ipex_marker.__spec__ = _ilu.spec_from_loader("intel_extension_for_pytorch", loader=None)
        _ipex_marker.__version__ = "marker"
        sys.modules["intel_extension_for_pytorch"] = _ipex_marker
if BACKEND == "xpu":
    # torch 2.9 XPU's memory_stats() can be empty, but Fooocus reads CUDA-style
    # keys from it. Fill the two it needs from the XPU memory APIs.
    import torch as _torch_xpu
    _xpu_stats_orig = _torch_xpu.xpu.memory_stats

    def _xpu_memory_stats(device=None):
        stats = dict(_xpu_stats_orig(device))
        stats.setdefault("reserved_bytes.all.current", _torch_xpu.xpu.memory_reserved(device))
        stats.setdefault("active_bytes.all.current", _torch_xpu.xpu.memory_allocated(device))
        return stats

    _torch_xpu.xpu.memory_stats = _xpu_memory_stats

# Configure Fooocus before it reads its args. TPU uses SDPA + bf16 and must not
# be pushed into the ROCm low-VRAM/FP16 policy. On CUDA, only force SDPA for an
# explicit sdpa/flash/sage request so 'auto' can still pick up xFormers.
try:
    # Import args_manager first so its final `args_parser.args = parse_args()`
    # happens before our overrides (otherwise it wipes `always_cpu`).
    import args_manager  # noqa: F401,E402
    import ldm_patched.modules.args_parser as _fooocus_args  # noqa: E402
    if BACKEND == "cpu":
        # Force Fooocus model management to use CPU (avoids CUDA init when
        # torch is a CPU-only build).
        _fooocus_args.args.always_cpu = -1
        _fooocus_args.args.always_low_vram = False
        _fooocus_args.args.always_normal_vram = False

    elif BACKEND == "cuda":
        if requested_attention in ("sdpa", "flash", "sage"):
            _fooocus_args.args.disable_xformers = True
            _fooocus_args.args.attention_pytorch = True
    else:
        _fooocus_args.args.disable_xformers = True
        _fooocus_args.args.attention_pytorch = True
    if TPU_AVAILABLE:
        _fooocus_args.args.always_normal_vram = True
        _fooocus_args.args.always_low_vram = False
    elif ROCM_AVAILABLE:
        _fooocus_args.args.vae_in_fp16 = True
        _fooocus_args.args.always_low_vram = True
    # CUDA uses Fooocus's own VRAM auto-detection.
except Exception:
    pass

def _apply_fooocus_test_mode():
    """Run Fooocus' normal pipeline on random dummy model weights."""
    import torch
    import modules.config as fooocus_config
    import modules.core as core
    import modules.model_loader as model_loader
    import modules.launch_util as launch_util
    import extras.expansion as expansion
    from ldm_patched.modules import (
        model_base,
        model_detection,
        model_management,
        model_patcher,
        model_sampling,
        sd as ldm_sd,
        supported_models,
    )

    # No upstream model/source artifacts are downloaded in test mode.
    model_loader.load_file_from_url = lambda *args, **kwargs: None
    launch_util.is_installed = lambda *args, **kwargs: True
    launch_util.run_pip = lambda *args, **kwargs: None
    launch_util.delete_folder_content = lambda *args, **kwargs: None

    # Prompt expansion is part of the pipeline but its extra model is not needed.
    class _DummyFooocusExpansion:
        def __init__(self, *args, **kwargs):
            self.patcher = model_patcher.ModelPatcher(
                torch.nn.Module(),
                load_device=torch.device("cpu"),
                offload_device=torch.device("cpu"),
                current_device=torch.device("cpu"),
            )

        def __call__(self, prompt, seed):
            return prompt

    expansion.FooocusExpansion = _DummyFooocusExpansion

    # Keep default model names while avoiding any file checks/downloads.
    fooocus_config.default_base_model_name = "test"
    fooocus_config.default_refiner_model_name = "None"
    fooocus_config.default_loras = [
        (False, "None", 1.0)
        for _ in range(fooocus_config.default_max_lora_number)
    ]
    fooocus_config.checkpoint_downloads = {}
    fooocus_config.lora_downloads = {}
    fooocus_config.vae_downloads = {}
    fooocus_config.embeddings_downloads = {}

    # Fooocus/torch compatibility for constructing dummy SDXL weights.
    _orig_make_beta_schedule = model_sampling.make_beta_schedule

    def _make_beta_schedule_tensor(*args, **kwargs):
        schedule = _orig_make_beta_schedule(*args, **kwargs)
        if isinstance(schedule, torch.Tensor):
            return schedule.to(dtype=torch.float64)
        return torch.as_tensor(schedule, dtype=torch.float64)

    model_sampling.make_beta_schedule = _make_beta_schedule_tensor

    def _randomize(module):
        with torch.no_grad():
            for parameter in module.parameters():
                if parameter.is_floating_point() or parameter.is_complex():
                    parameter.copy_(torch.randn_like(parameter))
                else:
                    parameter.copy_(torch.randint_like(parameter, -1, 2))
        return module

    def _test_load_model(ckpt_filename, vae_filename=None):
        """Construct SDXL/CLIP/VAE with random tensors instead of reading weights."""
        model_config = supported_models.SDXL(supported_models.SDXL.unet_config.copy())
        model_config.unet_config.update({
            "image_size": 32,
            "in_channels": 4,
            "out_channels": 4,
            "num_res_blocks": 2,
            "num_classes": "sequential",
            "adm_in_channels": 2816,
            "num_heads": -1,
            "num_head_channels": 64,
            "channel_mult": (1, 2, 4, 4),
            "attention_resolutions": (4, 2, 1),
            "use_spatial_transformer": True,
            "disable_middle_self_attn": False,
        })
        unet_config = model_detection.convert_config(model_config.unet_config)
        model_config = supported_models.SDXL(unet_config)
        unet = model_base.SDXL(model_config, model_type=model_base.ModelType.EPS)
        unet = _randomize(unet)

        clip_target = model_config.clip_target()
        clip = ldm_sd.CLIP(clip_target, embedding_directory=fooocus_config.path_embeddings)
        _randomize(clip.cond_stage_model)

        vae = ldm_sd.VAE(sd={})
        _randomize(vae.first_stage_model)

        load_device = model_management.get_torch_device()
        offload_device = model_management.unet_offload_device()
        patched_unet = model_patcher.ModelPatcher(
            unet,
            load_device=load_device,
            offload_device=offload_device,
            current_device=torch.device("cpu"),
        )
        return core.StableDiffusionModel(
            unet=patched_unet,
            vae=vae,
            clip=clip,
            clip_vision=None,
            filename=str(ckpt_filename),
            vae_filename=vae_filename,
        )

    core.load_model = _test_load_model

    # The VAE approximate preview models are not downloaded in test mode;
    # skip latent preview generation so the pipeline doesn't try to load them.
    core.get_previewer = lambda model: None

    # In test mode, keep SDXL conditioning explicitly populated with dummy
    # random ADM data; upstream `encode_adm` depends on pooled CLIP state.
    _orig_sdxl_extra_conds = model_base.SDXL.extra_conds

    def _test_sdxl_extra_conds(self, **kwargs):
        out = _orig_sdxl_extra_conds(self, **kwargs)
        if "y" not in out:
            noise = kwargs.get("noise")
            batch_size = int(noise.shape[0]) if noise is not None else 1
            device = kwargs.get("device", torch.device("cpu"))
            out["y"] = torch.randn(
                (batch_size, self.adm_channels),
                device=device,
                dtype=self.get_dtype(),
            )
        return out

    model_base.SDXL.extra_conds = _test_sdxl_extra_conds

    # Optional conv2d probe (CLI_AI_DEBUG_CONV=sync|print|1): on gfx1103 the
    # first UNet conv2d (right after LOW_VRAM model load + MIOpen solver find
    # for new shapes) intermittently dies with miopenStatusUnknownError /
    # hipErrorLaunchFailure unless the queue is drained after each of the
    # first few convs; standalone shape tests pass because they sync. "sync"
    # mode syncs after the first 16 GPU conv2d calls (negligible cost, solver
    # cache warm afterwards); "print" additionally logs shapes/strides.
    # test.sh enables "sync" for the Fooocus stage.
    _debug_conv_mode = os.environ.get("CLI_AI_DEBUG_CONV", "")
    if _debug_conv_mode in ("1", "sync", "print"):
        import threading as _threading
        import torch.nn.functional as _F

        _orig_conv2d = _F.conv2d
        _conv_state = {"n": 0}

        def _desc(t):
            if not isinstance(t, torch.Tensor):
                return repr(t)
            return (
                f"shape={tuple(t.shape)} stride={t.stride()} dtype={t.dtype} "
                f"device={t.device} contig={t.is_contiguous()} "
                f"ch_last={t.is_contiguous(memory_format=torch.channels_last)} "
                f"offset={t.storage_offset()} ptr={t.data_ptr():#x} "
                f"grad={t.requires_grad}"
            )

        def _debug_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            _conv_state["n"] += 1
            n = _conv_state["n"]
            if n <= 16 and isinstance(input, torch.Tensor) and input.is_cuda:
                if _debug_conv_mode in ("1", "print"):
                    print(
                        f"[debug-conv #{n}] tid={_threading.get_ident()} "
                        f"benchmark={torch.backends.cudnn.benchmark} "
                        f"stream={torch.cuda.current_stream().cuda_stream} "
                        f"stride={stride} pad={padding} dil={dilation} groups={groups}\n"
                        f"  in: {_desc(input)}\n  wt: {_desc(weight)}",
                        flush=True,
                    )
                out = _orig_conv2d(input, weight, bias, stride, padding, dilation, groups)
                if _debug_conv_mode in ("1", "sync"):
                    torch.cuda.synchronize()
                if _debug_conv_mode in ("1", "print"):
                    print(f"[debug-conv #{n}] OK out={_desc(out)}", flush=True)
                return out
            return _orig_conv2d(input, weight, bias, stride, padding, dilation, groups)

        _F.conv2d = _debug_conv2d


def _patch_vae_encode_gpu_with_cpu_fallback():
    """Run VAE encoding on GPU first, falling back to CPU on CUDA OOM.

    Upstream VAE.encode() retries OOM with tiled *GPU* encoding. On machines
    with little or no free VRAM, even the tiled GPU path can OOM, so add a CPU
    fallback: move the VAE (and pixels) to CPU, preserve dtype, and retry.
    """
    import torch
    try:
        from ldm_patched.modules import sd as _sd
        from ldm_patched.modules import model_management as _model_management
    except Exception:
        return

    _cls = _sd.VAE
    if getattr(_cls, "_cli_ai_vae_encode_cpu_fallback", False):
        return
    _orig_encode = _cls.encode

    def _is_oom(exc):
        oom_types = [torch.OutOfMemoryError, getattr(_model_management, "OOM_EXCEPTION", torch.OutOfMemoryError)]
        try:
            oom_types.append(torch.cuda.OutOfMemoryError)
        except Exception:
            pass
        if isinstance(exc, tuple(oom_types)):
            return True
        msg = str(exc).lower()
        return "out of memory" in msg or "not enough memory" in msg or "cuda oom" in msg

    def _move_vae_to_cpu(vae):
        cpu = torch.device("cpu")
        vae.device = cpu
        vae.output_device = cpu
        # Keep the VAE's original dtype; moving devices must not cast weights.
        model = vae.first_stage_model
        try:
            model.to(cpu)
        except Exception:
            pass
        patcher = getattr(vae, "patcher", None)
        if patcher is not None:
            patcher.load_device = cpu
            patcher.offload_device = cpu
            patcher.current_device = cpu

    def _encode_with_gpu_then_cpu_fallback(self, pixel_samples):
        try:
            return _orig_encode(self, pixel_samples)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            # The original call may have OOMed on GPU or tiled-GPU retry.
            # Release cached blocks, move pixels to CPU, move VAE to CPU/fp32,
            # and retry once. Leave VAE on CPU afterward to avoid repeating OOM.
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            _move_vae_to_cpu(self)
            try:
                retry_pixels = pixel_samples.detach().to(torch.device("cpu"))
            except Exception:
                retry_pixels = pixel_samples
            return _orig_encode(self, retry_pixels)

    _cls.encode = _encode_with_gpu_then_cpu_fallback
    _cls._cli_ai_vae_encode_cpu_fallback = True


def _patch_clip_position_ids_device():
    """Keep CLIPTextEmbeddings.position_ids on the same device as its weight.

    Fooocus's low-VRAM loader (ldm_patched.model_management.model_load) moves
    nn.Module weights to the accelerator but not registered buffers such as
    CLIPTextEmbeddings.position_ids. With recent torch versions, transformers'
    CLIP embedding then fails with "Expected all tensors to be on the same
    device, but got index is on cpu, different from other tensors on cuda:0".
    """
    try:
        from transformers.models.clip import modeling_clip as _clip_modeling
    except Exception:
        return
    _cls = _clip_modeling.CLIPTextEmbeddings
    if getattr(_cls, "_cli_ai_position_ids_device_patch", False):
        return
    _orig_forward = _cls.forward

    def _forward_with_position_ids_on_device(self, input_ids=None, position_ids=None, inputs_embeds=None):
        if position_ids is None:
            buffer = getattr(self, "position_ids", None)
            weight = getattr(getattr(self, "position_embedding", None), "weight", None)
            if buffer is not None and weight is not None and buffer.device != weight.device:
                self.position_ids = buffer.to(weight.device)
        return _orig_forward(
            self, input_ids=input_ids, position_ids=position_ids, inputs_embeds=inputs_embeds
        )

    _cls.forward = _forward_with_position_ids_on_device
    _cls._cli_ai_position_ids_device_patch = True


def _apply_fooocus_attention_backend():
    """Apply an optional CUDA attention kernel to Fooocus's cross-attention.

    Fooocus only exposes xFormers and PyTorch SDPA switches upstream. For an
    explicit flash/sage request we keep Fooocus on its SDPA path (so VAE and
    other unsupported shapes still work) and replace the module-level
    UNet/CLIP attention callables with a small adapter. Any tensor shape,
    dtype, mask or kernel failure falls back to the original SDPA function.
    """
    requested = CLI_ARGS.attention_backend

    if requested in ("vattention", "vattention-vulkan"):
        # Experimental: monkey-patch SDPA to the borrowed vattention reference.
        # "vattention" = pure-torch chunked reference. "vattention-vulkan" =
        # minimal Vulkan compute dispatch (proof-of-concept; falls back to ref).
        try:
            import torch
            import torch.nn.functional as _F
            if requested == "vattention-vulkan":
                from vattention.vulkan_sdpa import sdpa_vulkan as _vatt_impl
            else:
                from vattention.attention_ref import sdpa_chunked as _vatt_impl
        except Exception as exc:
            print(f"Fooocus attention: {requested} unavailable ({exc}); using defaults.", flush=True)
            return

        def _vatt_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kwargs):
            if requested == "vattention-vulkan":
                return _vatt_impl(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale)
            q_chunk = int(os.environ.get("CLI_AI_VATTENTION_CHUNK", os.environ.get("CLI_AI_XPU_SDPA_CHUNK", "256")))
            return _vatt_impl(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                              is_causal=is_causal, scale=scale, q_chunk=q_chunk)

        _F.scaled_dot_product_attention = _vatt_sdpa
        # Also patch fooocus module-level callables when present.
        try:
            from ldm_patched.ldm.modules import attention as fooocus_attention
            def _vatt_kernel(q, k, v, heads, mask=None):
                # q,k,v: (b, n, inner) in fooocus layout
                b, _, inner = q.shape
                dim_head = inner // heads
                qh = q.view(b, -1, heads, dim_head).transpose(1, 2)
                kh = k.view(b, -1, heads, dim_head).transpose(1, 2)
                vh = v.view(b, -1, heads, dim_head).transpose(1, 2)
                out = _vatt_sdpa(qh, kh, vh, attn_mask=mask, dropout_p=0.0, is_causal=False)
                return out.transpose(1, 2).reshape(b, -1, inner)
            fooocus_attention.optimized_attention = _vatt_kernel
            fooocus_attention.optimized_attention_masked = _vatt_kernel
            fooocus_attention.attention_pytorch = _vatt_kernel
        except Exception:
            pass
        label = "vulkan compute (proof-of-concept, fallback to ref)" if requested == "vattention-vulkan" else "chunked reference"
        print(f"Fooocus attention: {requested} ({label}, monkey-patched)", flush=True)
        return

    if BACKEND != "cuda":
        return

    try:
        import torch
        from ldm_patched.ldm.modules import attention as fooocus_attention
        from ldm_patched.modules import model_management
    except Exception as exc:
        print(f"Fooocus attention: could not inspect backend ({exc}); using defaults.", flush=True)
        return

    if requested in ("auto", "xformers", "sdpa"):
        if requested == "auto":
            if model_management.xformers_enabled():
                print("Fooocus attention: auto (xFormers)", flush=True)
            elif model_management.pytorch_attention_enabled():
                print("Fooocus attention: auto (PyTorch SDPA)", flush=True)
            else:
                print("Fooocus attention: auto (Fooocus default)", flush=True)
        elif requested == "xformers":
            if model_management.xformers_enabled():
                print("Fooocus attention: xFormers (forced)", flush=True)
            else:
                print(
                    "Fooocus attention: xFormers requested but unavailable; "
                    "using PyTorch SDPA.",
                    flush=True,
                )
        else:
            print("Fooocus attention: PyTorch SDPA (forced)", flush=True)
        return

    fallback = fooocus_attention.attention_pytorch
    warned = [False]

    def _fallback(q, k, v, heads, mask):
        return fallback(q, k, v, heads, mask)

    if requested == "flash":
        try:
            from flash_attn import flash_attn_func
        except Exception as exc:
            print(
                f"Fooocus attention: FlashAttention requested but unavailable "
                f"({type(exc).__name__}: {exc}); using PyTorch SDPA.",
                flush=True,
            )
            return
        if torch.cuda.get_device_capability() < (8, 0):
            print(
                "Fooocus attention: FlashAttention requires an Ampere or newer "
                "GPU; using PyTorch SDPA.",
                flush=True,
            )
            return

        def kernel(q, k, v, heads, mask=None):
            if (
                mask is not None
                or not q.is_cuda
                or q.dtype not in (torch.float16, torch.bfloat16)
            ):
                return _fallback(q, k, v, heads, mask)
            b, _, inner = q.shape
            if heads <= 0 or inner % heads:
                return _fallback(q, k, v, heads, mask)
            dim_head = inner // heads
            if dim_head > 256:
                return _fallback(q, k, v, heads, mask)
            qh = q.view(b, -1, heads, dim_head).contiguous()
            kh = k.view(b, -1, heads, dim_head).contiguous()
            vh = v.view(b, -1, heads, dim_head).contiguous()
            try:
                out = flash_attn_func(qh, kh, vh, dropout_p=0.0, causal=False)
            except Exception as exc:
                if not warned[0]:
                    print(
                        f"Fooocus attention: FlashAttention failed "
                        f"({type(exc).__name__}: {exc}); falling back to SDPA.",
                        flush=True,
                    )
                    warned[0] = True
                return _fallback(q, k, v, heads, mask)
            return out.reshape(b, -1, inner)

    else:  # sage
        try:
            from sageattention import sageattn
        except Exception as exc:
            print(
                f"Fooocus attention: SageAttention requested but unavailable "
                f"({type(exc).__name__}: {exc}); using PyTorch SDPA.",
                flush=True,
            )
            return

        def kernel(q, k, v, heads, mask=None):
            if mask is not None or not q.is_cuda:
                return _fallback(q, k, v, heads, mask)
            if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                return _fallback(q, k, v, heads, mask)
            b, _, inner = q.shape
            if heads <= 0 or inner % heads or q.shape[1] != k.shape[1]:
                return _fallback(q, k, v, heads, mask)
            dim_head = inner // heads
            if dim_head not in (64, 96, 128):
                return _fallback(q, k, v, heads, mask)
            qh = q.view(b, -1, heads, dim_head).contiguous()
            kh = k.view(b, -1, heads, dim_head).contiguous()
            vh = v.view(b, -1, heads, dim_head).contiguous()
            try:
                out = sageattn(qh, kh, vh, tensor_layout="NHD", is_causal=False)
            except Exception as exc:
                if not warned[0]:
                    print(
                        f"Fooocus attention: SageAttention failed "
                        f"({type(exc).__name__}: {exc}); falling back to SDPA.",
                        flush=True,
                    )
                    warned[0] = True
                return _fallback(q, k, v, heads, mask)
            return out.reshape(b, -1, inner)

    fooocus_attention.optimized_attention = kernel
    fooocus_attention.optimized_attention_masked = kernel
    fooocus_attention.attention_pytorch = kernel
    try:
        import ldm_patched.contrib.external_sag as _sag

        if getattr(_sag, "optimized_attention", None) is fallback:
            _sag.optimized_attention = kernel
    except Exception:
        pass
    print(
        f"Fooocus attention: {requested} (UNet/CLIP; VAE stays PyTorch SDPA)",
        flush=True,
    )


# Import launch first: upstream download_models() runs at import time there.
# webui imports async_worker, which starts the model-loading thread immediately;
# importing webui before launch makes a fresh install fail with a missing
# checkpoint because the worker starts before the download finishes.
if TEST_MODE:
    _apply_fooocus_test_mode()

_set_stage("loading models")
import launch  # noqa: F401,E402
_apply_fooocus_attention_backend()
import webui  # noqa: E402  (model loading / worker are now ready)
import modules.config  # noqa: E402
import modules.constants as _constants  # noqa: E402

_patch_clip_position_ids_device()
_patch_vae_encode_gpu_with_cpu_fallback()

if BACKEND == "xpu":
    # Fused SDPA fails on this Gen9 iGPU. --attention-split covers the UNet
    # only; CLIP and the VAE call F.scaled_dot_product_attention directly, so
    # route every call through a plain matmul + softmax (verified on XPU).
    import math as _math
    import torch as _torch
    import torch.nn.functional as _F

    # Prefer the experimental vattention reference/chunked implementation
    # (borrowed flash-attention project; see packages/vattention/).
    try:
        from vattention.attention_ref import sdpa_chunked as _vatt_sdpa_chunked
    except Exception:
        _vatt_sdpa_chunked = None

    def _sdpa_math(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        q_chunk = int(os.environ.get("CLI_AI_XPU_SDPA_CHUNK", "256"))
        if _vatt_sdpa_chunked is not None:
            return _vatt_sdpa_chunked(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                      is_causal=is_causal, scale=scale, q_chunk=q_chunk)
        scale = scale if scale is not None else 1.0 / _math.sqrt(query.size(-1))
        # Fallback: chunked over query tokens to avoid materializing a full
        # Nq x Nk score matrix (Gen9 iGPU OOM/hangs on large shapes).
        L = query.size(-2)
        if q_chunk <= 0 or q_chunk >= L:
            q_chunk = L
        outs = []
        for q_start in range(0, L, q_chunk):
            q_end = min(q_start + q_chunk, L)
            q = query[..., q_start:q_end, :]
            attn = _torch.matmul(q, key.transpose(-2, -1)) * scale
            if is_causal:
                S = key.size(-2)
                q_idx = _torch.arange(q_start, q_end, device=query.device).unsqueeze(-1)
                k_idx = _torch.arange(S, device=query.device).unsqueeze(0)
                attn = attn.masked_fill(k_idx > q_idx, float("-inf"))
            if attn_mask is not None:
                m = attn_mask
                if m.dim() >= 2 and m.size(-2) == L:
                    m = m[..., q_start:q_end, :]
                if m.dtype == _torch.bool:
                    attn = attn.masked_fill(~m, float("-inf"))
                else:
                    attn = attn + m
            attn = _torch.softmax(attn.float(), dim=-1).to(query.dtype)
            outs.append(_torch.matmul(attn, value))
        return outs[0] if len(outs) == 1 else _torch.cat(outs, dim=-2)

    if os.environ.get("CLI_AI_XPU_SDPA_COMPILE", "0") == "1":
        try:
            _sdpa_math = _torch.compile(_sdpa_math, dynamic=True)
            print("[XPU] compiled chunked SDPA", flush=True)
        except Exception as e:
            print(f"[XPU] SDPA compile failed, using eager: {e}", flush=True)

    _F.scaled_dot_product_attention = _sdpa_math

    # Fooocus's adaptive anisotropic (sharpness) filter runs on every sampling
    # step; on the Gen9 iGPU it takes ~10 s (fp32) to ~67 s (fp16) per call on
    # a 128x128 tensor, so sampling never advances. Pass its input through
    # unchanged on XPU (sharpening becomes a no-op; everything else is intact).
    import modules.anisotropic as _anisotropic
    _anisotropic.adaptive_anisotropic_filter = lambda x, g=None: x


def sanitize_filename(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9._-]", "", text)
    if not text:
        text = "prompt"
    return text[:80]


def resolve_output_path(path: str) -> str:
    """Resolve --output against the folder the CLI was run from.

    The upstream source is imported from its own directory (see the chdir()
    above), so a bare filename like ``beach.png`` would otherwise be written
    into that source cache instead of the caller's current folder.
    """
    path = os.path.expandvars(os.path.expanduser(path))
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(INVOCATION_DIR, path))


def main():
    args = CLI_ARGS
    prompt = args.prompt_opt if args.prompt_opt is not None else args.prompt
    if not prompt:
        _parser.error("a prompt is required")

    values = [component.value for component in webui.ctrls]

    try:
        prompt_index = webui.ctrls.index(webui.prompt)
        values[prompt_index] = prompt
    except ValueError:
        pass

    if args.negative is not None:
        try:
            neg_index = webui.ctrls.index(webui.negative_prompt)
            values[neg_index] = args.negative
        except (ValueError, AttributeError):
            pass

    import random

    if args.seed is not None:
        seed_value = args.seed
    else:
        seed_value = random.randint(_constants.MIN_SEED, _constants.MAX_SEED)

    if BACKEND == "xpu" and TEST_MODE:
        # Pipeline smoke test on the Intel iGPU: a small image and the 4-step
        # Lightning preset. Full-size SDXL is far too slow on Gen9 to finish.
        try:
            values[webui.ctrls.index(webui.aspect_ratios_selection)] = "128 128"
        except (ValueError, AttributeError):
            pass
        try:
            import modules.flags as _flags
            lightning = next(c.value for c in _flags.Performance if c.name == "LIGHTNING")
            values[webui.ctrls.index(webui.performance_selection)] = lightning
        except (ValueError, AttributeError, StopIteration):
            pass

    for attr, val in (("seed_random", False), ("image_seed", seed_value)):
        comp = getattr(webui, attr, None)
        if comp is not None and comp in webui.ctrls:
            values[webui.ctrls.index(comp)] = val

    try:
        grid_index = webui.ctrls.index(webui.generate_image_grid)
        values[grid_index] = False
    except (ValueError, AttributeError):
        pass

    try:
        imgnum_index = webui.ctrls.index(webui.image_number)
        values[imgnum_index] = 1
    except (ValueError, AttributeError):
        pass

    _set_stage("generation")
    task = webui.get_task(*values)

    for _ in webui.generate_clicked(task):
        pass
    _set_stage("saving")

    results = getattr(task, "results", []) or []
    image_paths = [p for p in results if isinstance(p, str) and os.path.exists(p)]
    if not image_paths:
        print("Generation finished but no output image was produced.", file=sys.stderr)
        sys.exit(1)

    src = image_paths[0]

    seed_for_name = getattr(task, "seed", seed_value)

    if args.output:
        dst = resolve_output_path(args.output)
    else:
        os.makedirs(os.path.join(SCRIPT_DIR, "outputs"), exist_ok=True)
        dst = os.path.join(SCRIPT_DIR, "outputs",
                           f"{sanitize_filename(prompt)}-{seed_for_name}.png")

    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    shutil.copyfile(src, dst)
    print(dst)
    _log_end("success", output=dst)
    os._exit(0)


if __name__ == "__main__":
    main()
