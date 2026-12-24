"""Rich runtime logging for the cli-ai CLIs.

Writes one log per run to ``logs/APP-YYYYMMDDHHMM-HOSTNAME-HW.log``:

  APP       fooocus or framepack
  DATE      start time, YYYYMMDDHHMM
  HOSTNAME  current host
  HW        GPU model (e.g. RTX3060, 780M) or CPU type

Once every 10 seconds the logger records:

- execution stage (loading, text encoding, VAE, sampling, attention, ...)
- CPU utilization (system + process) and per-core utilization
- process and system memory (RSS/VMS, RAM, swap)
- GPU utilization/memory, torch allocator stats, dedicated vs shared memory
- torch kernels currently running, with the module chain and Python stack
  that called them, plus argument/parameter names, shapes and dtypes
- concurrent kernels (overlap between threads), and the maximum observed
- an aggregate of every kernel dispatched during the interval (count, time,
  shapes/dtypes, modules, one stack per kernel)

Usage from a CLI::

    from runtime_log import install_runtime_log, log_event, set_stage

    install_runtime_log("framepack", invocation_dir)
    set_stage("sampling")
    log_event("event", "STAGE: sampling")

GPU kernels are asynchronous: an aten op returning does not mean the GPU
kernel finished. Kernel entries here are dispatch-level observations.
"""

from __future__ import annotations

import atexit
import datetime
import gzip
import os
import platform
import re
import socket
import sys
import threading
import time
import traceback

_STATE = {
    "installed": False,
    "app": None,
    "path": None,
    "fp": None,
    "lock": threading.Lock(),
    "stop": threading.Event(),
    "thread": None,
    "interval": 10.0,
    "stage": "startup",
    "seq": 0,
    "active": {},
    "op_id": 0,
    "max_concurrent": 0,
    "concurrent_samples": 0,
    "overlap_pairs": {},
    "agg": {},
    "agg_ops": 0,
    "module_stack": threading.local(),
    "thread_modes": threading.local(),
    "module_current": {},
    "param_names": {},
    "torch_hooks_installed": False,
    "dispatch_mode": None,
    "started": None,
}


# ---------------------------------------------------------------------------
# File handling / naming
# ---------------------------------------------------------------------------

def _amdgpu_drm_device():
    import glob
    for d in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if os.path.basename(os.path.realpath(os.path.join(d, "driver"))) == "amdgpu":
                return d
        except OSError:
            pass
    return "/sys/class/drm/card0/device"


def _now():
    return datetime.datetime.now().isoformat(timespec="milliseconds")


def _sanitize(text, default="unknown"):
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("_")
    return text or default


def _hw_name():
    """Short hardware tag: RTX3060, 780M, or the CPU model."""
    name = ""
    try:
        import shutil
        import subprocess
        if shutil.which("nvidia-smi"):
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip().splitlines()
            if out:
                name = out[0]
        if not name and shutil.which("rocminfo"):
            out = subprocess.run(
                ["rocminfo"], capture_output=True, text=True, timeout=5,
            ).stdout
            for line in out.splitlines():
                if "Marketing Name" in line and ":" in line:
                    cand = line.split(":", 1)[1].strip()
                    if cand and not re.search(r"CPU|RyzenAI|NPU", cand, re.I):
                        name = cand
                        break
        if not name and shutil.which("rocm-smi"):
            out = subprocess.run(
                ["rocm-smi", "--showproductname"], capture_output=True,
                text=True, timeout=5,
            ).stdout
            for line in out.splitlines():
                if "Card series" in line or "Card model" in line:
                    cand = line.split(":", 1)[-1].strip()
                    if cand:
                        name = cand
                        break
    except Exception:
        pass
    if not name:
        try:
            if os.path.exists(os.path.join(_amdgpu_drm_device(), "product_name")):
                with open(os.path.join(_amdgpu_drm_device(), "product_name")) as fh:
                    name = fh.read().strip()
        except Exception:
            pass
    if not name:
        try:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
        except Exception:
            pass
    if not name:
        name = platform.processor() or platform.machine() or "CPU"

    drop = {
        "nvidia", "geforce", "amd", "radeon", "graphics", "corporation",
        "inc", "technologies", "ltd", "gpu", "(r)", "(tm)", "intel",
        "core", "processor",
    }
    tokens = [t for t in re.split(r"[\s\[\]()]+", name) if t]
    kept = [t for t in tokens if t.lower().rstrip(".,") not in drop]
    tag = "".join(kept) if kept else "CPU"
    return _sanitize(tag[:40], "CPU")


def _cpu_info():
    model = platform.processor() or platform.machine()
    cores = threads = None
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
        threads = psutil.cpu_count(logical=True)
    except Exception:
        threads = os.cpu_count()
        cores = threads
        try:
            threads = len(os.sched_getaffinity(0))
        except Exception:
            pass
    return model, cores, threads


def _os_pretty_name():
    try:
        with open("/etc/os-release") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return platform.platform()


def _environment_kind():
    """Classify the runtime: bare metal, WSL2, docker/podman, VM, ..."""
    hints = []
    try:
        if os.path.exists("/run/.containerenv"):
            hints.append("podman container")
        if os.path.exists("/.dockerenv"):
            hints.append("docker container")
    except Exception:
        pass
    try:
        with open("/proc/version") as fh:
            if "microsoft" in fh.read().lower():
                hints.append("wsl2")
    except Exception:
        pass
    if os.environ.get("KUBERNETES_SERVICE_HOST"):
        hints.append("kubernetes")
    try:
        import shutil
        import subprocess
        if shutil.which("systemd-detect-virt"):
            out = subprocess.run(
                ["systemd-detect-virt"], capture_output=True, text=True, timeout=3,
            ).stdout.strip()
            if out and out != "none":
                hints.append(out)
    except Exception:
        pass
    if not hints:
        hints.append("bare metal")
    return ", ".join(dict.fromkeys(hints))


def _hardware_header():
    """Describe the machine at the top of every log."""
    lines = ["=" * 78, "HARDWARE / RUNTIME", "=" * 78]
    lines.append(f"host      : {socket.gethostname()}")
    lines.append(f"os        : {_os_pretty_name()} | {platform.system()} {platform.release()}")
    lines.append(f"environment: {_environment_kind()}")
    lines.append(f"kernel    : {platform.release()} ({platform.machine()})")
    model, cores, threads = _cpu_info()
    lines.append(f"cpu       : {model}")
    lines.append(f"cpu count : {cores} cores / {threads} threads")
    try:
        import psutil
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        lines.append(f"memory    : {_gb(vm.total)} GB RAM, {_gb(sm.total)} GB swap")
    except Exception:
        try:
            with open("/proc/meminfo") as fh:
                info = {}
                for line in fh:
                    key, val = line.split(":", 1)
                    info[key.strip()] = int(val.split()[0])
            lines.append(
                f"memory    : {_gb(info['MemTotal'] * 1024)} GB RAM, "
                f"{_gb(info.get('SwapTotal', 0) * 1024)} GB swap"
            )
        except Exception as e:
            lines.append(f"memory    : unavailable ({e})")
    try:
        import shutil
        import subprocess
        if shutil.which("lspci"):
            out = subprocess.run(
                ["lspci"], capture_output=True, text=True, timeout=5,
            ).stdout
            lines.append("lspci     :")
            lines.extend(f"  {ln}" for ln in out.splitlines())
        else:
            lines.append("lspci     : not installed")
    except Exception as e:
        lines.append(f"lspci     : unavailable ({e})")
    try:
        import shutil
        import subprocess
        if shutil.which("nvidia-smi"):
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            ).stdout.strip()
            for i, ln in enumerate(out.splitlines()):
                lines.append(f"gpu{i}      : {ln}")
    except Exception:
        pass
    try:
        import shutil
        import subprocess
        if shutil.which("rocminfo"):
            out = subprocess.run(
                ["rocminfo"], capture_output=True, text=True, timeout=5,
            ).stdout
            names = [ln.split(":", 1)[1].strip() for ln in out.splitlines() if "Marketing Name" in ln]
            for i, name in enumerate(dict.fromkeys(names)):
                lines.append(f"rocm gpu{i} : {name}")
    except Exception:
        pass
    lines.append(f"gpu tag   : {_hw_name()}")
    lines.append(f"python    : {sys.version.split()[0]} ({sys.executable})")
    torch = sys.modules.get("torch")
    if torch is not None:
        lines.append(
            f"torch     : {torch.__version__} cuda={torch.version.cuda} "
            f"hip={getattr(torch.version, 'hip', None)}"
        )
        try:
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                lines.append(
                    f"torch gpu : {torch.cuda.get_device_name(0)} | "
                    f"{_gb(props.total_memory)} GB | cc {props.major}.{props.minor}"
                )
        except Exception:
            pass
    else:
        lines.append("torch     : not imported yet")
    try:
        import shutil
        total, _used, free = shutil.disk_usage(os.getcwd())
        lines.append(f"disk cwd  : {_gb(total)} GB total, {_gb(free)} GB free")
    except Exception:
        pass
    lines.append("=" * 78)
    return "\n".join(lines)


def _open_log(app, log_dir):
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M")
    host = _sanitize(socket.gethostname(), "host")
    hw = _hw_name()
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f"{_sanitize(app, 'app')}-{stamp}-{host}-{hw}.log.gz")
    # Append mode allows an os.execv() re-launch to continue the same file;
    # each append is a valid gzip member and `zcat` concatenates them.
    fp = gzip.open(path, "ab")
    return path, fp


def _write(text):
    with _STATE["lock"]:
        fp = _STATE.get("fp")
        if fp is None:
            return
        try:
            fp.write((text.rstrip("\n") + "\n").encode("utf-8"))
            # Sync-flush keeps the log readable (zcat) while the process runs.
            fp.flush()
        except Exception:
            pass


def current_log_path():
    return _STATE.get("path")


def log_event(kind, message="", **fields):
    """Write an immediate event line (stage changes, errors, start/end)."""
    if not _STATE.get("installed"):
        return
    extra = " ".join(f"{k}={v}" for k, v in fields.items() if v not in (None, "", {}))
    line = f"{_now()} {kind}"
    if message:
        line += f" {message}"
    if extra:
        line += f" [{extra}]"
    _write(line)


def set_stage(stage):
    """Record the current execution stage (loading, VAE, sampling, ...)."""
    stage = str(stage)
    if _STATE.get("stage") == stage:
        return
    _STATE["stage"] = stage
    log_event("STAGE", stage)


# ---------------------------------------------------------------------------
# System snapshots
# ---------------------------------------------------------------------------

def _gb(n):
    try:
        return round(float(n) / (1024 ** 3), 3)
    except Exception:
        return None


def _mb(n):
    try:
        return round(float(n) / (1024 ** 2), 1)
    except Exception:
        return None


def _cpu_mem_snapshot():
    snap = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        proc = psutil.Process(os.getpid())
        mi = proc.memory_info()
        snap.update({
            "cpu_pct": psutil.cpu_percent(interval=None),
            "cpu_per_core": psutil.cpu_percent(interval=None, percpu=True),
            "proc_cpu_pct": round(proc.cpu_percent(interval=None), 1),
            "load1": round(os.getloadavg()[0], 2),
            "proc_rss_gb": _gb(mi.rss),
            "proc_vms_gb": _gb(getattr(mi, "vms", 0)),
            "ram_used_gb": _gb(vm.used),
            "ram_total_gb": _gb(vm.total),
            "ram_available_gb": _gb(vm.available),
            "swap_used_gb": _gb(sm.used),
            "swap_total_gb": _gb(sm.total),
        })
    except Exception as e:
        snap["cpu_mem_error"] = str(e)
    return snap


def _torch_snapshot():
    snap = {}
    torch = sys.modules.get("torch")
    if torch is None:
        return snap
    try:
        snap["torch_version"] = torch.__version__
        snap["torch_cuda"] = torch.version.cuda
        snap["torch_hip"] = getattr(torch.version, "hip", None)
        if torch.cuda.is_available():
            snap["gpu_name"] = torch.cuda.get_device_name(0)
            snap["torch_alloc_gb"] = _gb(torch.cuda.memory_allocated())
            snap["torch_reserved_gb"] = _gb(torch.cuda.memory_reserved())
            snap["torch_max_alloc_gb"] = _gb(torch.cuda.max_memory_allocated())
            try:
                free, total = torch.cuda.mem_get_info()
                snap["gpu_free_gb"] = _gb(free)
                snap["gpu_total_gb"] = _gb(total)
            except Exception:
                pass
            try:
                stats = torch.cuda.memory_stats()
                pinned = stats.get("pinned_bytes.all.current")
                if pinned is not None:
                    snap["shared_host_pinned_mb"] = _mb(pinned)
            except Exception:
                pass
    except Exception as e:
        snap["torch_snapshot_error"] = str(e)
    return snap


def _gpu_snapshot():
    snap = {}
    try:
        import shutil
        import subprocess
        if shutil.which("nvidia-smi"):
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            ).stdout.strip().splitlines()
            if out:
                parts = [p.strip() for p in out[0].split(",")]
                snap.update({
                    "gpu_util_pct": parts[0],
                    "gpu_dedicated_used_mb": parts[1],
                    "gpu_dedicated_total_mb": parts[2],
                    "gpu_power_w": parts[3],
                    "gpu_temp_c": parts[4],
                })
    except Exception:
        pass
    return snap


def _memory_line(snap):
    bits = []
    if snap.get("proc_rss_gb") is not None:
        bits.append(f"proc_rss={snap['proc_rss_gb']}GB")
    if snap.get("proc_vms_gb") is not None:
        bits.append(f"proc_vms={snap['proc_vms_gb']}GB")
    if snap.get("ram_used_gb") is not None:
        bits.append(f"ram {snap['ram_used_gb']}/{snap['ram_total_gb']}GB avail={snap['ram_available_gb']}GB")
    if snap.get("swap_used_gb") is not None:
        bits.append(f"swap {snap['swap_used_gb']}/{snap['swap_total_gb']}GB")
    if snap.get("gpu_dedicated_used_mb") is not None:
        bits.append(
            f"gpu dedicated {snap['gpu_dedicated_used_mb']}/{snap['gpu_dedicated_total_mb']}MB"
        )
    if snap.get("torch_alloc_gb") is not None:
        bits.append(f"torch alloc={snap['torch_alloc_gb']}GB reserved={snap.get('torch_reserved_gb')}GB")
    if snap.get("shared_host_pinned_mb") is not None:
        bits.append(f"shared_host_pinned={snap['shared_host_pinned_mb']}MB")
    elif snap.get("proc_rss_gb") is not None:
        bits.append(f"shared(host rss)={snap['proc_rss_gb']}GB")
    return " | ".join(bits)


# ---------------------------------------------------------------------------
# Module / parameter tracking (parameter names, who called a kernel)
# ---------------------------------------------------------------------------

def _module_chain():
    stack = getattr(_STATE["module_stack"], "stack", None) or []
    return "/".join(stack[-4:]) if stack else ""


def _register_direct_params(module, stack):
    names = _STATE["param_names"]
    try:
        for pname, param in module.named_parameters(recurse=False):
            names[param.data_ptr()] = f"{'/'.join(stack[-3:])}.{pname}"
        for bname, buf in module.named_buffers(recurse=False):
            if buf is not None:
                names[buf.data_ptr()] = f"{'/'.join(stack[-3:])}.{bname}"
    except Exception:
        pass


def _param_name_for(tensor):
    try:
        return _STATE["param_names"].get(tensor.data_ptr())
    except Exception:
        return None


def _install_module_hook():
    import torch

    if getattr(torch.nn.Module, "_cli_ai_runtime_log", False):
        return
    orig_call = torch.nn.Module.__call__

    def __call__(self, *args, **kwargs):
        try:
            _ensure_thread_mode()
        except Exception:
            pass
        st = _STATE["module_stack"]
        stack = getattr(st, "stack", None)
        if stack is None:
            stack = st.stack = []
        stack.append(self._get_name())
        _STATE["module_current"][threading.get_ident()] = _module_chain()
        try:
            _register_direct_params(self, stack)
            return orig_call(self, *args, **kwargs)
        finally:
            stack.pop()
            _STATE["module_current"][threading.get_ident()] = _module_chain()

    torch.nn.Module.__call__ = __call__
    torch.nn.Module._cli_ai_runtime_log = True

    # Enter the dispatch mode at thread start, i.e. before the thread can enter
    # an inference_mode region (see _ensure_thread_mode for why).
    if not getattr(threading.Thread, "_cli_ai_runtime_log", False):
        orig_run = threading.Thread.run

        def run(self):
            try:
                _ensure_thread_mode()
            except Exception:
                pass
            return orig_run(self)

        threading.Thread.run = run
        threading.Thread._cli_ai_runtime_log = True


# ---------------------------------------------------------------------------
# Op dispatch tracking (active kernels + per-interval aggregate)
# ---------------------------------------------------------------------------

_MAX_SHAPES = 4
_MAX_MODULES = 4
_MAX_DTYPES = 6
_MAX_PAIRS = 64


def _brief_arg(a, depth=0):
    if depth > 2:
        return type(a).__name__
    try:
        import torch
        if isinstance(a, torch.Tensor):
            name = _param_name_for(a)
            out = f"{tuple(a.shape)}:{str(a.dtype).replace('torch.', '')}:{a.device.type}"
            if name:
                out += f" param={name}"
            return out
    except Exception:
        pass
    if isinstance(a, (str, int, float, bool)) or a is None:
        return a
    if isinstance(a, (list, tuple)):
        if len(a) > 6:
            return f"{type(a).__name__}[{len(a)}]"
        return [_brief_arg(x, depth + 1) for x in a]
    if isinstance(a, dict):
        return {str(k): _brief_arg(v, depth + 1) for k, v in list(a.items())[:6]}
    return type(a).__name__


def _capture_stack(skip=2, limit=6):
    frames = []
    try:
        frame = sys._getframe(skip)
        while frame is not None and len(frames) < limit:
            if not frame.f_code.co_filename.endswith("runtime_log.py"):
                frames.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
            frame = frame.f_back
    except Exception:
        pass
    return frames


def _format_stack(frames):
    if not frames:
        return "      (no stack captured)"
    return "\n".join(
        f"      {os.path.basename(fn)}:{lineno} in {func}"
        for fn, lineno, func in frames
    )


def _enter_op(op, args, kwargs):
    now = time.perf_counter()
    tid = threading.get_ident()
    rec = {
        "op": op,
        "tid": tid,
        "start": now,
        "module": _STATE["module_current"].get(tid, ""),
        "stack": _capture_stack(skip=3, limit=6),
        "args": _brief_arg(args),
        "kwargs": _brief_arg(kwargs),
    }
    with _STATE["lock"]:
        _STATE["op_id"] += 1
        oid = _STATE["op_id"]
        rec["id"] = oid
        active = _STATE["active"]
        active[oid] = rec
        n = len(active)
        if n > _STATE["max_concurrent"]:
            _STATE["max_concurrent"] = n
        if n > 1:
            _STATE["concurrent_samples"] += 1
            if len(_STATE["overlap_pairs"]) < _MAX_PAIRS:
                others = sorted({r["op"] for r in active.values() if r["id"] != oid})
                for other in others:
                    key = " | ".join(sorted((op, other)))
                    _STATE["overlap_pairs"][key] = _STATE["overlap_pairs"].get(key, 0) + 1
    return rec


def _exit_op(rec, error=None):
    dur_ms = (time.perf_counter() - rec["start"]) * 1000.0
    with _STATE["lock"]:
        _STATE["active"].pop(rec["id"], None)
        agg = _STATE["agg"]
        entry = agg.get(rec["op"])
        if entry is None:
            entry = agg[rec["op"]] = {
                "count": 0, "total_ms": 0.0, "max_ms": 0.0,
                "shapes": [], "dtypes": [], "modules": [], "params": [], "kwargs": [],
                "stack": rec["stack"], "args": rec["args"],
                "errors": 0, "tids": set(),
            }
        entry["count"] += 1
        entry["total_ms"] += dur_ms
        entry["max_ms"] = max(entry["max_ms"], dur_ms)
        entry["tids"].add(rec["tid"])
        if error is not None:
            entry["errors"] += 1
        arg_text = str(rec["args"])
        for sig in re.findall(r"\([0-9, ]+\):[a-z0-9]+:[a-z]+", arg_text):
            if sig not in entry["shapes"] and len(entry["shapes"]) < _MAX_SHAPES:
                entry["shapes"].append(sig)
        for tok in re.findall(r":(float16|bfloat16|float32|float64|int8|int4|uint8|int32|int64|bool):", arg_text):
            if tok not in entry["dtypes"] and len(entry["dtypes"]) < _MAX_DTYPES:
                entry["dtypes"].append(tok)
        if rec["module"] and rec["module"] not in entry["modules"] and len(entry["modules"]) < _MAX_MODULES:
            entry["modules"].append(rec["module"])
        for pname in re.findall(r"param=([^\s,\]'\"]+)", str(rec["args"])):
            if pname not in entry["params"] and len(entry["params"]) < _MAX_MODULES:
                entry["params"].append(pname)
        if isinstance(rec["kwargs"], dict):
            for kname in rec["kwargs"]:
                if str(kname) not in entry["kwargs"] and len(entry["kwargs"]) < 8:
                    entry["kwargs"].append(str(kname))
        _STATE["agg_ops"] += 1


def _make_dispatch_mode():
    from torch.utils._python_dispatch import TorchDispatchMode

    class RuntimeLogMode(TorchDispatchMode):
        @classmethod
        def ignore_compile_internals(cls) -> bool:
            # Without this, dynamo skips EVERY frame while this mode is on the
            # stack ("non-infra torch dispatch mode present") and torch.compile
            # silently falls back to eager (0 counters, no inductor artifacts).
            # With True, torch.compile turns the mode off while tracing and
            # restores it for the compiled artifact's runtime, so logging of
            # eager and compiled ops both still work.
            return True

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            rec = _enter_op(str(func), args, kwargs)
            try:
                result = func(*args, **kwargs)
            except Exception as exc:
                _exit_op(rec, error=exc)
                raise
            _exit_op(rec)
            return result

    return RuntimeLogMode()


def _ensure_thread_mode():
    """Enter the dispatch mode once per thread that runs torch ops.

    TorchDispatchMode is thread-local, so a mode entered by the sampler thread
    would never see the main/worker threads' kernels.
    """
    tl = _STATE["thread_modes"]
    if getattr(tl, "mode", None) is not None or getattr(tl, "disabled", False):
        return
    if "torch" not in sys.modules:
        return
    try:
        import torch
        if torch.is_inference_mode_enabled():
            # Entering a TorchDispatchMode inside inference_mode makes torch
            # 2.1 bump version counters of inference tensors and raise
            # "Cannot set version_counter for inference tensor". The mode is
            # entered at thread start instead (see _install_module_hook).
            return
    except Exception:
        pass
    try:
        mode = _make_dispatch_mode()
        mode.__enter__()
        tl.mode = mode
    except Exception:
        tl.disabled = True


def _ensure_torch_hooks():
    if _STATE["torch_hooks_installed"]:
        return
    if "torch" not in sys.modules:
        return
    try:
        _install_module_hook()
        _STATE["torch_hooks_installed"] = True
    except Exception as e:
        log_event("LOG_ERROR", "could not install torch hooks", error=f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# 10-second sampler
# ---------------------------------------------------------------------------

def _snapshot():
    snap = {}
    snap.update(_cpu_mem_snapshot())
    snap.update(_torch_snapshot())
    snap.update(_gpu_snapshot())
    return snap


def _active_kernels_section():
    with _STATE["lock"]:
        active = list(_STATE["active"].values())
    if not active:
        return "kernels running: none"
    now = time.perf_counter()
    lines = [f"kernels running ({len(active)}):"]
    for rec in active[:12]:
        age = now - rec["start"]
        lines.append(
            f"  - {rec['op']} tid={rec['tid']} age={age:.2f}s module={rec['module'] or '-'}"
        )
        lines.append(f"    args={rec['args']}")
        if rec["kwargs"]:
            lines.append(f"    kwargs={rec['kwargs']}")
        lines.append(_format_stack(rec["stack"]))
    if len(active) > 12:
        lines.append(f"  ... {len(active) - 12} more")
    return "\n".join(lines)


def _concurrency_section():
    with _STATE["lock"]:
        max_conc = _STATE["max_concurrent"]
        overlapped = _STATE["concurrent_samples"]
        pairs = dict(_STATE["overlap_pairs"])
    lines = ["concurrency:"]
    lines.append(f"  max_simultaneous_kernels={max_conc} overlap_observations={overlapped}")
    for pair, count in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
        lines.append(f"  overlap {pair} x{count}")
    if not pairs:
        lines.append("  no overlapping kernels observed")
    return "\n".join(lines)


def _aggregate_section(top=12):
    with _STATE["lock"]:
        agg = _STATE["agg"]
        total_ops = _STATE["agg_ops"]
        _STATE["agg"] = {}
        _STATE["agg_ops"] = 0
        _STATE["max_concurrent"] = 0
        _STATE["concurrent_samples"] = 0
        _STATE["overlap_pairs"] = {}
    if not agg:
        return "kernels in interval: none"
    ranked = sorted(agg.items(), key=lambda kv: -kv[1]["total_ms"])
    lines = [f"kernels in interval ({total_ops} dispatches, {len(agg)} distinct):"]
    for op, e in ranked[:top]:
        lines.append(
            f"  {op}: count={e['count']} total={e['total_ms']:.1f}ms max={e['max_ms']:.1f}ms "
            f"tids={sorted(e['tids'])} errors={e['errors']}"
        )
        if e["shapes"]:
            lines.append(f"    shapes: {e['shapes']}")
        if e["dtypes"]:
            lines.append(f"    dtypes: {e['dtypes']}")
        if e["modules"]:
            lines.append(f"    modules: {e['modules']}")
        if e.get("params"):
            lines.append(f"    parameters: {e['params']}")
        if e.get("kwargs"):
            lines.append(f"    argument names: {e['kwargs']}")
        lines.append(_format_stack(e["stack"]))
    if len(agg) > top:
        rest = sum(e["total_ms"] for _, e in ranked[top:])
        lines.append(f"  ... {len(agg) - top} more kernels, {rest:.1f}ms total")
    return "\n".join(lines)


def _sample():
    _ensure_torch_hooks()
    snap = _snapshot()
    _STATE["seq"] += 1
    core = " ".join(f"{c}" for c in (
        [f"{p}%" for p in (snap.get("cpu_per_core") or [])]
    )) if snap.get("cpu_per_core") else ""
    lines = [
        f"===== sample #{_STATE['seq']} {_now()} interval={_STATE['interval']:.0f}s =====",
        f"stage: {_STATE['stage']}",
        f"cpu: system={snap.get('cpu_pct')}% process={snap.get('proc_cpu_pct')}% "
        f"load1={snap.get('load1')}",
    ]
    if core:
        lines.append(f"cpu cores: {core}")
    lines.append(f"memory: {_memory_line(snap)}")
    lines.append(
        f"gpu: util={snap.get('gpu_util_pct', 'n/a')}% "
        f"power={snap.get('gpu_power_w', 'n/a')}W temp={snap.get('gpu_temp_c', 'n/a')}C"
    )
    lines.append(_active_kernels_section())
    lines.append(_concurrency_section())
    lines.append(_aggregate_section())
    _write("\n".join(lines))


def _sampler():
    while not _STATE["stop"].wait(_STATE["interval"]):
        try:
            _sample()
        except Exception as e:
            log_event("LOG_ERROR", "sample failed", error=f"{type(e).__name__}: {e}")


def _hook_watcher():
    """Install torch hooks as soon as torch is imported.

    The first 10-second sample would otherwise miss every op that runs during
    startup (model loading, embeddings, ...).
    """
    for _ in range(1200):
        if _STATE["stop"].is_set() or _STATE["torch_hooks_installed"]:
            return
        if "torch" in sys.modules:
            _ensure_torch_hooks()
            if _STATE["torch_hooks_installed"]:
                return
        time.sleep(0.5)


# ---------------------------------------------------------------------------
# Install / teardown
# ---------------------------------------------------------------------------

def shutdown():
    """Flush and finish the log (atexit, or before os._exit)."""
    _STATE["stop"].set()
    try:
        _sample()
    except Exception:
        pass
    log_event("LOG_END", "process exiting")
    try:
        fp = _STATE.get("fp")
        if fp is not None:
            fp.flush()
            fp.close()
            _STATE["fp"] = None
    except Exception:
        pass


def install_runtime_log(app, invocation_dir=None, log_dir=None, interval=10.0):
    """Start the runtime logger for this process (idempotent)."""
    if _STATE.get("installed"):
        return _STATE.get("path")
    if os.environ.get("CLI_AI_RUNTIME_LOG", "1").lower() in ("0", "false", "no", "off"):
        return None
    invocation_dir = invocation_dir or os.getcwd()
    log_dir = log_dir or os.path.join(invocation_dir, "logs")
    try:
        path, fp = _open_log(app, log_dir)
    except Exception:
        return None

    _STATE.update({
        "installed": True,
        "app": app,
        "path": path,
        "fp": fp,
        "interval": float(interval),
        "started": time.time(),
    })

    # After an os.execv() re-launch into the CLI env, append to the same file
    # instead of writing a second hardware header.
    resumed = (
        os.environ.get("CLI_AI_RUNTIME_LOG_PATH") == path
        and os.path.getsize(path) > 0
    )
    os.environ["CLI_AI_RUNTIME_LOG_PATH"] = path
    if not resumed:
        _write(_hardware_header())
    log_event(
        "LOG_START", f"app={app} pid={os.getpid()}",
        argv=" ".join(sys.argv[1:]),
        cwd=os.getcwd(),
        python=sys.version.split()[0],
        executable=sys.executable,
        host=socket.gethostname(),
        platform=platform.platform(),
        interval_s=f"{_STATE['interval']:.0f}",
    )
    try:
        import torch
        log_event(
            "TORCH", "environment",
            version=torch.__version__,
            cuda=torch.version.cuda,
            hip=getattr(torch.version, "hip", None),
            cuda_available=torch.cuda.is_available(),
            device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        )
    except Exception:
        pass

    thread = threading.Thread(target=_sampler, daemon=True, name="cli-ai-runtime-log")
    thread.start()
    _STATE["thread"] = thread
    threading.Thread(target=_hook_watcher, daemon=True, name="cli-ai-runtime-hooks").start()

    atexit.register(shutdown)
    return path
