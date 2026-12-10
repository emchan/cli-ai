"""Runtime tracing for diffing CUDA vs ROCm runs.

Enable with:
  CLI_AI_TRACE=1
  CLI_AI_TRACE_LOG=/path/to/trace.log   (optional; defaults to stderr)
  CLI_AI_TRACE_ALL_OPS=1                 (default: 1; log every torch op)
  CLI_AI_TRACE_STACK=1                   (optional; include small Python stack per op)

Logs:
- startup environment / torch / GPU details
- periodic CPU/RAM/swap/GPU memory/utilization samples
- tensor allocations / aten op dispatch events (shapes/dtypes/devices/memory)
- op errors with stacks

Notes:
- GPU kernel execution is asynchronous; an op dispatch returning does not mean
  the kernel finished. Memory/overlap can differ across CUDA/ROCm because of
  async execution, allocator behavior, and stream scheduling.
"""

from __future__ import annotations

import atexit
import datetime
import json
import os
import sys
import threading
import time
import traceback


_STATE = {"installed": False, "log_file": None, "lock": threading.Lock(), "stop": threading.Event(), "thread": None, "seq": 0}


def _now():
    return datetime.datetime.now().isoformat(timespec="milliseconds")


def _log(kind, **fields):
    if not _STATE.get("installed"):
        return
    with _STATE["lock"]:
        _STATE["seq"] += 1
        rec = {"ts": _now(), "seq": _STATE["seq"], "kind": kind, **fields}
        line = json.dumps(rec, default=str, ensure_ascii=False)
        fp = _STATE.get("log_file")
        if fp:
            try:
                fp.write(line + "\n")
                fp.flush()
            except Exception:
                pass
        else:
            try:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
            except Exception:
                pass


def _bytes_gb(n):
    try:
        return round(float(n) / (1024 ** 3), 4)
    except Exception:
        return None


def _mem_snapshot():
    snap = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        sm = psutil.swap_memory()
        p = psutil.Process(os.getpid())
        mi = p.memory_info()
        snap["proc_rss_gb"] = _bytes_gb(mi.rss)
        snap["proc_vms_gb"] = _bytes_gb(getattr(mi, "vms", 0))
        snap["ram_used_gb"] = _bytes_gb(vm.used)
        snap["ram_total_gb"] = _bytes_gb(vm.total)
        snap["ram_available_gb"] = _bytes_gb(vm.available)
        snap["swap_used_gb"] = _bytes_gb(sm.used)
        snap["swap_total_gb"] = _bytes_gb(sm.total)
        snap["cpu_percent"] = psutil.cpu_percent(interval=None)
    except Exception as e:
        snap["mem_error"] = str(e)
    try:
        import torch
        if torch.cuda.is_available():
            snap["gpu_alloc_gb"] = _bytes_gb(torch.cuda.memory_allocated())
            snap["gpu_reserved_gb"] = _bytes_gb(torch.cuda.memory_reserved())
            snap["gpu_max_alloc_gb"] = _bytes_gb(torch.cuda.max_memory_allocated())
            snap["gpu_max_reserved_gb"] = _bytes_gb(torch.cuda.max_memory_reserved())
            try:
                free, total = torch.cuda.mem_get_info()
                snap["gpu_free_gb"] = _bytes_gb(free)
                snap["gpu_total_gb"] = _bytes_gb(total)
            except Exception:
                pass
    except Exception as e:
        snap["gpu_error"] = str(e)
    return snap


def _gpu_util():
    # Best-effort utilization; may not work on all systems.
    try:
        import shutil, subprocess
        if shutil.which("nvidia-smi"):
            r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2)
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                return {"nvidia_smi_util_pct": parts[0], "nvidia_smi_mem_used_mb": parts[1], "nvidia_smi_mem_total_mb": parts[2]}
    except Exception:
        pass
    try:
        import shutil, subprocess
        if shutil.which("rocm-smi"):
            r = subprocess.run(["rocm-smi", "--showuse", "--showmemuse", "--json"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2)
            if r.returncode == 0 and r.stdout.strip():
                return {"rocm_smi_json": r.stdout.strip()[:2000]}
    except Exception:
        pass
    return {}


def _sampler(interval):
    while not _STATE["stop"].wait(interval):
        try:
            snap = _mem_snapshot()
            snap.update(_gpu_util())
            _log("sample", **snap)
        except Exception as e:
            _log("sample_error", error=str(e))


def _tensor_info(t):
    try:
        import torch
        if isinstance(t, torch.Tensor):
            info = {
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "device": str(t.device),
                "requires_grad": bool(t.requires_grad),
                "contiguous": bool(t.is_contiguous()),
                "numel": int(t.numel()),
                "nbytes": int(t.numel() * t.element_size()),
            }
            try:
                info["data_ptr"] = int(t.data_ptr())
            except Exception:
                pass
            return info
    except Exception:
        pass
    return None


def _summarize_arg(a, depth=0):
    if depth > 2:
        return type(a).__name__
    try:
        import torch
        if isinstance(a, torch.Tensor):
            return _tensor_info(a)
    except Exception:
        pass
    if isinstance(a, (str, int, float, bool)) or a is None:
        return a
    if isinstance(a, (list, tuple)):
        if len(a) > 8:
            return {"type": type(a).__name__, "len": len(a), "items": [_summarize_arg(x, depth+1) for x in a[:8]]}
        return [_summarize_arg(x, depth+1) for x in a]
    if isinstance(a, dict):
        out = {}
        for i, (k, v) in enumerate(a.items()):
            if i >= 8:
                out["..."] = f"{len(a)-8} more"
                break
            out[str(k)] = _summarize_arg(v, depth+1)
        return out
    return type(a).__name__


def _result_tensors(r):
    out = []
    try:
        import torch
        if isinstance(r, torch.Tensor):
            out.append(r)
        elif isinstance(r, (list, tuple)):
            for x in r:
                if isinstance(x, torch.Tensor):
                    out.append(x)
    except Exception:
        pass
    return out


def _op_concurrency(op_name, args, kwargs, result_tensors):
    """Best-effort concurrency/overlap annotation.

    PyTorch GPU ops are usually asynchronous: dispatch can return before kernels
    complete. This means memory peaks and failures can depend on overlap/stream
    timing (and differ between CUDA and ROCm).
    """
    name = str(op_name).lower()
    has_cuda = False
    devices = set()
    try:
        import torch
        def _scan(x):
            nonlocal has_cuda
            if isinstance(x, torch.Tensor):
                devices.add(str(x.device))
                if x.is_cuda:
                    has_cuda = True
            elif isinstance(x, (list, tuple)):
                for i in x[:16]:
                    _scan(i)
            elif isinstance(x, dict):
                for i, v in enumerate(x.values()):
                    if i >= 16:
                        break
                    _scan(v)
        _scan(args)
        _scan(kwargs)
        _scan(result_tensors)
    except Exception:
        pass
    stream = None
    if has_cuda:
        try:
            import torch
            s = torch.cuda.current_stream()
            stream = {"id": int(getattr(s, "cuda_stream", 0) or 0), "device": str(getattr(s, "device", ""))}
        except Exception:
            pass
    # Heuristic: some collectives/copies may synchronize or use separate streams.
    may_sync = any(k in name for k in ("synchronize", "stream.synchronize", "wait_stream", "barrier", "all_reduce", "broadcast"))
    may_cross_stream = any(k in name for k in ("copy_", "_to_copy", "to.", "from", "all_reduce", "broadcast", "scatter", "gather"))
    return {
        "has_cuda_tensor": has_cuda,
        "devices_seen": sorted(devices),
        "cuda_stream": stream,
        "async_gpu_dispatch_possible": bool(has_cuda),
        "may_synchronize": may_sync,
        "may_cross_stream_or_copy": may_cross_stream,
        "note": "GPU execution may overlap with host and other GPU work; this log records dispatch-time state, not kernel completion." if has_cuda else "No CUDA tensor detected; likely CPU-synchronous dispatch path.",
    }


def _should_log_op(op_name, before, after, result):
    # User-requested mode: log all ops for diffing CUDA vs ROCm memory behavior.
    if os.environ.get("CLI_AI_TRACE_ALL_OPS", "1").lower() in ("1", "true", "yes", "on"):
        return True
    name = str(op_name).lower()
    alloc_markers = ("empty", "zeros", "ones", "rand", "full", "arange", "linspace", "eye",
                     "new_", "like", "_to_copy", "to.", "resize", "set_", "alloc", "malloc", "cudnn", "miopen")
    if any(m in name for m in alloc_markers):
        return True
    # log if gpu allocation changed
    try:
        ba = before.get("gpu_alloc_gb")
        aa = after.get("gpu_alloc_gb")
        if ba is not None and aa is not None and abs(aa - ba) >= 0.0001:
            return True
    except Exception:
        pass
    # log if result contains large tensors being created
    for t in result:
        try:
            if t.numel() * t.element_size() >= 1024 * 1024:  # >=1MB
                return True
        except Exception:
            pass
    return False


def _install_dispatch_logger():
    try:
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
    except Exception as e:
        _log("dispatch_unavailable", error=str(e))
        return

    class TraceMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op_name = str(func)
            before = _mem_snapshot()
            t0 = time.perf_counter()
            try:
                r = func(*args, **kwargs)
            except Exception as e:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                after = _mem_snapshot()
                rts = []
                _log("op_error", op=op_name, error=str(e), error_type=type(e).__name__,
                     dispatch_ms=round(dt_ms, 3),
                     before=before, after=after,
                     args=_summarize_arg(args), kwargs=_summarize_arg(kwargs),
                     concurrency=_op_concurrency(op_name, args, kwargs, rts),
                     stack="".join(traceback.format_stack(limit=10)))
                raise
            dt_ms = (time.perf_counter() - t0) * 1000.0
            after = _mem_snapshot()
            try:
                rts = _result_tensors(r)
                if _should_log_op(op_name, before, after, rts):
                    rec = {
                        "op": op_name,
                        "dispatch_ms": round(dt_ms, 3),
                        "args": _summarize_arg(args),
                        "kwargs": _summarize_arg(kwargs),
                        "results": [_tensor_info(t) for t in rts[:8]],
                        "result_count": len(rts),
                        "before": before,
                        "after": after,
                        "concurrency": _op_concurrency(op_name, args, kwargs, rts),
                    }
                    # include stack for allocator/compute-sensitive ops (or always if requested)
                    if os.environ.get("CLI_AI_TRACE_STACK", "").lower() in ("1", "true", "yes", "on") or any(
                        m in op_name.lower() for m in ("empty", "alloc", "_to_copy", "resize", "linear", "conv", "matmul", "mm", "addmm", "attention", "scaled_dot_product")
                    ):
                        rec["stack"] = "".join(traceback.format_stack(limit=6))
                    _log("op", **rec)
            except Exception as e:
                _log("op_log_error", op=op_name, error=str(e))
            return r

    try:
        mode = TraceMode()
        mode.__enter__()
        _STATE["dispatch_mode"] = mode
        _log("dispatch_installed", mode=type(mode).__name__)
    except Exception as e:
        _log("dispatch_install_error", error=str(e), tb=traceback.format_exc())


def install_trace_from_env():
    if _STATE.get("installed"):
        return
    if os.environ.get("CLI_AI_TRACE", "").lower() not in ("1", "true", "yes", "on"):
        return

    log_path = os.environ.get("CLI_AI_TRACE_LOG")
    fp = None
    if log_path:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        fp = open(log_path, "a", encoding="utf-8")
    _STATE["log_file"] = fp
    _STATE["installed"] = True

    _log("trace_start", pid=os.getpid(), argv=sys.argv, cwd=os.getcwd(),
         python=sys.version, executable=sys.executable,
         env={k: v for k, v in os.environ.items() if k.startswith(("CLI_AI_", "HSA_", "HIP", "ROCM", "CUDA", "PYTORCH", "TORCH", "AMD_", "MIOPEN", "NCCL", "RUST_LOG"))})

    try:
        import torch
        info = {
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "torch_hip_version": getattr(torch.version, "hip", None),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        }
        if torch.cuda.is_available():
            try:
                info["device_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["device_total_memory_gb"] = _bytes_gb(props.total_memory)
                info["device_capability"] = getattr(props, "gcnArchName", None) or str(getattr(props, "major", "")) + "." + str(getattr(props, "minor", ""))
            except Exception as e:
                info["device_info_error"] = str(e)
        _log("torch_info", **info)
    except Exception as e:
        _log("torch_info_error", error=str(e))

    try:
        snap = _mem_snapshot()
        snap.update(_gpu_util())
        _log("initial_snapshot", **snap)
    except Exception:
        pass

    interval = float(os.environ.get("CLI_AI_TRACE_INTERVAL", "2"))
    t = threading.Thread(target=_sampler, args=(interval,), daemon=True, name="cli-ai-trace")
    t.start()
    _STATE["thread"] = t

    _install_dispatch_logger()

    def _close():
        _STATE["stop"].set()
        try:
            _log("trace_end", **_mem_snapshot())
        except Exception:
            pass
        try:
            if _STATE.get("log_file"):
                _STATE["log_file"].flush()
                _STATE["log_file"].close()
        except Exception:
            pass

    atexit.register(_close)
