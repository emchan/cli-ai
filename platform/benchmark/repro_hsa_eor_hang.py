#!/usr/bin/env python3
"""Reproducer for the intermittent end-of-run HSA copy spin on gfx1103.

Symptom being reproduced (see learnings/GFX1103.md, "compile-hot verification"):
after the mp4 is saved, FramePack's cleanup (`unload_complete_models` ->
`Module.to(cpu)` on multi-GB modules, then `torch.cuda.empty_cache()`) hangs:
the process busy-spins at ~100% CPU inside native `libhsa-runtime64` while the
GPU shows idle, with no amdgpu MES/reset messages. The mp4 is already written;
the hung process must be killed manually.

This script uses ONLY dummy weights (random tensors / random-init modules) -
no model files. It stress-loops the exact resource pattern of the hang:

  storm : repeated  allocate(GPU) -> matmul -> D2H copy -> free  cycles.
          Tests raw HSA D2H copy reliability under allocation churn.
  gtt   : like storm but the working set deliberately exceeds the VRAM
          aperture so every phase forces TTM/GTT eviction during the D2H
          copies (mimics the 27-31 GB GTT peaks of real runs).
  eor   : simulates the end-of-run sequence itself: build large modules,
          run compute, then the production cleanup order
          (`m.to(cpu)` per module, `empty_cache`, `gc.collect`, exit).

A watchdog thread monitors progress; if a phase exceeds --timeout seconds the
script dumps evidence (all-thread tracebacks, per-thread kernel stacks/wchan,
rocm-smi, GTT/VRAM counters, env) to --evidence-dir and exits with code 42
(HANG). Exit 0 = all phases completed within timeout.

Env knobs under test (set by the runner, read here only for the evidence log):
  HSA_ENABLE_SDMA, GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION,
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL, PYTORCH_HIP_ALLOC_CONF.
"""
import argparse
import gc
import os
import sys
import threading
import time

T_HANG = 42  # exit code meaning "watchdog saw a stall"


def log(msg):
    print(f"[repro {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Watchdog:
    """Fails the process (exit 42) if no progress for `timeout` seconds."""

    def __init__(self, timeout, evidence_dir, label):
        self.timeout = timeout
        self.evidence_dir = evidence_dir
        self.label = label
        self.last = time.monotonic()
        self.phase = "init"
        self.lock = threading.Lock()
        self.stalled = threading.Event()
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def beat(self, phase=None):
        with self.lock:
            self.last = time.monotonic()
            if phase is not None:
                self.phase = phase

    def _loop(self):
        while not self.stalled.wait(1.0):
            if time.monotonic() - self.last > self.timeout:
                self._dump()
                os._exit(T_HANG)

    def _dump(self):
        os.makedirs(self.evidence_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = os.path.join(self.evidence_dir, f"{self.label}-{stamp}")
        import faulthandler
        try:
            with open(base + ".traceback", "w") as f:
                faulthandler.dump_traceback(all_threads=True, file=f)
        except Exception as e:
            log(f"traceback dump failed: {e}")
        # Per-thread kernel view (stack/wchan need root; status is always ok).
        try:
            with open(base + ".proc-tasks", "w") as f:
                for tid_dir in sorted(os.listdir(f"/proc/{os.getpid()}/task")):
                    p = f"/proc/{os.getpid()}/task/{tid_dir}"
                    try:
                        with open(p + "/stack") as fs:
                            stack = fs.read()
                    except Exception as e:
                        stack = f"<{e}>"
                    try:
                        with open(p + "/wchan") as fw:
                            wchan = fw.read().strip()
                    except Exception:
                        wchan = "?"
                    f.write(f"--- tid {tid_dir} wchan={wchan}\n{stack}\n")
        except Exception as e:
            log(f"proc task dump failed: {e}")
        for name, cmd in (("rocm-smi", "rocm-smi --showuse --showmeminfo vram --showpower"),
                          ("gtt", "cat /sys/class/drm/card*/device/mem_info_gtt_used "
                                  "/sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null"),
                          ("dmesg", "dmesg | tail -40"),
                          ("maps-hsa", "grep -E 'hsa|rocm|amdgpu' /proc/self/maps | awk '{print $6}' | sort | uniq -c")):
            try:
                import subprocess
                out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
                with open(base + f".{name}.txt", "w") as f:
                    f.write(out.stdout + out.stderr)
            except Exception as e:
                log(f"{name} dump failed: {e}")
        with open(base + ".env.txt", "w") as f:
            for k in sorted(os.environ):
                if any(s in k for s in ("HSA", "GPU", "HIP", "ROCM", "TUNABLEOP", "PYTORCH")):
                    f.write(f"{k}={os.environ[k]}\n")
        log(f"HANG detected (phase={self.phase}); evidence in {base}.*")


def allocate(wd, gb, dtype, device):
    """Allocate ~gb GiB of GPU memory as one tensor."""
    n = int(gb * (1024 ** 3) / (2 if dtype in (torch.bfloat16, torch.float16) else 4))
    t = torch.empty(max(n, 1), device=device, dtype=dtype)
    t.normal_(0, 0.1)  # touch it so pages are resident
    return t


import torch  # noqa: E402  (after argparse-free module docstring import order)


def phase_storm(wd, args):
    dev = "cuda"
    dtype = torch.bfloat16
    ok = 0
    for i in range(args.iters):
        wd.beat(f"storm-{i}")
        t0 = time.monotonic()
        ts = [allocate(wd, args.gb / args.n_tensors, dtype, dev) for _ in range(args.n_tensors)]
        # a bit of compute so queues are non-trivial
        for _ in range(args.compute_batches):
            _ = ts[0] @ ts[0].t() if ts[0].shape[0] >= 4096 else ts[0][:4096] @ ts[0][:4096].t()
        torch.cuda.synchronize()
        t_compute = time.monotonic() - t0
        t0 = time.monotonic()
        cpu = [t.to("cpu") for t in ts]  # the D2H copies the hang lives in
        torch.cuda.synchronize()
        t_copy = time.monotonic() - t0
        t0 = time.monotonic()
        del ts, cpu
        torch.cuda.empty_cache()
        gc.collect()
        t_free = time.monotonic() - t0
        wd.beat()
        ok += 1
        if args.verbose or (i + 1) % 25 == 0:
            log(f"storm iter {i+1}/{args.iters}: compute {t_compute:.2f}s "
                f"d2h {t_copy:.2f}s free {t_free:.2f}s "
                f"gtt_used={_gtt_used()/2**30:.1f}GiB")
    log(f"storm done: {ok} iters")
    return 0


def phase_gtt(wd, args):
    """Working set deliberately exceeds the aperture: forces eviction churn."""
    dev = "cuda"
    dtype = torch.bfloat16
    # total GPU footprint per phase ~ args.gb (default large, e.g. 24 GiB)
    for i in range(args.iters):
        wd.beat(f"gtt-{i}")
        t0 = time.monotonic()
        ts = [allocate(wd, args.gb / args.n_tensors, dtype, dev) for _ in range(args.n_tensors)]
        torch.cuda.synchronize()
        t_alloc = time.monotonic() - t0
        t0 = time.monotonic()
        cpu = [t.to("cpu") for t in ts]
        torch.cuda.synchronize()
        t_copy = time.monotonic() - t0
        t0 = time.monotonic()
        del ts, cpu
        torch.cuda.empty_cache()
        gc.collect()
        t_free = time.monotonic() - t0
        wd.beat()
        if args.verbose or (i + 1) % 10 == 0:
            log(f"gtt iter {i+1}/{args.iters}: alloc {t_alloc:.2f}s d2h {t_copy:.2f}s "
                f"free {t_free:.2f}s gtt_used={_gtt_used()/2**30:.1f}GiB")
    log(f"gtt done: {args.iters} iters")
    return 0


def _big_module(params_mb, dtype):
    n = params_mb * 1024 * 1024 // 2 if dtype in (torch.bfloat16, torch.float16) else params_mb * 1024 * 1024 // 4
    m = torch.nn.Sequential(
        torch.nn.Linear(3072, 3072, dtype=dtype),
        torch.nn.GELU(),
        torch.nn.Linear(3072, 3072, dtype=dtype),
    ).to("cuda")
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.02)
    return m


def phase_eor(wd, args):
    """Simulate the production end-of-run: big modules, compute, then the
    exact cleanup order used by unload_complete_models + empty_cache.
    Loops --iters times (each cycle = build -> compute -> cleanup -> exit-like)."""
    dev = "cuda"
    dtype = torch.bfloat16
    for cycle in range(args.iters):
        wd.beat(f"eor-build-{cycle}")
        mods = [_big_module(args.module_mb, dtype) for _ in range(args.n_tensors)]
        torch.cuda.synchronize()
        x = torch.randn(args.seq, 3072, device=dev, dtype=dtype)
        wd.beat(f"eor-compute-{cycle}")
        for _ in range(args.compute_batches):
            for m in mods:
                x = m(x)
            torch.cuda.synchronize()
        # production cleanup order (diffusers_helper.memory.unload_complete_models)
        wd.beat(f"eor-unload-{cycle}")
        for m in mods:
            m.to(device="cpu")  # <-- the documented hang site (Module.to -> libhsa spin)
        torch.cuda.empty_cache()
        gc.collect()
        wd.beat()
        if args.verbose or (cycle + 1) % 10 == 0:
            log(f"eor cycle {cycle+1}/{args.iters} gtt_used={_gtt_used()/2**30:.1f}GiB")
    log(f"eor done: {args.iters} cycles")
    return 0


def _gtt_used():
    import glob
    tot = 0
    for p in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        try:
            with open(p) as f:
                tot += int(f.read().strip())
        except Exception:
            pass
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["storm", "gtt", "eor"], default="storm")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--gb", type=float, default=4.0, help="working set GiB per phase")
    ap.add_argument("--module-mb", type=int, default=2048, help="eor: MB per module")
    ap.add_argument("--n-tensors", type=int, default=4)
    ap.add_argument("--seq", type=int, default=17962)
    ap.add_argument("--compute-batches", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=120.0, help="stall detector seconds")
    ap.add_argument("--evidence-dir", default="logs/perf/hsa-hang-repro/evidence")
    ap.add_argument("--label", default=os.environ.get("REPRO_LABEL", "run"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        log("no cuda device; abort")
        return 1
    torch.cuda.set_device(0)
    log(f"mode={args.mode} iters={args.iters} gb={args.gb} timeout={args.timeout}s "
        f"device={torch.cuda.get_device_name(0)} torch={torch.__version__} "
        f"hip={getattr(torch.version, 'hip', None)}")
    log("env: " + " ".join(f"{k}={v}" for k, v in sorted(os.environ.items())
                            if any(s in k for s in ("HSA", "GPU_MAX", "HIP", "ROCM", "PYTORCH_HIP"))))
    wd = Watchdog(args.timeout, args.evidence_dir, args.label)
    t0 = time.monotonic()
    rc = {"storm": phase_storm, "gtt": phase_gtt, "eor": phase_eor}[args.mode](wd, args)
    wd.beat("done")
    log(f"mode={args.mode} completed rc={rc} in {time.monotonic()-t0:.1f}s")
    return rc


if __name__ == "__main__":
    sys.exit(main())
