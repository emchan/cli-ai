#!/usr/bin/env python3
"""AMD GPU correctness/stability tester for the gfx1103 (780M) machine.

Sections (each reports PASS / FAIL / SKIP):
  1. System & GPU info      - kernel, GTT cmdline, rocm-smi, rocminfo
  2. Journal reset analysis - GPU wedges/resets, MES errors (host only)
  3. Vulkan enumeration     - vulkaninfo RADV device check
  4. HIP native correctness - compiles/runs hip_correctness_test.cpp
                              (vectorAdd, rocBLAS GEMM vs CPU, alloc churn)
  5. HIP mmap/GTT paths     - compiles/runs hip_mmap_gtt_test.cpp
                              (hipHostMallocMapped coherence, file-mmap +
                              hipHostRegisterMapped, churn, 4 GiB aggregate)
  6. ROCm torch correctness - GEMM/conv2d/conv3d/SDPA(math) vs CPU refs,
                              launch/alloc churn (needs the built torch venv)
  7. Stress + reset delta   - repeated large GEMMs; counts new GPU resets
                              in the journal during the loop (host only)
  8. Vulkan compute         - compiles vulkan_compute.comp with
                              glslangValidator and runs
                              vulkan_compute_test.cpp (dispatch + verify)
  9. GPU state              - sysfs DPM/memory state, devcoredump
                              presence, debugfs firmware info (root
                              where required), KFD topology,
                              /var/crash files; also snapshotted
                              before/after the generation-pattern
                              section.
 10. Generation pattern     - reproduces the demo failure pattern:
                              per step: CPU->GPU weight transfers
                              (DynamicSwap-style), large GEMM
                              (17226x3072x3072), RMSNorm pow/mean,
                              masked SDPA (mem-efficient, seq 5120),
                              large conv2d (544x704), empty_cache.
                              Then a child process running the same
                              loop is SIGKILLed mid-work (the MES
                              REMOVE_QUEUE wedge trigger suspected
                              from journal analysis); reports launch
                              failures, journal reset delta, and
                              post-kill kernel health. WARNING: this
                              section intentionally stresses the GPU
                              into the wedging regime; expect FAIL
                              while the bug is present. Host only
                              for the reset-delta part.

Usage:
  # on host, with built torch venv:
  LD_LIBRARY_PATH=$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
    ./build-gfx1103/torch-venv/bin/python platform/benchmark/tester/amd_gpu_tester.py

  # HIP/Vulkan sections are most reliable inside the ROCm dev container
  # (host ROCm 10.2 core ships no HIP headers; host has no Vulkan shader
  # toolchain). --install-vulkan-deps apt-installs the Vulkan toolkit
  # (vulkan-tools, mesa-vulkan-drivers, libvulkan-dev, glslang-tools):
  ./cli-ai-podman.sh bash -lc 'python3 /work/platform/benchmark/tester/amd_gpu_tester.py --install-vulkan-deps --skip-torch'
  # full run in container including torch correctness (built venv):
  ./cli-ai-podman.sh bash -lc 'apt-get install -y -qq vulkan-tools mesa-vulkan-drivers libvulkan-dev glslang-tools && /work/build-gfx1103/torch-venv/bin/python /work/platform/benchmark/tester/amd_gpu_tester.py'

Exit code: 0 = all executed sections PASS, 1 = any FAIL.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

RESULTS = []  # (section, status, detail)


def _amdgpu_drm_device():
    import glob
    for d in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        try:
            if os.path.basename(os.path.realpath(os.path.join(d, "driver"))) == "amdgpu":
                return d
        except OSError:
            pass
    return "/sys/class/drm/card0/device"


def report(section, status, detail=""):
    RESULTS.append((section, status, detail))
    suffix = f" — {detail}" if detail else ""
    print(f"[{status}] {section}{suffix}", flush=True)


def run(cmd, timeout=300, env=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT"
    except Exception as e:
        return -1, f"{type(e).__name__}: {e}"


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def journal_resets(since="today"):
    """Count 'GPU reset begin' lines in kernel journal; None if unavailable."""
    rc, out = run(["journalctl", "-k", "--since", "today", "--no-pager"], timeout=60)
    if rc != 0:
        return None, ""
    begins = [l for l in out.splitlines() if "GPU reset begin" in l]
    mes = [l for l in out.splitlines() if "MES failed to respond" in l]
    first = begins[0][:19] if begins else "-"
    last = begins[-1][:19] if begins else "-"
    detail = f"resets_today={len(begins)} mes_remove_queue_failures={len(mes)} first={first} last={last}"
    return len(begins), detail



def _read_text(path, limit=65536):
    try:
        with open(path, "rb") as f:
            data = f.read(limit)
        return data.decode(errors="replace").strip()
    except OSError:
        return None


def gpu_state_snapshot():
    """Collect readable AMD GPU state (sysfs/KFD/debugfs/devcoredump presence).

    Never reads devcoredump/data content (reading consumes the dump);
    only stats it. Debugfs register/firmware dumps are root-only on
    most kernels — failures there are reported with the sudo command
    needed, not treated as tester errors.
    """
    import glob as _glob

    snap = {"sysfs": {}, "kfd": {}, "debugfs": {}, "crash_files": []}
    cards = sorted(
        c for c in _glob.glob("/sys/class/drm/card[0-9]*")
        if os.path.isdir(os.path.join(c, "device"))
    )
    snap["cards"] = [os.path.basename(c) for c in cards]
    fields = [
        "mem_info_gtt_total", "mem_info_gtt_used",
        "mem_info_vis_vram_total", "mem_info_vis_vram_used",
        "power_state", "fw_version", "gpu_busy_percent",
        "pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk", "pp_dpm_state",
        "pp_cur_state",
    ]
    snap["devcoredump_exists"] = False
    snap["devcoredump_path"] = None
    snap["devcoredump_size"] = None
    for card in cards:
        dev = os.path.join(card, "device")
        vals = {}
        for fname in fields:
            v = _read_text(os.path.join(dev, fname), 4096)
            if v:
                vals[fname] = v[:300]
        snap["sysfs"][os.path.basename(card)] = vals
        dc_dir = os.path.join(dev, "devcoredump")
        if os.path.isdir(dc_dir):
            snap["devcoredump_exists"] = True
            snap["devcoredump_path"] = os.path.join(dc_dir, "data")
            try:
                snap["devcoredump_size"] = os.path.getsize(snap["devcoredump_path"])
            except OSError:
                snap["devcoredump_size"] = None
        ras = os.path.join(dev, "ras")
        if os.path.isdir(ras):
            snap["ras_dir"] = ras
            for fn in sorted(os.listdir(ras))[:10]:
                v = _read_text(os.path.join(ras, fn), 2048)
                if v:
                    snap.setdefault("ras", {})[fn] = v[:200]
    # debugfs: /sys/kernel/debug/dri/<pci>/amdgpu_* (usually root-only)
    try:
        entries = os.listdir("/sys/kernel/debug/dri")
        snap["debugfs"]["entries"] = entries[:10]
        for ent in entries:
            base = os.path.join("/sys/kernel/debug/dri", ent)
            if not os.path.isdir(base):
                continue
            for fname in ("amdgpu_fw_info", "amdgpu_pm_info"):
                # debugfs reads can block indefinitely on this kernel/GPU
                # (observed 2026-12-12) — always go through timeout(1).
                _rc, _out = run(["timeout", "3", "cat", os.path.join(base, fname)], timeout=10)
                v = _out if _rc == 0 else None
                if v:
                    keep = [
                        ln for ln in v.splitlines()
                        if any(k in ln for k in ("MES", "PSP", "GFX", "SDMA", "VCN", "JPEG", "fw", "FW", "version"))
                    ][:25]
                    snap["debugfs"][ent + "/" + fname] = keep
    except PermissionError:
        snap["debugfs"]["error"] = "permission denied reading /sys/kernel/debug/dri (need root, see sudo hints in report)"
    except OSError as e:
        snap["debugfs"]["error"] = str(e)
    # KFD topology (readable unprivileged)
    try:
        for nd in sorted(os.listdir("/sys/class/kfd/kfd/topology/nodes")):
            props = _read_text(os.path.join("/sys/class/kfd/kfd/topology/nodes", nd, "properties"), 8192)
            if props:
                d = {}
                for line in props.splitlines():
                    parts = line.rsplit(None, 1)
                    if len(parts) == 2:
                        d[parts[0]] = parts[1]
                snap["kfd"][nd] = {
                    k: d.get(k) for k in (
                        "simd_count", "gfx_target_version", "max_waves_per_simd",
                        "lds_size_in_kb", "gds_size_in_kb", "num_gws",
                        "vendor_id", "device_id", "wave_front_size",
                    )
                }
    except OSError:
        pass
    # apport crash files (metadata only)
    try:
        for fn in sorted(os.listdir("/var/crash")):
            pp = os.path.join("/var/crash", fn)
            try:
                sz = os.path.getsize(pp)
            except OSError:
                sz = -1
            snap["crash_files"].append((fn, sz))
    except OSError:
        pass
    return snap


def section_gpu_state(label="gpu-state"):
    snap = gpu_state_snapshot()
    parts = []
    for card, vals in snap.get("sysfs", {}).items():
        for k, v in vals.items():
            parts.append(f"{card}/{k}={v}")
    if snap.get("kfd"):
        parts.append(f"kfd={snap['kfd']}")
    if snap.get("ras"):
        parts.append(f"ras={snap['ras']}")
    if snap.get("crash_files"):
        parts.append(f"/var/crash={snap['crash_files'][:4]}")
    dbg_keys = [k for k in snap.get("debugfs", {}) if k not in ("error", "entries")]
    if dbg_keys:
        parts.append("debugfs=" + str({k: snap["debugfs"][k] for k in dbg_keys})[:500])
    elif "error" in snap.get("debugfs", {}):
        parts.append(
            "debugfs: " + snap["debugfs"]["error"]
            + " | sudo ls /sys/kernel/debug/dri/<pci>/ ; sudo cat /sys/kernel/debug/dri/<pci>/amdgpu_fw_info"
        )
    # Surface debugfs/root hints first so truncation cannot hide them.
    _dbg = [x for x in parts if x.startswith("debugfs")]
    parts = _dbg + [x for x in parts if not x.startswith("debugfs")]
    status = "PASS"
    detail = "; ".join(parts)[:900]
    if snap.get("devcoredump_exists"):
        dc_note = (
            f"DEVCOREDUMP PRESENT at {snap.get('devcoredump_path')} "
            f"size={snap.get('devcoredump_size')} — copy ASAP (reading consumes it): "
            f"sudo cp {snap.get('devcoredump_path')} /tmp/devcoredump.bin"
        )
        detail = dc_note + ("; " + detail if detail else "")
        status = "FAIL"
    if _in_container():
        status = "SKIP" if status == "PASS" else status
        detail = ("in-container snapshot (host sysfs visible; journal/debugfs limited) " + detail)[:900]
    report(label, status, detail)
    return snap


def section_system():
    name = "system/gpu-info"
    lines = []
    try:
        with open("/proc/cmdline") as f:
            cmdline = f.read()
        m = re.search(r"amdgpu\.gttsize=(\d+)", cmdline)
        lines.append(f"gttsize_cmdline={m.group(1) + 'MiB' if m else 'default'}")
    except OSError:
        pass
    _gpu_dev = _amdgpu_drm_device()
    for p in (os.path.join(_gpu_dev, "mem_info_gtt_total"),
              os.path.join(_gpu_dev, "mem_info_vis_vram_total")):
        try:
            with open(p) as f:
                lines.append(f"{os.path.basename(p)}={f.read().strip()}")
        except OSError:
            pass
    rc, out = run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"], timeout=60)
    if rc == 0:
        for key in ("Card Series", "GFX Version", "VRAM Total", "VRAM Used"):
            for line in out.splitlines():
                if key in line:
                    lines.append(line.strip())
                    break
    rc, out = run(["rocminfo"], timeout=120)
    if rc == 0:
        agents = len(re.findall(r"Agent .*?Name:", out))
        gfx = set(re.findall(r"Name:\s+(gfx\d+)", out))
        lines.append(f"rocminfo agents~{agents} gfx_targets={sorted(gfx)}")
    rc, out = run(["uname", "-r"], timeout=10)
    if rc == 0:
        lines.append(f"kernel={out.strip()}")
    if lines:
        report(name, "PASS", "; ".join(lines[:8]))
    else:
        report(name, "SKIP", "no rocm-smi/rocminfo/sysfs data (run on host)")


def _in_container():
    return os.path.exists("/run/.containerenv") or os.path.exists("/.dockerenv")


def section_journal():
    name = "journal-resets"
    if _in_container():
        report(name, "SKIP", "in-container: host kernel journal not visible")
        return
    n, detail = journal_resets()
    if n is None:
        report(name, "SKIP", "journalctl unavailable (in-container?)")
    elif n == 0:
        report(name, "PASS", detail)
    else:
        # Resets are recoverable but a high count indicates wedging under load.
        report(name, "FAIL" if n > 20 else "PASS", detail + " (see GFX1103.md 2026-12-12)")


VULKAN_PKGS = ["vulkan-tools", "libvulkan1", "mesa-vulkan-drivers",
              "libvulkan-dev", "glslang-tools", "spirv-tools"]


def ensure_vulkan_tools():
    """Optionally apt-install the Vulkan toolkit (--install-vulkan-deps)."""
    if not args_install_vulkan_deps:
        return
    if shutil.which("vulkaninfo") and shutil.which("glslangValidator"):
        return
    apt = shutil.which("apt-get")
    if not apt:
        print("[SKIP] --install-vulkan-deps: apt-get not found", flush=True)
        return
    prefix = [] if os.geteuid() == 0 else (["sudo", "-n"] if shutil.which("sudo") else None)
    if prefix is None:
        print("[SKIP] --install-vulkan-deps: need root or passwordless sudo", flush=True)
        return
    print("[..] installing Vulkan toolkit via apt: " + " ".join(VULKAN_PKGS), flush=True)
    run(prefix + [apt, "update", "-qq"], timeout=300)
    rc, out = run(prefix + [apt, "install", "-y", "-qq"] + VULKAN_PKGS, timeout=900)
    print(f"[..] apt install rc={rc}", flush=True)


def section_vulkan():
    name = "vulkan-enumeration"
    ensure_vulkan_tools()
    if not shutil.which("vulkaninfo"):
        report(name, "SKIP", "vulkaninfo not installed")
        return
    rc, out = run(["vulkaninfo", "--summary"], timeout=120)
    m = re.search(r"deviceName\s+=\s+(.*RADV.*)", out)
    api = re.search(r"apiVersion\s+=\s+([\d.]+)", out)
    drv = re.search(r"driverInfo\s+=\s+(.*)", out)
    if rc == 0 and m:
        report(name, "PASS", f"{m.group(1).strip()} api={api.group(1) if api else '?'} {drv.group(1).strip() if drv else ''}")
    else:
        report(name, "FAIL", f"vulkaninfo rc={rc}, no RADV device found")


def section_vulkan_compute():
    name = "vulkan-compute"
    ensure_vulkan_tools()
    glslang = shutil.which("glslangValidator")
    gxx = shutil.which("g++")
    if not glslang or not gxx:
        report(name, "SKIP", f"glslangValidator/g++ missing (glslang={glslang} g++={gxx}); use --install-vulkan-deps in container")
        return
    root = repo_root()
    shader = os.path.join(root, "platform", "benchmark", "tester", "vulkan_compute.comp")
    src = os.path.join(root, "platform", "benchmark", "tester", "vulkan_compute_test.cpp")
    if not (os.path.isfile(shader) and os.path.isfile(src)):
        report(name, "SKIP", "vulkan_compute.comp/cpp missing")
        return
    tmp = tempfile.mkdtemp(prefix="amd_gpu_tester_vk_")
    spv = os.path.join(tmp, "vk.spv")
    rc, out = run([glslang, "-V", shader, "-o", spv], timeout=120)
    if rc != 0:
        report(name, "SKIP", f"shader compile failed: {' | '.join(out.strip().splitlines()[-2:])[:250]}")
        return
    exe = os.path.join(tmp, "vulkan_compute_test")
    rc, out = run([gxx, "-O2", "-std=c++17", src, "-o", exe, "-lvulkan"], timeout=300)
    if rc != 0:
        report(name, "SKIP", f"C++ compile failed (libvulkan-dev?): {' | '.join(out.strip().splitlines()[-2:])[:250]}")
        return
    rc, out = run([exe, spv], timeout=300)
    passes = len(re.findall(r"PASS", out))
    fails = len(re.findall(r"FAIL", out))
    interesting = [l for l in out.splitlines() if "Vulkan compute" in l or "using:" in l]
    detail = "; ".join(interesting)[:300] if interesting else out.strip().splitlines()[-1][:250] if out.strip() else f"rc={rc}"
    report(name, "PASS" if rc == 0 and not fails and passes else "FAIL", f"rc={rc} {detail}")


def _compile_and_run_cpp(src, exe_name, extra_ld, timeout=600):
    """Compile a HIP C++ test with hipcc and run it. Returns (status, detail)."""
    hipcc = shutil.which("hipcc")
    if not hipcc:
        return "SKIP", "hipcc not found"
    tmp = tempfile.mkdtemp(prefix="amd_gpu_tester_")
    exe = os.path.join(tmp, exe_name)
    # Compiler search paths: our install/include for headers (rocblas.h etc.)
    # and every extra_ld dir as -L. extra_ld used to be applied ONLY to the
    # run-time LD_LIBRARY_PATH, so -lrocblas failed wherever no unversioned
    # system .so existed (container without rocblas-dev, 2026-12-20).
    cmd = [hipcc, "-O2", "-std=c++17"]
    inc = os.path.join(repo_root(), "build-gfx1103", "install", "include")
    if os.path.isdir(inc):
        cmd.append(f"-I{inc}")
    cmd += [f"-L{p}" for p in extra_ld if p]
    cmd += [src, "-o", exe]
    if "correctness" in exe_name:
        cmd.append("-lrocblas")
    rc, out = run(cmd, timeout=300)
    if rc != 0:
        tail = " | ".join(out.strip().splitlines()[-3:])
        return "SKIP", f"compile failed (headers?): {tail[:300]}"
    env = dict(os.environ)
    root = repo_root()
    parts = [p for p in extra_ld if p]
    if parts:
        env["LD_LIBRARY_PATH"] = ":".join(parts + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    rc, out = run([exe], timeout=timeout, env=env)
    # C++ tests print PASS/FAIL per sub-check and a DONE marker.
    fails = re.findall(r"FAIL", out)
    passes = len(re.findall(r"PASS", out))
    if rc == 0 and not fails and passes:
        return "PASS", f"{passes} checks passed"
    return "FAIL", f"rc={rc} passes={passes} fails={len(fails)} tail: {' | '.join(out.strip().splitlines()[-3:])[:300]}"


def section_hip():
    if args_skip_hip:
        report("hip-native", "SKIP", "--skip-hip")
        report("hip-mmap-gtt", "SKIP", "--skip-hip")
        return
    root = repo_root()
    install_lib = os.path.join(root, "build-gfx1103", "install", "lib")
    extra = [install_lib, "/opt/rocm/lib", "/opt/rocm-7.2.0/lib"]
    src = os.path.join(root, "platform", "benchmark", "tester", "hip_correctness_test.cpp")
    if os.path.isfile(src):
        report("hip-native", *_compile_and_run_cpp(src, "hip_correctness_test", extra))
    else:
        report("hip-native", "SKIP", "hip_correctness_test.cpp missing")
    src = os.path.join(root, "platform", "benchmark", "tester", "hip_mmap_gtt_test.cpp")
    if os.path.isfile(src):
        report("hip-mmap-gtt", *_compile_and_run_cpp(src, "hip_mmap_gtt_test", extra))
    else:
        report("hip-mmap-gtt", "SKIP", "hip_mmap_gtt_test.cpp missing")


def section_torch():
    name = "rocm-torch-correctness"
    if args_skip_torch:
        report(name, "SKIP", "--skip-torch")
        return
    try:
        import torch
        import torch.nn.functional as F
    except Exception as e:
        report(name, "SKIP", f"torch not importable ({type(e).__name__}); use build-gfx1103/torch-venv/bin/python")
        return
    if not torch.cuda.is_available():
        report(name, "SKIP", "torch.cuda not available (CPU build?)")
        return
    checks = []

    def chk(label, gpu, cpu, tol):
        err = (gpu.float().cpu() - cpu.float()).abs().max().item()
        checks.append((label, err, err < tol))

    torch.manual_seed(0)
    a = torch.randn(512, 512); b = torch.randn(512, 512)
    chk("fp32-gemm", a.cuda() @ b.cuda(), a @ b, 1e-3)
    chk("bf16-gemm", a.bfloat16().cuda() @ b.bfloat16().cuda(), a @ b, 0.5)
    x = torch.randn(2, 16, 37, 41); w = torch.randn(8, 16, 3, 3); bias = torch.randn(8)
    chk("conv2d", F.conv2d(x.cuda(), w.cuda(), bias.cuda(), padding=1), F.conv2d(x, w, bias, padding=1), 1e-4)
    x3 = torch.randn(1, 8, 5, 17, 19); w3 = torch.randn(4, 8, 3, 3, 3)
    chk("conv3d", F.conv3d(x3.cuda(), w3.cuda(), padding=1), F.conv3d(x3, w3, padding=1), 1e-4)
    q = torch.randn(2, 4, 64, 32); k = torch.randn(2, 4, 64, 32); v = torch.randn(2, 4, 64, 32)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    o = F.scaled_dot_product_attention(q.cuda(), k.cuda(), v.cuda())
    ref = torch.softmax((q @ k.transpose(-1, -2)) / (32 ** 0.5), dim=-1) @ v
    chk("sdpa-math", o, ref, 1e-4)
    # launch/alloc churn
    churn_fail = ""
    for i in range(50):
        try:
            t = torch.randn(256, 1024, device="cuda") @ torch.randn(1024, 256, device="cuda")
            torch.cuda.synchronize()
            del t
        except Exception as e:
            churn_fail = f"iter{i}: {type(e).__name__}: {str(e)[:120]}"
            break
    checks.append(("launch-churn-50", 0 if not churn_fail else 1, not churn_fail))
    bad = [c for c in checks if not c[2]]
    detail = "; ".join(f"{n} err={e:.2g}" for n, e, _ in checks)
    if churn_fail:
        detail += f" churn_fail={churn_fail}"
    report(name, "FAIL" if bad else "PASS", detail)


def _gen_workload_step(torch, F, step, sdpa_state):
    """One generation-like step. Returns op name on failure, else None via exception tagging."""
    # DynamicSwap-style weight transfers: many CPU-resident bf16
    # weights swapped to GPU and used, per step (real generation
    # swaps ~60 transformer blocks per diffusion step).
    x = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)
    for _b in range(32):
        w = torch.randn(3072, 3072, dtype=torch.bfloat16).cuda()
        y = x @ w
        del w, y
    torch.cuda.synchronize()
    # RMSNorm pow/mean (dit_common hot path where launch failures surfaced)
    _ = x.float().pow(2).mean(-1, keepdim=True)
    torch.cuda.synchronize()
    # Masked SDPA, mem-efficient backend, seq=5120 head_dim=512 (VAE mid-attn shape)
    if sdpa_state["q"] is None:
        torch.manual_seed(1)
        sdpa_state["q"] = torch.randn(1, 1, 5120, 512, device="cuda", dtype=torch.float16)
        idx = torch.arange(1, 6, device="cuda").repeat_interleave(1024)
        mx, my = torch.meshgrid(idx, idx, indexing="xy")
        sdpa_state["mask"] = torch.where(mx <= my, 0, -float("inf")).to(torch.float16).unsqueeze(0)
    q = sdpa_state["q"]
    _ = F.scaled_dot_product_attention(q, q, q, attn_mask=sdpa_state["mask"])
    torch.cuda.synchronize()
    # Large conv2d at VAE-decoder final resolution
    c = F.conv2d(
        torch.randn(17, 128, 544, 704, device="cuda", dtype=torch.bfloat16) * 0.1,
        torch.randn(3, 128, 3, 3, device="cuda", dtype=torch.bfloat16) * 0.01,
        padding=1,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    del x


def section_generation_pattern():
    name = "generation-pattern"
    if args_skip_generation:
        report(name, "SKIP", "--skip-generation-pattern")
        return
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        report(name, "SKIP", "torch not importable (needs built venv python)")
        return
    if not torch.cuda.is_available():
        report(name, "SKIP", "torch.cuda unavailable")
        return
    # Enable mem-efficient SDPA (the backend generation uses for masked attn)
    try:
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.enable_flash_sdp(False)
    except Exception:
        pass

    before, _ = journal_resets()
    snap_before = gpu_state_snapshot()
    steps = args_gen_steps
    fail_info = ""
    sdpa_state = {"q": None, "mask": None}
    # Hold ~16 GiB of GPU (GTT) allocations for the whole section,
    # mimicking preserved DynamicSwap transformer weights resident
    # during sampling; per-step allocations then churn in the
    # remaining fragmented space, as at real step 0.
    held = []
    try:
        for _h in range(args_gen_hold_gb):
            held.append(torch.empty(1024 * 1024 * 1024, device="cuda", dtype=torch.uint8))
    except Exception as e:
        fail_info = f"hold-alloc: {type(e).__name__}: {str(e)[:160]}"
        held = []
    t0 = time.time()
    for step in range(steps):
        try:
            if held:
                _ = held[step % len(held)].sum()
            _gen_workload_step(torch, F, step, sdpa_state)
        except Exception as e:
            fail_info = f"in-process step{step}: {type(e).__name__}: {str(e)[:160]}"
            break
    inproc_ok = not fail_info
    print(f"  generation-pattern in-process: {'OK' if inproc_ok else fail_info} ({time.time()-t0:.1f}s, {steps} steps)", flush=True)

    # Child-kill phase: spawn a subprocess looping the same workload,
    # SIGKILL it mid-flight (the suspected MES REMOVE_QUEUE trigger),
    # then probe kernel health in this process.
    # Skipped in-container only because the host journal isn't visible;
    # set AMD_GPU_TESTER_FORCE_KILL=1 to run it anyway (journal deltas
    # become unknown; the host-side wedge_loop checks the journal).
    kill_info = ""
    resets_during_kill = None
    if not _in_container() or os.environ.get("AMD_GPU_TESTER_FORCE_KILL") == "1":
        child_src = _gen_child_source()
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/tmp") as f:
            f.write(child_src)
            child_path = f.name
        before_kill, _ = journal_resets()
        proc = subprocess.Popen([sys.executable, child_path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(args_gen_kill_delay)
        try:
            proc.kill()  # SIGKILL with kernels queued — the wedge trigger
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except Exception:
            pass
        time.sleep(3)  # let any reset complete
        after_kill, _ = journal_resets()
        if before_kill is not None and after_kill is not None:
            resets_during_kill = after_kill - before_kill
        # post-kill health probe in this process
        health = "ok"
        try:
            a = torch.randn(512, 512, device="cuda")
            _ = a @ a
            torch.cuda.synchronize()
            big = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)
            w2 = torch.randn(3072, 3072, device="cuda", dtype=torch.bfloat16)
            _ = big @ w2
            torch.cuda.synchronize()
            del a, big, w2
        except Exception as e:
            health = f"{type(e).__name__}: {str(e)[:160]}"
        kill_info = (f"child SIGKILL after {args_gen_kill_delay}s; resets_during_kill={resets_during_kill}; "
                     f"post-kill health={'OK' if health == 'ok' else health}")
        print(f"  generation-pattern kill phase: {kill_info}", flush=True)
        try:
            os.unlink(child_path)
        except OSError:
            pass
    else:
        kill_info = "kill phase skipped in-container (no host journal)"

    del held
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    after, _ = journal_resets()
    delta = (after - before) if (before is not None and after is not None) else None
    detail_parts = []
    if not inproc_ok:
        detail_parts.append(fail_info)
    else:
        detail_parts.append(f"in-process {steps} steps OK")
    detail_parts.append(kill_info)
    detail_parts.append(f"gpu_resets_total={delta if delta is not None else 'unknown(in-container)'}")
    failed = (not inproc_ok) or (resets_during_kill or 0) > 0 or (delta or 0) > 0
    # post-kill health failure also counts (encoded in kill_info when in-process
    # probe failed) — apply in-container too when the kill phase was forced
    if kill_info and "post-kill health=OK" not in kill_info:
        failed = True
    snap_after = gpu_state_snapshot()
    detail_parts.append(
        f"devcoredump_before={snap_before.get('devcoredump_exists')} "
        f"devcoredump_after={snap_after.get('devcoredump_exists')}"
        + (f" path_after={snap_after.get('devcoredump_path')} size={snap_after.get('devcoredump_size')}" if snap_after.get("devcoredump_exists") else "")
    )
    if snap_after.get("devcoredump_exists") and not snap_before.get("devcoredump_exists"):
        failed = True
    report(name, "FAIL" if failed else "PASS", "; ".join(detail_parts)[:900])


def _gen_child_source():
    return (
        "import torch, torch.nn.functional as F, time, sys\n"
        "torch.backends.cuda.enable_mem_efficient_sdp(True)\n"
        "torch.backends.cuda.enable_math_sdp(True)\n"
        "sd={'q':None,'mask':None}\n"
        "held=[torch.empty(1024*1024*1024,device='cuda',dtype=torch.uint8) for _ in range(16)]\n"
        "step=0\n"
        "while True:\n"
        "    _=held[step%len(held)].sum(); torch.cuda.synchronize()\n"
        "    x=torch.randn(17226,3072,device='cuda',dtype=torch.bfloat16)\n"
        "    for _b in range(32):\n"
        "        w=torch.randn(3072,3072,dtype=torch.bfloat16).cuda(); y=x@w; del w,y\n"
        "    torch.cuda.synchronize()\n"
        "    _=x.float().pow(2).mean(-1,keepdim=True); torch.cuda.synchronize()\n"
        "    if sd['q'] is None:\n"
        "        sd['q']=torch.randn(1,1,5120,512,device='cuda',dtype=torch.float16)\n"
        "        idx=torch.arange(1,6,device='cuda').repeat_interleave(1024)\n"
        "        mx,my=torch.meshgrid(idx,idx,indexing='xy')\n"
        "        sd['mask']=torch.where(mx<=my,0,-float('inf')).to(torch.float16).unsqueeze(0)\n"
        "    q=sd['q']; _=F.scaled_dot_product_attention(q,q,q,attn_mask=sd['mask']); torch.cuda.synchronize()\n"
        "    c=F.conv2d(torch.randn(17,128,544,704,device='cuda',dtype=torch.bfloat16)*0.1, torch.randn(3,128,3,3,device='cuda',dtype=torch.bfloat16)*0.01, padding=1)\n"
        "    torch.cuda.synchronize(); torch.cuda.empty_cache()\n"
        "    del x,c; step+=1\n"
        "    print(f'child step {step} ok',flush=True)\n"
    )


def section_stress():
    name = "stress-reset-delta"
    if args_stress_iters <= 0:
        report(name, "SKIP", "--stress-iters=0")
        return
    try:
        import torch
    except Exception:
        report(name, "SKIP", "torch not importable")
        return
    if not torch.cuda.is_available():
        report(name, "SKIP", "torch.cuda unavailable")
        return
    before, _ = journal_resets()
    fails = 0
    for i in range(args_stress_iters):
        try:
            x = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(3072, 3072, device="cuda", dtype=torch.bfloat16)
            y = x @ w
            torch.cuda.synchronize()
            del x, w, y
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  stress iter{i} FAIL {type(e).__name__}: {str(e)[:200]}", flush=True)
            fails += 1
            break
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    after, _ = journal_resets()
    delta = (after - before) if (before is not None and after is not None) else None
    detail = f"iters={args_stress_iters} kernel_fails={fails} gpu_resets_during={delta if delta is not None else 'unknown(in-container)'}"
    report(name, "PASS" if fails == 0 and not delta else "FAIL", detail)


def main():
    global args_skip_hip, args_skip_torch, args_stress_iters
    ap = argparse.ArgumentParser(description="AMD GPU (gfx1103) correctness/stability tester")
    ap.add_argument("--skip-hip", action="store_true")
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--stress-iters", type=int, default=20)
    ap.add_argument("--install-vulkan-deps", action="store_true",
                    help="apt-install Vulkan toolkit (vulkan-tools, mesa ICDs, libvulkan-dev, glslang-tools) if missing")
    ap.add_argument("--skip-generation-pattern", action="store_true")
    ap.add_argument("--gpu-state-only", action="store_true", help="only run system/journal/gpu-state sections")
    ap.add_argument("--gen-steps", type=int, default=10, help="in-process generation-pattern steps (default 10)")
    ap.add_argument("--gen-kill-delay", type=int, default=60, help="seconds before SIGKILLing the pattern child (default 60)")
    ap.add_argument("--gen-hold-gb", type=int, default=16, help="GiB GPU memory held during pattern steps (default 16)")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    args_skip_hip = a.skip_hip
    args_skip_torch = a.skip_torch
    args_stress_iters = a.stress_iters
    globals()["args_install_vulkan_deps"] = a.install_vulkan_deps
    globals()["args_skip_generation"] = a.skip_generation_pattern
    globals()["args_gen_steps"] = a.gen_steps
    globals()["args_gen_kill_delay"] = a.gen_kill_delay
    globals()["args_gen_hold_gb"] = a.gen_hold_gb

    print("=" * 70)
    print("AMD GPU TESTER — gfx1103 / Radeon 780M")
    print("=" * 70)
    t0 = time.time()
    section_system()
    section_journal()
    section_gpu_state()
    if a.gpu_state_only:
        print("=" * 70)
        npass = sum(1 for _, s2, _ in RESULTS if s2 == "PASS")
        nfail = sum(1 for _, s2, _ in RESULTS if s2 == "FAIL")
        nskip = sum(1 for _, s2, _ in RESULTS if s2 == "SKIP")
        print(f"SUMMARY: PASS={npass} FAIL={nfail} SKIP={nskip} elapsed={time.time()-t0:.1f}s")
        return 1 if nfail else 0
    section_vulkan()
    section_vulkan_compute()
    section_hip()
    section_torch()
    section_stress()
    section_generation_pattern()
    print("=" * 70)
    npass = sum(1 for _, s, _ in RESULTS if s == "PASS")
    nfail = sum(1 for _, s, _ in RESULTS if s == "FAIL")
    nskip = sum(1 for _, s, _ in RESULTS if s == "SKIP")
    print(f"SUMMARY: PASS={npass} FAIL={nfail} SKIP={nskip} elapsed={time.time()-t0:.1f}s")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump({"results": RESULTS, "pass": npass, "fail": nfail, "skip": nskip}, f, indent=2)
    return 1 if nfail else 0


args_skip_hip = False
args_skip_torch = False
args_stress_iters = 20
args_install_vulkan_deps = False
args_skip_generation = False
args_gen_steps = 10
args_gen_kill_delay = 60
args_gen_hold_gb = 16

if __name__ == "__main__":
    sys.exit(main())
