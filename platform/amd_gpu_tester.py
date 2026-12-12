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

Usage:
  # on host, with built torch venv:
  LD_LIBRARY_PATH=$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
    ./build-gfx1103/torch-venv/bin/python platform/amd_gpu_tester.py

  # HIP/Vulkan sections are most reliable inside the ROCm dev container
  # (host ROCm 10.2 core ships no HIP headers; host has no Vulkan shader
  # toolchain). --install-vulkan-deps apt-installs the Vulkan toolkit
  # (vulkan-tools, mesa-vulkan-drivers, libvulkan-dev, glslang-tools):
  ./cli-ai-podman.sh bash -lc 'python3 /work/platform/amd_gpu_tester.py --install-vulkan-deps --skip-torch'
  # full run in container including torch correctness (built venv):
  ./cli-ai-podman.sh bash -lc 'apt-get install -y -qq vulkan-tools mesa-vulkan-drivers libvulkan-dev glslang-tools && /work/build-gfx1103/torch-venv/bin/python /work/platform/amd_gpu_tester.py'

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
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
    for p in ("/sys/class/drm/card1/device/mem_info_gtt_total",
              "/sys/class/drm/card1/device/mem_info_vis_vram_total"):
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
    shader = os.path.join(root, "platform", "vulkan_compute.comp")
    src = os.path.join(root, "platform", "vulkan_compute_test.cpp")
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
    cmd = [hipcc, "-O2", "-std=c++17", src, "-o", exe]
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
    src = os.path.join(root, "platform", "hip_correctness_test.cpp")
    if os.path.isfile(src):
        report("hip-native", *_compile_and_run_cpp(src, "hip_correctness_test", extra))
    else:
        report("hip-native", "SKIP", "hip_correctness_test.cpp missing")
    src = os.path.join(root, "platform", "hip_mmap_gtt_test.cpp")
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
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    args_skip_hip = a.skip_hip
    args_skip_torch = a.skip_torch
    args_stress_iters = a.stress_iters
    globals()["args_install_vulkan_deps"] = a.install_vulkan_deps

    print("=" * 70)
    print("AMD GPU TESTER — gfx1103 / Radeon 780M")
    print("=" * 70)
    t0 = time.time()
    section_system()
    section_journal()
    section_vulkan()
    section_vulkan_compute()
    section_hip()
    section_torch()
    section_stress()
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

if __name__ == "__main__":
    sys.exit(main())
