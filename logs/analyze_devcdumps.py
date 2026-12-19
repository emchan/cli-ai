"""Characterize archived amdgpu devcoredumps (wedge signature analysis).

Reads logs/crashdumps/*/devcd.bin[.gz] and prints a per-dump table of the
fields that matter for the gfx1103 MES/queue-teardown wedge:
  - kernel, dump time, reported GTT size
  - gfxhub page fault (address + protection-fault status)
  - GRBM_STATUS, CP ring RPTR/WPTR (stall = RPTR far behind WPPTR)
  - active compute HQDs (VMID/doorbell/PQ RPTR-WPTR)
  - MES registers (INSTR_PNTR / DEBUG_INTERRUPT_PNTR / CNTL)
  - SDMA0 status
Then prints the cross-dump consensus signature.
"""
import glob
import gzip
import json
import re


def read_dump(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rb").read().decode("utf-8", errors="ignore")
    with open(path, "r", errors="ignore") as fh:
        return fh.read()


def summarize(path):
    text = read_dump(path)
    lines = text.splitlines()
    out = {"path": path.replace("logs/crashdumps/", "")}

    for line in lines[:40]:
        for key in ("time", "kernel", "module"):
            if line.startswith(key + ":"):
                out[key] = line.split(":", 1)[1].strip()
        if line.startswith("gtt size:"):
            out["gtt"] = line.split(":", 1)[1].strip()

    for i, line in enumerate(lines):
        if "Page fault observed" in line:
            out["fault_addr"] = lines[i + 1].strip() if i + 1 < len(lines) else ""
            out["fault_status"] = lines[i + 2].strip() if i + 2 < len(lines) else ""
            break

    for name in (
        "regGRBM_STATUS",
        "regCP_RB_RPTR",
        "regCP_RB_WPTR",
        "regSDMA0_STATUS_REG",
        "regGCVM_L2_PROTECTION_FAULT_STATUS",
        "regCP_MES_INSTR_PNTR",
        "regCP_MES_DEBUG_INTERRUPT_INSTR_PNTR",
        "regCP_MES_CNTL",
    ):
        for line in lines:
            if line.startswith(name):
                out[name] = line.split()[-1]
                break

    # active HQDs (VMID != 0)
    active, cur = [], None
    for line in lines:
        m = re.match(r"mec (\d+), pipe (\d+), queue (\d+)", line.strip())
        if m:
            if cur and cur.get("vmid") not in (None, "0x00000000"):
                active.append(cur)
            cur = {"id": f"mec{m.group(1)}/p{m.group(2)}/q{m.group(3)}"}
        elif cur:
            for key, reg in (
                ("vmid", "regCP_HQD_VMID"),
                ("doorbell", "regCP_HQD_PQ_DOORBELL_CONTROL"),
                ("pq_rptr", "regCP_HQD_PQ_RPTR"),
                ("pq_wptr", "regCP_HQD_PQ_WPTR"),
                ("dequeue_req", "regCP_HQD_DEQUEUE_REQUEST"),
                ("active", "regCP_HQD_ACTIVE"),
            ):
                if line.startswith(reg):
                    cur[key] = line.split()[-1]
    if cur and cur.get("vmid") not in (None, "0x00000000"):
        active.append(cur)
    out["active_hqd"] = active

    # rings with RPTR != WPTR (stalled/busy) plus MES rings
    rings, cur = [], None
    for i, line in enumerate(lines):
        m = re.match(r"ring name: (.+)", line.strip())
        if m:
            if cur:
                rings.append(cur)
            cur = {"name": m.group(1).strip()}
        elif cur and line.startswith("Rptr:"):
            parts = line.replace(":", " ").split()
            try:
                cur["rptr"], cur["wptr"] = parts[1], parts[3]
            except IndexError:
                pass
    if cur:
        rings.append(cur)
    out["stalled_rings"] = [
        r for r in rings if r.get("rptr") != r.get("wptr") and "jpeg" not in r["name"]
    ]
    return out


def main():
    paths = sorted(glob.glob("logs/crashdumps/*/devcd.bin*")) + sorted(
        glob.glob("logs/crashdumps/devcd-capture-*.bin.gz")
    )
    results = [summarize(p) for p in paths]

    print(f"{'dump':38} {'kernel':20} {'GRBM':12} {'RB rptr/wptr':22} {'fault status'}")
    for r in results:
        rb = f"{r.get('regCP_RB_RPTR','?')}/{r.get('regCP_RB_WPTR','?')}"
        print(
            f"{r['path']:38} {r.get('kernel','?'):20} "
            f"{r.get('regGRBM_STATUS','?'):12} {rb:22} "
            f"{r.get('fault_status','?')}"
        )

    print("\n== per-dump detail ==")
    for r in results:
        print(f"\n--- {r['path']}")
        print(f"  time={r.get('time')} gtt={r.get('gtt')}")
        print(f"  fault: {r.get('fault_addr')} | {r.get('fault_status')}")
        print(f"  MES: instr={r.get('regCP_MES_INSTR_PNTR')} "
              f"dbg={r.get('regCP_MES_DEBUG_INTERRUPT_INSTR_PNTR')} "
              f"cntl={r.get('regCP_MES_CNTL')}")
        print(f"  SDMA0={r.get('regSDMA0_STATUS_REG')} "
              f"L2_fault_status={r.get('regGCVM_L2_PROTECTION_FAULT_STATUS')}")
        print(f"  stalled rings: {r.get('stalled_rings')}")
        print(f"  active HQDs ({len(r.get('active_hqd', []))}): {r.get('active_hqd')}")

    # consensus
    print("\n== consensus across dumps ==")
    kernels = {r.get("kernel") for r in results}
    gtts = {r.get("gtt") for r in results}
    faults = {r.get("fault_addr") for r in results}
    statuses = {r.get("fault_status") for r in results}
    sdm = {r.get("regSDMA0_STATUS_REG") for r in results}
    mes_i = {r.get("regCP_MES_INSTR_PNTR") for r in results}
    l2 = {r.get("regGCVM_L2_PROTECTION_FAULT_STATUS") for r in results}
    print(f"  kernels: {kernels}")
    print(f"  reported gtt size: {gtts}")
    print(f"  fault addresses: {faults}")
    print(f"  fault statuses: {statuses}")
    print(f"  SDMA0 status values: {sdm}")
    print(f"  MES instr ptrs: {mes_i}")
    print(f"  L2 protection fault status: {l2}")
    print(f"  dumps with >=1 stalled ring: "
          f"{sum(1 for r in results if r.get('stalled_rings'))}/{len(results)}")
    print(f"  dumps with active HQD VMIDs: "
          f"{sum(1 for r in results if r.get('active_hqd'))}/{len(results)}")


if __name__ == "__main__":
    main()
