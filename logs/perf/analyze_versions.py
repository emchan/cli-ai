#!/usr/bin/env python3
"""Systemic-change analysis across all gc_11_0_1_mec.bin revisions.

Inputs : mec_<date>_<sha8>.bin in this dir + optional old/new reference
         files passed as args.
Outputs: chronological table (size, header fields, checksum), pairwise
         consecutive diffs (byte counts + region buckets), footer/header
         churn pattern, and lineage position of the reference files.
"""
import glob, hashlib, os, struct, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))

def hdr(d):
    w = struct.unpack_from("<10I", d, 0)
    return {
        "size": w[0], "type": w[1], "w2": w[2], "ip": w[3],
        "ver": w[4], "payload": w[5], "extra": w[6],
        "cksum": w[7], "w8": w[8], "w9": w[9],
    }

def sha(b):
    return hashlib.sha256(b).hexdigest()[:16]

def region(p, size):
    if p < 64: return "hdr"
    if p < 56 + 66752: return "active"
    if p < size - 4992: return "tables"
    return "tail"

def load_versions():
    vers = []
    for f in sorted(glob.glob(os.path.join(HERE, "mec_*.bin"))):
        base = os.path.basename(f)[4:]  # <date>_<sha8>.bin
        date, sha8 = base.rsplit("_", 1)
        d = open(f, "rb").read()
        vers.append({"date": date, "sha8": sha8.replace(".bin", ""), "path": f, "data": d})
    vers.sort(key=lambda v: v["date"])
    return vers

def main():
    vers = load_versions()
    if not vers:
        print("no versions found"); return
    refs = {}
    for a in sys.argv[1:]:
        refs[a] = open(a, "rb").read()

    print(f"=== {len(vers)} revisions of gc_11_0_1_mec.bin ===")
    print(f"{'date':11s} {'sha8':9s} {'size':>7s} {'ver':>5s} {'ip':>3s} {'payload':>8s} {'cksum':>10s} {'sha256':16s}")
    for v in vers:
        h = hdr(v["data"])
        v["hdr"] = h
        print(f"{v['date']:11s} {v['sha8']:9s} {h['size']:7d} 0x{h['ver']:02x}  0x{h['ip']:02x} {h['payload']:8d} 0x{h['cksum']:08x} {sha(v['data']):16s}")

    # lineage position of reference files (old/new installed)
    allb = {sha(v["data"]): v["date"] for v in vers}
    for name, d in refs.items():
        m = allb.get(sha(d))
        print(f"\nref {os.path.basename(name)}: size={len(d)} sha={sha(d)} -> matches upstream {m or 'NO MATCH (Ubuntu-local variant?)'}")

    print("\n=== pairwise consecutive diffs ===")
    print(f"{'from -> to':27s} {'diff_bytes':>10s} {'hdr':>5s} {'active':>7s} {'tables':>7s} {'tail':>6s} {'size_delta':>10s}")
    for a, b in zip(vers, vers[1:]):
        da, db = a["data"], b["data"]
        n = min(len(da), len(db))
        cnt = collections.Counter()
        ndiff = 0
        # sample all bytes (268KB is cheap)
        for i in range(n):
            if da[i] != db[i]:
                ndiff += 1
                cnt[region(i + 1, n)] += 1
        # size-diff tail counted as fully different
        tail = abs(len(da) - len(db))
        ndiff += tail
        print(f"{a['date']} -> {b['date']:11s} {ndiff:10d} {cnt.get('hdr',0):5d} {cnt.get('active',0):7d} "
              f"{cnt.get('tables',0):7d} {cnt.get('tail',0)+tail:6d} {len(db)-len(da):+10d}")

    # systemic checks
    print("\n=== systemic patterns ===")
    vers_bytes = [v["hdr"]["ver"] for v in vers]
    print("header version word across history:", [f"0x{x:02x}" for x in vers_bytes])
    cksums = [v["hdr"]["cksum"] for v in vers]
    print("header cksum unique per build:", len(set(cksums)) == len(cksums))
    # footer churn: last4992B / last256B pairwise identity
    for win in (256, 4992):
        same = 0
        for a, b in zip(vers, vers[1:]):
            if a["data"][-win:] == b["data"][-win:]:
                same += 1
        print(f"last {win}B identical between consecutive builds: {same}/{len(vers)-1}")
    # active-region: are changes localized or global? for each pair report % of active region
    print("\nactive-region change density (% of ~67KB active zone):")
    for a, b in zip(vers, vers[1:]):
        da, db = a["data"], b["data"]
        n = min(len(da), len(db))
        act_diff = sum(1 for i in range(56, min(66752 + 56, n)) if da[i] != db[i])
        print(f"  {a['date']} -> {b['date']}: {act_diff*100//66696}%")

if __name__ == "__main__":
    main()
