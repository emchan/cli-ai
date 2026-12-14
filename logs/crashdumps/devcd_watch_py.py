#!/usr/bin/env python3
import os, time, glob, shutil, subprocess
outdir = "/tmp/opencode/gtt/devcd-py-captures"
os.makedirs(outdir, exist_ok=True)
end = time.time() + 1800
n = 0
while time.time() < end:
    for d in glob.glob("/sys/class/drm/card*/device/devcoredump/data"):
        ts = time.strftime("%Y%m%d-%H%M%S")
        f = os.path.join(outdir, f"devcd-capture-{ts}.bin")
        try:
            with open(d, "rb") as src, open(f, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
            with open(os.path.join(outdir, "captures.log"), "a") as fh:
                fh.write(f"{time.ctime()} captured {f}\n")
        except Exception as e:
            pass
        break
    # busy poll
print("done")
