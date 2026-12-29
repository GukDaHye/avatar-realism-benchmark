#!/usr/bin/env python3
"""Run a command, poll nvidia-smi every 200 ms and write VRAM and time to JSON.

  vram_monitor_h200.py --out-json m.json [--label X] [--timeout-sec N] -- <command> [args...]

The process-tree handling is scripts/remote/vram_monitor.py. This wrapper adds residual_vram_mib and lifts
cold_start_sec / warm_infer_sec, which the child may report by writing {"cold_start_sec": .., "warm_infer_sec": ..}
to the path in $GARMENT_STATS_JSON (both stay null otherwise). GB means MiB / 1024. Exits with the child's exit code.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "remote"))
import vram_monitor  # noqa: E402


def main():
    if "--out-json" not in sys.argv:
        return vram_monitor.main()  # prints usage
    out = os.path.abspath(sys.argv[sys.argv.index("--out-json") + 1])
    os.environ["GARMENT_STATS_JSON"] = out + ".torch.json"  # the file the base monitor reads back
    os.environ["GPU_BENCH_LOCK_HELD"] = os.environ.get("GPU_GARMENT_LOCK_HELD", "")
    code = vram_monitor.main()
    with open(out) as f:
        r = json.load(f)
    r.pop("vram_under_15gb", None)
    r["residual_vram_mib"] = r.pop("residual_vram_delta_mib", None)
    stats = r.pop("torch", None) or {}
    r["cold_start_sec"], r["warm_infer_sec"] = stats.pop("cold_start_sec", None), stats.pop("warm_infer_sec", None)
    if stats:
        r["child_stats"] = stats
    with open(out, "w") as f:
        json.dump(r, f, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())
