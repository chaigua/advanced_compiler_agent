#!/usr/bin/env python3
"""Site measurement using the repository's cases, verification, parser and FLOPs/bytes.

This capture uses the platform clock policy. It does not claim the separate
ascend950-profiler-locked-v1 protocol without a verified site clock lock.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fp8_delivery import (
    ROOT,
    baseline,
    cases,
    optimized,
    require_reservation,
    seed,
    setup,
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def clocks():
    from benchmarks.ascend.clocks import _Frequency

    driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
    values = []
    for component in (0, 1):
        info = _Frequency()
        rc = driver.dsmi_get_aicore_info(
            (component << 16) | int(os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0")),
            ctypes.byref(info),
        )
        values.append(
            {"rc": rc, "rated_mhz": info.rated_mhz, "current_mhz": info.current_mhz}
        )
    return values


class SiteTimer:
    def __init__(self, root):
        import torch
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.root = root
        self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, "int32")

    def measure(self, fn, args=(), *, reset=None, name="call"):
        import torch
        from benchmarks.ascend.timing import _profile, FLUSH_NAME
        from benchmarks.ascend.profile_parser import _parse_ffts_profile

        samples = []
        for index in range(-3, 15):
            if reset is not None:
                reset()
            self.flush(self.buffer)
            torch.npu.synchronize()
            if index < 0:
                output = fn(*args)
                torch.npu.synchronize()
            else:
                with _profile(self.root / name / f"repeat-{index:02d}") as prof:
                    output = fn(*args)
                    torch.npu.synchronize()
                    prof.step()
                record = _parse_ffts_profile(
                    Path(prof.prof_if.prof_path), 1, exclude_name_marker=FLUSH_NAME
                )
                if record["latency_ms"] <= 0 or record["profile_excluded_kernel_count"]:
                    raise RuntimeError(
                        "Invalid device activity or cache flush inside timing window"
                    )
                record["clocks"] = clocks()
                record["profile_path"] = str(prof.prof_if.prof_path)
                samples.append(record)
            del output
        values = [r["latency_ms"] for r in samples]
        return {
            "protocol": "fp8-site-profiler-platform-clock-v1",
            "warmup": 3,
            "repeats": 15,
            "cache_eviction_bytes": 1 << 30,
            "timer": "repository FFTS device-interval union",
            "clock_policy": "platform-default",
            "formal_locked_protocol": False,
            "samples_ms": values,
            "median_ms": statistics.median(values),
            "latency_ms": statistics.mean(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "records": samples,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--case-regex")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    reservation = require_reservation()
    torch = setup()
    from benchmarks.api import Implementation
    from benchmarks.ascend.runner import benchmark_case

    code = ROOT / "src/tileops/kernels/ascend/attention/fp8_lightning_indexer.py"
    code_hash = hashlib.sha256(code.read_bytes()).hexdigest()
    dump(
        args.run_dir / "environment.json",
        {
            "reservation": reservation,
            "python": sys.version,
            "packages": {
                n: importlib.metadata.version(n)
                for n in ["torch", "torch-npu", "tilelang"]
            },
            "kernel_sha256": code_hash,
            "clock_policy": "platform-default",
            "clocks_before": clocks(),
            "npu_smi_before": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )
    timer = None if args.verify_only else SiteTimer(args.run_dir / "profiles")
    rows = []
    for case in cases():
        if args.case_regex and not re.search(args.case_regex, case.id):
            continue
        torch.manual_seed(seed(case.id))
        op = optimized(case)
        old = baseline(case)
        result = benchmark_case(
            case,
            {"baseline": Implementation(old), "optimized": Implementation(op)},
            timer,
            name=case.id,
            verify_only=args.verify_only,
        )
        flops, num_bytes = map(int, op.eval_roofline())
        row = {
            "case": case.id,
            "seed": seed(case.id),
            "params": case.params,
            "flops": flops,
            "bytes": num_bytes,
            "compute_peak_flops": 756.9408e12,
            "bandwidth_reference_bytes_s": 1.6e12,
            "implementations": result,
        }
        for tag, record in result.items():
            if not args.verify_only:
                seconds = record["measurement"]["median_ms"] / 1000
                record.update(
                    mfu=flops / seconds / 756.9408e12,
                    mbu=num_bytes / seconds / 1.6e12,
                    mbu_basis="repository logical bytes model, not measured physical traffic",
                )
                print(
                    case.id,
                    tag,
                    "us",
                    seconds * 1e6,
                    "MFU",
                    record["mfu"],
                    "MBU",
                    record["mbu"],
                    flush=True,
                )
        rows.append(row)
        dump(args.run_dir / "result.json", rows)
        case._release()
    assert rows, "No selected cases"
    assert hashlib.sha256(code.read_bytes()).hexdigest() == code_hash
    dump(
        args.run_dir / "receipt.json",
        {
            "status": "passed",
            "cases": len(rows),
            "kernel_sha256": code_hash,
            "formal_locked_protocol": False,
            "npu_smi_after": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )


if __name__ == "__main__":
    main()
