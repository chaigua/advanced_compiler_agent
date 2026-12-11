#!/usr/bin/env python3
"""Compare the new checkout and baseline using repository cases and verification.

The site supplies platform-default clocks, not a verified locking command.
The profiler timer is retained as an explicit option. When profiling channels are
unavailable, use --timer event and retain the different timing scope.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import statistics
import subprocess
import sys
from pathlib import Path

delivery_path = Path(__file__).resolve().parents[1]
project_path = delivery_path.parents[1] / "TileOPs-ascend950"
sys.path[:0] = [str(project_path / "src"), str(project_path), str(delivery_path)]
from benchmarks.ascend.timing import ProfilerTimer  # noqa: E402 -- checkout import paths above
from cumsum_delivery import DELIVERY, ROOT, baseline, cases, optimized, seed, setup  # noqa: E402


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


class ReadOnlyClocks:
    def __init__(self):
        from benchmarks.ascend.clocks import _Frequency

        self.info_type = _Frequency
        self.driver = ctypes.CDLL("/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so")
        self.driver.dsmi_get_aicore_info.argtypes = [ctypes.c_int, ctypes.POINTER(_Frequency)]
        self.samples = []

    def check(self):
        values = []
        for component in (0, 1):
            info = self.info_type()
            rc = self.driver.dsmi_get_aicore_info(component << 16, ctypes.byref(info))
            if rc:
                raise RuntimeError(f"Clock readback failed: component {component}, rc={rc}")
            values.append({"rated_mhz": info.rated_mhz, "current_mhz": info.current_mhz})
        self.samples.append(values)
        return values


class SiteTimer(ProfilerTimer):
    def measure(self, fn, args=(), *, reset=None, name="call", search=False):
        result = super().measure(fn, args, reset=reset, name=name, search=search)
        result.update(
            protocol="cumsum-profiler-platform-clock-v1",
            clock_policy="platform-default",
            formal_locked_protocol=False,
        )
        return result


class EventTimer:
    """Elapsed NPU Event time; deliberately distinct from FFTS kernel busy time."""

    def __init__(self, directory, clocks):
        import torch
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

        self.clocks = clocks
        self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, "int32")

    def measure(self, fn, args=(), *, reset=None, name="call"):
        import torch

        values, readbacks = [], []
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        for index in range(-3, 15):
            if reset is not None:
                reset()
            self.flush(self.buffer)
            torch.npu.synchronize()
            if index < 0:
                output = fn(*args)
                torch.npu.synchronize()
            else:
                start.record()
                output = fn(*args)
                end.record()
                end.synchronize()
                elapsed = float(start.elapsed_time(end))
                if elapsed <= 0:
                    raise RuntimeError("NPU Event returned a non-positive duration")
                values.append(elapsed)
                readbacks.append(self.clocks.check())
            del output
        return {
            "protocol": "cumsum-npu-event-platform-clock-v1",
            "timer": "torch.npu.Event",
            "metric": "median_device_elapsed_ms",
            "clock_policy": "platform-default",
            "formal_locked_protocol": False,
            "warmup": 3,
            "repeats": 15,
            "flush_bytes": 1 << 30,
            "samples_ms": values,
            "median_ms": statistics.median(values),
            "latency_ms": statistics.mean(values),
            "min_ms": min(values),
            "max_ms": max(values),
            "stdev_ms": statistics.stdev(values),
            "clock_readbacks": readbacks,
            "scope": "full public Op between NPU Events, including launch gaps and device ramp-up",
        }


def fingerprints():
    files = [
        ROOT / "src/tileops/kernels/ascend/mamba/scans.py",
        ROOT / "src/tileops/kernels/ascend/mamba/ssd_chunk_cumsum.py",
        ROOT / "src/tileops/ops/mamba/ssd_chunk_cumsum.py",
        ROOT / "src/tileops/manifest/spec/mamba.yaml",
        DELIVERY / "kernel/baseline.py",
        DELIVERY / "cumsum_delivery.py",
        Path(__file__),
    ]
    return {
        str(p.relative_to(DELIVERY.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--timer", choices=["event", "profiler"], default="event")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    from benchmarks.api import Implementation
    from benchmarks.ascend.guard import require_reservation
    from benchmarks.ascend.runner import benchmark_case, runtime_versions

    reservation = require_reservation()
    torch = setup()
    import torch_npu

    import tileops

    clocks = ReadOnlyClocks()
    before = fingerprints()
    dump(args.run_dir / "sources.json", before)
    dump(
        args.run_dir / "environment.json",
        {
            "reservation": reservation,
            "python": sys.version,
            "import_root": tileops.__file__,
            "packages": {
                n: importlib.metadata.version(n) for n in ["torch", "torch-npu", "tilelang"]
            },
            "cann_components": runtime_versions(torch_npu.utils.get_cann_version),
            "clock_policy": "platform-default",
            "timer": args.timer,
            "clocks_before": clocks.check(),
            "npu_smi_before": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )
    timer_class = EventTimer if args.timer == "event" else SiteTimer
    timer = None if args.verify_only else timer_class(args.run_dir / "profiles", clocks)
    rows = []
    for index, case in enumerate(cases()):
        torch.manual_seed(seed(case.id))
        print("RUNNING", case.id, flush=True)
        op = optimized(case)
        old = baseline(case)
        result = benchmark_case(
            case,
            {"baseline": Implementation(old), "optimized": Implementation(op)},
            timer,
            name=f"{index:02d}",
            verify_only=args.verify_only,
        )
        flops, num_bytes = map(int, op.eval_roofline())
        row = {
            "case": case.id,
            "seed": seed(case.id),
            "params": case.params,
            "flops": flops,
            "bytes": num_bytes,
            "compute_peak_flops": 23e12,
            "bandwidth_reference_bytes_s": 1.6e12,
            "implementations": result,
        }
        for tag, record in result.items():
            if not args.verify_only:
                seconds = record["measurement"]["median_ms"] / 1000
                record.update(
                    mfu=flops / seconds / 23e12,
                    mbu=num_bytes / seconds / 1.6e12,
                    mbu_basis="semantic input/output bytes, not measured physical memory traffic",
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
    assert fingerprints() == before, "Measured source changed during the run"
    dump(args.run_dir / "clock-readbacks.json", clocks.samples)
    dump(
        args.run_dir / "receipt.json",
        {
            "status": "passed",
            "cases": len(rows),
            "source_changed": False,
            "formal_locked_protocol": False,
            "npu_smi_after": subprocess.check_output(["npu-smi", "info"], text=True),
        },
    )


if __name__ == "__main__":
    main()
