"""Measure the repository baseline and optimized SSD using identical manifest inputs."""

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[1]


class Frequency(ctypes.Structure):
    _fields_ = [("rated_mhz", ctypes.c_uint), ("current_mhz", ctypes.c_uint)]


class ObservedClocks:
    """Record the platform clock without changing shared device settings."""

    def __init__(self):
        self.device = int(os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0"))
        self.driver = ctypes.CDLL(
            "/usr/local/Ascend/driver/lib64/driver/libdrvdsmi_host.so"
        )
        self.samples = []

    def check(self):
        values = []
        for component in (0, 1):
            value = Frequency()
            rc = self.driver.dsmi_get_aicore_info(
                self.device | (component << 16), ctypes.byref(value)
            )
            if rc:
                raise RuntimeError(f"Cannot read device clock: {rc}")
            values.append(
                {"rated_mhz": value.rated_mhz, "current_mhz": value.current_mhz}
            )
        self.samples.append(values)
        return values


def load_baseline():
    spec = importlib.util.spec_from_file_location(
        "ssd_baseline", PACKAGE / "kernel/baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AscendSSDChunkStateKernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-regex", default=".*")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    from benchmarks.ascend.guard import require_reservation

    reservation = require_reservation()
    import torch
    import torch_npu
    import tilelang
    import tileops.ascend  # noqa: F401
    from benchmarks.api import cases
    from tileops.backend import register_kernel_builder
    from tileops.kernels.mamba.call_spec import SSDChunkStateCall
    from tileops.ops.mamba.ssd_chunk_state import SSDChunkStateFwdOp
    from workloads.device import set_run_device

    set_run_device("npu")
    baseline = load_baseline()

    def baseline_builder(x, Bmat, dt, dA_cumsum, seq_idx):
        b, _, h, p = x.shape
        _, _, c, q = dt.shape
        _, _, g, n = Bmat.shape
        call = SSDChunkStateCall(
            batch=b,
            num_chunks=c,
            chunk_len=q,
            n_heads=h,
            d_head=p,
            d_state=n,
            n_groups=g,
            dtype=x.dtype,
            dt_dtype=dt.dtype,
            has_seq_idx=seq_idx is not None,
            device=x.device,
        )
        kernel = baseline(call)
        dummy = torch.empty((b, c * q), dtype=torch.int32, device=x.device)

        def run(x, Bmat, dt, dA_cumsum, seq_idx=None):
            return kernel(x, Bmat, dt, dA_cumsum, dummy if seq_idx is None else seq_idx)

        return run

    register_kernel_builder(
        op="SSDChunkStateFwdOp", target="ssd-baseline", build_kernel=baseline_builder
    )
    clocks = ObservedClocks()
    before = clocks.check()
    props = torch.npu.get_device_properties(0)
    cube_cores = int(props.cube_core_num)
    peak = cube_cores * 8192 * before[0]["rated_mhz"] * 1e6
    metadata = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True
        ).strip(),
        "physical_device": int(os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0")),
        "device": torch.npu.get_device_name(0),
        "cube_cores": cube_cores,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "cann_compiler": (
            Path(os.environ["ASCEND_HOME_PATH"])
            / "x86_64-linux/ascend_toolkit_install.info"
        ).read_text(),
        "cann_runtime": (
            Path(os.environ["ASCEND_OPP_PATH"]).parent
            / "x86_64-linux/ascend_toolkit_install.info"
        ).read_text(),
        "driver": Path("/usr/local/Ascend/driver/version.info").read_text(),
        "npu_smi": subprocess.check_output(
            ["npu-smi", "info", "-t", "common", "-i", str(clocks.device)], text=True
        ),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "tilelang": tilelang.__version__,
        "reservation": reservation,
        "clock_policy": "platform-default-observed-not-locked",
        "compute_peak_flops_s": peak,
        "memory_peak_bytes_s": 1.6e12,
        "mfu_source": "repository model FLOPs and measured duration",
        "mbu_source": "model input/output bytes and measured duration; not physical traffic",
        "correctness": "not_run",
        "precision": "not_run",
        "gpu_rerun": "not_run",
    }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    warmup, repeats = 3, 15
    from tilelang.profiler.msprof import get_msprof_cache_flush_kernel

    flush_bytes = 1 << 30
    flush_buffer = torch.empty(flush_bytes // 4, dtype=torch.int32, device="npu")
    flush = get_msprof_cache_flush_kernel(flush_bytes // 4, "int32")

    all_rows = []
    for case in cases(SSDChunkStateFwdOp):
        if not re.search(args.case_regex, case.id):
            continue
        seed = int.from_bytes(hashlib.sha256(case.id.encode()).digest()[:4], "little")
        torch.manual_seed(seed)
        inputs = case.inputs
        row = {
            "case_id": case.id,
            "params": case.params,
            "seed": seed,
            "implementations": {},
        }
        implementations = {
            "baseline": SSDChunkStateFwdOp(target="ssd-baseline"),
            "optimized": SSDChunkStateFwdOp(),
        }
        for name, op in implementations.items():
            print(f"MEASURE {case.id} {name}", flush=True)
            output = op(*inputs)
            torch.npu.synchronize()
            del output
            flops, byte_count = op.eval_roofline()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured_output = op(*inputs)
            torch.npu.synchronize()
            samples = []
            for iteration in range(warmup + repeats):
                flush(flush_buffer)
                torch.npu.synchronize()
                clocks.check()
                start, end = (
                    torch.npu.Event(enable_timing=True),
                    torch.npu.Event(enable_timing=True),
                )
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)
                if iteration >= warmup:
                    samples.append(elapsed)
            measured = {
                "protocol": "ascend950-graph-events-cold-input-observed-clocks",
                "metric": "complete_op_device_event_latency_ms",
                "warmup": warmup,
                "repeats": repeats,
                "flush_bytes": flush_bytes,
                "samples_ms": samples,
                "latency_ms": statistics.mean(samples),
                "median_ms": statistics.median(samples),
                "min_ms": min(samples),
                "max_ms": max(samples),
            }
            t = measured["median_ms"] * 1e-3
            measured.update(
                flops=int(flops),
                bytes=int(byte_count),
                mfu=flops / (t * peak),
                mbu=byte_count / (t * 1.6e12),
            )
            del graph, captured_output
            row["implementations"][name] = measured
            print(
                f"RESULT {case.id} {name} {measured['median_ms'] * 1000:.4f} us",
                flush=True,
            )
        all_rows.append(row)
        with (args.output / "samples.jsonl").open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
    metadata["clock_samples"] = clocks.samples
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "result.json").write_text(
        json.dumps({"environment": metadata, "cases": all_rows}, indent=2, default=str)
        + "\n"
    )


if __name__ == "__main__":
    main()
