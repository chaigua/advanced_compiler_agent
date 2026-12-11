"""Reproduce unlocked diagnostic device-busy measurements; no formal clock-lock claim."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from importlib.metadata import version

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / "TileOPs-ascend950"
sys.path[:0] = [str(SOURCE / "src"), str(SOURCE)]

# Imports follow source-path selection so the measured checkout is unambiguous.
import torch  # noqa: E402
import torch_npu  # noqa: E402
import tileops.ascend  # noqa: E402,F401
from benchmarks import api as bench  # noqa: E402
from benchmarks.api import Implementation  # noqa: E402
from benchmarks.ascend.profile_parser import _parse_ffts_profile  # noqa: E402
from benchmarks.ascend.runner import benchmark_case, runtime_versions  # noqa: E402
from benchmarks.ascend.timing import FLUSH_BYTES, FLUSH_NAME, _profile  # noqa: E402
from benchmarks.ops.bench_gqa_dense_bwd import baseline_implementation  # noqa: E402
from tilelang.profiler.msprof import get_msprof_cache_flush_kernel  # noqa: E402
from tileops.attention import GQADenseBwdOp  # noqa: E402
from workloads.device import set_run_device  # noqa: E402
from workloads.numerics import Request, verify, check_inputs_preserved  # noqa: E402

PEAK_FLOPS = 28 * 1650e6 * 4096 * 2
PEAK_BYTES = 1.6e12


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")


def snapshot():
    guard = os.environ.get("TILEOPS_NPU_GUARD")
    if not guard:
        raise RuntimeError(
            "TILEOPS_NPU_GUARD must name the site's reservation/probe script"
        )
    result = subprocess.run(
        [sys.executable, guard, "_probe"], capture_output=True, text=True, check=True
    )
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError("device probe emitted no JSON")


class DiagnosticTimer:
    """Use the repository profiler window and parser; retain raw samples and clock readbacks."""

    def __init__(self, root):
        self.root = root
        self.flush_buffer = torch.empty(
            FLUSH_BYTES // 4, device="npu:0", dtype=torch.int32
        )
        self.flush = get_msprof_cache_flush_kernel(FLUSH_BYTES // 4, "int32")
        with _profile(root / "flush-check") as prof:
            self.flush(self.flush_buffer)
            torch.npu.synchronize()
            prof.step()
        _parse_ffts_profile(
            Path(prof.prof_if.prof_path),
            1,
            exclude_name_marker=FLUSH_NAME,
            require_marker_seen=True,
        )

    def prepare(self, reset):
        if reset:
            reset()
        self.flush(self.flush_buffer)
        torch.npu.synchronize()

    def measure(self, fn, args=(), *, reset=None, name="call"):
        for _ in range(3):
            self.prepare(reset)
            output = fn(*args)
            torch.npu.synchronize()
            del output
        before = snapshot()
        if before["health"] != {"rc": 0, "value": 0}:
            raise RuntimeError("selected device is not healthy")
        records = []
        for repeat in range(3):
            self.prepare(reset)
            with _profile(self.root / name / f"sample-{repeat}") as prof:
                output = fn(*args)
                torch.npu.synchronize()
                prof.step()
            del output
            parsed = _parse_ffts_profile(
                Path(prof.prof_if.prof_path), 1, exclude_name_marker=FLUSH_NAME
            )
            if parsed["profile_excluded_kernel_count"] or parsed["latency_ms"] <= 0:
                raise RuntimeError(
                    "invalid or cache-flush-contaminated profiler window"
                )
            parsed["profile_path"] = str(
                Path(prof.prof_if.prof_path).relative_to(self.root)
            )
            records.append(parsed)
        values = [row["latency_ms"] for row in records]
        return dict(
            protocol="gqa-950pr-unlocked-diagnostic-v1",
            formal=False,
            clock_locked=False,
            metric="median_device_busy_union_ms",
            warmup=3,
            flush_bytes=FLUSH_BYTES,
            samples_ms=values,
            median_ms=statistics.median(values),
            min_ms=min(values),
            max_ms=max(values),
            records=records,
            device_before=before,
            device_after=snapshot(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", default="")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    physical = int(os.environ["TILEOPS_PHYSICAL_DEVICE"])
    set_run_device("npu:0")
    torch.npu.set_device(0)
    env = dict(
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        physical_device=physical,
        logical_device="npu:0",
        torch=torch.__version__,
        torch_npu=version("torch-npu"),
        tilelang=version("tilelang"),
        runtime=runtime_versions(torch_npu.utils.get_cann_version),
        device=snapshot(),
        peak_flops=PEAK_FLOPS,
        peak_bandwidth_bytes_per_s=PEAK_BYTES,
        peak_basis="950PR 28 Cube x 1650 MHz x 4096 MAC/cycle x 2; HBM 1.6 TB/s",
        mbu_basis="effective minimum tensor I/O from Op.eval_roofline; not measured HBM traffic",
    )
    paths = [
        SOURCE / p
        for p in [
            "src/tileops/ops/attention/gqa/dense_bwd.py",
            "src/tileops/kernels/ascend/attention/gqa_dense_bwd.py",
            "src/tileops/kernels/ascend/attention/gqa_dense_bwd_impl.py",
            "workloads/attention/gqa/dense_bwd.py",
            "src/tileops/manifest/spec/attention.yaml",
            "benchmarks/ops/bench_gqa_dense_bwd.py",
            "benchmarks/ascend/profile_parser.py",
            "benchmarks/ascend/timing.py",
        ]
    ]
    env["source_sha256"] = {
        str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    write(args.output / "environment.json", env)
    timer = DiagnosticTimer(args.output / "profiles")
    for case in bench.cases(GQADenseBwdOp):
        if args.case and args.case not in case.id:
            continue
        torch.manual_seed(1235)
        op = GQADenseBwdOp(**case.arguments)
        plans = {
            "tileops": Implementation(op),
            "repository-baseline": baseline_implementation(case),
        }
        for trial in range(3):
            ordered = plans if trial % 2 == 0 else dict(reversed(list(plans.items())))
            with torch.no_grad():
                comparable = {
                    tag: impl
                    for tag, impl in ordered.items()
                    if not impl.noncomparable_reason
                }
                result = benchmark_case(
                    case, comparable, timer, name=f"{case.id}/trial-{trial}"
                )
                for tag, impl in ordered.items():
                    if not impl.noncomparable_reason:
                        continue
                    request = Request(impl.run, case.inputs, preserve_inputs=True)
                    try:
                        check = verify(
                            case.reference,
                            case.inputs,
                            evidence=case.verification,
                            requests={tag: request},
                        )[tag]
                        correctness = {
                            "status": "passed-this-trial",
                            "max_abs_err": check.max_abs_err,
                        }
                    except AssertionError as error:
                        correctness = {"status": "failed", "detail": str(error)}
                    check_inputs_preserved(request, case.inputs)
                    result[tag] = {
                        "correctness": correctness,
                        "no_ratio": True,
                        "noncomparable_reason": impl.noncomparable_reason,
                        "measurement": timer.measure(
                            impl.run, case.inputs, name=f"{case.id}/trial-{trial}/{tag}"
                        ),
                    }

            flops, io_bytes = map(float, op.eval_roofline())
            for tag, value in result.items():
                ms = value["measurement"]["median_ms"]
                row = dict(
                    case=case.id,
                    trial=trial,
                    implementation=tag,
                    parameters=case.params,
                    flops=flops,
                    io_bytes=io_bytes,
                    mfu=flops / (ms * 1e-3 * PEAK_FLOPS),
                    effective_mbu=io_bytes / (ms * 1e-3 * PEAK_BYTES),
                    **value,
                )
                with (args.output / "measurements.jsonl").open("a") as stream:
                    stream.write(
                        json.dumps(row, default=str, ensure_ascii=False) + "\n"
                    )
                print(case.id, trial, tag, f"{ms * 1000:.3f} us", flush=True)
        case._release()
        del op, plans, ordered, result
        gc.collect()
        torch.npu.empty_cache()
    write(args.output / "complete.json", {"complete": True})


if __name__ == "__main__":
    main()
