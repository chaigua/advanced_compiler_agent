#!/usr/bin/env python3
"""Paired MinP device measurements using the new repository's FFTS parser.

The site uses platform clocks and cooperative per-card reservations. This is
not an ascend950-profiler-locked-v1 receipt. Preserve every sample and report
both the repository mean and the delivery median.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from min_p_delivery import DELIVERY, ROOT, baseline, cases, optimized, reservation, seed, setup

P_VECTOR = 23.6544e12
BW = 1.6e12


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def query(*args):
    r = subprocess.run(["npu-smi", "info", *args], capture_output=True, text=True, timeout=20)
    return {"returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr}


def fingerprints():
    paths = [ROOT / "src/tileops/kernels/ascend/sampling/min_p.py",
             ROOT / "src/tileops/manifest/spec/sampling.yaml",
             ROOT / "benchmarks/ascend/profile_parser.py",
             DELIVERY / "kernel/baseline.py", DELIVERY / "min_p_delivery.py", Path(__file__)]
    return {str(p.relative_to(DELIVERY.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


class PairTimer:
    def __init__(self, root):
        import torch
        from tilelang.profiler.msprof import get_msprof_cache_flush_kernel
        self.root = root
        self.buffer = torch.empty((1 << 30) // 4, dtype=torch.int32, device="npu")
        self.flush = get_msprof_cache_flush_kernel((1 << 30) // 4, "int32")

    def prepare(self):
        import torch
        self.flush(self.buffer)
        torch.npu.synchronize()

    def sample(self, fn, args, name):
        import torch
        from benchmarks.ascend.timing import _profile, FLUSH_NAME
        from benchmarks.ascend.profile_parser import _parse_ffts_profile, _resolve_kernel_names
        self.prepare()
        with _profile(self.root / name) as prof:
            output = fn(*args)
            torch.npu.synchronize()
            prof.step()
        path = Path(prof.prof_if.prof_path)
        record = _parse_ffts_profile(path, 1, exclude_name_marker=FLUSH_NAME)
        names = _resolve_kernel_names(path)
        seen = set()
        for f in path.rglob("ffts_profile*"):
            if f.name.endswith(".done"):
                continue
            for v in struct.iter_unpack("<16q", f.read_bytes()):
                if v[1]:
                    seen.add((v[0] >> 32) & 65535)
        missing = {k: v for k, v in names.items() if k not in seen}
        if missing:
            raise RuntimeError(f"Named device tasks not covered by FFTS: {missing}")
        if record["latency_ms"] <= 0 or record["profile_excluded_kernel_count"]:
            raise RuntimeError("Missing device execution or cache flush inside the timing window")
        record.update(profile_path=str(path), named_kernel_count=len(names),
                      uncovered_named_tasks=missing)
        del output
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    claim = reservation()
    torch = setup()
    from benchmarks.api import Implementation
    from benchmarks.ascend.runner import benchmark_case, runtime_versions
    import torch_npu
    physical = os.environ.get("TILEOPS_PHYSICAL_DEVICE", "0")
    hashes = fingerprints()
    environment = {"reservation": claim, "python": sys.version,
                   "packages": {n: importlib.metadata.version(n) for n in ["torch", "torch-npu", "tilelang"]},
                   "cann_components": runtime_versions(torch_npu.utils.get_cann_version),
                   "device": torch.npu.get_device_name(0), "physical_device": int(physical),
                   "clock_policy": "platform-default", "formal_locked_protocol": False,
                   "source_sha256": hashes, "npu_smi_before": query(),
                   "frequency_before": query("-t", "freq", "-i", physical)}
    dump(args.run_dir / "environment.json", environment)
    timer = PairTimer(args.run_dir / "profiles")
    rows = []
    for case in cases():
        torch.manual_seed(seed(case.id))
        op = optimized()
        old = baseline(case)
        implementations = {"baseline": Implementation(old), "optimized": Implementation(op)}
        checks = benchmark_case(case, implementations, None, name=case.id, verify_only=True)
        flops, num_bytes = map(int, op.eval_roofline())
        x, probability = case.inputs
        row = {"case_id": case.id, "batch": x.shape[0], "vocab": x.shape[1],
               "dtype": str(x.dtype).split(".")[-1], "seed": seed(case.id),
               "input_sha256": [hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for t in case.inputs],
               "flops": flops, "bytes": num_bytes, "compute_peak_ops_s": P_VECTOR,
               "bandwidth_reference_bytes_s": BW, "implementations": checks}
        records = {tag: [] for tag in implementations}
        for rnd in range(3):
            order = ["baseline", "optimized"] if rnd % 2 == 0 else ["optimized", "baseline"]
            for tag in order:
                fn = implementations[tag].run
                for _ in range(3):
                    timer.prepare()
                    output = fn(*case.inputs)
                    torch.npu.synchronize()
                    del output
                for index in range(5):
                    sample = timer.sample(fn, case.inputs, f"{case.id}/{tag}-round-{rnd}/sample-{index}")
                    sample.update(round=rnd, index=index)
                    records[tag].append(sample)
                    with (args.run_dir / "samples.jsonl").open("a") as out:
                        out.write(json.dumps({"case_id": case.id, "implementation": tag, **sample}) + "\n")
                print(case.id, rnd, tag, "mean_us", round(statistics.mean(s["latency_ms"] for s in records[tag]) * 1000, 4), flush=True)
        for tag, samples in records.items():
            times = [s["latency_ms"] for s in samples]
            seconds = statistics.median(times) / 1000
            checks[tag].update(measurement={"protocol": "minp-site-paired-ffts-platform-clock-v1",
                                           "formal_locked_protocol": False, "warmup_per_round": 3,
                                           "rounds": 3, "samples_per_round": 5, "cache_eviction_bytes": 1 << 30,
                                           "samples_ms": times, "median_ms": statistics.median(times),
                                           "mean_ms": statistics.mean(times), "min_ms": min(times), "max_ms": max(times),
                                           "records": samples},
                               mfu=flops / (P_VECTOR * seconds), mbu=num_bytes / (BW * seconds),
                               mbu_basis="interface-byte estimate from new repository eval_roofline; not physical HBM utilization")
        row["speedup"] = checks["baseline"]["measurement"]["median_ms"] / checks["optimized"]["measurement"]["median_ms"]
        rows.append(row)
        dump(args.run_dir / "result.json", rows)
        case._release()
    if fingerprints() != hashes:
        raise RuntimeError("Measured source changed during the run")
    dump(args.run_dir / "receipt.json", {"status": "passed", "cases": len(rows), "samples": len(rows) * 30,
         "formal_locked_protocol": False, "source_sha256": hashes,
         "npu_smi_after": query(), "frequency_after": query("-t", "freq", "-i", physical)})


if __name__ == "__main__":
    main()
