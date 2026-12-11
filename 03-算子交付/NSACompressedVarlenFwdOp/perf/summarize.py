#!/usr/bin/env python3
"""Summarize three NPU runs and retain the decoded device PMU evidence."""

import argparse
import hashlib
import json
import shutil
import statistics
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nsa_delivery  # noqa: F401 - configure vendored package paths
from benchmarks.ascend.profile_parser import _resolve_kernel_names
from benchmarks.ascend.timing import FLUSH_NAME


def pipes(path):
    names = _resolve_kernel_names(path)
    records = []
    for source in path.rglob("ffts_profile*"):
        if source.name.endswith(".done"):
            continue
        data = source.read_bytes()
        if len(data) % 128:
            raise ValueError(f"Incomplete FFTS record: {source}")
        for offset in range(0, len(data), 128):
            values = struct.unpack_from("<16q", data, offset)
            if values[1] == 0:
                continue
            name = names.get((values[0] >> 32) & 65535, "unknown")
            if FLUSH_NAME in name:
                continue
            records.append(
                {
                    "name": name,
                    "engine": "aiv" if values[2] >= 1 << 31 else "aic",
                    "start_ns": values[14],
                    "end_ns": values[15],
                    "total_cycles": values[1],
                    "vec_cycles": values[4],
                    "mad_cycles": values[5],
                    "scalar_cycles": values[6],
                    "mte1_cycles": values[7],
                    "mte2_cycles": values[8],
                    "mte3_cycles": values[9],
                    "fixpipe_cycles": values[12],
                    "source_sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent
    raw = json.loads((args.run_dir / "result.json").read_text())
    receipt = json.loads((args.run_dir / "receipt.json").read_text())
    assert receipt["status"] == "passed" and len(raw) == 9
    rows = []
    pmu = []
    for case in dict.fromkeys(r["case"] for r in raw):
        source_rows = [r for r in raw if r["case"] == case]
        assert sorted(r["round"] for r in source_rows) == [0, 1, 2]
        first = source_rows[0]
        flops, num_bytes = first["flops"], first["bytes"]
        compute, bandwidth = first["compute_peak_flops"], first["bandwidth_reference_bytes_s"]
        row = {
            k: first[k]
            for k in [
                "case",
                "params",
                "flops",
                "bytes",
                "compute_peak_flops",
                "bandwidth_reference_bytes_s",
            ]
        }
        row["memory_model_lower_bound_us"] = num_bytes / bandwidth * 1e6
        row["model_mfu_ceiling"] = min(1, flops * bandwidth / num_bytes / compute)
        row["implementations"] = {}
        for tag in ("baseline", "optimized"):
            samples = [r["implementations"][tag]["measurement"]["median_ms"] for r in source_rows]
            median = statistics.median(samples)
            records = []
            for source_row in source_rows:
                for i, sample in enumerate(
                    source_row["implementations"][tag]["measurement"]["records"]
                ):
                    parsed = pipes(Path(sample["profile_path"]))
                    pmu.append(
                        {
                            "case": case,
                            "implementation": tag,
                            "round": source_row["round"],
                            "sample": i,
                            "records": parsed,
                        }
                    )
                    records.extend(parsed)
            ratios = {}
            for engine in ("aic", "aiv"):
                items = [r for r in records if r["engine"] == engine]
                total = sum(r["total_cycles"] for r in items)
                ratios[engine] = (
                    {
                        pipe: sum(r[pipe + "_cycles"] for r in items) / total
                        for pipe in ("vec", "mad", "scalar", "mte1", "mte2", "mte3", "fixpipe")
                    }
                    if total
                    else None
                )
            row["implementations"][tag] = {
                "round_medians_us": [v * 1000 for v in samples],
                "median_us": median * 1000,
                "mfu": flops / (median / 1000) / compute,
                "mbu": num_bytes / (median / 1000) / bandwidth,
                "pmu_cycle_weighted_ratios": ratios,
            }
        row["speedup"] = (
            row["implementations"]["baseline"]["median_us"]
            / row["implementations"]["optimized"]["median_us"]
        )
        rows.append(row)
    for source, target in [
        ("result.json", "raw_results.json"),
        ("environment.json", "environment.json"),
        ("receipt.json", "receipt.json"),
    ]:
        shutil.copyfile(args.run_dir / source, destination / target)
    (destination / "result.json").write_text(json.dumps(rows, indent=2) + "\n")
    (destination / "device_records.json").write_text(json.dumps(pmu, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
