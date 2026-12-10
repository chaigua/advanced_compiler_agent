#!/usr/bin/env python3
"""Summarize every retained sample using the team's median convention."""

import csv
import json
import shutil
import statistics
import sys
from pathlib import Path


def summarize(run_dir):
    own = Path(__file__).resolve().parent
    rows = json.loads((run_dir / "result.json").read_text())
    receipt = json.loads((run_dir / "receipt.json").read_text())
    assert receipt["status"] == "passed" and len(rows) == 5
    official = json.loads((own.parent / "evidence/official-h200.json").read_text())
    h200 = {row["case"]: row["properties"] for row in official["cases"]}
    summaries = []
    for row in rows:
        summary = {"case": row["case"], "flops": row["flops"], "bytes": row["bytes"]}
        for tag in ("baseline", "optimized"):
            record = row["implementations"][tag]
            measured = record["measurement"]
            samples = measured["samples_ms"]
            assert len(samples) == 15
            median_ms = statistics.median(samples)
            assert median_ms == measured["median_ms"]
            summary.update(
                {
                    f"{tag}_us": median_ms * 1000,
                    f"{tag}_mfu": row["flops"] / (median_ms / 1000) / 23e12,
                    f"{tag}_mbu": row["bytes"] / (median_ms / 1000) / 1.6e12,
                    f"{tag}_min_us": min(samples) * 1000,
                    f"{tag}_max_us": max(samples) * 1000,
                    f"{tag}_cv": statistics.stdev(samples) / statistics.mean(samples),
                }
            )
        gpu = h200[row["case"]]
        assert int(gpu["tileops_flops"]) == row["flops"]
        assert int(gpu["tileops_bytes"]) == row["bytes"]
        summary["speedup_vs_npu_baseline"] = summary["baseline_us"] / summary["optimized_us"]
        summary["official_h200_us"] = float(gpu["tileops_device_busy_ms"]) * 1000
        summary["official_h200_vs_npu_ratio"] = (
            summary["official_h200_us"] / summary["optimized_us"]
        )
        summaries.append(summary)
    result = {
        "op": "SSDChunkCumsumFwdOp",
        "run_dir": str(run_dir),
        "statistic": "median of all 15 NPU Event elapsed-time samples",
        "compute_peak_flops": 23e12,
        "bandwidth_reference_bytes_s": 1.6e12,
        "mbu_basis": "semantic input/output bytes; not measured physical HBM traffic",
        "clock_policy": "platform-default",
        "formal_locked_protocol": False,
        "gpu_comparison": "official published H200, matched workload and dtype, not shared input tensors",
        "gpu_snapshot_commit": official["snapshot_commit"],
        "cases": summaries,
    }
    (own / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    shutil.copyfile(run_dir / "result.json", own / "raw_samples.json")
    with (own / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]).resolve())
