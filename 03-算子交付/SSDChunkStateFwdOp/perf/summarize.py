"""Summarize three SSD benchmark rounds without discarding samples."""

import argparse
import json
from pathlib import Path
import shutil
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "runs"
    raw.mkdir(exist_ok=True)
    rounds = []
    for number in range(1, 4):
        source = args.run_dir / f"measurement-{number:02d}/result.json"
        rounds.append(json.loads(source.read_text()))
        shutil.copyfile(source, raw / f"{number:02d}.json")
    result = {
        "protocol": "ascend950-graph-events-cold-input-observed-clocks",
        "aggregation": "median of three round medians; each round has 15 samples",
        "compute_peak_flops_s": rounds[0]["environment"]["compute_peak_flops_s"],
        "memory_peak_bytes_s": rounds[0]["environment"]["memory_peak_bytes_s"],
        "mbu_basis": "logical model input/output bytes; not measured physical HBM traffic",
        "kernel_commit": rounds[0]["environment"]["source_commit"],
        "raw_rounds": [f"runs/{n:02d}.json" for n in range(1, 4)],
        "cases": [],
    }
    table = [
        "# SSDChunkStateFwdOp 性能汇总",
        "",
        "每轮 15 次样本取中位数，再取三轮中位数；原始样本完整保留在 runs/。时间单位为 μs。MBU 为模型估算的有效 MBU。",
        "",
        "| 用例 | baseline μs | 优化 μs | 加速比 | baseline MFU | 优化 MFU | baseline MBU | 优化 MBU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    details = [
        "",
        "| 用例 | 实现 | 三轮中位数 μs | 全部样本最小–最大 μs |",
        "|---|---|---|---:|",
    ]
    for first in rounds[0]["cases"]:
        case_id = first["case_id"]
        row = {"case_id": case_id, "params": first["params"], "implementations": {}}
        for name in ("baseline", "optimized"):
            observations = [
                next(c for c in r["cases"] if c["case_id"] == case_id)[
                    "implementations"
                ][name]
                for r in rounds
            ]
            medians = [o["median_ms"] for o in observations]
            samples = [s for o in observations for s in o["samples_ms"]]
            duration = statistics.median(medians)
            flops, byte_count = observations[0]["flops"], observations[0]["bytes"]
            row["implementations"][name] = {
                "round_medians_ms": medians,
                "median_ms": duration,
                "min_ms": min(samples),
                "max_ms": max(samples),
                "sample_count": len(samples),
                "flops": flops,
                "bytes": byte_count,
                "mfu": flops / (duration * 1e-3 * result["compute_peak_flops_s"]),
                "mbu": byte_count / (duration * 1e-3 * result["memory_peak_bytes_s"]),
            }
            detail = ", ".join(f"{v * 1000:.3f}" for v in medians)
            details.append(
                f"| {case_id} | {name} | {detail} | {min(samples) * 1000:.3f}–{max(samples) * 1000:.3f} |"
            )
        base, opt = (row["implementations"][name] for name in ("baseline", "optimized"))
        row["speedup"] = base["median_ms"] / opt["median_ms"]
        table.append(
            f"| {case_id} | {base['median_ms'] * 1000:.3f} | {opt['median_ms'] * 1000:.3f} | "
            f"{row['speedup']:.2f}× | {base['mfu']:.2%} | {opt['mfu']:.2%} | "
            f"{base['mbu']:.2%} | {opt['mbu']:.2%} |"
        )
        result["cases"].append(row)
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "summary.md").write_text("\n".join(table + details) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
