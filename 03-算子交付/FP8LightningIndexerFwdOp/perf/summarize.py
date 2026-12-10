#!/usr/bin/env python3
"""Summarize a completed capture and the frozen official H200 reference."""

import argparse
import json
from pathlib import Path


def summarize(rows, gpu):
    by_id = {r["case"]: r for r in gpu}
    assert len(rows) == len(by_id) == 18
    assert {r["case"] for r in rows} == set(by_id)
    result = {
        "cases": [],
        "aggregate_basis": "sum of FLOPs/bytes divided by sum of case medians",
    }
    for row in rows:
        f, b = row["flops"], row["bytes"]
        p, bw = row["compute_peak_flops"], row["bandwidth_reference_bytes_s"]
        lower_s = max(f / p, b / bw)
        assert by_id[row["case"]]["flops"] == f
        values = {
            "case": row["case"],
            "flops": f,
            "logical_bytes": b,
            "params": row["params"],
            "ideal_lower_bound_ms": lower_s * 1000,
            "mfu_upper": f / p / lower_s,
            "mbu_upper": b / bw / lower_s,
            "h200_ms": by_id[row["case"]]["latency_ms"],
        }
        for tag in ("baseline", "optimized"):
            capture = row["implementations"][tag]
            values[tag] = {
                "ms": capture["measurement"]["median_ms"],
                "mfu": capture["mfu"],
                "mbu": capture["mbu"],
            }
        values["speedup"] = values["baseline"]["ms"] / values["optimized"]["ms"]
        values["h200_over_npu"] = values["h200_ms"] / values["optimized"]["ms"]
        values["ideal_bound_fraction"] = lower_s * 1000 / values["optimized"]["ms"]
        result["cases"].append(values)
    total_f = sum(r["flops"] for r in rows)
    total_b = sum(r["bytes"] for r in rows)
    aggregate = {
        "flops": total_f,
        "logical_bytes": total_b,
        "compute_peak_flops": p,
        "bandwidth_reference_bytes_s": bw,
    }
    for tag in ("baseline", "optimized"):
        total_ms = sum(r[tag]["ms"] for r in result["cases"])
        aggregate[tag] = {
            "total_ms": total_ms,
            "mfu": total_f / p / (total_ms / 1000),
            "mbu": total_b / bw / (total_ms / 1000),
        }
    aggregate["h200_total_ms"] = sum(r["h200_ms"] for r in result["cases"])
    aggregate["speedup"] = (
        aggregate["baseline"]["total_ms"] / aggregate["optimized"]["total_ms"]
    )
    aggregate["h200_over_npu"] = (
        aggregate["h200_total_ms"] / aggregate["optimized"]["total_ms"]
    )
    bound_s = sum(r["ideal_lower_bound_ms"] for r in result["cases"]) / 1000
    aggregate["ideal_lower_bound_ms"] = bound_s * 1000
    aggregate["mfu_upper"] = total_f / p / bound_s
    aggregate["mbu_upper"] = total_b / bw / bound_s
    aggregate["ideal_bound_fraction"] = (
        bound_s * 1000 / aggregate["optimized"]["total_ms"]
    )
    result["aggregate"] = aggregate
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    gpu = json.loads(Path(__file__).with_name("official_h200.json").read_text())
    result = summarize(json.loads(args.result.read_text()), gpu)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
