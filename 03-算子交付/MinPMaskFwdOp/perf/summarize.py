"""Recompute delivery medians, utilization estimates and official-H200 references."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE / "result.json").read_text())
h200 = json.loads((HERE / "h200_reference.json").read_text())
gpu = {r["case_id"]: r for r in h200["cases"]}
summary = {"statistic": "sum of case medians; utilization = sum(work) / sum(case median time) / peak",
           "mfu_basis": "semantic operations / FP32 Vector reference peak (23.6544e12 ops/s)",
           "mbu_basis": "repository interface bytes / 1.6e12 bytes/s; effective estimate, not physical HBM utilization",
           "cases": [], "aggregate": {}}
for row in rows:
    item = {k: row[k] for k in ("case_id", "batch", "vocab", "dtype", "flops", "bytes", "speedup")}
    for tag in ("baseline", "optimized"):
        impl = row["implementations"][tag]
        m = impl["measurement"]
        item[tag] = {"median_us": 1000 * m["median_ms"], "mean_us": 1000 * m["mean_ms"],
                     "min_us": 1000 * m["min_ms"], "max_us": 1000 * m["max_ms"],
                     "samples": len(m["samples_ms"]), "mfu": impl["mfu"], "mbu": impl["mbu"]}
    official = gpu.get(row["case_id"])
    if official:
        assert (official["flops"], official["bytes"]) == (row["flops"], row["bytes"])
        item["h200_us"] = official["device_busy_ms"] * 1000
        item["h200_over_npu"] = item["h200_us"] / item["optimized"]["median_us"]
    else:
        item["h200_us"] = None
        item["h200_over_npu"] = None
    summary["cases"].append(item)
F, D = sum(r["flops"] for r in rows), sum(r["bytes"] for r in rows)
for tag in ("baseline", "optimized"):
    t = sum(r[tag]["median_us"] for r in summary["cases"])
    summary["aggregate"][tag] = {"sum_median_us": t, "mfu": F / (t * 1e-6 * 23.6544e12), "mbu": D / (t * 1e-6 * 1.6e12)}
a = summary["aggregate"]
a["speedup"] = a["baseline"]["sum_median_us"] / a["optimized"]["sum_median_us"]
a["latency_reduction"] = 1 - 1 / a["speedup"]
summary["h200_reference_only"] = {"source_commit": h200["source_commit"], "matched_cases": len(gpu),
                                  "missing_cases": h200["missing_cases"], "same_input_replay": False,
                                  "npu_no_slower_count": sum(r["h200_over_npu"] is not None and r["h200_over_npu"] >= 1 for r in summary["cases"])}
(HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (HERE / "summary.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["case", "baseline_us", "optimized_us", "speedup", "baseline_MFU_pct", "optimized_MFU_pct", "baseline_effective_MBU_pct", "optimized_effective_MBU_pct", "H200_us", "H200_over_NPU"])
    for r in summary["cases"]:
        b, o = r["baseline"], r["optimized"]
        w.writerow([r["case_id"], b["median_us"], o["median_us"], r["speedup"], b["mfu"]*100, o["mfu"]*100, b["mbu"]*100, o["mbu"]*100, r["h200_us"], r["h200_over_npu"]])
print(json.dumps(summary["aggregate"], indent=2))
