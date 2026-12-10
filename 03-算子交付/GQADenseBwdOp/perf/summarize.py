"""Aggregate three trials per implementation; export MFU and minimum-I/O MBU."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = [json.loads(line) for line in args.input.read_text().splitlines()]
    cases = list(dict.fromkeys(r["case"] for r in raw))
    results = []
    for case in cases:
        for tag in ("repository-baseline", "tileops"):
            rows = sorted(
                [r for r in raw if r["case"] == case and r["implementation"] == tag],
                key=lambda r: r["trial"],
            )
            if [r["trial"] for r in rows] != [0, 1, 2]:
                raise ValueError(f"incomplete or duplicated trials: {case}/{tag}")
            times = [r["measurement"]["median_ms"] * 1000 for r in rows]
            values = [v * 1000 for r in rows for v in r["measurement"]["samples_ms"]]
            row = dict(
                correctness_backed=all(not r.get("no_ratio", False) for r in rows),
                case=case,
                implementation=tag,
                trial_us=times,
                median_us=statistics.median(times),
                min_us=min(values),
                max_us=max(values),
                flops=rows[0]["flops"],
                io_bytes=rows[0]["io_bytes"],
                mfu=statistics.median(r["mfu"] for r in rows),
                effective_mbu=statistics.median(r["effective_mbu"] for r in rows),
            )
            results.append(row)
    aggregate = {}
    for tag in ("repository-baseline", "tileops"):
        rows = [r for r in results if r["implementation"] == tag]
        aggregate[tag] = dict(
            mean_case_mfu=statistics.mean(r["mfu"] for r in rows),
            mean_case_effective_mbu=statistics.mean(r["effective_mbu"] for r in rows),
            total_us=sum(r["median_us"] for r in rows),
            weighted_mfu=sum(r["flops"] for r in rows)
            / (sum(r["median_us"] for r in rows) * 1e-6 * 378.4704e12),
            weighted_effective_mbu=sum(r["io_bytes"] for r in rows)
            / (sum(r["median_us"] for r in rows) * 1e-6 * 1.6e12),
        )
    aggregate["speedup_total"] = (
        aggregate["repository-baseline"]["total_us"] / aggregate["tileops"]["total_us"]
    )
    verified = {
        r["case"]
        for r in results
        if r["implementation"] == "repository-baseline" and r["correctness_backed"]
    }
    aggregate["verified_case_count"] = len(verified)
    aggregate["verified_speedup_total"] = sum(
        r["median_us"]
        for r in results
        if r["implementation"] == "repository-baseline" and r["case"] in verified
    ) / sum(
        r["median_us"]
        for r in results
        if r["implementation"] == "tileops" and r["case"] in verified
    )
    summary = dict(
        aggregation="median of three trial medians; arithmetic mean over 16 cases is the headline; weighted values shown separately",
        formal=False,
        aggregate=aggregate,
        cases=results,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    base = [r for r in results if r["implementation"] == "repository-baseline"]
    optimized = [r for r in results if r["implementation"] == "tileops"]
    labels = [
        c.replace("llama-", "")
        .replace("-bfloat16", " BF16")
        .replace("-float16", " FP16")
        .replace("-short", " S512")
        .replace("-long", " S2048")
        .replace("-mha", " MHA")
        for c in cases
    ]
    positions = list(range(len(cases)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
    for offset, rows, label, color in [
        (-0.18, base, "Repository baseline", "#7d8da1"),
        (0.18, optimized, "C75", "#237bb1"),
    ]:
        axes[0].barh(
            [i + offset for i in positions],
            [r["median_us"] for r in rows],
            height=0.34,
            label=label,
            color=color,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Device busy time (us, log scale)")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    axes[0].legend()
    for offset, key, label, color in [
        (-0.18, "mfu", "MFU", "#237bb1"),
        (0.18, "effective_mbu", "Effective MBU", "#4ca07b"),
    ]:
        axes[1].barh(
            [i + offset for i in positions],
            [r[key] * 100 for r in optimized],
            height=0.34,
            label=label,
            color=color,
        )
    axes[1].axvline(90, color="#b34d4d", linestyle="--", label="MFU target 90%")
    axes[1].set_xlabel("C75 utilization (%)")
    axes[1].set_xlim(0, 100)
    axes[1].legend()
    fig.suptitle("GQADenseBwdOp | Ascend 950PR | unlocked diagnostic measurement")
    fig.tight_layout()
    fig.savefig(args.output / "performance.png", dpi=150)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
