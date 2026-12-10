#!/usr/bin/env python3
"""Render summary.csv with matplotlib; no NPU access is required."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
with (args.directory / "summary.csv").open() as f:
    rows = list(csv.DictReader(f))
labels = [
    r["case"].removeprefix("mamba2-").replace("-bfloat16", " BF16").replace("-float16", " FP16")
    for r in rows
]
fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
for offset, key, name, color in [
    (-0.25, "baseline_us", "950PR repository baseline", "#8b9bab"),
    (0, "optimized_us", "950PR optimized", "#2479aa"),
    (0.25, "official_h200_us", "Official H200 (published)", "#54a46c"),
]:
    ax.bar(
        [i + offset for i in range(len(rows))],
        [float(r[key]) for r in rows],
        0.25,
        label=name,
        color=color,
    )
ax.set_xticks(range(len(rows)), labels, rotation=12)
ax.set_yscale("log")
ax.set_ylabel("Median time (microseconds, log scale)")
ax.set_title("SSDChunkCumsumFwdOp")
ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.text(
    0.02,
    -0.04,
    "NPU: Event elapsed. H200: CUPTI kernel busy time (official 2026-12-09). Different timers and inputs.",
    fontsize=9,
)
fig.savefig(args.directory / "comparison.png", dpi=180, bbox_inches="tight")
