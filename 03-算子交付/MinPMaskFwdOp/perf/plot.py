"""Render the measured medians; requires matplotlib, does not access an accelerator."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
rows = json.loads((p / "summary.json").read_text())["cases"]
labels = [f"B{r['batch']} V{r['vocab']} {r['dtype']}" for r in rows]
y = list(range(len(rows)))
fig, ax = plt.subplots(figsize=(11, 5.2), layout="constrained")
ax.barh([v-0.22 for v in y], [r["baseline"]["median_us"] for r in rows], height=0.22, label="New-repo NPU baseline", color="#94a3b8")
ax.barh(y, [r["optimized"]["median_us"] for r in rows], height=0.22, label="Optimized NPU", color="#2563eb")
for i, r in enumerate(rows):
    if r["h200_us"] is not None:
        ax.barh(i+0.22, r["h200_us"], height=0.22, color="#16a34a", label="Published H200 reference" if i == 0 else None)
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Median device execution time (us; log scale)")
ax.set_title("MinPMaskFwdOp: 950PR migration measurements, 2026-12-10")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(loc="lower right")
fig.savefig(p / "comparison.svg")
fig.savefig(p / "comparison.png", dpi=150)

svg = p / "comparison.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
