#!/usr/bin/env python3
"""Plot the collected results; requires matplotlib in the reporting environment."""

import json
from pathlib import Path


def main():
    destination = Path(__file__).resolve().parent
    rows = json.loads((destination / "result.json").read_text())
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    x = list(range(len(rows)))
    for ax, metric, label in zip(
        axes, ("median_us", "mfu", "mbu"), ("Device time (us)", "MFU (%)", "Model MBU (%)")
    ):
        scale = 1 if metric == "median_us" else 100
        for tag, offset, color in [("baseline", -0.18, "#8d99ae"), ("optimized", 0.18, "#247ba0")]:
            ax.bar(
                [i + offset for i in x],
                [r["implementations"][tag][metric] * scale for r in rows],
                0.36,
                label=tag,
                color=color,
            )
        ax.set_xticks(x, ["8x1k fp16", "4x1k fp16", "ragged bf16"], rotation=15)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(destination / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
