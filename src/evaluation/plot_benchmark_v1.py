"""Publication plot for the paired checkpoint evaluation."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np


def plot_paired_deltas(results: dict[str, dict[str, Any]], destination: Path) -> None:
    rows = [
        ("Forecast-aware heuristic", results["overall"]["forecast"]),
        ("Reactive heuristic", results["overall"]["heuristic"]),
        ("Double-DQN", results["overall"]["ddqn"]),
        ("Fixed three-stop (dry only)", results["dry_green"]["dry_fixed"]),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 4.2), layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    rng = np.random.default_rng(42)
    for i, (_, row) in enumerate(rows):
        delta = [value for _, value in row["deltas"]]
        ax.scatter(delta, i - 0.12 + rng.uniform(-0.12, 0.12, len(delta)), s=16,
                   color="#397b94", alpha=0.58, linewidths=0)
        lo, hi = row["ci95"]
        ax.hlines(i + 0.16, lo, hi, color="#092e4a", linewidth=2.4)
        ax.scatter(row["mean"], i + 0.16, color="#092e4a", s=32, zorder=3)
        ax.text(1.015, i, f"{row['mean']:+.1f} s\n{row['wins']}/{row['n']} wins",
                transform=ax.get_yaxis_transform(), va="center", color="#092e4a", fontsize=10)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.axvline(0, linewidth=1.1, linestyle="--", color="#566578")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.16)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Seconds saved by PPO (reference time − PPO time)")
    ax.set_title("One dot per jointly finished seed  ·  Mean and paired bootstrap 95% CI",
                 loc="left", fontsize=10, color="#465a6e", pad=14)
    fig.suptitle("Where PPO gains race time", fontsize=19, fontweight="bold", x=0.02, ha="left")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
