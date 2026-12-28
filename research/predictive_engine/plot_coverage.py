import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
curve = data["selective_curve"]
x = range(len(curve))
model = [row["controls"]["price_volume"]["accuracy"] for row in curve]
baseline = [row["controls"]["always_not_up"]["matched_control_accuracy"] for row in curve]
up = [row["controls"]["always_up"]["matched_control_accuracy"] for row in curve]
balanced = [row["balanced_accuracy"] for row in curve]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
ax.plot(x, model, color="#12566B", linewidth=3.2, marker="o", label="Research model")
ax.plot(x, baseline, color="#EDB455", linewidth=1.9, linestyle="--", label="Always NOT-UP on the same rows")
ax.plot(x, balanced, color="#406BA4", linewidth=1.6, linestyle=":", label="Research model balanced accuracy")
ax.plot(x, up, color="#777D84", linewidth=1.3, linestyle="--", label="Always UP on the same rows")
ax.set_xticks(list(x), [f"{row['target']:.0%}" for row in curve])
ax.set_ylim(.22,.79)
ax.set_xlabel("Target share of the eligible stock universe")
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
ax.set_ylabel("Accuracy")
ax.set_title("Selective accuracy tracks the majority baseline", loc="left", pad=12, fontweight="bold")
ax.grid(axis="y", color="#E7E9EB")
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(.03,.32), fontsize=9)
fig.savefig(sys.argv[2], dpi=180, facecolor="white")

