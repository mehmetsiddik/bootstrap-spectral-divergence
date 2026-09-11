"""
Builds the power-delay trade-off figure (Figure 9 in the paper) from
results/size_power_delay_summary.csv, which is produced by
Simulation_Study.ipynb.

Run from inside the src/ folder:
    python make_power_delay_figure.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

df = pd.read_csv("../results/size_power_delay_summary.csv")

STAT_ORDER = ["KL_reverse", "KL_forward", "Jeffreys", "Bhattacharyya"]
STAT_LABELS = {
    "KL_reverse": r"$T_{\mathrm{KL}}^{1\to0}$",
    "KL_forward": r"$T_{\mathrm{KL}}^{0\to1}$",
    "Jeffreys": r"$T_{\mathrm{J}}$",
    "Bhattacharyya": r"$T_{\mathrm{B}}$",
}
COLORS = {
    "KL_reverse": "#1b9e77",
    "KL_forward": "#d95f02",
    "Jeffreys": "#7570b3",
    "Bhattacharyya": "#e7298a",
}

SCENARIOS = ["Global_1.50", "SingleSpike_2.00", "Balanced_2.00", "DenseRotated"]
SCEN_LABELS = {
    "Global_1.50": "Global inflation (1.50)",
    "SingleSpike_2.00": "Single spike",
    "Balanced_2.00": "Balanced",
    "DenseRotated": "Dense rotated",
}
MARKERS = {
    "Global_1.50": "o",
    "SingleSpike_2.00": "^",
    "Balanced_2.00": "s",
    "DenseRotated": "D",
}

K = 50
sub = df[(df.k == K) & (df.scenario.isin(SCENARIOS))]

fig, ax = plt.subplots(figsize=(8.6, 5.4))

for stat in STAT_ORDER:
    for scen in SCENARIOS:
        row = sub[(sub.scenario == scen) & (sub.statistic == stat)]
        dp = row["detection_probability_within_max"].values[0]
        delay = row["mean_delay_detected"].values[0]
        if np.isnan(delay):
            ax.scatter(560, max(dp, 0.02), marker=MARKERS[scen], facecolor="none",
                       edgecolor=COLORS[stat], s=90, linewidth=1.6, zorder=3)
        else:
            ax.scatter(delay, dp, marker=MARKERS[scen], color=COLORS[stat], s=90,
                       edgecolor="black", linewidth=0.5, zorder=3)

stat_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS[s],
                        markeredgecolor='black', markersize=9, label=STAT_LABELS[s])
                 for s in STAT_ORDER]
scen_handles = [Line2D([0], [0], marker=MARKERS[sc], color='gray', linestyle='None',
                        markersize=9, label=SCEN_LABELS[sc]) for sc in SCENARIOS]

leg1 = ax.legend(handles=stat_handles, title="Statistic", loc="upper left",
                  bbox_to_anchor=(1.01, 1.0), fontsize=8, title_fontsize=9, frameon=True)
ax.add_artist(leg1)
ax.legend(handles=scen_handles, title="Scenario", loc="upper left",
          bbox_to_anchor=(1.01, 0.55), fontsize=8, title_fontsize=9, frameon=True)

ax.set_xlabel("Mean detection delay (observations)")
ax.set_ylabel("Detection probability within horizon")
ax.set_xlim(0, 620)
ax.set_ylim(-0.03, 1.08)
ax.axvspan(0, 300, color="#f0f0f0", zorder=0)
ax.text(150, 1.03, "favourable region", fontsize=8, ha="center", color="dimgray")
ax.grid(alpha=0.3, zorder=0)

fig.tight_layout()
fig.savefig("../figures/simulation_power_delay_Q1.pdf")
fig.savefig("../figures/simulation_power_delay_Q1.png", dpi=200)
print("saved")
