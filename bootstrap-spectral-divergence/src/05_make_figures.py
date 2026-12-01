"""All figures from results/ (run 01-04 first)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT, FIG = ROOT / "results", ROOT / "figures"; FIG.mkdir(exist_ok=True)
d = json.load(open(OUT / "all_results.json"))

COLOR = {"KL01": "tab:blue", "KL10": "tab:orange", "Jeffreys": "tab:green", "Bhattacharyya": "tab:red"}
MARK = {"KL01": "o", "KL10": "s", "Jeffreys": "^", "Bhattacharyya": "d"}
LINE = {"KL01": "-", "KL10": "--", "Jeffreys": "-.", "Bhattacharyya": ":"}
LABEL = {"KL01": "KL(0$\\to$1)", "KL10": "KL(1$\\to$0)", "Jeffreys": "Jeffreys", "Bhattacharyya": "Bhattacharyya"}
ORDER = ["KL01", "KL10", "Jeffreys", "Bhattacharyya"]

# ---------------- Figure 1: heatmap of first-window power, k=50 ----------------
scenarios = ["Global_1.25","Global_1.50","Global_2.00","SingleSpike_2.00","TwoSpike_2.00","Balanced_2.00","DenseRotated"]
scen_label = {"Global_1.25":"Global 1.25","Global_1.50":"Global 1.50","Global_2.00":"Global 2.00",
              "SingleSpike_2.00":"Single spike","TwoSpike_2.00":"Two spike","Balanced_2.00":"Balanced","DenseRotated":"Dense rotated"}
mat = np.array([[d["power_k50"][sc][s] for s in ORDER] for sc in scenarios])
fig, ax = plt.subplots(figsize=(6.2,4.4))
im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LABEL[s] for s in ORDER], rotation=20, ha="right")
ax.set_yticks(range(len(scenarios))); ax.set_yticklabels([scen_label[s] for s in scenarios])
for i in range(len(scenarios)):
    for j in range(len(ORDER)):
        ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center",
                 color="white" if mat[i,j] < 0.6 else "black", fontsize=8)
cb = fig.colorbar(im, ax=ax); cb.set_label("First-window power")
ax.set_title("First-window power at $k=50$ across alternatives")
fig.tight_layout(); fig.savefig(FIG/"simulation_power_heatmap_Q1.pdf"); plt.close(fig)

# ---------------- Figure 2: power curves vs gamma ----------------
pc = pd.read_csv(OUT/"power_curve.csv")
fig, ax = plt.subplots(figsize=(6.2,4.2))
for s in ORDER:
    ax.plot(pc["gamma"], pc[s], color=COLOR[s], marker=MARK[s], linestyle=LINE[s],
             markersize=4, markevery=3, label=LABEL[s])
ax.axhline(0.05, color="gray", linewidth=0.8, linestyle=":")
ax.set_xlabel(r"Global inflation factor $\gamma$ ($\Sigma_1=\gamma I_p$)")
ax.set_ylabel("First-window power")
ax.set_title("Power under global covariance inflation, $k=50$")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"simulation_power_curves_Q1.pdf"); plt.close(fig)

# ---------------- Figure 3: detection path (preserve original look, fixed x-ticks) ----------------
path_df = pd.read_csv(OUT/"detection_path.csv")
fig, ax = plt.subplots(figsize=(6.6,4.2))
for s in ORDER:
    ax.plot(path_df["window"], path_df[s], color=COLOR[s], marker=MARK[s], linestyle=LINE[s],
             markersize=5, label=LABEL[s])
ax.axhline(1.0, color="gray", linewidth=0.9)
ax.text(0.3, 1.04, "Bootstrap threshold", color="gray", fontsize=8, transform=ax.get_yaxis_transform())
change_idx = path_df[path_df["regime"]=="Post-change"]["window"].min()
ax.axvline(change_idx-0.5, color="gray", linestyle="--", linewidth=0.9)
ax.text(change_idx-0.4, ax.get_ylim()[1]*0.95, "Change", color="gray", fontsize=8)
all_windows = path_df["window"].values
ax.set_xticks(all_windows); ax.set_xticklabels([str(int(w)) for w in all_windows])
ax.set_xlabel("Monitoring window index")
ax.set_ylabel("Statistic / critical value")
ax.set_title("Representative monitoring path, $k=50$, Global 1.50")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(FIG/"simulation_detection_path_Q1.pdf"); plt.close(fig)

# ---------------- Figure A1: calibration across k ----------------
size_by_k = d["size_by_k"]
ks = sorted(int(k) for k in size_by_k.keys())
fig, ax = plt.subplots(figsize=(6.2,4.2))
for s in ORDER:
    vals = [size_by_k[str(k)][s] for k in ks]
    ax.plot(ks, vals, color=COLOR[s], marker=MARK[s], linestyle=LINE[s], label=LABEL[s])
ax.axhline(0.05, color="gray", linewidth=0.8, linestyle=":")
for k in ks:
    ax.axhline(d["alpha_k"][str(k)], color="lightgray", linewidth=0.5)
ax.set_xlabel("Window size $k$"); ax.set_ylabel("Empirical rejection rate under $H_0$")
ax.set_title("Bootstrap calibration across window sizes")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG/"simulation_calibration_appendix_Q1.pdf"); plt.close(fig)

# ---------------- Figure A2: power-delay scatter, k=50 ----------------
delay = d["delay_results"]
fig, ax = plt.subplots(figsize=(6.2,4.4))
markers_scn = {"Global_1.50":"o","SingleSpike_2.00":"s","Balanced_2.00":"^","DenseRotated":"D"}
for scn, mk in markers_scn.items():
    for s in ORDER:
        dp = delay[scn][s]["detection_probability"]; md = delay[scn][s]["mean_delay"]
        ax.scatter(md, dp, color=COLOR[s], marker=mk, s=55,
                    edgecolor="black", linewidth=0.4)
from matplotlib.lines import Line2D
leg1 = [Line2D([0],[0], marker=mk, color="w", markerfacecolor="gray", markeredgecolor="black", label=scn.replace("_2.00","").replace("_"," "), markersize=8) for scn,mk in markers_scn.items()]
leg2 = [Line2D([0],[0], marker="o", color=COLOR[s], label=LABEL[s], markersize=7) for s in ORDER]
leg_a = ax.legend(handles=leg1, title="Scenario", loc="lower right", fontsize=7, frameon=False)
ax.add_artist(leg_a)
ax.legend(handles=leg2, title="Statistic", loc="upper right", fontsize=7, frameon=False)
ax.set_xlabel("Mean detection delay (observations)")
ax.set_ylabel("Detection probability")
ax.set_title("Power-delay trade-off, $k=50$")
fig.tight_layout(); fig.savefig(FIG/"simulation_power_delay_Q1.pdf"); plt.close(fig)

print("Figures written:", sorted(p.name for p in FIG.glob("*.pdf")))


def plot_one(tag, title, fname, approx_dates=False):
    df = pd.read_csv(OUT/f"realdata_{tag}.csv", parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(7.2,4.0))
    for s in ORDER:
        sub = df[df["statistic"]==s]
        ax.plot(sub["date"], sub["normalized_value"], color=COLOR[s], linewidth=1.1, label=LABEL[s])
    ax.axhline(1.0, color="gray", linewidth=0.9, linestyle="--")
    ax.set_ylabel("Statistic / critical value")
    xlabel = "Date (approximate business-day calendar)" if approx_dates else "Date"
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    fig.tight_layout()
    fig.savefig(FIG/fname, dpi=200 if fname.endswith(".png") else None)
    plt.close(fig)

plot_one("EuStockMarkets", "EuStockMarkets covariance-monitoring path", "empirical_monitoring_EuStockMarkets_Q1.png", approx_dates=True)
plot_one("FF10", "Fama--French 10 industry portfolios: covariance-monitoring path", "empirical_monitoring_FF10_Q1.pdf")
plot_one("GAFA", "gafa_stock covariance-monitoring path", "empirical_monitoring_GAFA_Q1.pdf")
print("done", sorted(p.name for p in FIG.glob("empirical_monitoring*")))
