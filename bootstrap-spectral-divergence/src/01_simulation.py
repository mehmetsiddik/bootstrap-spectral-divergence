"""Main simulation study (p=10, n0=500). Writes results/all_results.json,
results/power_curve.csv, results/detection_path.csv."""
import json, time
import numpy as np, pandas as pd
from pathlib import Path
from spectral_tools import *

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)

SEED = 20260520
rng = np.random.default_rng(SEED)
B_BOOT, R_MC, R_DELAY, MAX_POST_WINDOWS = 3000, 3000, 1500, 25
ALPHA_FWER, NMAX, RIDGE = 0.05, 200, 0.02
P, N0, K_MAIN = 10, 500, 50
K_VALUES = [20, 30, 50, 75]

SCENARIOS, EIG_DENSE, _ = build_scenarios(P, rng)
t0 = time.time()

thresholds, alpha_k_map = {}, {}
for k in K_VALUES:
    Lk = int(np.ceil(NMAX / k))
    alpha_k = min(ALPHA_FWER / Lk, 0.99)   # each window size calibrated separately
    alpha_k_map[k] = alpha_k
    bv = bootstrap_null_values(P, N0, k, B_BOOT, RIDGE, rng)
    thresholds[k] = {s: float(np.quantile(bv[s], 1 - alpha_k)) for s in STAT_NAMES}
    print(f"k={k} alpha_k={alpha_k:.5f} thresholds={thresholds[k]}")

size_by_k = {k: one_window_perf(P, N0, k, SCENARIOS["Null"], thresholds[k], R_MC, RIDGE, rng)
             for k in K_VALUES}

power_k50 = {name: one_window_perf(P, N0, K_MAIN, S, thresholds[K_MAIN], R_MC, RIDGE, rng)
             for name, S in SCENARIOS.items() if name != "Null"}

rows = []
for g in np.round(np.arange(1.00, 2.51, 0.05), 2):
    r = {"gamma": g}
    r.update(one_window_perf(P, N0, K_MAIN, g * np.eye(P), thresholds[K_MAIN], R_MC, RIDGE, rng))
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "power_curve.csv", index=False)

delay_results = {n: detection_delay(P, N0, K_MAIN, SCENARIOS[n], thresholds[K_MAIN],
                                    R_DELAY, RIDGE, rng, MAX_POST_WINDOWS)
                 for n in ["Global_1.50", "SingleSpike_2.00", "Balanced_2.00", "DenseRotated"]}

# one representative monitoring path (8 pre-change + 10 post-change windows)
S0h = sample_covariance(mvn_sample(N0, np.eye(P), rng), RIDGE)
prow = []
for w in range(1, 19):
    Sig = np.eye(P) if w <= 8 else SCENARIOS["Global_1.50"]
    st = all_statistics(S0h, sample_covariance(mvn_sample(K_MAIN, Sig, rng), RIDGE), K_MAIN)
    prow.append({"window": w, "regime": "Pre-change" if w <= 8 else "Post-change",
                 **{s: st[s] / thresholds[K_MAIN][s] for s in STAT_NAMES}})
pd.DataFrame(prow).to_csv(OUT / "detection_path.csv", index=False)

json.dump({"thresholds": thresholds, "alpha_k": alpha_k_map, "size_by_k": size_by_k,
           "power_k50": power_k50, "delay_results": delay_results,
           "eig_dense": EIG_DENSE.tolist(),
           "settings": {"B_BOOT": B_BOOT, "R_MC": R_MC, "R_DELAY": R_DELAY,
                        "MAX_POST_WINDOWS": MAX_POST_WINDOWS, "ALPHA_FWER": ALPHA_FWER,
                        "NMAX": NMAX, "RIDGE": RIDGE, "P": P, "N0": N0,
                        "K_MAIN": K_MAIN, "K_VALUES": K_VALUES, "SEED": SEED}},
          open(OUT / "all_results.json", "w"), indent=2)
print(f"done in {time.time()-t0:.0f}s")
