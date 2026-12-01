"""Real-data monitoring (EuStockMarkets, FF10, GAFA) with all four statistics.
Settings: reference n0=250, window k=50, step 10, B=3000, alpha_FWER=0.05, rho=0.02."""
import time, json
import numpy as np
import pandas as pd
from pathlib import Path
from spectral_tools import *

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
DATA = ROOT / "data"

rng = np.random.default_rng(20260521)
K, STEP, B_BOOT, ALPHA_FWER, RIDGE, N_REF = 50, 10, 3000, 0.05, 0.02, 250

def compute_statistics(S0, S1, k):
    return all_statistics(S0, S1, k)

def run(tag, returns_df, dates, n_ref, k, step, b_boot, alpha_fwer, ridge, rng):
    returns_df = returns_df.reset_index(drop=True)
    reference = returns_df.iloc[:n_ref]
    monitoring_starts = list(range(n_ref, len(returns_df)-k+1, step))
    n_tests = len(monitoring_starts)
    alpha_per_test = alpha_fwer / n_tests

    p = returns_df.shape[1]
    S0_hat = sample_covariance(reference.values, ridge=ridge)

    boot_values = {s: np.empty(b_boot) for s in STAT_NAMES}
    for b in range(b_boot):
        X0s = rng.multivariate_normal(mean=np.zeros(p), cov=S0_hat, size=n_ref)
        Ys  = rng.multivariate_normal(mean=np.zeros(p), cov=S0_hat, size=k)
        S0s = sample_covariance(X0s, ridge=ridge); S1s = sample_covariance(Ys, ridge=ridge)
        st = compute_statistics(S0s, S1s, k)
        for s in STAT_NAMES: boot_values[s][b] = st[s]
    thresholds = {s: float(np.quantile(boot_values[s], 1-alpha_per_test)) for s in STAT_NAMES}

    rows = []
    for start in monitoring_starts:
        end = start + k
        window = returns_df.iloc[start:end]
        S1_hat = sample_covariance(window.values, ridge=ridge)
        st = compute_statistics(S0_hat, S1_hat, k)
        date_label = dates[end-1]
        for s in STAT_NAMES:
            rows.append({"date": date_label, "statistic": s, "raw_value": st[s],
                         "critical_value": thresholds[s],
                         "normalized_value": st[s]/thresholds[s],
                         "alarm": st[s] > thresholds[s]})
    path_df = pd.DataFrame(rows)
    path_df.to_csv(OUT/f"realdata_{tag}.csv", index=False)

    alarm_summary = (path_df[path_df["alarm"]].groupby("statistic")
                      .agg(first_alarm_date=("date","first"), n_alarms=("alarm","sum"))
                      .reset_index())
    print(f"[{tag}] n_tests={n_tests} alpha_per_test={alpha_per_test:.6f}")
    print(f"[{tag}] thresholds={ {s: round(v,3) for s,v in thresholds.items()} }")
    print(f"[{tag}] alarms:\n{alarm_summary}\n")
    return {"n_tests": n_tests, "alpha_per_test": alpha_per_test, "thresholds": thresholds,
            "alarm_summary": alarm_summary.to_dict(orient="records")}

# ---- EuStockMarkets (no dates in csv; reconstruct approximate business-day calendar) ----
eu = pd.read_csv(DATA / "EuStockMarkets_log_returns.csv")
eu_dates = pd.bdate_range(start="1991-01-02", periods=len(eu)).strftime("%Y-%m-%d").tolist()

# ---- FF10 ----
ff = pd.read_csv(DATA / "FF10_Industry_Daily_Returns.csv", index_col=0)
ff_dates = pd.to_datetime(ff.index).strftime("%Y-%m-%d").tolist()
ff = ff.reset_index(drop=True)

# ---- GAFA ----
gafa_raw = pd.read_csv(DATA / "GAFA_log_returns.csv")
gafa_dates = pd.to_datetime(gafa_raw["Date"]).dt.strftime("%Y-%m-%d").tolist()
gafa = gafa_raw.drop(columns=["Date"])

t0=time.time()
results = {}
results["EuStockMarkets"] = run("EuStockMarkets", eu, eu_dates, N_REF, K, STEP, B_BOOT, ALPHA_FWER, RIDGE, rng)
print(f"[{time.time()-t0:.1f}s] EuStockMarkets done")
results["FF10"] = run("FF10", ff, ff_dates, N_REF, K, STEP, B_BOOT, ALPHA_FWER, RIDGE, rng)
print(f"[{time.time()-t0:.1f}s] FF10 done")
results["GAFA"] = run("GAFA", gafa, gafa_dates, N_REF, K, STEP, B_BOOT, ALPHA_FWER, RIDGE, rng)
print(f"[{time.time()-t0:.1f}s] GAFA done")

json.dump(results, open(OUT/"realdata_summary.json","w"), indent=2, default=str)
print("DONE")
