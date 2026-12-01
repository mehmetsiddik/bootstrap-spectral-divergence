"""Global contraction alternative (Sigma1 = 0.67 I), k=50. Run after 01.
Adds the 'Global_0.67' entries to results/all_results.json."""
import json
import numpy as np
from pathlib import Path
from spectral_tools import *

ROOT = Path(__file__).resolve().parent.parent
f = ROOT / "results" / "all_results.json"
P, N0, K, RIDGE = 10, 500, 50, 0.02
rng = np.random.default_rng(20260520)
alpha_k = 0.05 / int(np.ceil(200 / K))
bv = bootstrap_null_values(P, N0, K, 3000, RIDGE, rng)
crit = {s: float(np.quantile(bv[s], 1 - alpha_k)) for s in STAT_NAMES}
S1 = 0.67 * np.eye(P)
probs = one_window_perf(P, N0, K, S1, crit, 3000, RIDGE, rng)
dd = detection_delay(P, N0, K, S1, crit, 1500, RIDGE, rng, 25)
out = json.load(open(f))
out["power_k50"]["Global_0.67"] = probs
out["delay_results"]["Global_0.67"] = dd
json.dump(out, open(f, "w"), indent=2)
print(probs); print(dd)
