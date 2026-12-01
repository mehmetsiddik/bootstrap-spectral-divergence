"""Numerical illustration of the window-selection rule k_opt (Gamma* = 1.5 I)."""
import json, math
import numpy as np
from pathlib import Path
from spectral_tools import *

ROOT = Path(__file__).resolve().parent.parent
P, N0, RIDGE, BETA = 10, 500, 0.02, 0.90
rng = np.random.default_rng(777)
res = {}
for k in [20, 30, 50, 75]:
    alpha_k = 0.05 / int(np.ceil(200 / k))
    bv = bootstrap_null_values(P, N0, k, 3000, RIDGE, rng)
    crit = {s: float(np.quantile(bv[s], 1 - alpha_k)) for s in STAT_NAMES}
    pw = one_window_perf(P, N0, k, 1.5 * np.eye(P), crit, 3000, RIDGE, rng)
    res[k] = {"pi_k": pw}
    for s in ["KL10", "Jeffreys"]:
        pik = min(max(pw[s], 1e-6), 1 - 1e-6)
        mk = math.ceil(math.log(1 - BETA) / math.log(1 - pik))
        res[k][s] = {"pi_k": pw[s], "m_k": mk, "k_times_m_k": k * mk}
json.dump(res, open(ROOT / "results" / "kopt_example.json", "w"), indent=2)
for k, v in res.items():
    print(k, {s: v[s] for s in ["KL10", "Jeffreys"]})
