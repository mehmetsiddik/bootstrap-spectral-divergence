"""Table 1 (simulation summary, k=50) as CSV, from results/all_results.json."""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.load(open(ROOT / "results" / "all_results.json"))
names = {"KL10": "KL(1->0)", "KL01": "KL(0->1)", "Jeffreys": "Jeffreys", "Bhattacharyya": "Bhattacharyya"}
rows = []
for s, lab in names.items():
    rows.append({"scenario": "Null", "statistic": lab, "size": d["size_by_k"]["50"][s]})
for scen in ["Global_1.50", "Global_0.67", "SingleSpike_2.00", "Balanced_2.00", "DenseRotated"]:
    for s, lab in names.items():
        rows.append({"scenario": scen, "statistic": lab,
                     "first_window_power": d["power_k50"][scen][s],
                     "detection_probability": d["delay_results"][scen][s]["detection_probability"],
                     "mean_delay": d["delay_results"][scen][s]["mean_delay"]})
pd.DataFrame(rows).round(3).to_csv(ROOT / "results" / "table1_simulation_summary.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
