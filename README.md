# Bootstrap-Calibrated Spectral Divergence Tests for Online Covariance Monitoring

Code and data for the paper "Bootstrap-Calibrated Spectral Divergence Tests
for Online Detection of Covariance Matrix Changes" (Cadirci & Singull).

All code is Python (NumPy, SciPy, pandas, Matplotlib).

## Repository structure

- data - return series used in the real-data application
- figures - final figures as they appear in the paper
- results - CSV output behind each table/figure
- src - helper script for the power-delay figure
- Simulation_Study.ipynb - main simulation notebook
- Real_Data_Applications.ipynb - real-data notebook
- requirements.txt - Python package versions

## data

- EuStockMarkets_log_returns.csv - daily log returns (%) of DAX, SMI, CAC, FTSE, 1991-1998
- FF10_Industry_Daily_Returns.csv - daily returns (%) of the Fama-French 10 industry portfolios
- GAFA_log_returns.csv - daily log returns (%) of AAPL, AMZN, FB, GOOG, 2014-2018

## Notebooks

Simulation_Study.ipynb produces the bootstrap thresholds, the size/power/delay
table, the power curves, the ROC curves, the monitoring-path figure, and the
window-selection table.

Real_Data_Applications.ipynb produces the return and cumulative-return plots
for the three datasets, plus the EuStockMarkets monitoring path.

## src

make_power_delay_figure.py builds the power-delay trade-off figure from
results/size_power_delay_summary.csv.

## results

CSV output from the notebooks: bootstrap critical values, the full
size/power/detection-probability/mean-delay grid across window sizes and
scenarios, power-curve data, ROC data, and the monitoring-path series.

## Reproducing the numbers

Simulation_Study.ipynb has a QUICK_RUN flag near the top.

QUICK_RUN = True is fast but gives noisier Monte Carlo estimates
(B_BOOT=1000, R_MC=500, R_DELAY=300). This is what the current figures and
table are based on.

QUICK_RUN = False uses the larger replication counts meant for the final
version (B_BOOT >= 3000, R_MC >= 2000) and should be used for the
submitted numbers.

## Setup

pip install -r requirements.txt

## Citation

If you use this code, please cite the paper (details to be added once
published).
