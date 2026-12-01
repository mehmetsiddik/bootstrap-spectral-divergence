# README

Code, data and results for "Bootstrap-Calibrated Spectral Divergence Tests for Online Detection of Covariance Matrix Changes".

## Folders

- `data/` : daily return files (EuStockMarkets, FF10 industry portfolios, GAFA).
- `src/` : Python scripts (below).
- `results/` : output of the scripts (JSON and CSV files, including `table1_simulation_summary.csv`).
- `figures/` : figures used in the manuscript.

## Run order

Run from the `src/` folder.

1. `python 01_simulation.py` : main simulation (p=10, n0=500, k=50; k in {20,30,50,75} for calibration).
2. `python 02_contraction_scenario.py` : global contraction alternative (0.67 I). Run after step 1.
3. `python 03_kopt_example.py` : numerical example for the window-size rule k_opt.
4. `python 04_realdata_monitoring.py` : monitoring of the three real datasets.
5. `python 05_make_figures.py` : all figures.
6. `python 06_make_table1.py` : Table 1 as a CSV file.

`spectral_tools.py` contains the shared functions (shrinkage covariance, relative eigenvalues, the four statistics, bootstrap calibration).

## Settings

- Simulation: B=3000 bootstrap draws, 3000 Monte Carlo replications for size and power, 1500 for detection delay, alpha_FWER=0.05, shrinkage 0.02, seed 20260520 (k_opt example: seed 777).
- Real data: reference sample of 250 observations, window k=50, step 10, B=3000, per-test level 0.05 divided by the number of tests, seed 20260521.
- For EuStockMarkets, the dates are rebuilt as business days starting 1991-01-02.

## Notation

KL10 is D_KL(P1||P0) and KL01 is D_KL(P0||P1), as in the manuscript.

## Note

Result and figure files from earlier versions of the repository (for example `simulation_bootstrap_calibration_Q1.png`) are replaced by the files in this version. The existing notebooks are unchanged.
