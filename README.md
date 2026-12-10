# A trending softplus negative binomial network autoregression for monthly political violence in Nigeria

Code for the paper submitted to *Thailand Statistician*. The paper proposes the TSNB-NAR model:

- monthly counts in the 36 states and the FCT follow a negative binomial distribution;
- the mean is the softplus transform of the state's own lagged count, its neighbours' average lagged count, the lagged mean, a state intercept and linear trend, a rainy-season term and an election-month term.

## What is here

| Path | Content |
|---|---|
| `code/snbnar.py` | Model class: softplus and log-linear network count autoregressions, Poisson QMLE with an analytic recursive score, moment estimator of the NB dispersion, sandwich covariance, one-step forecasts, simulation, NB scores and PIT |
| `code/design.py` | Loads the state-month panel and the adjacency matrix and builds the design (state intercepts, trends, season, elections) |
| `code/00_data.py` | Rebuilds the state-month counts from the ACLED file on HDX (see *Data* below) |
| `code/02_application.py` | Full-sample fits of six models, Wald tests, diagnostics, sensitivity to the softplus constant, 12-month expanding-window forecasts and spillover responses |
| `code/02b_spj_app.py` | Split-panel jackknife on the two halves of the sample |
| `code/02c_hinge.py` | Sensitivity fit with state trends that may change slope in June 2022 |
| `code/03_simulation.py` | Monte Carlo study on the real 37-state network (scenario A: fitted values; scenario B: no network effect) |
| `code/03b_spj.py` | Half-sample fits for the jackknife in the simulation |
| `code/04_figures.py` | Figures 1-4 |
| `code/05_tables.py` | LaTeX tables and the numbers quoted in the text |
| `data/raw/nga_adm1_*.txt` | State adjacency and simplified state boundaries derived from the OCHA COD-AB boundaries (HDX, CC BY-IGO) |
| `manuscript/` | LaTeX source on the journal's official template: `preamble.tex` is the preamble of the Thailand Statistician file `templatethailstat.tex`, unchanged apart from two layout lines at the end |
| `output/` | Model output used in the paper (derived statistics only) |
| `figures/` | Figures as used in the paper |

## Data

The event counts come from the Armed Conflict Location & Event Data project (ACLED), via the Humanitarian Data Exchange dataset `nigeria-acled-conflict-data`, file `nigeria_hrp_political_violence_events_and_fatalities_by_month-year_as-of-09dec2026.xlsx`. ACLED's terms of use do not allow the counts to be redistributed, so they are not in this repository. Download the file and run

```
python code/00_data.py path/to/the.xlsx
```

This writes `data/raw/acled_events_state_month_2012_2026.csv`. The script prints the SHA-256 of the result, which matches the file used in the paper when the same HDX file is used: `b78a2ae3cfdcbbe18cdcdf5dc8e00a2f7306ac84b7fbef46e40a5af4307c537b`.

## Running

Python 3.10 or later with numpy, scipy, pandas, matplotlib and openpyxl.

The simulation writes one line per replication to `output/sim_raw.jsonl` and skips replications already there, so it can be stopped and resumed. The paper's tables use the replications in that file: 400, 288 and 200 for scenario A at T = 60, 120 and 180 (the run was resumed with smaller targets to save time), and 100 per T for scenario B.

```
cd code
python 02_application.py      # about 3 minutes
python 02b_spj_app.py
python 02c_hinge.py
OMP_NUM_THREADS=1 python 03_simulation.py 400 100    # scenario A and B replications per T; resumable
OMP_NUM_THREADS=1 python 03b_spj.py 100
python 04_figures.py
python 05_tables.py
sh ../build.sh                 # LaTeX: manuscript, blinded manuscript and title page
```

## Licence

Code: MIT. Boundary-derived files: CC BY-IGO (OCHA). ACLED data: ACLED terms of use.
