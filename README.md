# AH-MPC: code and results

Adaptive hybrid forecasting and rolling-horizon dispatch of a microgrid with wind, PV, battery, genset and flexible load.

## Data (download first, not included)
- Case A: Rye microgrid 2020, https://doi.org/10.5281/zenodo.4448894 (CC BY 4.0)
- Case B: Norwegian community data 2024 (published 2025), https://doi.org/10.5281/zenodo.18018656, workbook saved as `raw/nec.xlsx`

## Files
| File | Purpose |
|---|---|
| `data.py` | loads both cases, aligns the archived weather forecasts, builds the samples; `MG_CASE`, `MG_SITE` choose the case |
| `forecast.py`, `models.py` | LightGBM, LSTM, TCN and attention TCN quantile forecasters |
| `hybrid.py` | online expert weights and online conformal calibration (Algorithm 1) |
| `ems.py` | MILP and scenario scheduler, balancing layer, rainflow wear |
| `simulate.py` | closed-loop simulation of every controller (Algorithm 2), metrics |
| `experiments.py`, `jobs.py`, `mkjobs.py`, `settings.json` | final runs with the frozen settings, site sizing and stress cases |
| `ahs_queue.sh`, `ahs_dev.py` | tuning on Case A and six-site runs of the scenario version AH-MPC-S and of S-MPC with trees (added after the first test results) |
| `offline.py` | offline optimum (one linear program per site) |
| `dev2.py`, `smpc_dev.py`, `ahs_dev.py`, `r*.json` | development runs on Case A and its rescaled copies, with their results |
| `netcheck.py` | hourly AC power flow in pandapower |
| `sites.py`, `sitefc.py`, `sitefc_table.py`, `analyze.py`, `tables.py`, `facts.py` | tables and the numbers quoted in the text |
| `fig1.py`, `figs.py`, `draw1.py`, `draw2.py` | figures; the drawing scripts load optional style helpers and need `figures/` to exist |
| `paper/make.py`, `paper/build.py` | fill the tables into the text (`paper/text.json` holds the longer passages) and build the Word file; `paper/tidy.py` orders its elements |

## Order of execution
```
export PYTHONPATH=$PWD OMP_NUM_THREADS=1 MG_RAW=$PWD/raw MG_OUT=$PWD/out
python forecast.py tune MODEL; python forecast.py final MODEL     # naive gbm lstm tcn atcn
python experiments.py forecasts
python dev2.py 4 r11.json                                          # one of the development grids
bash sitefc.sh K                                                   # forecasts of household site K = 0..5
python mkjobs.py
MG_CASE=nec MG_SITE=K MG_CFG=$PWD/out MG_OUT=$PWD/out_sK python jobs.py test 4 jobs_base.json
python sites.py; python tables.py
```
In the code the sites are numbered 0 to 5; the paper calls them 1 to 6.

Files `run_test_CASE_NAME.json` hold the settings and metrics of one run, `ts_test_CASE_NAME.csv.gz` its hourly schedule and `net_*.json` the power-flow check. Names: `prop` AH-MPC, `dmpc` tuned D-MPC, `dmpc_std` conventional D-MPC, `smpc` scenario MPC with our forecast, `smpc_gbm` scenario MPC with LightGBM, `ahs` scenario version of AH-MPC, `abl_*` ablations, `sens_*` sensitivity runs.

Several options in `simulate.py` (`Er`, `W`, `adp`, `pwe`, `fq`, `vf`, `sdp`, `ens`) belong to designs that were tested on the development data and rejected; the last ones need `vf.c`, built with `gcc -Ofast -march=native -shared -fPIC -o vf5.so vf.c -lm`.
