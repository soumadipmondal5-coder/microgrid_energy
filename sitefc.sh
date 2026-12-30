#!/bin/bash
# Forecasts of household site $1 (LightGBM, LSTM with three seeds, yesterday's profile, then the calibrated hybrid) with the settings chosen on Case A
k=$1; export MG_CASE=nec MG_SITE=$k MG_CFG=$PWD/out MG_OUT=$PWD/out_s$k OMP_NUM_THREADS=1; mkdir -p out_s$k
for m in naive gbm lstm; do [ -f out_s$k/fc_$m.npy ] || python forecast.py final $m > logs/s${k}_$m.log 2>&1 || echo "site $k $m failed"; done
[ -f out_s$k/fc_hybrid.npz ] || python experiments.py forecasts > logs/s${k}_hybrid.log 2>&1 || echo "site $k hybrid failed"
echo "site $k ready"
