#!/usr/bin/env bash
# Tables 2 and 6: all 14 baselines + SWING, LSTM backbone, T2 - T1 = 1, five seeds.
#   bash scripts/reproduce/main_table.sh                 # both datasets
#   bash scripts/reproduce/main_table.sh physionet19     # one dataset
#   EXPLAINERS="IG SWING" SEEDS=0 bash scripts/reproduce/main_table.sh mimic3o
# Test batch sizes are the ones used for the paper (they matter for batch-wise optimised maskers).
source "$(dirname "$0")/common.sh"

DATASETS=${*:-"mimic3o physionet19"}
EXPLAINERS=${EXPLAINERS:-"LIME GradSHAP IG DeepLIFT FO AFO FIT WinIT Dynamask Extrmask ContraLSP TimeX TimeXPP TIMING SWING"}

for seed in ${SEEDS}; do
    for data in ${DATASETS}; do
        for explainer in ${EXPLAINERS}; do
            bs=1000
            [[ ${explainer} == "LIME" ]] && bs=10000
            run_explain LSTM "${data}" "${explainer}" "${seed}" 1 "${bs}" ""
        done
    done
done
finish
