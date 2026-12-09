#!/usr/bin/env bash
# Table 9: larger time differences T2 - T1 in {6, 24} on MIMIC-III with the LSTM backbone.
# WinIT is only run for T2 - T1 = 6 (generator window limit), as in the paper.
source "$(dirname "$0")/common.sh"

EXPLAINERS=${EXPLAINERS:-"IG DeepLIFT AFO WinIT TIMING SWING"}

for seed in ${SEEDS}; do
    for td in 6 24; do
        for explainer in ${EXPLAINERS}; do
            [[ ${explainer} == "WinIT" && ${td} == 24 ]] && continue
            run_explain LSTM mimic3o "${explainer}" "${seed}" "${td}" 100 ""
        done
    done
done
finish
