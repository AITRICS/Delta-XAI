#!/usr/bin/env bash
# Table 8: CNN and Transformer backbones on MIMIC-III (T2 - T1 = 1), five strongest baselines + SWING.
source "$(dirname "$0")/common.sh"

EXPLAINERS=${EXPLAINERS:-"IG DeepLIFT AFO WinIT TIMING SWING"}

for seed in ${SEEDS}; do
    for model in CNN Transformer; do
        for explainer in ${EXPLAINERS}; do
            bs=1000
            if [[ ${explainer} == "WinIT" ]]; then
                [[ ${model} == "CNN" ]] && bs=100 || bs=10   # WinIT is memory hungry
            fi
            run_explain "${model}" mimic3o "${explainer}" "${seed}" 1 "${bs}" ""
        done
    done
done
finish
