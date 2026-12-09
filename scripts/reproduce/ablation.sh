#!/usr/bin/env bash
# Table 3: ablation of SWING on MIMIC-III, LSTM backbone, T2 - T1 = 24.
#   RBS = retrospective baseline selection, DPI = dual-path integration,
#   PHI = piecewise-linear historical integration, d = baseline distance (--swing_td, default 1).
# NOTE: the raw outputs of this table were not archived, so the flag <-> row mapping below follows the
# definitions in Appendix H and the code; it has not been checked number-by-number against the paper.
source "$(dirname "$0")/common.sh"

run_variant() {  # <suffix> [swing flags...]
    local suffix=$1; shift
    for seed in ${SEEDS}; do
        run_explain LSTM mimic3o SWING "${seed}" 24 100 "${suffix}" "$@"
    done
}

run_variant ""                    # SWING (full)
run_variant "_abl_wo_RBS_PHI"     --swing_baseline zero --swing_path linear
run_variant "_abl_wo_RBS"         --swing_baseline zero
run_variant "_abl_wo_DPI"         --swing_overall_path cross
for d in 0 3 5 10; do
    run_variant "_abl_d${d}"      --swing_td "${d}"
done
finish
