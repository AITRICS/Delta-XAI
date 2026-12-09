#!/usr/bin/env bash
# Step 1 of the data pipeline: raw MIMIC-III / PhysioNet 2019 -> NCL h5 files (non_scaled.h5, scaled.h5).
#
#   bash preprocessing/build_h5.sh mimic3        <MIMIC-III v1.4 CSV dir>             <work dir>
#   bash preprocessing/build_h5.sh physionet2019 <dir with training_setA/ training_setB/> <work dir>
#
# Output: <work dir>/h5/{mimic3,physionet2019}/{non_scaled,scaled}.h5
# Requires the preprocessing environment (see README): python 3.8, pandas 2.0.3 (>= 2 reads the MIMIC-III
# GCS-eye value "None" as missing, as in the paper), numpy 1.20.3, scikit-learn 1.0.2,
# h5py 2.10.0 (3.x crashes in NCL for MIMIC-III), pyyaml, tqdm.
# MIMIC-III takes ~3.5 hours and ~15 GB of disk (mimic3-benchmarks intermediates).
set -euo pipefail

DATASET=$1
SRC=$(realpath "$2")
WORK=$(realpath -m "$3")
BENCH_COMMIT=ea0314c7cbd369f62e2237ace6f683740f867e3a   # YerevaNN/mimic3-benchmarks
NCL_COMMIT=2763f768c8908452e066821375e6c0f6387ec344     # ratschlab/ncl
mkdir -p "${WORK}/external" "${WORK}/h5/${DATASET}"

clone() {  # <url> <dir> <commit>
    [[ -d "$2" ]] || git clone -q "$1" "$2"
    [[ $(git -C "$2" rev-parse HEAD) == "$3" ]] || git -C "$2" checkout -q "$3"
}
clone https://github.com/ratschlab/ncl.git "${WORK}/external/ncl" "${NCL_COMMIT}"
NCL_PRE="${WORK}/external/ncl/data/preprocess"
# NCL skips writing scaled.h5 when one already exists (it does not honour --overwrite for it), so a
# re-run would silently keep a stale scaled.h5. Remove both outputs before building.
rm -f "${WORK}/h5/${DATASET}/non_scaled.h5" "${WORK}/h5/${DATASET}/scaled.h5"

if [[ ${DATASET} == "mimic3" ]]; then
    clone https://github.com/YerevaNN/mimic3-benchmarks.git "${WORK}/external/mimic3-benchmarks" "${BENCH_COMMIT}"
    B="${WORK}/mimic3"
    pushd "${WORK}/external/mimic3-benchmarks" > /dev/null
    python -m mimic3benchmark.scripts.extract_subjects "${SRC}" "${B}/root/"
    python -m mimic3benchmark.scripts.validate_events "${B}/root/"
    python -m mimic3benchmark.scripts.extract_episodes_from_subjects "${B}/root/"
    python -m mimic3benchmark.scripts.split_train_and_test "${B}/root/"
    python -m mimic3benchmark.scripts.create_multitask "${B}/root/" "${B}/multitask/"
    python -m mimic3models.split_train_val "${B}/multitask"
    popd > /dev/null
    python "${NCL_PRE}/build_dataset.py" --dataset mimic3 --load_path "${B}/multitask" \
        --save_path "${WORK}/h5/mimic3" --resource_path "${NCL_PRE}/mimic3_resources" --static_columns Height
elif [[ ${DATASET} == "physionet2019" ]]; then
    # NCL expects all 40,336 .psv files of training_setA and training_setB in a single folder
    MERGED="${WORK}/physionet2019_merged"
    mkdir -p "${MERGED}"
    find "${SRC}/training_setA" "${SRC}/training_setB" -maxdepth 1 -name "*.psv" -exec ln -sf {} "${MERGED}/" \;
    python "${NCL_PRE}/build_dataset.py" --dataset physionet2019 --load_path "${MERGED}/" \
        --save_path "${WORK}/h5/physionet2019" --resource_path "${NCL_PRE}/physionet2019_resources" \
        --static_columns Age Gender Unit1 Unit2 HospAdmTime
else
    echo "unknown dataset ${DATASET} (mimic3 | physionet2019)" >&2; exit 1
fi
ls -l "${WORK}/h5/${DATASET}"
