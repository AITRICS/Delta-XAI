#!/usr/bin/env bash
# Re-train the black-box classifiers. The checkpoints used in the paper are released in pretrained/;
# use them to reproduce the tables. This script is for re-creating them from scratch.
#
#   LSTM        : classifier/train_lstm.py (port of the original trainer), 48-hour windows from
#                 `make_deltaxai_data.py --variant classifier` in data/<dataset>_classifier/
#   CNN/Transformer: run.py --train (Adam, lr 1e-3, 30 epochs, best validation AUROC, seed 42) on the
#                 Delta-XAI pickles in data/<dataset>/
#
#   bash scripts/reproduce/train_classifiers.sh [mimic3o|physionet19 ...]
#   OUT_CKPT=ckpt_retrained MODELS="LSTM" bash scripts/reproduce/train_classifiers.sh physionet19
source "$(dirname "$0")/common.sh"

DATASETS=${*:-"mimic3o physionet19"}
MODELS=${MODELS:-"LSTM CNN Transformer"}
OUT_CKPT=${OUT_CKPT:-ckpt_retrained}
TRAIN_BS=${TRAIN_BS:-1024}

for data in ${DATASETS}; do
    for model in ${MODELS}; do
        gpu=${_GPU_ARR[$(( _JOB_IDX % ${#_GPU_ARR[@]} ))]}; _JOB_IDX=$(( _JOB_IDX + 1 ))
        mkdir -p "${OUT_CKPT}/${data}/${model}"
        if [[ ${model} == "LSTM" ]]; then
            cmd=(python -m classifier.train_lstm --data "${data}"
                 --train_pkl "${DATA_ROOT}/${data}_classifier/train.pkl"
                 --val_pkl "${DATA_ROOT}/${data}_classifier/val.pkl"
                 --save_dir "${OUT_CKPT}/${data}/LSTM")
        else
            cmd=(python -m run --train --skipexplain --cv 0 --data "${data}" --datapath "${DATA_ROOT}/${data}"
                 --modeltype "${model}" --ckptpath "${OUT_CKPT}/${data}/${model}/model.best.pth.tar"
                 --explainer IG --testbs "${TRAIN_BS}" --outpath "${OUT_CKPT}/${data}/${model}")
        fi
        echo "[train gpu${gpu}] ${cmd[*]}"
        [[ -n "${DRY_RUN:-}" ]] && continue
        wait_slot
        CUDA_VISIBLE_DEVICES=${gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "${cmd[@]}" \
            > "${OUT_CKPT}/${data}/${model}/train_stdout.log" 2>&1 &
    done
done
wait
