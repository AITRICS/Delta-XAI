#!/usr/bin/env bash
# Shared helpers for the paper reproduction scripts. Source it from the repository root.
#
# Environment variables (all optional):
#   GPUS="0 1 2 3"     GPUs to use (round-robin)            default: all visible GPUs
#   JOBS_PER_GPU=1     concurrent runs per GPU
#   SEEDS="0 1 2 3 4"  explainer / test-sampling seeds     default: the five seeds of the paper
#   DATA_ROOT=data     folder with <dataset>/{train,val,test}.pkl
#   CKPT_ROOT=pretrained   folder with <dataset>/<model>/model.best.pth.tar (+ FIT/WinIT generators, TimeX/TimeXPP explainers)
#   OUT_ROOT=output    where results are written
#   DRY_RUN=1          only print the commands

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ -z "${GPUS:-}" ]]; then
    GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')
    GPUS=${GPUS:-0}
fi
read -r -a _GPU_ARR <<< "${GPUS}"
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
MAX_JOBS=$(( ${#_GPU_ARR[@]} * JOBS_PER_GPU ))
SEEDS=${SEEDS:-"0 1 2 3 4"}
DATA_ROOT=${DATA_ROOT:-data}
CKPT_ROOT=${CKPT_ROOT:-pretrained}
OUT_ROOT=${OUT_ROOT:-output}
_JOB_IDX=0
_OUTS=()

wait_slot() {
    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do wait -n; done
}

# run_explain <model> <data> <explainer> <seed> <time_difference> <testbs> <out_suffix> [extra run.py args...]
run_explain() {
    local model=$1 data=$2 explainer=$3 seed=$4 td=$5 bs=$6 suffix=$7
    shift 7
    local ckpt="${CKPT_ROOT}/${data}/${model}/model.best.pth.tar"
    local out="${OUT_ROOT}/${model}_${data}_${explainer}_${seed}_samples_5_td_${td}_top_points_50_top_ratio_0.01_use_top_points_True${suffix}"
    if [[ ! -f "${ckpt}" ]]; then
        echo "[skip] missing checkpoint ${ckpt}" >&2; return
    fi
    if [[ -f "${out}/${data}/results.csv" ]]; then
        echo "[done] ${out}"; return
    fi
    local gpu=${_GPU_ARR[$(( _JOB_IDX % ${#_GPU_ARR[@]} ))]}
    _JOB_IDX=$(( _JOB_IDX + 1 ))
    local cmd=(python -m run --eval --cv 0 --data "${data}" --datapath "${DATA_ROOT}/${data}"
        --modeltype "${model}" --ckptpath "${ckpt}" --explainer "${explainer}" --explainerseed "${seed}"
        --testbs "${bs}" --num_samples_per_instance 5 --time_difference "${td}"
        --top_points 50 --top_ratio 0.01 --use_top_points True --substitution carry_forward
        --ckpt_save_path "${CKPT_ROOT}/${data}/explainer_ckpt/${explainer}/${model}" --vis False --outpath "${out}" "$@")
    echo "[run gpu${gpu}] ${cmd[*]}"
    [[ -n "${DRY_RUN:-}" ]] && return
    wait_slot
    mkdir -p "${out}"
    _OUTS+=("${out}/${data}/results.csv")
    CUDA_VISIBLE_DEVICES=${gpu} CUBLAS_WORKSPACE_CONFIG=:4096:8 "${cmd[@]}" > "${out}/stdout.log" 2>&1 &
}

finish() {
    wait
    local failed=0 f
    for f in "${_OUTS[@]+"${_OUTS[@]}"}"; do
        if [[ ! -f "${f}" ]]; then
            echo "[FAILED] no ${f} -- see $(dirname "$(dirname "${f}")")/stdout.log" >&2
            failed=$(( failed + 1 ))
        fi
    done
    if (( failed > 0 )); then
        echo "${failed} run(s) failed." >&2; return 1
    fi
    echo "All runs finished. Summarise with: python scripts/reproduce/summarize.py ${OUT_ROOT}"
}
