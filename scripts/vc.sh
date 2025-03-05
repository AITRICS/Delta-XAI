test_vc_small() {
    data=vitalcare
    datapath=data/vc/vital_care_small
    modeltype=lstm_vc
    plotpath=plots/vital_care_small
    ckptpath=ckpt
    cv=0
    num_ensemble=1

    # explainer_list="shapley lime kernelshap ig deeplift fo afo fit winit shapley_time ig_time"
    explainer_list="afo"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logpath logs/new_vc_small \
            --outpath output/new_vc_small \
            --plotpath plots/new_vc_small \
            --logfile ${data}_${explainer}_init_vc_new_vc_small \
            --resultfile ${data}_${explainer}_init_vc_new_vc_small \
            --plotpath ${plotpath} \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1
        wait_n
        i=$((i + 1))
    done
}

test_vc() {
    data=vitalcare
    datapath=data/vc/vital_care
    modeltype=lstm_vc
    plotpath=plots/vital_care
    ckptpath=ckpt
    cv=0
    # num_ensemble=10
    num_ensemble=1

    # explainer_list="shapley lime kernelshap ig deeplift fo afo fit winit shapley_time ig_time"
    # explainer_list="lime deeplift fo afo"
    explainer_list="shapley_time ig_time deeplift_time"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logpath logs/new_vc \
            --outpath output/new_vc \
            --plotpath plots/new_vc \
            --logfile ${data}_${explainer}_init_vc_new_vc \
            --resultfile ${data}_${explainer}_init_vc_new_vc \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1 &
        wait_n
        i=$((i + 1))
    done
}

test_score_delta_model() {
    data=vitalcare
    datapath=data/vc/vital_care
    modeltype=lstm_vc
    plotpath=plots/vital_care
    ckptpath=ckpt
    cv=0
    num_ensemble=1

    explainer_list="ig deeplift lime deeplift fo afo shapley_time ig_time deeplift_time fit winit"
    # explainer_list="dynamask"

    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logpath logs/new_vc_score_delta    \
            --outpath output/new_vc_score_delta \
            --plotpath plots/new_vc_score_delta \
            --logfile ${data}_${explainer}_init_vc_new_vc_score_delta \
            --resultfile ${data}_${explainer}_init_vc_new_vc_score_delta \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1 &
        wait_n
        i=$((i + 1))
    done
}

wait_n() {
    background=($(jobs -p))
    echo ${num_max_jobs}
    if ((${#background[@]} >= num_max_jobs)); then
        wait -n
    fi
}

GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
i=0
num_max_jobs=20

# test_vc_small
# test_vc
test_score_delta_model
