test_vc() {
    data=vitalcare
    datapath=data/vc/vital_care_small
    modeltype=lstm_vc
    plotpath=plots/vital_care_small
    ckptpath=ckpt
    cv=0
    # num_ensemble=10
    num_ensemble=1

    # explainer_list="ig deeplift gradientshap fo afo fitcf winitcf shapley shapley_time ig_time deeplift_time"
    # explainer_list="shapley_time"
    explainer_list="ig"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logfile ${data}_${explainer}_init_vc_small \
            --resultfile ${data}_${explainer}_init_vc_small \
            --plotpath ${plotpath} \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1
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
num_max_jobs=10

test_vc
