test_vc() {
    data=vitalcare
    datapath=data/vital_care
    modeltype=lstm_vc
    ckptpath=ckpt
    cv=0

    explainer_list="winitcf fitcf fo afo deeplift gradientshap ig deeplift_carryforward gradientshap_carryforward ig_carryforward"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logfile ${data}_${explainer}_init \
            --resultfile ${data}_${explainer}_init \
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
num_max_jobs=8

test_vc