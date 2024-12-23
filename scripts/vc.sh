test_vc() {
    data=vitalcare
    datapath=data/vital_care
    modeltype=lstm_vc
    ckptpath=ckpt/TRANSFORMERGRUD/VitalCare

    # explainer_list="ig deeplift gradientshap fo afo dynamask fit winit"
    explainer_list="winitcf"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --eval \
            --explainer ${explainer} \
            --logfile ${data}_${explainer}_standard \
            --mask std end \
            2>&1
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
i=3
num_max_jobs=8

test_vc