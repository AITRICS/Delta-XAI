train_gen_fit_winit() {
    modeltype=LSTM
    # data_list="mimic3o physionet19"
    # data_list="mimic3o"
    data_list="physionet19"
    explainer_list="WinIT"
    # explainer_list="FIT"
    # explainer_list="WinIT"
    # explainer_list="TimeX TimeXPP"

    for data in ${data_list}; do
        datapath=data/${data}
        ckptpath=ckpt/${data}/LSTM/model.best.pth.tar
        for explainer in ${explainer_list}; do
            saveckptpath=explainer_ckpt/${explainer}/${data}/${modeltype}/
            # CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            CUDA_VISIBLE_DEVICES="0,1,2,3" CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            --traingen \
            --testbs 2048 \
            --data ${data} \
            --testbs 1024 \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --ckpt_save_path ${saveckptpath} \
            --pret_ckpt_path ${ckptpath} \
            --epoch 300 \
            --cv 0 \
            --explainer ${explainer} \
            2>&1
        wait_n
        i=$((i + 1))
        done
    done
}

train_gen() {
    modeltype=LSTM
    # data_list="mimic3o physionet19"
    # data_list="mimic3o"
    data_list="physionet19"
    # data_list="mimic3o"
    # explainer_list="fit winit"
    # explainer_list="TimeX TimeXPP"
    # explainer_list="TimeX"
    explainer_list="TimeXPP"

    for data in ${data_list}; do
        datapath=data/${data}
        ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
        for explainer in ${explainer_list}; do
            saveckptpath=explainer_ckpt/${explainer}/${data}/${modeltype}/
            # CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            CUDA_VISIBLE_DEVICES="0,1,2,3" CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            --traingen \
            --skipexplain \
            --data ${data} \
            --testbs 1024 \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --ckpt_save_path ${saveckptpath} \
            --pret_ckpt_path ${ckptpath} \
            --epoch 50 \
            --cv 0 \
            --explainer ${explainer} \
            2>&1
        wait_n
        i=$((i + 1))
        done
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
num_max_jobs=20

train_gen