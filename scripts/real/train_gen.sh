train_gen_fit_winit() {
    modeltype=LSTM
    # data_list="mimic3o physionet19"
    # data_list="mimic3o"
    data_list="activityo"
    explainer_list="WinIT"

    for data in ${data_list}; do
        datapath=data/${data}
        ckptpath=ckpt/${data}/LSTM/model.best.pth.tar
        for explainer in ${explainer_list}; do
            saveckptpath=explainer_ckpt/${explainer}/${data}/${modeltype}/
            CUDA_VISIBLE_DEVICES="0,1,2,3,4,5" CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            --traingen \
            --data ${data} \
            --testbs 1024 \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --num_samples_per_instance 100000 \
            --ckpt_save_path ${saveckptpath} \
            --pret_ckpt_path ${ckptpath} \
            --epoch 300 \
            --cv 0 \
            --explainer ${explainer} \
            2>&1 &
        i=$((i + 1))
        done
    done
}

train_gen() {
    modeltype_list="Transformer LSTM CNN"
    # data_list="mimic3o physionet19"
    data_list="activityo"
    explainer_list="TimeXPP"
    
    for modeltype in ${modeltype_list}; do
        for data in ${data_list}; do
            datapath=data/${data}
            ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
            for explainer in ${explainer_list}; do
                saveckptpath=explainer_ckpt/${explainer}/${data}/${modeltype}/
                # CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                    --traingen \
                    --skipexplain \
                    --data ${data} \
                    --testbs 1024 \
                    --datapath ${datapath} \
                    --num_samples_per_instance 100000 \
                    --modeltype ${modeltype} \
                    --ckptpath ${ckptpath} \
                    --ckpt_save_path ${saveckptpath} \
                    --pret_ckpt_path ${ckptpath} \
                    --archtype ${modeltype} \
                    --epoch 50 \
                    --cv 0 \
                    --explainer ${explainer} \
                2>&1 &
            wait_n
            i=$((i + 1))
            done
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

GPUS=(4 5 6 7)
# GPUS=(2 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
i=0
num_max_jobs=8

# train_gen
train_gen_fit_winit