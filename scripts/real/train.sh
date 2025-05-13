
train_set_functions() {
    # modeltype_list="mtand seft gru"
    modeltype_list="CNN LSTM Transformer"
    # modeltype_list="CNN"
    # modeltype_list="transformer"
    data_list="activityo"
    # data_list="stateo"
    for data in ${data_list}; do
        for modeltype in ${modeltype_list}; do
            CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                --data ${data} \
                --modeltype ${modeltype} \
                --train \
                --testbs 128 \
                --cv 0 \
                --num_samples_per_instance 100000 \
                --skipexplain \
                --datapath ./data/${data} \
                --outpath ./output/${modeltype}_${data}_train \
                --ckptpath ./ckpt/${data}/${modeltype}/model.best.pth.tar \
                2>&1 &
            i=$((i + 1))
        done
    done
}


GPUS=(5 6 7)
NUM_GPUS=${#GPUS[@]}
i=0

train_set_functions
