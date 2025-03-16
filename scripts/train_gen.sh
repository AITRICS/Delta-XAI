train_joint() {
    data=mimic3o
    datapath=data/mimic3o
    modeltype=LSTM
    ckptpath=ckpt/LSTM/mimic3o/model.best.pth.tar

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
        --traingen \
        --data ${data} \
        --datapath ${datapath} \
        --modeltype ${modeltype} \
        --ckptpath ${ckptpath} \
        --cv 0 \
        --explainer fit \
        --skipexplain
}

wait_n() {
    background=($(jobs -p))
    echo ${num_max_jobs}
    if ((${#background[@]} >= num_max_jobs)); then
        wait -n
    fi
}

GPUS=(0 1 2 3)
NUM_GPUS=${#GPUS[@]}
i=0
num_max_jobs=4

train_joint
