train_gru() {
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
        --data mimic \
        --train \
        --skipexplain
}

train_set_functions() {
    # modeltype_list="mtand seft gru"
    modeltype_list="cnn"
    # modeltype_list="transformer"
    for modeltype in ${modeltype_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
            --data physionet19 \
            --modeltype ${modeltype} \
            --train \
            --batchsize 128 \
	    --cv 0 \
            --skipexplain \
            --datapath /home/andy/hdd/Delta-XAI/data/physionet19/ \
	    --outpath /home/andy/hdd/eunseo/VC-XAI/output/output_${modeltype}_physionet19 \
	    --ckptpath /home/andy/hdd/eunseo/VC-XAI/ckpt/ckpt_${modeltype}_physionet19 \
            2>&1 &
        i=$((i + 1))
    done
}

GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
i=5

# train_gru
train_set_functions
