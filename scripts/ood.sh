
wait_n() {
    background=($(jobs -p))
    echo ${num_max_jobs}
    if ((${#background[@]} >= num_max_jobs)); then
        wait -n
    fi
}

run_ood() {
    data_list="activityo"
    cv=0

    modeltype_list="LSTM"

    explainer_list="SWING"

    # evaluation
    num_samples_per_instance=100000
    time_difference=1
    top_points=50
    top_ratio=0.01
    use_top_points=True
    #seed_list="0 1 2 3 4"
    seed_list="0"
    # run
    num_max_jobs=5
    i=5

    substitution_list="carry_forward zero mean"
    # substitution_list="carry_forward"
    for seed in ${seed_list}; do
        for modeltype in ${modeltype_list}; do
            for explainer in ${explainer_list}; do
                for data in ${data_list}; do
                    for substitution in ${substitution_list}; do
                        ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                        datapath=data/${data}
                        wait_n

                        # --trainood \ 
                        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                            --eval \
                            --ood \
                            --cv ${cv} \
                            --data ${data} \
                            --testbs 512 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path ./ckpt/${data}/ood/lstm.best.pth.tar \
                            --explainer ${explainer} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --substitution ${substitution} \
                            --outpath output/${modeltype}_${data}_${explainer}_${substitution}_${seed}_OODDDDDD_LSTM \
                            --vis False \
                            --num_vis 10 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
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

GPUS=(0 1 2 3 4 5 6 7)
#NUM_GPUS=${#GPUS[@]}
NUM_GPUS=8
num_max_jobs=10

#train_ood
run_ood