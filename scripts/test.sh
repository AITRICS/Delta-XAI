run_main_table() {
    cv=0
    num_ensemble=1
    # seed_list="0 1 2 3 4"
    seed_list="0"

    # data_list="mimic3o physionet19"
    data_list="mimic3o"
    # data_list="physionet19"
    modeltype_list="LSTM"
    # explainer_list="HistIG GradSHAP IG DeepLIFT FO AFO FIT WinIT TIMING"
    # explainer_list="IG HistIG IH ContraLSP"
    # explainer_list="ContraLSP"
    # explainer_list="HistIG IH ContraLSP"
    # explainer_list="HistIG"
    explainer_list="IG HistIG ContraLSP IH"
    num_max_jobs=2

    # for pair in ${explainer_dataset_pairs}; do
    #     explainer=$(echo $pair | cut -d':' -f1)
    #     target_dataset=$(echo $pair | cut -d':' -f2)

    #     for modeltype in ${modeltype_list}; do
    #         for data in ${data_list}; do
    #             # Skip if this dataset doesn't match the target dataset for this explainer
    #             if [ "$data" != "$target_dataset" ]; then
    #                 continue
    #             fi

    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                 --eval \
    #                 --cv ${cv} \
    #                 --data ${data} \
    #                 --testbs 1000 \
    #                 --explainerseed ${seed} \
    #                 --datapath ${datapath} \
    #                 --modeltype ${modeltype} \
    #                 --numensemble ${num_ensemble} \
    #                 --ckptpath ${ckptpath} \
    #                 --explainer ${explainer} \
    #                 --time_difference 3 \
    #                 --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                 --vis False \
    #                 2>&1
    #             done
    #         done
    #     done
    # done

    for modeltype in ${modeltype_list}; do
        for explainer in ${explainer_list}; do
            for data in ${data_list}; do
                ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
                datapath=data/${data}
                for seed in ${seed_list}; do
                    wait_n
                    i=$((i + 1))

                    # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                    CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                        --eval \
                        --cv ${cv} \
                        --data ${data} \
                        --testbs 2000 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --modeltype ${modeltype} \
                        --numensemble ${num_ensemble} \
                        --ckptpath ${ckptpath} \
                        --explainer ${explainer} \
                        --time_difference 1 \
                        --top_points 50 \
                        --top_ratio 0.01 \
                        --use_top_points True \
                        --outpath output/${modeltype}_${data}_${explainer}_${seed} \
                        --vis False \
                        --num_vis 10 \
                        2>&1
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
NUM_GPUS=${#GPUS[@]}
i=1
num_max_jobs=5

run_main_table
# ablation_study
# vis
