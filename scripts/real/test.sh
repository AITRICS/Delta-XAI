run_main_table() {
    # data
    data_list="activityo"
    # data_list="stateo"
    # data_list="physionet19"
    cv=0

    # model
    # modeltype_list="LSTM Transformer CNN"
    modeltype_list="Transformer CNN LSTM"
    # modeltype_list="LSTM"

    # explainer
    # explainer_list="LIME GradSHAP IG DeepLIFT FO AFO FIT WinIT TIMING"
    # explainer_list="Dynamask Extrmask ContraLSP TimeX TimeXPP"
    # explainer_list="SWING"
    # explainer_list="FIT WinIT"
    # explainer_list="IG"
    # explainer_list="SWING TIMING DeepLIFT IG ContraLSP TimeXPP"
    # explainer_list="SWING TIMING DeepLIFT IG ContraLSP TimeXPP"
    explainer_list="SWING TIMING DeepLIFT IG ContraLSP TimeXPP AFO WinIT"
    # explainer_list="SWING TIMING DeepLIFT IG ContraLSP"
    # explainer_list="TimeXPP"
    # evaluation
    num_samples_per_instance=200
    time_difference=1
    top_points=50
    top_ratio=0.01
    use_top_points=True
    seed_list="0 1 2 3 4"
    # seed_list="0"

    # run
    i=0
    for modeltype in ${modeltype_list}; do
        for explainer in ${explainer_list}; do
            for data in ${data_list}; do
                ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                datapath=data/${data}
                for seed in ${seed_list}; do
                    wait_n
                    CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                        --eval \
                        --cv ${cv} \
                        --data ${data} \
                        --testbs 100 \
                        --num_segments 10 \
                        --max_seg_len 10 \
                        --min_seg_len 10 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data}/${modeltype} \
                        --explainer ${explainer} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --archtype ${modeltype} \
                        --use_top_points ${use_top_points} \
                        --outpath output/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 10 \
                        2>&1 &
                    i=$((i + 1))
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
num_max_jobs=8

run_main_table