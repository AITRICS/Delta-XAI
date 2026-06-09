run_main_table() {
    # data
    data_list="mimic3o physionet19"
    # data_list="mimic3o"
    cv=0

    # model
    # modeltype_list="LSTM Transformer CNN"
    modeltype_list="LSTM"

    # explainer
    # explainer_list="LIME GradSHAP IG DeepLIFT FO AFO FIT WinIT TIMING"
    # explainer_list="Dynamask Extrmask ContraLSP TimeX TimeXPP"
    # explainer_list="SWING SWINGOLD IG DeepLIFT AFO WinIT TIMING"
    explainer_list="ContraLSP"

    swing_n_samples=50

    # evaluation
    num_samples_per_instance=5
    time_difference_list="1"

    top_points=50
    top_ratio=0.01
    use_top_points=True
    seed_list="0 1 2 3 4"
    # run
    num_max_jobs=5
    i=0

    for seed in ${seed_list}; do
        for modeltype in ${modeltype_list}; do
            for time_difference in ${time_difference_list}; do
                for explainer in ${explainer_list}; do
                    for data in ${data_list}; do
                        ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                        datapath=data/${data}
                        wait_n

                        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                            --eval \
                            --cv ${cv} \
                            --data ${data} \
                            --testbs 200 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path explainer_ckpt/${explainer}/${data}/${modeltype} \
                            --explainer ${explainer} \
                            --swing_n_samples ${swing_n_samples} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --outpath output/iclr/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                            --vis False \
                            --num_vis 150 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
            done
        done
    done
}

run_other_datasets() {
    # # data
    # data_list="delayed_spikeo spikeo stateo switch_featureo"
    # cv=0

    # # model
    # modeltype_list="LSTM"

    # # explainer
    # # explainer_list="SWING SWINGOLD IG DeepLIFT AFO WinIT TIMING"
    # explainer_list="TIMING"
    
    # swing_n_samples=5

    # # evaluation
    # num_samples_per_instance=5
    # time_difference=1
    # top_points=50
    # top_ratio=0.01
    # use_top_points=True
    # seed_list="0 1 2 3 4"

    # # run
    # num_max_jobs=20
    # i=0
    # for seed in ${seed_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         for explainer in ${explainer_list}; do
    #             for data in ${data_list}; do
    #                 ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #                 datapath=data/${data}
    #                 wait_n

    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs 200 \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --num_samples_per_instance ${num_samples_per_instance} \
    #                     --time_difference ${time_difference} \
    #                     --modeltype ${modeltype} \
    #                     --ckptpath ${ckptpath} \
    #                     --ckpt_save_path explainer_ckpt/${explainer}/${data}/${modeltype} \
    #                     --explainer ${explainer} \
    #                     --swing_n_samples ${swing_n_samples} \
    #                     --num_samples_per_instance ${num_samples_per_instance} \
    #                     --time_difference ${time_difference} \
    #                     --top_points ${top_points} \
    #                     --top_ratio ${top_ratio} \
    #                     --use_top_points ${use_top_points} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                     --vis False \
    #                     --num_vis 150 \
    #                     2>&1 &

    #                 i=$((i + 1))
    #             done
    #         done
    #     done
    # done

    # # data
    # data_list="delayed_spikeo spikeo stateo switch_featureo"
    # cv=0

    # # model
    # modeltype_list="LSTM"

    # # explainer
    # # explainer_list="SWING SWINGOLD IG DeepLIFT AFO WinIT TIMING"
    # explainer_list="TIMING"
    
    # swing_n_samples=5

    # # evaluation
    # num_samples_per_instance=50
    # time_difference=1
    # top_points=50
    # top_ratio=0.01
    # use_top_points=True
    # seed_list="0 1 2 3 4"

    # # run
    # num_max_jobs=20
    # i=0
    # for seed in ${seed_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         for explainer in ${explainer_list}; do
    #             for data in ${data_list}; do
    #                 ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #                 datapath=data/${data}
    #                 wait_n

    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs 200 \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --num_samples_per_instance ${num_samples_per_instance} \
    #                     --time_difference ${time_difference} \
    #                     --modeltype ${modeltype} \
    #                     --ckptpath ${ckptpath} \
    #                     --ckpt_save_path explainer_ckpt/${explainer}/${data}/${modeltype} \
    #                     --explainer ${explainer} \
    #                     --swing_n_samples ${swing_n_samples} \
    #                     --num_samples_per_instance ${num_samples_per_instance} \
    #                     --time_difference ${time_difference} \
    #                     --top_points ${top_points} \
    #                     --top_ratio ${top_ratio} \
    #                     --use_top_points ${use_top_points} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                     --vis False \
    #                     --num_vis 150 \
    #                     2>&1 &

    #                 i=$((i + 1))
    #             done
    #         done
    #     done
    # done

    data_list="activityo"
    cv=0

    # model
    modeltype_list="LSTM"

    # explainer
    # explainer_list="SWING SWINGOLD IG DeepLIFT AFO WinIT TIMING"
    explainer_list="TIMING"
    
    swing_n_samples=50

    # evaluation
    num_samples_per_instance=200
    time_difference=1
    top_points=50
    top_ratio=0.01
    use_top_points=True
    seed_list="0 1 2 3 4"

    # run
    num_max_jobs=10
    for seed in ${seed_list}; do
        for modeltype in ${modeltype_list}; do
            for explainer in ${explainer_list}; do
                for data in ${data_list}; do
                    ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                    datapath=data/${data}
                    wait_n

                    CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                        --eval \
                        --cv ${cv} \
                        --data ${data} \
                        --testbs 200 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data}/${modeltype} \
                        --explainer ${explainer} \
                        --swing_n_samples ${swing_n_samples} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --outpath output/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 150 \
                        2>&1 &

                    i=$((i + 1))
                done
            done
        done
    done
}

ablation_and_hparam() {
    # data
    data_list="mimic3o"
    cv=0

    # model
    modeltype_list="LSTM"

    # evaluation
    num_samples_per_instance=5
    time_difference=24 # 1
    top_points=50
    top_ratio=0.01
    use_top_points=True

    seed_list="0 1 2 3 4"
    # seed_list="0"

    # explainer
    explainer_list="SWING"

    swing_overall_path_list="near far" # far

    # swing_baseline=carry_forward
    # swing_path=dual
    # swing_n_samples=50
    # swing_td=1
    # for swing_overall_path in ${swing_overall_path_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         for explainer in ${explainer_list}; do
    #             for data in ${data_list}; do
    #                 ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #                 datapath=data/${data}
    #                 for seed in ${seed_list}; do
    #                     wait_n

    #                     CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                         --eval \
    #                         --cv ${cv} \
    #                         --data ${data} \
    #                         --testbs 128 \
    #                         --explainerseed ${seed} \
    #                         --datapath ${datapath} \
    #                         --num_samples_per_instance ${num_samples_per_instance} \
    #                         --time_difference ${time_difference} \
    #                         --modeltype ${modeltype} \
    #                         --ckptpath ${ckptpath} \
    #                         --ckpt_save_path explainer_ckpt/${explainer}/${data} \
    #                         --top_points ${top_points} \
    #                         --top_ratio ${top_ratio} \
    #                         --use_top_points ${use_top_points} \
    #                         --explainer ${explainer} \
    #                         --swing_baseline ${swing_baseline} \
    #                         --swing_path ${swing_path} \
    #                         --swing_n_samples ${swing_n_samples} \
    #                         --swing_td ${swing_td} \
    #                         --swing_overall_path ${swing_overall_path} \
    #                         --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_overall_path}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                         --vis False \
    #                         --num_vis 10 \
    #                         2>&1 &

    #                     i=$((i + 1))
    #                 done
    #             done
    #         done
    #     done
    # done

    swing_overall_path=dual

    swing_baseline=zero
    swing_path=dual
    swing_n_samples=50
    swing_td=1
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
                        --testbs 128 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --swing_baseline ${swing_baseline} \
                        --swing_path ${swing_path} \
                        --swing_n_samples ${swing_n_samples} \
                        --swing_td ${swing_td} \
                        --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 10 \
                        2>&1 &

                    i=$((i + 1))
                done
            done
        done
    done

    # swing_baseline=carry_forward
    # swing_path=dual
    # swing_n_samples=50
    # swing_td=1

    # swing_path_list="linear old new dual"
    # # swing_path_list="old"
    # # swing_path_list="linear new"
    # for modeltype in ${modeltype_list}; do
    #     for explainer in ${explainer_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #             datapath=data/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n

    #                 for swing_path in ${swing_path_list}; do
    #                     CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                         --eval \
    #                         --cv ${cv} \
    #                         --data ${data} \
    #                         --testbs 128 \
    #                         --explainerseed ${seed} \
    #                         --datapath ${datapath} \
    #                         --num_samples_per_instance ${num_samples_per_instance} \
    #                         --time_difference ${time_difference} \
    #                         --modeltype ${modeltype} \
    #                         --ckptpath ${ckptpath} \
    #                         --ckpt_save_path explainer_ckpt/${explainer}/${data} \
    #                         --top_points ${top_points} \
    #                         --top_ratio ${top_ratio} \
    #                         --use_top_points ${use_top_points} \
    #                         --explainer ${explainer} \
    #                         --swing_baseline ${swing_baseline} \
    #                         --swing_path ${swing_path} \
    #                         --swing_n_samples ${swing_n_samples} \
    #                         --swing_td ${swing_td} \
    #                         --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                         --vis False \
    #                         --num_vis 10 \
    #                         2>&1 &

    #                     i=$((i + 1))
    #                 done
    #             done
    #         done
    #     done
    # done

    # swing_baseline=carry_forward
    # swing_path=dual
    # swing_n_samples=50
    # swing_td=1

    # swing_td_list="0 1 2 3 5 10"
    # # swing_td_list="3 4"
    # for modeltype in ${modeltype_list}; do
    #     for explainer in ${explainer_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #             datapath=data/${data}

    #             for seed in ${seed_list}; do
    #                 for swing_td in ${swing_td_list}; do
    #                     wait_n

    #                     CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                         --eval \
    #                         --cv ${cv} \
    #                         --data ${data} \
    #                         --testbs 128 \
    #                         --explainerseed ${seed} \
    #                         --datapath ${datapath} \
    #                         --num_samples_per_instance ${num_samples_per_instance} \
    #                         --time_difference ${time_difference} \
    #                         --modeltype ${modeltype} \
    #                         --ckptpath ${ckptpath} \
    #                         --ckpt_save_path explainer_ckpt/${explainer}/${data} \
    #                         --top_points ${top_points} \
    #                         --top_ratio ${top_ratio} \
    #                         --use_top_points ${use_top_points} \
    #                         --explainer ${explainer} \
    #                         --swing_baseline ${swing_baseline} \
    #                         --swing_path ${swing_path} \
    #                         --swing_n_samples ${swing_n_samples} \
    #                         --swing_td ${swing_td} \
    #                         --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                         --vis False \
    #                         --num_vis 10 \
    #                         2>&1 &

    #                     i=$((i + 1))
    #                 done
    #             done
    #         done
    #     done
    # done

    seed_list="0"

    swing_baseline=zero
    swing_path=dual
    swing_n_samples=50
    swing_td=1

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
                        --testbs 128 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --swing_baseline ${swing_baseline} \
                        --swing_path ${swing_path} \
                        --swing_n_samples ${swing_n_samples} \
                        --swing_td ${swing_td} \
                        --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 10 \
                        2>&1 &

                    i=$((i + 1))
                done
            done
        done
    done

    # swing_baseline=carry_forward
    # swing_path=dual
    # swing_n_samples=50
    # swing_td=1

    # swing_n_samples_list="10 20 30 50 100"
    # # swing_n_samples_list="10 20"
    # for modeltype in ${modeltype_list}; do
    #     for explainer in ${explainer_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
    #             datapath=data/${data}

    #             for seed in ${seed_list}; do
    #                 for swing_n_samples in ${swing_n_samples_list}; do
    #                     wait_n

    #                     CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
    #                         --eval \
    #                         --cv ${cv} \
    #                         --data ${data} \
    #                         --testbs 128 \
    #                         --explainerseed ${seed} \
    #                         --datapath ${datapath} \
    #                         --num_samples_per_instance ${num_samples_per_instance} \
    #                         --time_difference ${time_difference} \
    #                         --modeltype ${modeltype} \
    #                         --ckptpath ${ckptpath} \
    #                         --ckpt_save_path explainer_ckpt/${explainer}/${data} \
    #                         --top_points ${top_points} \
    #                         --top_ratio ${top_ratio} \
    #                         --use_top_points ${use_top_points} \
    #                         --explainer ${explainer} \
    #                         --swing_baseline ${swing_baseline} \
    #                         --swing_path ${swing_path} \
    #                         --swing_n_samples ${swing_n_samples} \
    #                         --swing_td ${swing_td} \
    #                         --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
    #                         --vis False \
    #                         --num_vis 10 \
    #                         2>&1 &

    #                     i=$((i + 1))
    #                 done
    #             done
    #         done
    #     done
    # done
}

ablation_and_hparam_swingold() {
    # data
    data_list="mimic3o"
    cv=0

    # model
    modeltype_list="LSTM"

    # evaluation
    num_samples_per_instance=5
    time_difference=24 # 1
    top_points=50
    top_ratio=0.01
    use_top_points=True

    seed_list="0 1 2 3 4"
    # seed_list="0"

    # explainer
    explainer_list="SWINGOLD"

    swing_overall_path_list="near far" # far

    swing_baseline=carry_forward
    swing_path=dual
    swing_n_samples=50
    swing_td=1
    for swing_overall_path in ${swing_overall_path_list}; do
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
                            --testbs 128 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --swing_baseline ${swing_baseline} \
                            --swing_path ${swing_path} \
                            --swing_n_samples ${swing_n_samples} \
                            --swing_td ${swing_td} \
                            --swing_overall_path ${swing_overall_path} \
                            --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_overall_path}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                            --vis False \
                            --num_vis 10 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
            done
        done
    done

    swing_overall_path=dual

    swing_baseline=zero
    swing_path=linear
    swing_n_samples=50
    swing_td=1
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
                        --testbs 128 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --swing_baseline ${swing_baseline} \
                        --swing_path ${swing_path} \
                        --swing_n_samples ${swing_n_samples} \
                        --swing_td ${swing_td} \
                        --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 10 \
                        2>&1 &

                    i=$((i + 1))
                done
            done
        done
    done

    swing_baseline=carry_forward
    swing_path=dual
    swing_n_samples=50
    swing_td=1

    swing_path_list="linear old new dual"
    # swing_path_list="old"
    # swing_path_list="linear new"
    for modeltype in ${modeltype_list}; do
        for explainer in ${explainer_list}; do
            for data in ${data_list}; do
                ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                datapath=data/${data}
                for seed in ${seed_list}; do
                    wait_n

                    for swing_path in ${swing_path_list}; do
                        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                            --eval \
                            --cv ${cv} \
                            --data ${data} \
                            --testbs 128 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --swing_baseline ${swing_baseline} \
                            --swing_path ${swing_path} \
                            --swing_n_samples ${swing_n_samples} \
                            --swing_td ${swing_td} \
                            --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                            --vis False \
                            --num_vis 10 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
            done
        done
    done

    swing_baseline=carry_forward
    swing_path=dual
    swing_n_samples=50
    swing_td=1

    swing_n_samples_list="10 20 30 50 100"
    # swing_n_samples_list="10 20"
    for modeltype in ${modeltype_list}; do
        for explainer in ${explainer_list}; do
            for data in ${data_list}; do
                ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                datapath=data/${data}

                for seed in ${seed_list}; do
                    for swing_n_samples in ${swing_n_samples_list}; do
                        wait_n

                        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                            --eval \
                            --cv ${cv} \
                            --data ${data} \
                            --testbs 128 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --swing_baseline ${swing_baseline} \
                            --swing_path ${swing_path} \
                            --swing_n_samples ${swing_n_samples} \
                            --swing_td ${swing_td} \
                            --outpath output/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                            --vis False \
                            --num_vis 10 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
            done
        done
    done

    swing_baseline=carry_forward
    swing_path=dual
    swing_n_samples=50
    swing_td=1

    swing_td_list="0 1 2 3 5 10"
    # swing_td_list="3 4"
    for modeltype in ${modeltype_list}; do
        for explainer in ${explainer_list}; do
            for data in ${data_list}; do
                ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                datapath=data/${data}

                for seed in ${seed_list}; do
                    for swing_td in ${swing_td_list}; do
                        wait_n

                        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                            --eval \
                            --cv ${cv} \
                            --data ${data} \
                            --testbs 128 \
                            --explainerseed ${seed} \
                            --datapath ${datapath} \
                            --num_samples_per_instance ${num_samples_per_instance} \
                            --time_difference ${time_difference} \
                            --modeltype ${modeltype} \
                            --ckptpath ${ckptpath} \
                            --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                            --top_points ${top_points} \
                            --top_ratio ${top_ratio} \
                            --use_top_points ${use_top_points} \
                            --explainer ${explainer} \
                            --swing_baseline ${swing_baseline} \
                            --swing_path ${swing_path} \
                            --swing_n_samples ${swing_n_samples} \
                            --swing_td ${swing_td} \
                            --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                            --vis False \
                            --num_vis 10 \
                            2>&1 &

                        i=$((i + 1))
                    done
                done
            done
        done
    done

    seed_list="0"

    swing_baseline=zero
    swing_path=dual
    swing_n_samples=50
    swing_td=1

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
                        --testbs 128 \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --num_samples_per_instance ${num_samples_per_instance} \
                        --time_difference ${time_difference} \
                        --modeltype ${modeltype} \
                        --ckptpath ${ckptpath} \
                        --ckpt_save_path explainer_ckpt/${explainer}/${data} \
                        --top_points ${top_points} \
                        --top_ratio ${top_ratio} \
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --swing_baseline ${swing_baseline} \
                        --swing_path ${swing_path} \
                        --swing_n_samples ${swing_n_samples} \
                        --swing_td ${swing_td} \
                        --outpath output/iclr/${modeltype}_${data}_${explainer}_${swing_baseline}_${swing_path}_${swing_n_samples}_${swing_td}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis False \
                        --num_vis 10 \
                        2>&1 &

                    i=$((i + 1))
                done
            done
        done
    done
}

vis() {
    # data
    # data_list="mimic3o physionet19"
    data_list="mimic3o"
    cv=0

    # model
    modeltype_list="LSTM"
    # explainer_list="SWING SWINGOLD TIMING LIME GradSHAP IG DeepLIFT FO AFO FIT WinIT Dynamask Extrmask ContraLSP TimeX TimeXPP"
    explainer_list="SWING"

    # evaluation
    num_samples_per_instance=5
    time_difference=1
    top_points=50
    top_ratio=0.01
    use_top_points=True
    seed_list="0"
    num_max_jobs=8
    i=0

    for seed in ${seed_list}; do
        for modeltype in ${modeltype_list}; do
            for explainer in ${explainer_list}; do
                for data in ${data_list}; do
                    ckptpath=ckpt/${data}/${modeltype}/model.best.pth.tar
                    datapath=data/${data}
                    wait_n

                    CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m run \
                        --eval \
                        --cv ${cv} \
                        --data ${data} \
                        --testbs 200 \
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
                        --use_top_points ${use_top_points} \
                        --explainer ${explainer} \
                        --outpath output/iclr/vis/${modeltype}_${data}_${explainer}_${seed}_samples_${num_samples_per_instance}_td_${time_difference}_top_points_${top_points}_top_ratio_${top_ratio}_use_top_points_${use_top_points} \
                        --vis True \
                        --num_vis 500 \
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
num_max_jobs=5

# run_main_table
# run_other_datasets
ablation_and_hparam
# ablation_and_hparam_swingold
# vis