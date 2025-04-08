test_vc_small() {
    data=vitalcare
    datapath=data/vc/vital_care_small
    modeltype=lstm_vc
    plotpath=plots/vital_care_small
    ckptpath=ckpt
    cv=0
    num_ensemble=1

    # explainer_list="shap lime kernelshap ig deeplift fo afo fit winit shapley_time ig_time"
    explainer_list="afo"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logpath logs/new_vc_small \
            --outpath output/new_vc_small \
            --plotpath plots/new_vc_small \
            --logfile ${data}_${explainer}_init_vc_new_vc_small \
            --resultfile ${data}_${explainer}_init_vc_new_vc_small \
            --plotpath ${plotpath} \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1
        wait_n
        i=$((i + 1))
    done
}

test_vc() {
    data=vitalcare
    datapath=data/vc/vital_care
    modeltype=lstm_vc
    plotpath=plots/vital_care
    ckptpath=ckpt
    cv=0
    # num_ensemble=10
    num_ensemble=1

    # explainer_list="shap lime kernelshap ig deeplift fo afo fit winit shapley_time ig_time"
    # explainer_list="lime deeplift fo afo"
    explainer_list="shapley_time ig_time deeplift_time"
    for explainer in ${explainer_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --logpath logs/new_vc \
            --outpath output/new_vc \
            --plotpath plots/new_vc \
            --logfile ${data}_${explainer}_init_vc_new_vc \
            --resultfile ${data}_${explainer}_init_vc_new_vc \
            --testbs 2000 \
            --numensemble ${num_ensemble} \
            2>&1 &
        wait_n
        i=$((i + 1))
    done
}

run_main_table() {
    cv=0
    num_ensemble=1

    data_list="mimic3o physionet19"
    modeltype_list="LSTM SEFT"
    # explainer_list="lime kernelshap ig deeplift fo afo fit winit deltashap"
    # explainer_list="deltashap ig deeplift fo afo fit winit lime kernelshap"
    explainer_list="afo"

    seed_list="0 1 2 3 4"

    # num_max_jobs=1
    # # data_list="mimic3o physionet19"
    # data_list="mimic3o"
    # modeltype_list="LSTM"
    # explainer_list="afo"

    # for explainer in ${explainer_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs 20000 \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done

    # num_max_jobs=5
    # # data_list="mimic3o physionet19"
    # data_list="mimic3o physionet19"
    # modeltype_list="SEFT"
    # # explainer_list="lime kernelshap ig deeplift fo afo fit winit deltashap"
    # # explainer_list="deltashap ig deeplift fo afo fit winit lime kernelshap"
    # explainer_list="deltashap ig deeplift winit fit fo lime"
    # seed_list="0 1 2 3 4"
    # for explainer in ${explainer_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         if [ "${explainer}" = "ig" ]; then
    #             testbs=25
    #         elif [ "${explainer}" = "deltashap" ]; then
    #             testbs=100
    #         else
    #             testbs=250
    #         fi

    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done

    # num_max_jobs=5
    # data_list="mimic3o physionet19"
    # modeltype_list="LSTM"
    # explainer_list="fit"
    # seed_list="0 1 2 3 4"
    # for explainer in ${explainer_list}; do
    #     if [ "${explainer}" = "fo" ]; then
    #         testbs=1000
    #     else
    #         testbs=400
    #     fi

    #     for modeltype in ${modeltype_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done

    num_max_jobs=5
    # data_list="mimic3o physionet19"
    data_list="physionet19"
    modeltype_list="LSTM"
    explainer_list="gradientshap"
    seed_list="0 1 2 3 4"

    for explainer in ${explainer_list}; do
        for modeltype in ${modeltype_list}; do
            testbs=10000

            for data in ${data_list}; do
                ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
                datapath=data/${data}
                plotpath=plots/${data}
                for seed in ${seed_list}; do
                    wait_n
                    i=$((i + 1))

                    # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                    CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                        --eval \
                        --cv ${cv} \
                        --data ${data} \
                        --testbs ${testbs} \
                        --explainerseed ${seed} \
                        --datapath ${datapath} \
                        --modeltype ${modeltype} \
                        --numensemble ${num_ensemble} \
                        --ckptpath ${ckptpath} \
                        --explainer ${explainer} \
                        --outpath output/${modeltype}_${data}_${explainer}_${seed} \
                        --resultfile ${modeltype}_${data}_${explainer}_${seed} \
                        --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
                        --logfile ${modeltype}_${data}_${explainer}_${seed} \
                        --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
                        --vis False \
                        2>&1
                done
            done
        done
    done

    # num_max_jobs=1
    # data_list="mimic3o physionet19"
    # modeltype_list="SEFT"
    # explainer_list="afo"
    # seed_list="0 1 2 3 4"

    # for explainer in ${explainer_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         if [ "${modeltype}" = "SEFT" ]; then
    #             testbs=250
    #         else
    #             testbs=500
    #         fi

    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1
    #             done
    #         done
    #     done
    # done

    # num_max_jobs=5
    # data_list="mimic3o physionet19"
    # # modeltype_list="LSTM SEFT"
    # modeltype_list="LSTM"
    # explainer_list="kernelshap"
    # seed_list="0 1 2 3 4"
    # for explainer in ${explainer_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         if [ "${modeltype}" = "SEFT" ]; then
    #             testbs=250
    #         else
    #             testbs=20000
    #         fi

    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done

    # num_max_jobs=5
    # data_list="mimic3o physionet19"
    # modeltype_list="SEFT"
    # explainer_list="deltashap fo fit"
    # seed_list="0 1 2 3 4"
    # for explainer in ${explainer_list}; do
    #     if [ "${explainer}" = "fo" ]; then
    #         testbs=250
    #     else
    #         testbs=100
    #     fi

    #     for modeltype in ${modeltype_list}; do
    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done

    # num_max_jobs=1
    # data_list="mimic3o"
    # modeltype_list="LSTM SEFT"
    # explainer_list="afo"
    # seed_list="0 1 2 3 4"
    # for explainer in ${explainer_list}; do
    #     for modeltype in ${modeltype_list}; do
    #         if [ "${modeltype}" = "SEFT" ]; then
    #             testbs=100
    #         else
    #             testbs=250
    #         fi

    #         for data in ${data_list}; do
    #             ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    #             datapath=data/${data}
    #             plotpath=plots/${data}
    #             for seed in ${seed_list}; do
    #                 wait_n
    #                 i=$((i + 1))

    #                 # CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                 CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
    #                     --eval \
    #                     --cv ${cv} \
    #                     --data ${data} \
    #                     --testbs ${testbs} \
    #                     --explainerseed ${seed} \
    #                     --datapath ${datapath} \
    #                     --modeltype ${modeltype} \
    #                     --numensemble ${num_ensemble} \
    #                     --ckptpath ${ckptpath} \
    #                     --explainer ${explainer} \
    #                     --outpath output/${modeltype}_${data}_${explainer}_${seed} \
    #                     --resultfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
    #                     --logfile ${modeltype}_${data}_${explainer}_${seed} \
    #                     --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
    #                     --vis False \
    #                     2>&1 &
    #             done
    #         done
    #     done
    # done
}

ablation_study() {
    cv=0
    num_ensemble=1

    data=mimic3o
    modeltype=LSTM
    explainer=deltashap
    seed_list="0 1 2 3 4"

    deltashap_n_samples=25
    deltashap_normalize=True
    deltashap_baseline=carryforward

    ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
    datapath=data/${data}
    plotpath=plots/${data}

    # standard
    for seed in ${seed_list}; do
        CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
            --eval \
            --cv ${cv} \
            --data ${data} \
            --testbs 250 \
            --explainerseed ${seed} \
            --datapath ${datapath} \
            --modeltype ${modeltype} \
            --numensemble ${num_ensemble} \
            --ckptpath ${ckptpath} \
            --explainer ${explainer} \
            --deltashap_n_samples ${deltashap_n_samples} \
            --deltashap_normalize ${deltashap_normalize} \
            --deltashap_baseline ${deltashap_baseline} \
            --outpath output/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
            --resultfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
            --logpath logs/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
            --logfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
            --plotpath plots/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
            --vis False \
            2>&1
        wait_n
        i=$((i + 1))
    done

    deltashap_n_samples_list="1 10 100"
    deltashap_normalize=True
    deltashap_baseline=carryforward
    for deltashap_n_samples in ${deltashap_n_samples_list}; do
        for seed in ${seed_list}; do
            CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                --eval \
                --cv ${cv} \
                --data ${data} \
                --testbs 250 \
                --explainerseed ${seed} \
                --datapath ${datapath} \
                --modeltype ${modeltype} \
                --numensemble ${num_ensemble} \
                --ckptpath ${ckptpath} \
                --explainer ${explainer} \
                --deltashap_n_samples ${deltashap_n_samples} \
                --deltashap_normalize ${deltashap_normalize} \
                --deltashap_baseline ${deltashap_baseline} \
                --outpath output/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --resultfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logpath logs/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --plotpath plots/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --vis False \
                2>&1
            wait_n
            i=$((i + 1))
        done
    done

    deltashap_n_samples=25
    deltashap_normalize=True
    deltashap_baseline_list="zero"
    for deltashap_baseline in ${deltashap_baseline_list}; do
        for seed in ${seed_list}; do
            CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                --eval \
                --cv ${cv} \
                --data ${data} \
                --testbs 250 \
                --explainerseed ${seed} \
                --datapath ${datapath} \
                --modeltype ${modeltype} \
                --numensemble ${num_ensemble} \
                --ckptpath ${ckptpath} \
                --explainer ${explainer} \
                --deltashap_n_samples ${deltashap_n_samples} \
                --deltashap_normalize ${deltashap_normalize} \
                --deltashap_baseline ${deltashap_baseline} \
                --outpath output/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --resultfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logpath logs/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --plotpath plots/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --vis False \
                2>&1
            wait_n
            i=$((i + 1))
        done
    done

    deltashap_n_samples=25
    deltashap_normalize_list="False"
    deltashap_baseline=carryforward
    for deltashap_normalize in ${deltashap_normalize_list}; do
        for seed in ${seed_list}; do
            CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                --eval \
                --cv ${cv} \
                --data ${data} \
                --testbs 250 \
                --explainerseed ${seed} \
                --datapath ${datapath} \
                --modeltype ${modeltype} \
                --numensemble ${num_ensemble} \
                --ckptpath ${ckptpath} \
                --explainer ${explainer} \
                --deltashap_n_samples ${deltashap_n_samples} \
                --deltashap_normalize ${deltashap_normalize} \
                --deltashap_baseline ${deltashap_baseline} \
                --outpath output/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --resultfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logpath logs/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --plotpath plots/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --vis False \
                2>&1
            wait_n
            i=$((i + 1))
        done
    done

    deltashap_n_samples_list="100"
    deltashap_normalize=True
    deltashap_baseline=carryforward
    for deltashap_n_samples in ${deltashap_n_samples_list}; do
        for seed in ${seed_list}; do
            CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
                --eval \
                --cv ${cv} \
                --data ${data} \
                --testbs 250 \
                --explainerseed ${seed} \
                --datapath ${datapath} \
                --modeltype ${modeltype} \
                --numensemble ${num_ensemble} \
                --ckptpath ${ckptpath} \
                --explainer ${explainer} \
                --deltashap_n_samples ${deltashap_n_samples} \
                --deltashap_normalize ${deltashap_normalize} \
                --deltashap_baseline ${deltashap_baseline} \
                --outpath output/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --resultfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logpath logs/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --logfile ${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --plotpath plots/${modeltype}_${data}_${explainer}_${seed}_${deltashap_n_samples}_${deltashap_normalize}_${deltashap_baseline} \
                --vis False \
                2>&1
            wait_n
            i=$((i + 1))
        done
    done
}

# vis() {
#     cv=0
#     data_list="mimic3o"
#     modeltype_list="LSTM"
#     explainer_list="deltashap"
#     seed_list="0"
#     vis_dir="plots/ieee_access"

#     for explainer in ${explainer_list}; do
#         for modeltype in ${modeltype_list}; do
#             for data in ${data_list}; do
#                 ckptpath=ckpt/${modeltype}/${data}/model.best.pth.tar
#                 datapath=data/${data}
#                 plotpath=plots/${data}
#                 for seed in ${seed_list}; do
#                     CUDA_VISIBLE_DEVICES=${GPUS[i % ${NUM_GPUS}]} CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m winit.run \
#                         --eval \
#                         --cv ${cv} \
#                         --data ${data} \
#                         --testbs 1000 \
#                         --explainerseed ${seed} \
#                         --datapath ${datapath} \
#                         --modeltype ${modeltype} \
#                         --ckptpath ${ckptpath} \
#                         --explainer ${explainer} \
#                         --outpath output/${modeltype}_${data}_${explainer}_${seed} \
#                         --resultfile ${modeltype}_${data}_${explainer}_${seed} \
#                         --logpath logs/${modeltype}_${data}_${explainer}_${seed} \
#                         --logfile ${modeltype}_${data}_${explainer}_${seed} \
#                         --plotpath plots/${modeltype}_${data}_${explainer}_${seed} \
#                         --top 25 \
#                         --vis True \
#                         --num_vis 200 \
#                         --vis_dir ${vis_dir} \
#                         2>&1
#                     wait_n
#                     i=$((i + 1))
#                 done
#             done
#         done
#     done
# }

wait_n() {
    background=($(jobs -p))
    echo ${num_max_jobs}
    if ((${#background[@]} >= num_max_jobs)); then
        wait -n
    fi
}

GPUS=(0 1 2 3 4 5 6 7)
NUM_GPUS=${#GPUS[@]}
i=0
num_max_jobs=5

# test_vc_small
# test_vc
run_main_table
# ablation_study
# vis
