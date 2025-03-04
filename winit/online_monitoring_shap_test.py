import os
import argparse
import torch
import torch.backends.cudnn as cudnn
import pickle
import pdb
import time
import random
import copy

import pandas as pd
import numpy as np

from multiprocessing import Pool
from tqdm import tqdm
from models import LSTM_VC, ScoreDeltaEnsembleModel
from explainer.explainers import ShapleyValueSamplingExplainer


def score_delta_shap(inputs):
    data_path, base, model, explainer, save_path = inputs
    infer = pickle.load(open(data_path, "rb"))

    lv = torch.tensor(infer["last_v"]).to("cuda")
    if len(lv.shape) == 1:
        return 0
    lti = torch.tensor(infer["last_ti"]).to("cuda")
    lty = torch.tensor(infer["last_ty"]).to("cuda")

    rv = torch.tensor(infer["rest_v"]).to("cuda")
    rti = torch.tensor(infer["rest_ti"]).to("cuda")
    rty = torch.tensor(infer["rest_ty"]).to("cuda")

    age = torch.tensor(infer["age"]).type_as(torch.cuda.FloatTensor()).to("cuda")

    lv0 = torch.tensor(base["data"]).to("cuda").repeat(lv.shape[0], 1)
    age0 = (
        torch.tensor(base["age"])
        .to("cuda")
        .repeat(lv.shape[0])
        .type_as(torch.cuda.FloatTensor())
    )

    output, scoreA, scoreB = model(lv, lti, lty, rv, rti, rty, age)
    output0, scoreA, scoreB0 = model(lv0, lti, lty, rv, rti, rty, age0)

    shap = explainer.attribute(lv, lti, lty, rv, rti, rty, age.view(-1, 1))

    fi_scores = dict()
    fi_scores["current_output"] = scoreB.tolist()
    fi_scores["previous_output"] = scoreA.tolist()
    fi_scores["dynamic_feature_importance"] = shap[0].tolist()
    fi_scores["dynamic_feature_index"] = lty.tolist()
    fi_scores["age_feature_importance"] = shap[1].tolist()
    fi_scores["delayed_effect"] = output0.tolist()
    fi_scores["time"] = infer["time"]
    fi_scores["label"] = infer["label"]

    save_path = os.path.join(save_path, data_path.split("/")[-1])
    with open(save_path, "wb") as f:
        pickle.dump(fi_scores, f)

    return 0


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    data_list = os.listdir(args.infer_dir)
    data_list = [os.path.join(args.infer_dir, item) for item in data_list]

    model_list = [LSTM_VC(18, 49, 1, "cuda").eval() for _ in range(10)]
    ckp_list = [
        os.path.join(args.checkpoint_dir, item)
        for item in os.listdir(args.checkpoint_dir)
    ]
    ckp_list = [torch.load(item) for item in ckp_list]

    for idx, model in enumerate(model_list):
        model.load_state_dict(ckp_list[idx]["model_state"])
        model.train(False)
    model_list = list(
        map(lambda x: torch.nn.DataParallel(x.cuda(), device_ids=range(1)), model_list)
    )

    ensemble_model = ScoreDeltaEnsembleModel(model_list, "cuda").eval()
    ensemble_model = torch.nn.DataParallel(ensemble_model.cuda(), device_ids=range(1))
    cudnn.benchmark = True

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    base = pickle.load(open(args.base_sample, "rb"))

    explainer = ShapleyValueSamplingExplainer("cuda", base, 10)
    explainer.set_model(ensemble_model)
    for d in tqdm(data_list, total=len(data_list)):
        score_delta_shap((d, base, ensemble_model, explainer, args.save_dir))
    """
    inputs = [(d, base, copy.deepcopy(ensemble_model), 
               copy.deepcopy(explainer), args.save_dir) for d in data_list]

    pool = Pool(processes=1)
    for r in tqdm(pool.imap_unordered(score_delta_shap, inputs), total=len(data_list)):
        continue
    pool.close()
    pool.join()
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", "-s", type=int, default=5959)
    parser.add_argument("--checkpoint_dir", "-cpd", type=str, default=None)
    parser.add_argument("--infer_dir", "-id", type=str, default=None)
    parser.add_argument("--save_dir", "-sd", type=str, default=None)
    parser.add_argument("--base_sample", "-bs", type=str, default="base.pkl")
    args = parser.parse_args()

    main(args)
