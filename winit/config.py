from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings(action="ignore")


FEATURE_MAP = {
    "PULSE": 0,
    "RESP": 1,
    "SBP": 2,
    "DBP": 3,
    "TEMP": 4,
    "SpO2": 5,
    "GCS": 6,
    "BILIRUBIN": 7,
    "LACTATE": 8,
    "CREATININE": 9,
    "PLATELET": 10,
    "APH": 11,
    "SODIUM": 12,
    "POTASSIUM": 13,
    "HEMATOCRIT": 14,
    "WBC": 15,
    "HCO3": 16,
    "CRP": 17,
}

FEATURE_RANGE = {
    "PULSE": (0, 300),
    "RESP": (0, 120),
    "SBP": (0, 300),
    "DBP": (0, 300),
    "TEMP": (25, 50),
    "SpO2": (0, 100),  # Changed from SPO2 to SpO2
    "GCS": (3, 15),
    "BILIRUBIN": (0, 75),
    "LACTATE": (0, 20),
    "CREATININE": (0, 20),
    "PLATELET": (0, 1000),
    "APH": (0, 14),  # Changed from PH to APH
    "SODIUM": (0, 500),
    "POTASSIUM": (0, 15),
    "HEMATOCRIT": (0, 100),
    "WBC": (0, 100),
    "HCO3": (0, 100),
    "CRP": (0, 900),
}

# Normalize the normal values using feature ranges
NORMAL_VALUE = {
    feature: (value - FEATURE_RANGE[feature][0])
    / (FEATURE_RANGE[feature][1] - FEATURE_RANGE[feature][0])
    for feature, value in {
        "PULSE": 80,  # Median of 60-100 bpm
        "RESP": 16,  # Median of 12-20 breaths/min
        "SBP": 105,  # Median of 90-120 mmHg
        "DBP": 70,  # Median of 60-80 mmHg
        "TEMP": 37,  # Median of 36.5-37.5°C
        "SpO2": 100.0,
        "GCS": 15,
        "BILIRUBIN": 0.6,
        "LACTATE": 0.7,
        "CREATININE": 0.8,
        "PLATELET": 300,
        "APH": 7.4,
        "SODIUM": 140,
        "POTASSIUM": 4.2,
        "HEMATOCRIT": 45,
        "WBC": 7,
        "HCO3": 24,
        "CRP": 1.5,
    }.items()
}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default="spike",
        help="Dataset",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4],
        help="Simulation Spike Delay amount",
    )
    parser.add_argument(
        "--explainer",
        nargs="+",
        type=str,
        default=["winit"],
        help="Explainer model",
    )
    parser.add_argument(
        "--cv",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="CV to run",
    )
    parser.add_argument("--testbs", type=int, default=-1, help="test batch size")
    parser.add_argument(
        "--dataseed", type=int, default=1234, help="random state for data split"
    )
    parser.add_argument("--datapath", type=str, default=None, help="path to data")
    parser.add_argument(
        "--explainerseed", type=int, default=2345, help="random state for explainer"
    )

    # paths
    parser.add_argument(
        "--outpath", type=str, default="./output/", help="path to output files"
    )
    parser.add_argument(
        "--ckptpath",
        type=str,
        default="./ckpt/",
        help="path to model and generator files",
    )
    parser.add_argument(
        "--plotpath", type=str, default="./plots/", help="path to plotting results"
    )
    parser.add_argument(
        "--logpath", type=str, default="./logs/", help="path to logging output"
    )
    parser.add_argument(
        "--resultfile", type=str, default="results.csv", help="result csv file name"
    )
    parser.add_argument("--logfile", type=str, default=None, help="log file name")

    # run options
    parser.add_argument("--train", action="store_true", help="Run model training")
    parser.add_argument(
        "--traingen", action="store_true", help="Run generator training"
    )
    parser.add_argument(
        "--skipexplain", action="store_true", help="skip explanation generation"
    )
    parser.add_argument(
        "--eval", action="store_true", help="run feature importance evalation"
    )
    parser.add_argument(
        "--cum",
        type=eval,
        default=True,
        help="run feature importance evalation in cumulative setting (only for int k)",
    )
    parser.add_argument(
        "--loglevel",
        type=str,
        default="info",
        choices=["warning", "info", "error", "debug"],
        help="Logging level",
    )
    parser.add_argument(
        "--nondeterministic", action="store_true", help="Non-deterministic pytorch."
    )

    # model args and train lr
    parser.add_argument(
        "--hiddensize", type=int, default=200, help="hidden size for base model"
    )
    parser.add_argument(
        "--batchsize", type=int, default=128, help="batch size for base model"
    )
    parser.add_argument(
        "--dropout", type=float, default=0.5, help="dropout rate for base model"
    )
    parser.add_argument(
        "--numlayers",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="number of layers in an RNN-based base model",
    )
    parser.add_argument(
        "--modeltype",
        type=str,
        default="gru",
        help="model architecture type for base model",
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="learning rate for model training"
    )

    # generator args
    parser.add_argument("--joint", action="store_true", help="use joint generator")
    parser.add_argument(
        "--conditional", action="store_true", help="use conditional generator"
    )

    # dynamask args
    parser.add_argument(
        "--area", type=float, nargs="+", default=None, help="Dynamask Area"
    )
    parser.add_argument(
        "--blurtype",
        type=str,
        choices=["gaussian", "fadema"],
        default=None,
        help="Dynamask blur type",
    )
    parser.add_argument(
        "--deletion", type=bool, default=None, help="Run Dynamask in deletion mode"
    )
    parser.add_argument(
        "--sizereg", type=int, default=None, help="Dynamask size regulator param"
    )
    parser.add_argument(
        "--timereg", type=int, default=None, help="Dynamask time regulator param"
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=["logloss", "ce"],
        default=None,
        help="Dynamask loss type",
    )
    parser.add_argument("--epoch", type=int, default=200, help="Dynamask Epochs")
    parser.add_argument(
        "--lastonly",
        type=str,
        default=None,
        choices=["True", "False"],
        help="Dynamask use last timestep only",
    )

    # WinIT args (and FIT args for samples)
    parser.add_argument(
        "--window", nargs="+", type=int, default=[10], help="WinIT window size"
    )
    parser.add_argument(
        "--winitmetric",
        type=str,
        nargs="+",
        choices=["kl", "js", "pd"],
        default=["pd"],
        help="WinIT metrics for divergence of distributions",
    )
    parser.add_argument(
        "--usedatadist",
        action="store_true",
        help="Use samples from data distribution instead of generator to generate "
        "masked features in WinIT",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=-1,
        help="Number of samples in generating masked features in WinIT",
    )
    parser.add_argument("--top_p", type=float, default=0.2)

    # carryforward_args
    parser.add_argument(
        "--forecastor",
        type=str,
        choices=["linear", "mlp"],
        default="linear",
        help="WinIT metrics for divergence of distributions",
    )

    # eval args
    parser.add_argument(
        "--maskseed",
        type=int,
        default=43814,
        help="Seed for tie breaker on importance scores.",
    )
    parser.add_argument(
        "--mask",
        nargs="+",
        # default=["point"],
        default=["mam"],
        help="Mask strategy",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top X observations to mask per time series",
    )
    parser.add_argument(
        "--toppc",
        type=float,
        default=0.2,
        help="Percentage of top observations to mask in all time series.",
    )
    parser.add_argument(
        "--drop",
        nargs="+",
        type=str,
        default=["local"],
        help="Masking strategy",
    )
    parser.add_argument(
        "--aggregate",
        nargs="+",
        type=str,
        choices=["mean", "max", "absmax"],
        default=["mean"],
        help="Aggregating methods for observations over windows.",
    )
    parser.add_argument(
        "--numensemble",
        type=int,
        default=1,
        help="Number of ensemble models",
    )
    # Add explainer arguments
    parser.add_argument(
        "--use_carryforward",
        type=eval,
        default=True,
        help="Use carry-forward baseline for supported explainers",
    )

    parser.add_argument(
        "--vis",
        type=eval,
        default=False,
        help="Visualize explanations",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run the model on",
    )

    return parser.parse_args()
