from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings(action="ignore")
import itertools
import logging
import pathlib
from datetime import datetime
from typing import Dict, Any, List
import numpy as np
import pandas as pd

from data.dataloader import (
    Mimic,
    SimulatedSwitch,
    SimulatedState,
    SimulatedSpike,
    DeltaXAIDataset,
    VitalCareData,
    Mimic3o,
    Physionet19,
)
from explainer.explainers import BaseExplainer
from explainer.fit import FIT
from explainer.winit import WinIT
from utils.masker import Masker


# FEATURE_MAP = { # VitalCare
#     "PULSE": 0,
#     "RESP": 1,
#     "SBP": 2,
#     "DBP": 3,
#     "TEMP": 4,
#     "SpO2": 5,
#     "GCS": 6,
#     "BILIRUBIN": 7,
#     "LACTATE": 8,
#     "CREATININE": 9,
#     "PLATELET": 10,
#     "APH": 11,
#     "SODIUM": 12,
#     "POTASSIUM": 13,
#     "HEMATOCRIT": 14,
#     "WBC": 15,
#     "HCO3": 16,
#     "CRP": 17,
# }

# FEATURE_MAP = { # MIMIC-III
#     "Height": 0,
#     "Hours": 1,
#     "DBP": 2,
#     "FiO2": 3,
#     "Glucose": 4,
#     "HR": 5,
#     "MBP": 6,
#     "SpO2": 7,
#     "RR": 8,
#     "SBP": 9,
#     "Temp": 10,
#     "Weight": 11,
#     "pH": 12,
#     "Cap. Refill": 13,
#     "GCS-E0": 14,
#     "GCS-E1": 15,
#     "GCS-E2": 16,
#     "GCS-E3": 17,
#     "GCS-M0": 18,
#     "GCS-M1": 19,
#     "GCS-M2": 20,
#     "GCS-M3": 21,
#     "GCS-M4": 22,
#     "GCS-M5": 23,
#     "GCS-T0": 24,
#     "GCS-T1": 25,
#     "GCS-T2": 26,
#     "GCS-T3": 27,
#     "GCS-T4": 28,
#     "GCS-T5": 29,
#     "GCS-T6": 30,
#     "GCS-T7": 31,
#     "GCS-T8": 32,
#     "GCS-T9": 33,
#     "GCS-T10": 34,
#     "GCS-T11": 35,
#     "GCS-T12": 36,
#     "GCS-V0": 37,
#     "GCS-V1": 38,
#     "GCS-V2": 39,
#     "GCS-V3": 40,
#     "GCS-V4": 41
# }

FEATURE_MAP = {
    "Height": 0,
    "Hours": 1,
    "Diastolic Blood Pressure": 2,
    "Fraction Inspired Oxygen": 3,
    "Glucose": 4,
    "Heart Rate": 5,
    "Mean Arterial Pressure": 6,
    "Oxygen Saturation": 7,
    "Respiratory Rate": 8,
    "Systolic Blood Pressure": 9,
    "Temperature": 10,
    "Weight": 11,
    "pH": 12,
    "Capillary Refill Rate": 13,
    "GCS Eye Opening 0": 14,
    "GCS Eye Opening 1": 15,
    "GCS Eye Opening 2": 16,
    "GCS Eye Opening 3": 17,
    "GCS Motor Response 0": 18,
    "GCS Motor Response 1": 19,
    "GCS Motor Response 2": 20,
    "GCS Motor Response 3": 21,
    "GCS Motor Response 4": 22,
    "GCS Motor Response 5": 23,
    "GCS Total 0": 24,
    "GCS Total 1": 25,
    "GCS Total 2": 26,
    "GCS Total 3": 27,
    "GCS Total 4": 28,
    "GCS Total 5": 29,
    "GCS Total 6": 30,
    "GCS Total 7": 31,
    "GCS Total 8": 32,
    "GCS Total 9": 33,
    "GCS Total 10": 34,
    "GCS Total 11": 35,
    "GCS Total 12": 36,
    "GCS Verbal Response 0": 37,
    "GCS Verbal Response 1": 38,
    "GCS Verbal Response 2": 39,
    "GCS Verbal Response 3": 40,
    "GCS Verbal Response 4": 41,
}

# FEATURE_MAP = { # PhysioNet 2019
#     "Gender": 0,
#     "Unit1": 1,
#     "Unit2": 2,
#     "Age": 3,
#     "HospAdmTime": 4,
#     "Hours": 5,
#     "HR": 6,
#     "SpO2": 7,
#     "Temp": 8,
#     "SBP": 9,
#     "MAP": 10,
#     "DBP": 11,
#     "RR": 12,
#     "EtCO2": 13,
#     "BE": 14,
#     "HCO3": 15,
#     "FiO2": 16,
#     "pH": 17,
#     "PaCO2": 18,
#     "SaO2": 19,
#     "AST": 20,
#     "BUN": 21,
#     "AlkPhos": 22,
#     "Ca": 23,
#     "Cl": 24,
#     "Cr": 25,
#     "BiliD": 26,
#     "Glucose": 27,
#     "Lactate": 28,
#     "Mg": 29,
#     "Phos": 30,
#     "K": 31,
#     "BiliT": 32,
#     "TropI": 33,
#     "Hct": 34,
#     "Hgb": 35,
#     "PTT": 36,
#     "WBC": 37,
#     "Fib": 38,
#     "Plt": 39
# }

# FEATURE_NAMES = {
#     "Patient Gender": 0,
#     "Hospital Unit Type 1": 1,
#     "Hospital Unit Type 2": 2,
#     "Patient Age": 3,
#     "Hospital Admission Time": 4,
#     "Hours Since Admission": 5,
#     "Heart Rate": 6,
#     "Oxygen Saturation": 7,
#     "Body Temperature": 8,
#     "Systolic Blood Pressure": 9,
#     "Mean Arterial Pressure": 10,
#     "Diastolic Blood Pressure": 11,
#     "Respiratory Rate": 12,
#     "End-tidal CO2": 13,
#     "Base Excess": 14,
#     "Bicarbonate": 15,
#     "Fraction of Inspired O2": 16,
#     "Blood pH": 17,
#     "Partial Pressure CO2": 18,
#     "Arterial O2 Saturation": 19,
#     "Aspartate Aminotransferase": 20,
#     "Blood Urea Nitrogen": 21,
#     "Alkaline Phosphatase": 22,
#     "Calcium": 23,
#     "Chloride": 24,
#     "Creatinine": 25,
#     "Direct Bilirubin": 26,
#     "Blood Glucose": 27,
#     "Blood Lactate": 28,
#     "Magnesium": 29,
#     "Phosphate": 30,
#     "Potassium": 31,
#     "Total Bilirubin": 32,
#     "Troponin I": 33,
#     "Hematocrit": 34,
#     "Hemoglobin": 35,
#     "Partial Thromboplastin Time": 36,
#     "White Blood Cell Count": 37,
#     "Fibrinogen": 38,
#     "Platelet Count": 39
# }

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

# Mean and standard deviation for MIMIC-III features (for unnormalization)
FEATURE_MEAN = {
    "Height": 169.205709,
    "Hours": 130.768304,
    "Capillary Refill Rate": 0.147333,
    "Diastolic Blood Pressure": 61.089489,
    "Fraction Inspired Oxygen": 0.502612,
    "Glascow Coma Scale Eye Opening": 3.441144,
    "Glascow Coma Scale Motor Response": 5.312734,
    "Glascow Coma Scale Total": 9.706133,
    "Glascow Coma Scale Verbal Response": 3.143159,
    "Glucose": 137.852357,
    "Heart Rate": 85.581663,
    "Mean Arterial Pressure": 79.419124,
    "Oxygen Saturation": 96.740761,
    "Respiratory Rate": 19.819856,
    "Systolic Blood Pressure": 122.518329,
    "Temperature": 36.942249,
    "Weight": 84.240189,
    "pH": 7.143808,
}

FEATURE_STD = {
    "Height": 11.948060,
    "Hours": 196.464241,
    "Capillary Refill Rate": 0.354437,
    "Diastolic Blood Pressure": 14.652923,
    "Fraction Inspired Oxygen": 0.167981,
    "Glascow Coma Scale Eye Opening": 0.918765,
    "Glascow Coma Scale Motor Response": 1.403024,
    "Glascow Coma Scale Total": 3.745524,
    "Glascow Coma Scale Verbal Response": 1.909381,
    "Glucose": 51.831027,
    "Heart Rate": 17.527301,
    "Mean Arterial Pressure": 15.729320,
    "Oxygen Saturation": 4.820498,
    "Respiratory Rate": 6.204572,
    "Systolic Blood Pressure": 22.909507,
    "Temperature": 0.777391,
    "Weight": 24.830271,
    "pH": 0.707209,
}

# Map feature indices to their names for easier lookup
FEATURE_INDEX_TO_NAME = {v: k for k, v in FEATURE_MAP.items()}


class Params:
    def __init__(self, argdict: Dict[str, Any]):
        self.argdict = argdict

        self._all_explainer_dict: Dict[str, List[Dict[str, Any]]] | None = None
        self._generators_to_train: Dict[str, List[Dict[str, Any]]] | None = None

        self._outpath: pathlib.Path | None = None
        self._ckptpath: pathlib.Path | None = None
        self._model_args: Dict[str, Any] | None = None
        self._model_train_args: Dict[str, Any] | None = None

        self._datasets = self._resolve_datasets()
        self._resolve_model_args()
        self._resolve_explainers()
        self._init_logging()

    @property
    def datasets(self) -> DeltaXAIDataset:
        return self._datasets

    @property
    def model_args(self) -> Dict[str, Any]:
        return {} if self._model_args is None else self._model_args

    @property
    def model_train_args(self) -> Dict[str, Any]:
        return {} if self._model_train_args is None else self._model_train_args

    @property
    def all_explainer_dict(self) -> Dict[str, List[Dict[str, Any]]]:
        return {} if self._all_explainer_dict is None else self._all_explainer_dict

    @property
    def generators_to_train(self) -> Dict[str, List[Dict, str, Any]]:
        return {} if self._generators_to_train is None else self._generators_to_train

    @property
    def outpath(self) -> pathlib.Path | None:
        return None if self._outpath is None else self._outpath

    @property
    def ckptpath(self) -> pathlib.Path | None:
        return None if self._ckptpath is None else self._ckptpath

    def _resolve_datasets(self) -> DeltaXAIDataset:
        data = self.argdict["data"]
        testbs = self.argdict["testbs"]
        batch_size = self.argdict["batchsize"]
        data_path = self.argdict["datapath"]
        data_seed = self.argdict["dataseed"]
        cv_to_use = self.argdict["cv"]
        nondeterministic = self.argdict["nondeterministic"]
        kwargs = {
            "batch_size": batch_size,
            "seed": data_seed,
            "cv_to_use": cv_to_use,
            "deterministic": not nondeterministic,
        }
        if data_path is not None:
            kwargs["data_path"] = data_path

        if data == "spike":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            delay = self.argdict["delay"]
            return SimulatedSpike(delay=delay, **kwargs)
        elif data == "mimic":
            kwargs["testbs"] = 1000 if testbs == -1 else testbs
            return Mimic(**kwargs)
        elif data == "switch":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            return SimulatedSwitch(**kwargs)
        elif data == "state":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            return SimulatedState(**kwargs)
        elif data == "vitalcare":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            data_path = self.argdict["datapath"]
            return VitalCareData(self.argdict, **kwargs)
        elif data == "mimic3o":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            return Mimic3o(self.argdict, **kwargs)
        elif data == "physionet19":
            kwargs["testbs"] = 300 if testbs == -1 else testbs
            return Physionet19(self.argdict, **kwargs)

        raise ValueError(f"Unknown data {data}")

    def _resolve_explainers(self) -> None:
        explainers = self.argdict["explainer"]
        nsamples = self.argdict["samples"]
        all_explainer_dict = {}
        generator_dict = {}
        for explainer in explainers:
            if explainer == "dynamask":
                explainer_dict = self._resolve_dynamask_explainer_dict()
                all_explainer_dict[explainer] = [explainer_dict]
            elif explainer == "winit":
                windows = self.argdict["window"]
                winit_metrics = self.argdict["winitmetric"]
                winit_explainer_dict_list = []
                generator_dict_list = []
                for window in windows:
                    explainer_dict_window = {
                        "window_size": window,
                        "joint": self.argdict["joint"],
                        "conditional": self.argdict["conditional"],
                        "usedatadist": self.argdict["usedatadist"],
                        "random_state": self.argdict["explainerseed"],
                    }
                    if nsamples != -1:
                        explainer_dict_window["n_samples"] = nsamples
                    for winit_metric in winit_metrics:
                        explainer_dict = explainer_dict_window.copy()
                        explainer_dict["metric"] = winit_metric
                        winit_explainer_dict_list.append(explainer_dict)

                    generator_dict_list.append(explainer_dict_window)
                all_explainer_dict[explainer] = winit_explainer_dict_list
                generator_dict["winit"] = generator_dict_list
            else:
                explainer_dict = {}
                if explainer in ["fit", "fo", "afo"] and nsamples != -1:
                    explainer_dict["n_samples"] = nsamples
                if explainer == "fit":
                    generator_dict["fit"] = [explainer_dict]
                if "forecast" in explainer or "counterfactual" in explainer:
                    explainer_dict["forecastor"] = self.argdict["forecastor"]
                    generator_dict[explainer] = [explainer_dict]
                all_explainer_dict[explainer] = [explainer_dict]
        self._all_explainer_dict = all_explainer_dict
        self._generators_to_train = generator_dict

    def _resolve_dynamask_explainer_dict(self) -> Dict[str, Any]:
        data = self.argdict["data"]
        area = self.argdict["area"]
        loss = self.argdict["loss"]
        timereg = self.argdict["timereg"]
        sizereg = self.argdict["sizereg"]
        deletion_mode = self.argdict["deletion"]
        blur_type = self.argdict["blurtype"]
        explainer_dict = {"num_epoch": self.argdict["epoch"]}
        if loss is not None:
            explainer_dict["loss"] = loss
        if area is not None:
            explainer_dict["area_list"] = area
        elif data == "mimic":
            explainer_dict["area_list"] = [0.05]
        if timereg is not None:
            explainer_dict["time_reg_factor"] = timereg
        elif data == "mimic":
            explainer_dict["time_reg_factor"] = 0
        if sizereg is not None:
            explainer_dict["size_reg_factor_dilation"] = sizereg
        elif data == "mimic":
            explainer_dict["size_reg_factor_dilation"] = 10000
        if deletion_mode is not None:
            explainer_dict["deletion_mode"] = deletion_mode
        elif data == "mimic":
            explainer_dict["deletion_mode"] = True
        if blur_type is not None:
            explainer_dict["blur_type"] = blur_type
        elif data == "mimic":
            explainer_dict["blur_type"] = "fadema"
        return explainer_dict

    def _resolve_model_args(self) -> None:
        hidden_size = self.argdict["hiddensize"]
        dropout = self.argdict["dropout"]
        num_layers = self.argdict["numlayers"]
        model_type = self.argdict["modeltype"].upper()
        num_ensemble = self.argdict["numensemble"]
        lr = self.argdict["lr"]
        self._model_args = {
            "hidden_size": hidden_size,
            "dropout": dropout,
            "num_layers": num_layers,
            "model_type": model_type,
            "num_ensemble": num_ensemble,
        }

        if lr is None:
            if isinstance(self._datasets, Mimic):
                if model_type == "MTAND":
                    lr = 1e-4
                elif model_type in ["SEFT", "GRU"]:
                    lr = 1e-3
            else:
                lr = 1e-3

        if isinstance(self._datasets, Mimic):
            if model_type == "GRU":
                num_epochs = 100
            elif model_type == "CONV":
                num_epochs = 10
            elif model_type == "LSTM":
                num_epochs = 30
            elif model_type in ["MTAND", "SEFT"]:
                num_epochs = 300
        else:
            num_epochs = 30
        self._model_train_args = {"num_epochs": num_epochs, "lr": lr}

        base_out_path = pathlib.Path(self.argdict["outpath"])
        base_ckpt_path = pathlib.Path(self.argdict["ckptpath"])
        self._outpath = base_out_path
        self._ckptpath = base_ckpt_path

    def _init_logging(self) -> logging.Logger:
        format = "%(asctime)s %(levelname)8s %(name)25s: %(message)s"
        log_formatter = logging.Formatter(format)

        if self.argdict["logfile"] is None:
            time_str = datetime.now().strftime("%Y%m%d-%H%M")
            log_file_name = f"log_{time_str}.log"
        else:
            log_file_name = self.argdict["logfile"]

        log_path = pathlib.Path(self.argdict["outpath"])
        log_path.mkdir(parents=True, exist_ok=True)
        log_file_name = log_path / log_file_name
        logging.basicConfig(
            format=format, level=logging.getLevelName(self.argdict["loglevel"].upper())
        )

        root_logger = logging.getLogger()
        file_handler = logging.FileHandler(str(log_file_name))
        file_handler.setFormatter(log_formatter)
        root_logger.addHandler(file_handler)
        return root_logger

    def _resolve_path(self, base_path: pathlib.Path, model_type: str, num_layers: int):
        if model_type == "GRU":
            return base_path / f"gru{num_layers}layer"
        elif model_type == "LSTM":
            return base_path / "lstm"
        elif model_type == "CONV":
            return base_path / "conv"
        else:
            return base_path / f"{model_type}"

    def get_maskers(self, explainer: BaseExplainer) -> List[Masker]:
        maskers = []
        seed = self.argdict["maskseed"]
        absolutize = not isinstance(explainer, (WinIT, FIT))
        num_last_timesteps = self.argdict["num_last_timesteps"]

        for drop, aggregate_method in itertools.product(
            self.argdict["drop"], self.argdict["aggregate"]
        ):
            if drop == "bal":
                mask_methods = ["std"]
                top = self.argdict["top"]
                balanced = True
            elif drop == "local":
                mask_methods = self.argdict["mask"]
                top = self.argdict["top"]
                balanced = False
            else:
                mask_methods = self.argdict["mask"]
                top = self.argdict["toppc"]
                balanced = False

            for mask_method in mask_methods:
                maskers.append(
                    Masker(
                        mask_method,
                        top,
                        balanced,
                        seed,
                        absolutize,
                        aggregate_method,
                        num_last_timesteps=num_last_timesteps,
                    )
                )
        return maskers


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="spike", help="Dataset")
    parser.add_argument(
        "--delay",
        type=int,
        default=0,
        choices=[0, 1, 2, 3, 4],
        help="Simulation Spike Delay amount",
    )
    parser.add_argument(
        "--explainer", nargs="+", type=str, default=["winit"], help="Explainer model"
    )
    parser.add_argument(
        "--cv", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="CV to run"
    )
    parser.add_argument("--testbs", type=int, default=-1, help="test batch size")
    parser.add_argument(
        "--dataseed", type=int, default=1234, help="random state for data split"
    )
    parser.add_argument("--datapath", type=str, default=None, help="path to data")
    parser.add_argument(
        "--explainerseed", type=int, default=2345, help="random state for explainer"
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to run the model on"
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
        "--resultfile", type=str, default="results.csv", help="result csv file name"
    )
    parser.add_argument("--logfile", type=str, default="log.txt", help="log file name")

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
        "--drop", type=str, nargs="+", default=["local"], help="drop features"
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
        help="Use samples from data distribution instead of generator to generate masked features in WinIT",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=-1,
        help="Number of samples in generating masked features in WinIT",
    )
    parser.add_argument(
        "--top_p", type=float, default=0.2, help="Top p for masked features in WinIT"
    )

    # DeltaSHAP args
    parser.add_argument(
        "--deltashap_n_samples",
        type=int,
        default=25,
        help="Number of samples for DeltaSHAP",
    )
    parser.add_argument(
        "--deltashap_normalize",
        type=eval,
        default=True,
        help="Normalize DeltaSHAP scores",
    )
    parser.add_argument(
        "--deltashap_baseline",
        type=str,
        default="carryforward",
        choices=["carryforward", "zero"],
        help="Baseline for DeltaSHAP",
    )

    # eval args
    parser.add_argument(
        "--maskseed",
        type=int,
        default=43814,
        help="Seed for tie breaker on importance scores.",
    )
    parser.add_argument(
        "--mask", type=str, nargs="+", default=["point"], help="Mask strategy"
    )
    parser.add_argument(
        "--top", type=int, default=25, help="Percents to mask per time series"
    )
    parser.add_argument(
        "--num_last_timesteps",
        type=int,
        default=1,
        help="Number of last timesteps to mask",
    )
    parser.add_argument(
        "--aggregate",
        type=str,
        nargs="+",
        default=["mean"],
        choices=["mean", "max", "absmax"],
        help="Aggregating methods for observations over windows.",
    )
    parser.add_argument(
        "--numensemble", type=int, default=1, help="Number of ensemble models"
    )

    parser.add_argument(
        "--vis", type=eval, default=False, help="Visualize explanations"
    )
    parser.add_argument(
        "--vis_dir", type=str, default="plots", help="Visualize explanations"
    )
    parser.add_argument(
        "--num_vis", type=int, default=10, help="Number of samples to visualize"
    )
    return parser.parse_args()
