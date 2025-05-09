from __future__ import annotations

import logging
import pathlib
import time
from datetime import datetime
import warnings
warnings.filterwarnings(action="ignore")
from typing import Any, Dict, List
from tqdm import tqdm

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn import metrics
import torch
torch.set_printoptions(linewidth=250)
torch.cuda.reset_peak_memory_stats("cuda")
from torch.utils.data import DataLoader

from data.dataloader import (
    DeltaXAIDataset,
    SimulatedData,
    SimulatedSpike,
    SimulatedSwitch,
    SimulatedState,
    Mimic,
    Mimic3o,
    Physionet19
)
from explainer.base import BaseExplainer, ExplainerConfig, BaselineType
from explainer.fit import FIT
from explainer.winit import WinIT
from explainer.timex import TimeX
from explainer.timexpp import TimeXPP
from models.generator import GeneratorTrainingResults
from modeltrainer import ModelTrainerWithCv
from utils.masker import Masker
from utils.plot import BoxPlotter, visualize_per_sample_attribution, visualize_temporal_evolution
from utils.utils import aggregate_scores, append_df_to_csv, set_seed
from conf.config import get_args, FEATURE_MAP

from txai.models.bc_model import AblationParameters, transformer_default_args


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
        data_path = self.argdict["datapath"]
        data_seed = self.argdict["dataseed"]
        cv_to_use = self.argdict["cv"]
        kwargs = {
            "batch_size": testbs,
            "seed": data_seed,
            "cv_to_use": cv_to_use,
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
                if explainer in ["FIT", "FO", "AFO"] and nsamples != -1:
                    explainer_dict["n_samples"] = nsamples
                if explainer == "FIT":
                    generator_dict["FIT"] = [explainer_dict]
                if explainer in ["TimeX", "TimeXPP"] :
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
        model_type = self.argdict["modeltype"].upper()
        hidden_size = 200
        dropout = 0.5
        num_layers = 1
        num_ensemble = 1
        lr = 1e-3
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
        logging.basicConfig(format=format, level="INFO")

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
        absolutize = not isinstance(explainer, (WinIT, FIT, TimeX, TimeXPP))
        substitution = self.argdict["substitution"]
        top = self.argdict["top"]
        maskers.append(
            Masker(
                top,
                absolutize,
                substitution,
            )
        )
        return maskers


class ExplanationRunner:
    """
    Our main class for training the model, training the generator, running explanations and
    evaluating explanations for various datasets.
    """

    def __init__(
        self,
        args,
        dataset: DeltaXAIDataset,
        device,
        out_path: pathlib.Path,
        ckpt_path: pathlib.Path,
    ):
        """
        Constructor

        Args:
            dataset:
                The dataset wished to be run.
            device:
                The torch device.
            out_path:
                The path of the files containing the results of the explainer.
            ckpt_path:
                The path of the files containing the model and the generator checkpoints.
        """
        self.args = args
        self.dataset = dataset
        self.device = device
        self.out_path = out_path
        self.ckpt_path = ckpt_path

        self.model_trainers: ModelTrainerWithCv | None = None
        self.explainers: Dict[int, BaseExplainer] | None = None
        self.importances: Dict[int, np.ndarray] | None = None
        self.elapsed_times: Dict[int, float] | None = None

        self.log = logging.getLogger(ExplanationRunner.__name__)

    def init_model(
        self,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        model_type: str = "GRU",
        verbose_eval: int = 10,
        early_stopping: bool = True,
        num_ensemble: int = 10,
        multi_gpu: bool = True,
    ) -> None:
        """
        Initialize the base models.

        Args:
            hidden_size:
                The hidden size of the models
            dropout:
                The dropout rate of the models.
            num_layers:
                The number of layers of the models for GRU or LSTM.
            model_type:
                The model type of the models. GRU, LSTM or CONV.
            verbose_eval:
               Training metrics is logged at every given verbose_eval epoch.
            early_stopping:
               Whether apply early stopping or not.
            num_ensemble:
               Number of ensemble models to train.
            multi_gpu:
               Whether to use multiple GPUs for the model.
        """
        self.model_trainers = ModelTrainerWithCv(
            self.args,
            self.dataset,
            self.ckpt_path,
            hidden_size,
            dropout,
            num_layers,
            model_type,
            self.device,
            verbose_eval,
            early_stopping,
            num_ensemble,
            multi_gpu=multi_gpu,
        )

    def train_model(
        self,
        num_epochs: int,
        lr: float = 0.001,
        weight_decay: float = 0.001,
        use_all_times: bool = True,
    ) -> None:
        """
        Train the base models and log the test results.

        Args:
            num_epochs:
                The number of epochs to train the models.
            lr:
                The learning rate.
            weight_decay:
                The weight decay.
            use_all_times:
                Whether we use all timesteps or only the last timesteps to train the models.
        """
        if self.model_trainers is None:
            raise RuntimeError("Initialize the model first.")
        self.model_trainers.train_models(
            num_epochs, lr, weight_decay, use_all_times=use_all_times
        )
        self.model_trainers.load_model()
        self._get_test_results(use_all_times)

    def load_model(self, use_all_times: bool = True) -> None:
        """
        Load the base models and log the test results.

        Args:
            use_all_times:
                Whether we use all timesteps or only the last timesteps to train the models.
        """
        if self.model_trainers is None:
            raise RuntimeError("Initialize the model first.")
        self.model_trainers.load_model()
        self._get_test_results(use_all_times)

    def _get_test_results(self, use_all_times: bool) -> None:
        test_results = self.model_trainers.get_test_results(use_all_times)
        test_accs = [round(v.accuracy, 6) for v in test_results.values()]
        test_aucs = [round(v.auc, 6) for v in test_results.values()]
        test_auprcs = [round(v.auprc, 6) for v in test_results.values()]
        test_f1s = [round(v.f1, 6) for v in test_results.values()]
        self.log.info(
            f"Average Accuracy = {np.mean(test_accs):.4f}\u00b1{np.std(test_accs):.4f}"
        )
        self.log.info(f"Model Accuracy on Tests = {test_accs}.")
        self.log.info(
            f"Average AUROC = {np.mean(test_aucs):.4f}\u00b1{np.std(test_aucs):.4f}"
        )
        self.log.info(f"Model AUROC on Tests = {test_aucs}.")
        self.log.info(
            f"Average AUPRC = {np.mean(test_auprcs):.4f}\u00b1{np.std(test_auprcs):.4f}"
        )
        self.log.info(f"Model AUPRC on Tests = {test_auprcs}.")
        self.log.info(
            f"Average F1 = {np.mean(test_f1s):.4f}\u00b1{np.std(test_f1s):.4f}"
        )
        self.log.info(f"Model F1 on Tests = {test_f1s}.")

    def _get_optimal_cutoff(self, use_all_times: bool, split, metric) -> None:
        optimal_cutoff_dict = self.model_trainers.get_optimal_cutoff(
            use_all_times, split, metric
        )
        for cv, cutoff in optimal_cutoff_dict.items():
            self.log.info(f"Optimal cutoff for CV {cv} = {cutoff:.4f}")
        return optimal_cutoff_dict

    def run_inference(
        self,
        dataloader: DataLoader,
    ) -> Dict[int, np.ndarray]:
        """
        Run inference using a dataloader.

        Args:
            dataloader: DataLoader containing the data

        Returns:
            Dictionary of CV to numpy arrays of predictions
        """
        return self.model_trainers.run_inference(dataloader)

    def clean_up(self, clean_importance=True, clean_explainer=True, clean_model=False):
        """
        Clean up.

        Args:
            clean_importance:
                indicate whether we clean the importance stored.
            clean_explainer:
                indicate whether we clean the explainer stored.
            clean_model:
                indicate whether we clean the model stored.
        """
        if clean_model and self.model_trainers is not None:
            del self.model_trainers
            self.model_trainers = None
        if clean_explainer and self.explainers is not None:
            del self.explainers
            self.explainers = None
        if clean_importance and self.importances is not None:
            del self.importances
            self.importances = None
        torch.cuda.empty_cache()

    def get_explainers(
        self,
        args,
        explainer_name: str,
        explainer_dict: Dict[str, Any],
    ) -> None:
        """Initialize explainers for each CV fold

        Args:
            args: General arguments
            explainer_name: Name of the explainer to use
            explainer_dict: Additional arguments for the explainer
        """
        config = ExplainerConfig(
            device=self.device,
            baseline_type=BaselineType.TIME_DELTA,
            window_size=args["window_size"],
            time_difference=args["time_difference"],
            additional_args=explainer_dict,
        )
        self.explainers = {}

        # Dynamically import the explainer class
        try:
            module_name = f"explainer.{explainer_name.lower()}"
            module = __import__(module_name, fromlist=[explainer_name])
            ExplainerClass = getattr(module, explainer_name)
        except (ImportError, AttributeError) as e:
            raise ValueError(f"Explainer '{explainer_name}' not found: {e}")

        for cv in self.dataset.cv_to_use():
            if explainer_name == "AFO":
                explainer = ExplainerClass(config, self.dataset.train_loaders[cv])
            elif explainer_name == "FIT":
                explainer_dict.update(
                    {
                        "feature_size": self.dataset.feature_size,
                        "data_name": self.dataset.get_name(),
                        "path": self._get_generator_path(cv),
                    }
                )

                explainer = ExplainerClass(
                    config,
                    device=config.device,
                    feature_size=config.additional_args["feature_size"],
                    data_name=config.additional_args["data_name"],
                    path=self._get_generator_path(cv),
                    counterfactual_strategy="generator",
                )
            elif explainer_name == "WinIT":
                explainer = ExplainerClass(
                    config,
                    num_features=self.dataset.feature_size,
                    data_name=self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=None,
                    window_size=(
                        args.window_size if hasattr(args, "window_size") else 10
                    ),
                    num_samples=args.num_samples if hasattr(args, "num_samples") else 3,
                    conditional=(
                        args.conditional if hasattr(args, "conditional") else False
                    ),
                    joint=args.joint if hasattr(args, "joint") else False,
                    metric=args.metric if hasattr(args, "metric") else "pd",
                    random_state=(
                        args.random_state if hasattr(args, "random_state") else None
                    ),
                    counterfactual_strategy="generator",
                    args=args,
                )
            elif explainer_name == "DeltaSHAP":
                if args["deltashap_baseline"] == "carryforward":
                    config.baseline_type = BaselineType.CARRY_FORWARD
                elif args["deltashap_baseline"] == "time_delta":
                    config.baseline_type = BaselineType.TIME_DELTA
                elif args["deltashap_baseline"] == "zero":
                    config.baseline_type = BaselineType.ZERO
                config.n_samples = args["deltashap_n_samples"]
                config.additional_args["normalize"] = args["deltashap_normalize"]

                explainer = ExplainerClass(
                    config, self.model_trainers.model_trainers[cv].model
                )
            elif explainer_name == "GT":
                config.top = args["top"]
                explainer = ExplainerClass(config)
            elif explainer_name in ['TimeX', 'TimeXPP']:
                default_transformer_args = transformer_default_args
                default_abl_params = AblationParameters(archtype=args['archtype'])
                loss_weight_dict = {
                    "gsat": args['gsat_weight'],
                    "connect": args['connect_weight'],
                }
                explainer = ExplainerClass(
                    config=config,
                    device=config.device,
                    pret_ckpt_path=args['pret_ckpt_path'],
                    ckpt_save_path=args['ckpt_save_path'],
                    d_inp=self.dataset.train_mu.shape[-1],
                    max_len=self.dataset.train_mu.shape[0],
                    n_classes=1,
                    n_prototypes=args['n_prototypes'],
                    gsat_r=args['gsat_r'],
                    transformer_args=default_transformer_args,
                    ablation_parameters=default_abl_params,
                    loss_weight_dict=loss_weight_dict,
                    archtype=args['archtype'],
                    mu=self.dataset.train_mu,
                    std=self.dataset.train_std,
                )
            else:
                explainer = ExplainerClass(config)

            self.explainers[cv] = explainer

    def train_generators(
        self, num_epochs: int
    ) -> Dict[int, GeneratorTrainingResults] | None:
        """
        Train the generator if applicable. Test the generator and save the generator
        training results.

        Args:
            num_epochs:
                Train the generator for number of epochs.

        Returns:
            The generator training results. None if the explainer has no generator to train.
        """
        if self.explainers is None:
            raise RuntimeError(
                "explainer is not initialized. Call get_explainer to initialize."
            )
        results = {}
        generator_array_path = self._get_generator_array_path()
        generator_array_path.mkdir(parents=True, exist_ok=True)
        for cv in self.dataset.cv_to_use():
            self.log.info(f"Training generator for cv={cv}")
            gen_result = self.explainers[cv].train_generators(
                self.dataset.train_loaders,
                self.dataset.valid_loaders,
                num_epochs,
            )
            self.explainers[cv].test_generators(self.dataset.test_loader)
            if gen_result is not None:
                results[cv] = gen_result
                np.save(
                    generator_array_path / f"{gen_result.name}_train_loss_cv_{cv}.npy",
                    gen_result.train_loss_trends,
                )
                np.save(
                    generator_array_path / f"{gen_result.name}_valid_loss_cv_{cv}.npy",
                    gen_result.valid_loss_trends,
                )
                np.save(
                    generator_array_path / f"{gen_result.name}_best_epoch_cv_{cv}.npy",
                    gen_result.best_epochs,
                )
        if len(results) > 0:
            return results
        return None

    def load_generators(self):
        """
        Load the generator and print the test results.
        """
        if self.explainers is None:
            raise RuntimeError(
                "explainer is not initialized. Call get_explainer to initialize."
            )

        for cv in self.dataset.cv_to_use():
            self.explainers[cv].load_generators()
            # self.explainers[cv].test_generators(self.dataset.test_loader)

    def _get_generator_path(self, cv: int) -> pathlib.Path:
        return pathlib.Path(self.ckpt_path).parent / self.dataset.get_name() / str(cv)

    def set_model_for_explainer(self, set_eval: bool = True):
        """
        Set the base model for the explainer.

        Args:
            set_eval:
                Set the model to eval mode. If False, leave the model as is.
        """
        if self.explainers is None:
            raise RuntimeError(
                "explainer is not initialized. Call get_explainer to initialize."
            )

        for cv in self.dataset.cv_to_use():
            # Get the model, unwrapping from DataParallel and PredictWrapper if needed
            model = self.model_trainers.model_trainers[cv].model
            self.explainers[cv].set_model(model, set_eval=set_eval)

    def run_attributes(self) -> None:
        """
        Run attribution method for the explainer on the test set.
        """
        if self.explainers is None:
            raise RuntimeError(
                "explainer is not initialized. Call get_explainer to initialize."
            )

        self.importances, self.elapsed_times = self._run_attributes_recursive(
            self.dataset.test_loader
        )

    # # TODO: remove below
    # def run_attributes(self) -> None:
    #     """
    #     Run attribution method for the explainer on the test set.
    #     """
    #     if self.explainers is None:
    #         raise RuntimeError(
    #             "explainer is not initialized. Call get_explainer to initialize."
    #         )

    #     # import pdb; pdb.set_trace()

    #     # Create a new test loader with batch size 1
    #     original_test_dataset = self.dataset.test_loader.dataset
    #     single_batch_loader = torch.utils.data.DataLoader(
    #         original_test_dataset,
    #         batch_size=1,
    #         shuffle=False,  # Maintain original order
    #         num_workers=self.dataset.test_loader.num_workers,
    #         pin_memory=getattr(self.dataset.test_loader, 'pin_memory', False)
    #     )

    #     self.importances, self.elapsed_times = self._run_attributes_recursive(
    #         single_batch_loader
    #     )

    def _run_attributes_recursive(
        self, dataloader: DataLoader
    ) -> Dict[int, np.ndarray]:
        """
        A convenient method to run attributes when we adjust the batch size if cuda is out of
        memory

        Args:
            dataloader:
                The data loader for the input for attributes

        Returns:
            A dictionary of CV to the attribution.
        """
        try:
            return self._run_attributes(dataloader)
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                # reduce batch size
                new_batch_size = dataloader.batch_size // 2
                if 0 < new_batch_size < dataloader.batch_size:
                    self.log.warning(
                        f"CUDA out of memory! Reducing batch size from "
                        f"{dataloader.batch_size} to {new_batch_size}"
                    )
                    new_loader = DataLoader(dataloader.dataset, new_batch_size)
                    # self.test_loader.batch_size = new_batch_size
                    return self._run_attributes_recursive(new_loader)
            raise e

    def _run_attributes(self, dataloader: DataLoader) -> Dict[int, np.ndarray]:
        """
        Run feature attribution.

        Args:
            dataloader:
                The data loader for the input for attributes

        Returns:
            A dictionary of CV to the attribution and elapsed times.
        """
        all_importance_scores = {}
        elapsed_times = {}  # New dictionary to store elapsed times

        for cv in self.dataset.cv_to_use():
            importance_scores = []
            total_time = 0
            num_batches = 0

            for i, batch in tqdm(enumerate(dataloader)):
                batch = [x.to(self.device) for x in batch]
                start_time = time.time()

                score = self.explainers[cv].attribute(batch)

                end_time = time.time()
                total_time += end_time - start_time
                num_batches += 1

                importance_scores.append(score)
            importance_scores = np.concatenate(importance_scores, 0)
            all_importance_scores[cv] = importance_scores
            elapsed_times[cv] = total_time / num_batches

            self.log.info(
                f"CV {cv}: Average attribution time per batch: {elapsed_times[cv]:.4f} seconds"
            )

        return all_importance_scores, elapsed_times

    def evaluate_simulated_importance(self, aggregate_methods) -> pd.DataFrame:
        if not isinstance(self.dataset, SimulatedData):
            raise ValueError(
                "non simulated dataset does not have simulated importances."
            )

        if self.importances is None:
            raise ValueError(
                "No importances is loaded. Call load_importance or run_attribute first."
            )

        ground_truth_importance = self.dataset.load_ground_truth_importance()
        absolutize = not isinstance(next(iter(self.explainers.values())), (FIT, WinIT))
        df = self._evaluate_importance_with_gt(ground_truth_importance, absolutize, aggregate_methods)
        self._plot_boxes(num_to_plot=20, aggregate_methods=aggregate_methods)
        return df

    def evaluate_performance_drop(
        self,
        maskers: List[Masker],
    ) -> pd.DataFrame:
        testset = list(self.dataset.test_loader.dataset)
        x_test, mask_test, pid_test, interval_test = (
            torch.stack([x[0] for x in testset]).cpu().numpy(),
            torch.stack([x[1] for x in testset]).cpu().numpy(),
            torch.stack([x[2] for x in testset]).cpu().numpy(),
            torch.stack([x[3] for x in testset]).cpu().numpy(),
        )

        # Get original predictions once
        orig_preds = self.run_inference(self.dataset.test_loader)
        orig_pred = orig_preds.flatten()

        dfs = {}
        self.masked_data = {}
        for masker in maskers:
            self.log.info(f"Beginning performance drop for mask={masker.get_name()} in cumulative setting")
            total = masker.top

            batch_size = self.dataset.test_loader.batch_size
            drop_datasets = []
            preserve_datasets = []
            macro_drop_datasets = []
            macro_preserve_datasets = []

            last_masked_data_drop = None
            last_masked_data_preserve = None
            for i in range(total):
                masker.top = i + 1
                masker.select_top = True

                drop_xs, drop_masks, drop_importance = masker.mask(x_test, mask_test, self.importances)
                drop_masked_testset = [(torch.from_numpy(drop_xs[0][i]), torch.from_numpy(drop_masks[0][i])) + item[2:] for i, item in enumerate(testset)]
                drop_datasets.append(drop_masked_testset)
                
                macro_drop_xs, macro_drop_masks, macro_drop_importance = masker.macro_mask(x_test, mask_test, self.importances, pid_test, interval_test)
                macro_drop_masked_testset = [(torch.from_numpy(macro_drop_xs[0][i]), torch.from_numpy(macro_drop_masks[0][i])) + item[2:] for i, item in enumerate(testset)]
                macro_drop_datasets.append(macro_drop_masked_testset)

                if i == total - 1:
                    last_masked_data_drop = {"new_xs": drop_xs, "new_masks": drop_masks, "importance_masks": drop_importance}
                    last_masked_data_macro_drop = {"new_xs": macro_drop_xs, "new_masks": macro_drop_masks, "importance_masks": macro_drop_importance}

                masker.select_top = False

                preserve_xs, preserve_masks, preserve_importance = masker.mask(x_test, mask_test, self.importances)
                preserve_masked_testset = [(torch.from_numpy(preserve_xs[0][i]), torch.from_numpy(preserve_masks[0][i])) + item[2:] for i, item in enumerate(testset)]
                preserve_datasets.append(preserve_masked_testset)

                macro_preserve_xs, macro_preserve_masks, macro_preserve_importance = masker.macro_mask(x_test, mask_test, self.importances, pid_test, interval_test)
                macro_preserve_masked_testset = [(torch.from_numpy(macro_preserve_xs[0][i]), torch.from_numpy(macro_preserve_masks[0][i])) + item[2:] for i, item in enumerate(testset)]
                macro_preserve_datasets.append(macro_preserve_masked_testset)

                if i == total - 1:
                    last_masked_data_preserve = {"new_xs": preserve_xs, "new_masks": preserve_masks, "importance_masks": preserve_importance}
                    last_masked_data_macro_preserve = {"new_xs": macro_preserve_xs, "new_masks": macro_preserve_masks, "importance_masks": macro_preserve_importance}

            drop_preds = []
            preserve_preds = []
            macro_drop_preds = []
            macro_preserve_preds = []

            for i in range(total):
                drop_loader = DataLoader(drop_datasets[i], batch_size=batch_size, shuffle=False)
                preserve_loader = DataLoader(preserve_datasets[i], batch_size=batch_size, shuffle=False)
                macro_drop_loader = DataLoader(macro_drop_datasets[i], batch_size=batch_size, shuffle=False)
                macro_preserve_loader = DataLoader(macro_preserve_datasets[i], batch_size=batch_size, shuffle=False)

                drop_pred = self.run_inference(drop_loader)
                preserve_pred = self.run_inference(preserve_loader)
                macro_drop_pred = self.run_inference(macro_drop_loader)
                macro_preserve_pred = self.run_inference(macro_preserve_loader)

                drop_preds.append(drop_pred)
                preserve_preds.append(preserve_pred)
                macro_drop_preds.append(macro_drop_pred)
                macro_preserve_preds.append(macro_preserve_pred)

            if last_masked_data_drop:
                last_masked_data_drop["new_preds"] = drop_preds[-1]
            if last_masked_data_preserve:
                last_masked_data_preserve["new_preds"] = preserve_preds[-1]

            self.masked_data[masker.get_name()] = {"drop": last_masked_data_drop, "preserve": last_masked_data_preserve, "macro_drop": last_masked_data_macro_drop, "macro_preserve": last_masked_data_macro_preserve}

            df = pd.DataFrame()
            for cv in self.dataset.cv_to_use():
                pred_diff_list = []
                pred_preserve_list = []

                pred_macro_drop_list = []
                pred_macro_preserve_list = []

                per_instance_pred_diff_list= []
                per_instance_pred_preserve_list= []

                prev_drop_pred = orig_pred
                prev_preserve_pred = orig_pred
                prev_macro_drop_pred = orig_pred
                prev_macro_preserve_pred = orig_pred

                for i in range(total):
                    drop_pred = drop_preds[i].flatten()
                    avg_pred_diff = np.abs(prev_drop_pred - drop_pred).mean().item()
                    
                    pred_diff_list.append(avg_pred_diff)
                    per_instance_pred_diff_list.append(np.abs(prev_drop_pred - drop_pred))
                    prev_drop_pred = drop_pred

                    preserve_pred = preserve_preds[i].flatten()
                    avg_pred_preserve = np.abs(prev_preserve_pred - preserve_pred).mean().item()

                    pred_preserve_list.append(avg_pred_preserve)
                    per_instance_pred_preserve_list.append(np.abs(prev_preserve_pred - preserve_pred))
                    prev_preserve_pred = preserve_pred

                    macro_drop_pred = macro_drop_preds[i].flatten()
                    avg_macro_pred_diff = np.abs(prev_macro_drop_pred - macro_drop_pred).mean().item()
                    pred_macro_drop_list.append(avg_macro_pred_diff)
                    prev_macro_drop_pred = macro_drop_pred

                    macro_preserve_pred = macro_preserve_preds[i].flatten()
                    avg_macro_pred_preserve = np.abs(prev_macro_preserve_pred - macro_preserve_pred).mean().item()
                    pred_macro_preserve_list.append(avg_macro_pred_preserve)
                    prev_macro_preserve_pred = macro_preserve_pred

                cum_pred_diff_list = np.cumsum(pred_diff_list)
                cum_pred_preserve_list = np.cumsum(pred_preserve_list)
                cum_pred_macro_drop_list = np.cumsum(pred_macro_drop_list)
                cum_pred_macro_preserve_list = np.cumsum(pred_macro_preserve_list)

                area_pred_diff = np.trapz(cum_pred_diff_list) / total
                area_pred_preserve = np.trapz(cum_pred_preserve_list) / total
                area_pred_macro_drop = np.trapz(cum_pred_macro_drop_list) / total
                area_pred_macro_preserve = np.trapz(cum_pred_macro_preserve_list) / total

                importances = self.importances[cv]
                batch_size = importances.shape[0]
                flattened_importances = importances.reshape(batch_size, -1)
                top_indices = np.argsort(-flattened_importances, axis=1)[:, :total]
                bottom_indices = np.argsort(flattened_importances, axis=1)[:, :total]
                top_values = np.zeros((total, batch_size))
                bottom_values = np.zeros((total, batch_size))
                for i in range(batch_size):
                    top_values[:, i] = flattened_importances[i, top_indices[i]]
                    bottom_values[:, i] = flattened_importances[i, bottom_indices[i]]
                
                cc_drop = np.corrcoef(top_values, per_instance_pred_diff_list)[0, 1] # correlation coefficient between top importances and pred diffs
                cc_preserve = np.corrcoef(bottom_values, per_instance_pred_preserve_list)[0, 1] # correlation coefficient between bottom importances and pred diffs
                avg_mask_count = (masker.all_masked_count[cv].sum() / len(x_test)).item()

                df[cv] = pd.Series(
                    {
                        "Prediction Difference": cum_pred_diff_list[-1],
                        "Area Under Prediction Difference": area_pred_diff,
                        "Prediction Preservation": cum_pred_preserve_list[-1],
                        "Area Under Prediction Preservation": area_pred_preserve,
                        "Macro Prediction Difference": cum_pred_macro_drop_list[-1],
                        "Area Under Macro Prediction Difference": area_pred_macro_drop,
                        "Macro Prediction Preservation": cum_pred_macro_preserve_list[-1],
                        "Area Under Macro Prediction Preservation": area_pred_macro_preserve,
                        "Correlation Coefficient in Top Importances": cc_drop,
                        "Correlation Coefficient in Bottom Importances": cc_preserve,
                        "Avg. Mask Count": avg_mask_count,
                    }
                )

            df = df.transpose()
            dfs[masker.get_name()] = df

        if dfs:
            combined_df = pd.concat(dfs, axis=0)
            combined_df.index.name = "mask method"
            return combined_df
        else:
            return pd.DataFrame()

    def _plot_boxes(
        self,
        num_to_plot,
        aggregate_methods: List[str],
        x_other: List[Dict[int, torch.Tensor]] | None = None,
        mask_other: List[Dict[int, torch.Tensor]] | None = None,
        importance_mask_other: List[Dict[int, torch.Tensor]] | None = None,
        mask_name: str = "",
    ) -> None:
        """
        Plot comprehensive visualization including original/masked inputs, masks, and importances.
        """
        explainer_name = self.get_explainer_name()
        plotter = BoxPlotter(self.dataset, self.out_path, num_to_plot, explainer_name)

        if self.importances is not None and x_other is not None:
            for aggregate_method in aggregate_methods:
                testset = list(self.dataset.test_loader.dataset)
                x_test = torch.stack([x[0] for x in testset]).cpu().numpy()
                mask_test = torch.stack([x[1] for x in testset]).cpu().numpy()
                y_test = torch.stack([x[-1] for x in testset]).cpu().numpy()

                # Get original predictions
                orig_preds = self.run_inference(self.dataset.test_loader)

                # Create masked testset for inference
                masked_testset = [
                    (x_other[0][i], mask_other[0][i]) + item[2:]
                    for i, item in enumerate(testset)
                ]
                batch_size = self.dataset.test_loader.batch_size
                masked_test_loader = DataLoader(
                    masked_testset, batch_size=batch_size, shuffle=False
                )

                new_preds = self.run_inference(masked_test_loader)

                plotter.plot_combined_visualization(
                    self.importances,
                    aggregate_method,
                    x_test,
                    mask_test,
                    {k: v.cpu().numpy() for k, v in x_other[0].items()},
                    {k: v.cpu().numpy() for k, v in mask_other[0].items()},
                    {k: v.cpu().numpy() for k, v in importance_mask_other[0].items()},
                    orig_preds,
                    new_preds,
                    y_test,
                    mask_name,
                )

    def _evaluate_importance_with_gt(
        self,
        ground_truth_importance: np.ndarray,
        absolutize: bool,
        aggregate_methods: List[str],
    ):
        ground_truth_importance = ground_truth_importance[:, :, 1:].reshape(
            len(ground_truth_importance), -1
        )
        dfs = {}
        for aggregate_method in aggregate_methods:
            df = pd.DataFrame()
            for cv, importance_unaggregated in self.importances.items():
                importance_scores = aggregate_scores(
                    importance_unaggregated, aggregate_method
                )
                importance_scores = importance_scores[:, :, 1:].reshape(
                    len(importance_scores), -1
                )

                # compute mean ranks
                ranks = rankdata(-importance_scores, axis=1)
                ranks_min = rankdata(-importance_scores, axis=1, method="min")
                gt_positions = np.where(ground_truth_importance)
                gt_ranks = ranks[gt_positions]
                gt_ranks_min = ranks_min[gt_positions]
                mean_rank = np.mean(gt_ranks)
                mean_rank_min = np.mean(gt_ranks_min)

                gt_score = ground_truth_importance.flatten()
                explainer_score = importance_scores.flatten()

                if absolutize:
                    explainer_score = np.abs(explainer_score)

                if np.any(np.isnan(explainer_score)):
                    self.log.warning("NaNs appear in explainer scores!")

                explainer_score = np.nan_to_num(explainer_score)
                auc_score = metrics.roc_auc_score(gt_score, explainer_score)
                aupr_score = metrics.average_precision_score(gt_score, explainer_score)
                prec_score, rec_score, thresholds = metrics.precision_recall_curve(
                    gt_score, explainer_score
                )
                auprc_score = (
                    metrics.auc(rec_score, prec_score) if rec_score.shape[0] > 1 else -1
                )

                pos_ratio = ground_truth_importance.sum() / len(ground_truth_importance)
                result = {
                    "Auroc": auc_score,
                    "Avpr": aupr_score,
                    "Auprc": auprc_score,
                    "Mean rank": mean_rank,
                    "Mean rank (min)": mean_rank_min,
                    "Pos ratio": pos_ratio,
                }
                self.log.info(f"cv={cv}")
                for k, v in result.items():
                    self.log.info(f"{k:20}: {v:.4f}")
                df[cv] = pd.Series(result)
            df = df.transpose()
            df.index.name = "cv"
            dfs[aggregate_method] = df
        df_all = pd.concat(dfs, axis=0)
        df_all.index.name = "aggregate method"
        return df_all

    def _get_mask_array_path(self) -> pathlib.Path:
        return self.out_path / self.dataset.get_name() / "array"

    def _get_cum_array_path(self) -> pathlib.Path:
        return self.out_path / self.dataset.get_name() / "cum_array"

    def _get_generator_array_path(self) -> pathlib.Path:
        return self.out_path / self.dataset.get_name() / "generator_array"

    def get_explainer_name(self) -> str:
        if self.explainers is None:
            return ""
        return next(iter(self.explainers.values())).get_name()

    def visualize(self):
        testset = list(self.dataset.test_loader.dataset)
        num_to_vis = min(getattr(self.args, "num_vis", 20), len(testset))

        x_test = torch.stack([x[0] for x in testset[:num_to_vis]]).to(self.device)
        mask_test = torch.stack([x[1] for x in testset[:num_to_vis]]).to(self.device)
        # pid_test = torch.stack([x[2] for x in testset[:num_to_vis]]).to(self.device)
        y_test = torch.stack([x[-1] for x in testset[:num_to_vis]]).to(self.device)

        plotter = BoxPlotter(
            self.dataset,
            self.out_path,
            num_to_plot=len(x_test),
            explainer_name=self.get_explainer_name(),
        )

        # Calculate original predictions for all CV folds
        orig_preds = {}
        for cv in self.dataset.cv_to_use():
            with torch.no_grad():
                # Get the model for this CV fold
                model = self.model_trainers.model_trainers[cv].model
                model.eval()
                orig_preds[cv] = model.predict(x_test, mask_test).detach().cpu().numpy()

                sample_importances = self.importances[cv][: len(x_test)]
                self.explainers[cv].set_model(model)
                carry_forward_values = self.create_baseline(x_test)
                carry_forward_predictions = model(carry_forward_values, mask_test).detach()

                batch = [x_test, mask_test, y_test]
                self.explainers[cv].attribute(batch)

                # sample_importances_np = sample_importances.cpu().numpy() if isinstance(sample_importances, torch.Tensor) else sample_importances
                # predictions_np = orig_preds[cv]
                # carry_forward_predictions_np = carry_forward_predictions.cpu().numpy() if isinstance(carry_forward_predictions, torch.Tensor) else carry_forward_predictions

                # visualize_per_sample_attribution(
                #     attributions=sample_importances_np,
                #     predictions=predictions_np,
                #     carry_forward_predictions=carry_forward_predictions_np,
                #     mask_test=mask_test.cpu().numpy(),
                #     inputs=x_test.cpu().numpy(),
                #     carry_forward_inputs=carry_forward_values.cpu().numpy(),
                #     feature_names=list(FEATURE_MAP.keys()),
                #     save_dir=self.out_path / "visualizations",
                # );

        if hasattr(self, "masked_data"):
            def safe_convert_to_numpy(obj):
                if isinstance(obj, dict):
                    return {k: safe_convert_to_numpy(v) for k, v in obj.items()}
                elif isinstance(obj, torch.Tensor):
                    return obj.cpu().numpy()
                else:
                    return obj

            for masker_name, masker_data in self.masked_data.items():
                if "drop" in masker_data:
                    drop_data = masker_data["drop"]
                    plotter.plot_combined_visualization(
                        self.importances,
                        x_test.cpu().numpy(),
                        mask_test.cpu().numpy(),
                        safe_convert_to_numpy(drop_data["new_xs"]),
                        safe_convert_to_numpy(drop_data["new_masks"]),
                        safe_convert_to_numpy(drop_data["importance_masks"]),
                        orig_preds,  # Use the orig_preds dictionary we populated above
                        {cv: drop_data["new_preds"] for cv in self.dataset.cv_to_use()},
                        y_test.cpu().numpy(),
                        f"{masker_name}_drop",
                    )

                if "preserve" in masker_data:
                    preserve_data = masker_data["preserve"]
                    plotter.plot_combined_visualization(
                        self.importances,
                        x_test.cpu().numpy(),
                        mask_test.cpu().numpy(),
                        safe_convert_to_numpy(preserve_data["new_xs"]),
                        safe_convert_to_numpy(preserve_data["new_masks"]),
                        safe_convert_to_numpy(preserve_data["importance_masks"]),
                        orig_preds,  # Use the orig_preds dictionary we populated above
                        {
                            cv: preserve_data["new_preds"]
                            for cv in self.dataset.cv_to_use()
                        },
                        y_test.cpu().numpy(),
                        f"{masker_name}_preserve",
                    )

    def create_baseline(self, x):
        baseline = x.clone()
        baseline[:, -1, :] = baseline[:, -2, :]
        return baseline



def display_compact_dataframe(df, max_rows=20, max_colwidth=50, col_truncate=50):
    """
    Display DataFrame in a compact format with truncated columns and formatted numbers.

    Args:
        df: pandas DataFrame to display
        max_rows: maximum number of rows to display
        max_colwidth: maximum width for each column
        col_truncate: number of characters to keep in column names
    """
    log = logging.getLogger("Base")

    # Save original display settings
    original_settings = {
        "max_columns": pd.get_option("display.max_columns"),
        "width": pd.get_option("display.width"),
        "max_rows": pd.get_option("display.max_rows"),
        "float_format": pd.get_option("display.float_format"),
        "max_colwidth": pd.get_option("display.max_colwidth"),
    }

    try:
        # Configure display settings for compact output
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", None)
        pd.set_option("display.max_rows", max_rows)
        pd.set_option("display.float_format", "{:.2g}".format)
        pd.set_option("display.max_colwidth", max_colwidth)

        # Create copy of DataFrame to avoid modifying original
        df_display = df.copy()
        df_display.columns = [col[:col_truncate] for col in df_display.columns]

        output = ["\nResults:"]
        for col in df_display.columns:
            value = df_display[col].values[0] if len(df_display) > 0 else None
            output.append(" " * 4 + f"{col}: {value}")

        log.info("\n".join(output))

    finally:
        # Restore original settings
        for setting, value in original_settings.items():
            pd.set_option(f"display.{setting}", value)


if __name__ == "__main__":
    parser = get_args()
    data = parser.data
    explainers = parser.explainer
    skip_explain = parser.skipexplain
    eval_explain = parser.eval
    train_models = parser.train
    train_gen = parser.traingen
    result_file = parser.resultfile
    explainer_seed = parser.explainerseed
    device = parser.device

    params = Params(parser.__dict__)
    dataset = params.datasets
    model_args = params.model_args
    model_train_args = params.model_train_args
    all_explainer_dict = params.all_explainer_dict
    out_path = params.outpath
    ckpt_path = params.ckptpath

    start_time = time.time()
    log = logging.getLogger("Base")
    for k, v in parser.__dict__.items():
        log.info(f"{k:20}: {v}")
    first = True
    save_failed = False
    
    parser.window_size = 48

    all_df = []
    dataset.load_data()
    runner = ExplanationRunner(parser, dataset, device, out_path, ckpt_path)
    runner.init_model(**model_args)
    use_all_times = not isinstance(dataset, Mimic)
    if train_models:
        runner.train_model(**model_train_args, use_all_times=use_all_times)
    else:
        runner.load_model(use_all_times)

    if train_gen:
        generators_to_train = params.generators_to_train
        for explainer_name, explainer_dict_list in generators_to_train.items():
            for explainer_dict in explainer_dict_list:
                runner.get_explainers(parser.__dict__, explainer_name, explainer_dict=explainer_dict)
                log.info(f"Training Generator...Data={dataset.get_name()}, Explainer={explainer_name}")
                runner.train_generators(num_epochs=parser.epoch)
        log.info("Training Generator Done.")

    for explainer_name, explainer_dict_list in all_explainer_dict.items():
        for explainer_dict in explainer_dict_list:
            explainer_start_time = time.time()

            set_seed(explainer_seed)
            runner.clean_up(clean_importance=True, clean_explainer=True, clean_model=False)
            runner.get_explainers(parser.__dict__, explainer_name, explainer_dict=explainer_dict)
            runner.set_model_for_explainer(set_eval=explainer_name != "fit")

            if not skip_explain:
                log.info(f"Running Explanations...Data={dataset.get_name()}, Explainer={explainer_name}, Dict={explainer_dict}")

                runner.load_generators()
                runner.run_attributes()

                importances = runner.importances
                elapsed_times = runner.elapsed_times

                log.info("Explanations done.")

            if not eval_explain:
                continue

            log.info(f"Evaluating importance...Data={dataset.get_name()}, Explainer={explainer_name}")

            if runner.importances is None:
                runner.load_importance()
            if isinstance(dataset, SimulatedData):
                df = runner.evaluate_simulated_importance(parser["aggregate"])
            else:
                maskers = params.get_maskers(next(iter(runner.explainers.values())))
                df = runner.evaluate_performance_drop(maskers)
            log.info("Evaluating importance done.")

            df = df.reset_index()
            original_columns = df.columns
            df["Dataset"] = dataset.get_name()
            df["Explainer"] = next(iter(runner.explainers.values())).get_name()
            df["Elapsed Real Time"] = np.mean(list(elapsed_times.values()))
            df["Peak Memory"] = f"{torch.cuda.max_memory_allocated(device) / 1024**2:.2f}"

            df = df[["Dataset", "Explainer"] + list(original_columns) + ["Elapsed Real Time", "Peak Memory"]]

            print(f"{df=}")

            all_df.append(df)
            result_path = out_path / dataset.get_name()
            result_path.mkdir(parents=True, exist_ok=True)
            error_code = append_df_to_csv(df, result_path / result_file)
            if first:
                first = False
            else:
                if error_code != 0:
                    save_failed = True
            display_compact_dataframe(df)

            if parser.vis:
                runner.visualize()
    log.info(f"All done! Time elapsed: {time.time() - start_time}")
