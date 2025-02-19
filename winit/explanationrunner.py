from __future__ import annotations

import logging
import pathlib
import pickle as pkl
from typing import Any, Dict, List
from tqdm import tqdm
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn import metrics
from torch.utils.data import DataLoader

from winit.models import mTAND, SeFT
from winit.dataloader import WinITDataset, SimulatedData
from winit.explainer.dynamaskexplainer import (
    DynamaskExplainer,
    DynamaskSetExplainer,
)
from winit.explainer.masker import Masker
from winit.explainer.explainers import (
    BaseExplainer,
    MockExplainer,
    IGExplainer,
    DeepLiftExplainer,
    FOExplainer,
    AFOExplainer,
    LIMEExplainer,
    KernelShapExplainer,
    ShapleyValueExplainer,
    ShapleyValueTimeExplainer,
    DeepLiftTimeExplainer,
    IGTimeExplainer,
)
from winit.explainer.generator.generator import GeneratorTrainingResults
from winit.explainer.fitexplainers import (
    FITExplainer,
    FITSetZeroExplainer,
    FITSetCFExplainer,
    FITCFExplainer,
)
from winit.explainer.winitexplainers import (
    WinITExplainer,
    WinITSetZeroExplainer,
    WinITSetZeroLongExplainer,
    WinITSetCFExplainer,
    WinITHiddenExplainer,
)
from winit.explainer.winitcfexplainers import WinITCFExplainer
from winit.explainer.carryforward_explainers import (
    GradientShapCFExplainer,
    DeepLiftCFExplainer,
    IGCFExplainer,
)
from winit.explainer.masker import FEATURE_MAP

from winit.modeltrainer import ModelTrainerWithCv
from winit.plot import BoxPlotter, visualize_per_sample_attribution, visualize_temporal_evolution
from winit.utils import aggregate_scores


class ExplanationRunner:
    """
    Our main class for training the model, training the generator, running explanations and
    evaluating explanations for various datasets.
    """

    def __init__(
        self,
        args,
        dataset: WinITDataset,
        device,
        out_path: pathlib.Path,
        ckpt_path: pathlib.Path,
        plot_path: pathlib.Path,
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
            plot_path:
                The path of the files containing plots or numpy arrays.
        """
        self.args = args
        self.dataset = dataset
        self.device = device
        self.out_path = out_path
        self.ckpt_path = ckpt_path
        self.plot_path = plot_path
        self.out_path.mkdir(parents=True, exist_ok=True)
        self.ckpt_path.mkdir(parents=True, exist_ok=True)
        self.plot_path.mkdir(parents=True, exist_ok=True)
        self.log = logging.getLogger(ExplanationRunner.__name__)
        print(f"{self.plot_path=}")

        self.model_trainers: ModelTrainerWithCv | None = None
        self.explainers: Dict[int, BaseExplainer] | None = None
        self.importances: Dict[int, np.ndarray] | None = None
        self.elapsed_times: Dict[int, float] | None = None

    def init_model(
        self,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        model_type: str = "GRU",
        verbose_eval: int = 10,
        early_stopping: bool = True,
        num_ensemble: int = 10,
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
        """
        self.model_trainers = ModelTrainerWithCv(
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
        if isinstance(self.args["p"], str):
            split, metric = self.args["p"].split(
                "_"
            )  # split: valid, test (choice), metric: f1, accuracy, precision, recall (choice)
            self.optimal_cutoff_dict = self._get_optimal_cutoff(
                use_all_times, split, metric
            )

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
        data: torch.Tensor | Dict[int, torch.Tensor] | None = None,
        mask: torch.Tensor | Dict[int, torch.Tensor] | None = None,
        static: torch.Tensor | Dict[int, torch.Tensor] | None = None,
        delta: torch.Tensor | Dict[int, torch.Tensor] | None = None,
        with_activation: bool = True,
        return_all: bool = True,
    ) -> Dict[int, np.ndarray]:
        """
        Run inference.

        Args:
            data:
                The data to be run. Shape of the batch = (num_samples, num_features, num_times).
                If it is a Tensor, it will be run inference on the data for all CVs. If it is a
                dictionary of CV to Tensor, it will run inference on the data with the model
                corresponding to the CV. If it is None, the inference will be run on the test set
                of the dataset.
            with_activation:
                Whether activation should be used.
            return_all:
                Whether return all the timesteps or the last one.

        Returns:
            A dictionary of CV to numpy arrays of shape (num_samples, num_classes, num_times)
            if return_all is True. Otherwise, the numpy arrays will be of shape
            (num_samples, num_classes).
        """
        return self.model_trainers.run_inference(
            data, mask, static, delta, with_activation, return_all
        )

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
        """
        A "routing" function to retrieve the corresponding explainer.

        Args:
            explainer_name:
                The name of the explainer.
            explainer_dict:
                The necessary args to initiate the explainer.
        """
        # Get p value with default of -1.0 if not specified
        p_value = explainer_dict.get("p", -1.0)

        if explainer_name == "winit":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "winitsetzero":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITSetZeroExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "winitsetzerolong":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITSetZeroLongExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "winitsetcf":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITSetCFExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "winithidden":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITHiddenExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "winitcf":
            train_loaders = (
                self.dataset.train_loaders
                if explainer_dict.get("usedatadist") is True
                else None
            )
            self.explainers = {}
            kwargs = explainer_dict.copy()
            if "usedatadist" in kwargs:
                kwargs.pop("usedatadist")
            for cv in self.dataset.cv_to_use():
                train_loader = train_loaders[cv] if train_loaders is not None else None
                self.explainers[cv] = WinITCFExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    train_loader=train_loader,
                    args=args,
                    **kwargs,
                )

        elif explainer_name == "fit":
            self.explainers = {}
            for cv in self.dataset.cv_to_use():
                self.explainers[cv] = FITExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    **explainer_dict,
                )

        elif explainer_name == "fitsetzero":
            self.explainers = {}
            for cv in self.dataset.cv_to_use():
                self.explainers[cv] = FITSetZeroExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    **explainer_dict,
                )

        elif explainer_name == "fitsetcf":
            self.explainers = {}
            for cv in self.dataset.cv_to_use():
                self.explainers[cv] = FITSetCFExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=self._get_generator_path(cv),
                    **explainer_dict,
                )

        elif explainer_name == "ig":
            self.explainers = {
                cv: IGExplainer(self.device, p=p_value, use_carryforward_baseline=True)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "deeplift":
            self.explainers = {
                cv: DeepLiftExplainer(
                    self.device, p=p_value, use_carryforward_baseline=True
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "fo":
            self.explainers = {
                cv: FOExplainer(self.device, p=p_value, use_carryforward_baseline=True)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "afo":
            self.explainers = {
                cv: AFOExplainer(
                    self.device,
                    self.dataset.train_loaders[cv],
                    p=p_value,
                    use_carryforward_baseline=True,
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "kernelshap":
            self.explainers = {
                cv: KernelShapExplainer(self.device, p_value)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "shapley":
            self.explainers = {
                cv: ShapleyValueExplainer(self.device, p_value)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "fitcf":
            from pathlib import Path

            self.explainers = {
                cv: FITCFExplainer(
                    self.device,
                    self.dataset.feature_size,
                    self.dataset.get_name(),
                    path=Path("."),
                    **explainer_dict,
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "mock":
            self.explainers = {cv: MockExplainer() for cv in self.dataset.cv_to_use()}

        elif explainer_name == "dynamask":
            self.explainers = {
                cv: DynamaskExplainer(self.device, **explainer_dict)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "dynamaskset":
            self.explainers = {
                cv: DynamaskSetExplainer(self.device, **explainer_dict)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "ig_carryforward":
            self.explainers = {
                cv: IGCFExplainer(
                    self.device,
                    (
                        p_value
                        if isinstance(p_value, (float, int))
                        else self.optimal_cutoff_dict[cv]
                    ),
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "deeplift_carryforward":
            self.explainers = {
                cv: DeepLiftCFExplainer(
                    self.device,
                    (
                        p_value
                        if isinstance(p_value, (float, int))
                        else self.optimal_cutoff_dict[cv]
                    ),
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "gradientshap_carryforward":
            self.explainers = {
                cv: GradientShapCFExplainer(
                    self.device,
                    (
                        p_value
                        if isinstance(p_value, (float, int))
                        else self.optimal_cutoff_dict[cv]
                    ),
                )
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "shapley_time":
            self.explainers = {
                cv: ShapleyValueTimeExplainer(self.device, p_value)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "deeplift_time":
            self.explainers = {
                cv: DeepLiftTimeExplainer(self.device, p_value)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "ig_time":
            self.explainers = {
                cv: IGTimeExplainer(self.device, p_value)
                for cv in self.dataset.cv_to_use()
            }

        elif explainer_name == "lime":
            self.explainers = {
                cv: LIMEExplainer(self.device) for cv in self.dataset.cv_to_use()
            }

        else:
            raise ValueError("%s explainer not defined!" % explainer_name)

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
                self.dataset.train_loaders[cv],
                self.dataset.valid_loaders[cv],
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
        return self.ckpt_path / self.dataset.get_name() / str(cv)

    def _get_importance_path(self) -> pathlib.Path:
        return self.out_path / self.dataset.get_name()

    def _get_importance_file_name(self, cv: int):
        return f"{self.explainers[cv].get_name()}_test_importance_scores_{cv}.pkl"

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
            self.explainers[cv].set_model(
                self.model_trainers.model_trainers[cv].model, set_eval=set_eval
            )
            print(f"set explainer model for cv={cv}")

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
            A dictionary of CV to the attribution.
        """
        all_importance_scores = {}
        elapsed_times = {}  # New dictionary to store elapsed times

        for cv in self.dataset.cv_to_use():
            importance_scores = []
            total_time = 0  # Track total time for this CV
            num_batches = 0  # Count number of batches

            for batch in tqdm(dataloader):
                x = batch[0].to(self.device)
                mask = batch[2].to(self.device)
                delta = batch[3].to(self.device)
                static = batch[4].to(self.device)

                # Get attributions
                start_time = time.time()
                score = self.explainers[cv].attribute(x, mask, delta, static)
                end_time = time.time()
                total_time += end_time - start_time
                num_batches += 1

                # Get normal predictions
                predictions = []
                carry_forward_predictions = []

                with torch.no_grad():
                    for t in range(x.shape[2]):
                        # Current input setup
                        curr_x = x[:, :, :t + 1]
                        curr_mask = mask[:, :t + 1] if mask is not None else None
                        curr_delta = delta[:, :t + 1] if delta is not None else None
                        timesteps = torch.linspace(0, 1, x.shape[2])[:t + 1]
                        
                        # Normal prediction
                        pred = self.explainers[cv].base_model.predict(curr_x, curr_mask, curr_delta, static, timesteps)
                        predictions.append(pred[:, -1].detach().cpu().numpy())
                        
                        # Carry-forward prediction (for t > 0)
                        if t > 0:
                            # Create carry-forward input
                            cf_x = curr_x.clone()
                            cf_x[:, :, -1] = curr_x[:, :, -2]  # Use previous timestep values
                            
                            # Get prediction with carry-forward input
                            cf_pred = self.explainers[cv].base_model.predict(cf_x, curr_mask, curr_delta, static, timesteps)
                            carry_forward_predictions.append(cf_pred[:, -1].detach().cpu().numpy())
                        else:
                            carry_forward_predictions.append(None)  # No carry-forward for first timestep

                predictions = np.stack(predictions)
                carry_forward_predictions = np.array([p if p is not None else predictions[0] for p in carry_forward_predictions])

                print(f"before visualize_per_sample_attribution")

                visualize_per_sample_attribution(
                    attributions=score,
                    predictions=predictions,
                    carry_forward_predictions=carry_forward_predictions,
                    mask_test=mask,
                    feature_names=list(FEATURE_MAP.keys()),
                    save_dir='plots/my_attributions'
                )

                # visualize_temporal_evolution(
                #     x,
                #     mask,
                #     predictions,
                #     list(FEATURE_MAP.keys()),
                #     save_dir='plots/temporal'
                # )

                print(f"after visualize_per_sample_attribution")

                if isinstance(self.explainers[cv].base_model, (mTAND, SeFT)):
                    score[mask.cpu() == 0] = float("-inf")

                importance_scores.append(score)

            importance_scores = np.concatenate(importance_scores, 0)
            all_importance_scores[cv] = importance_scores
            elapsed_times[cv] = total_time / num_batches  # Store average time per batch

            self.log.info(
                f"CV {cv}: Average attribution time per batch: {elapsed_times[cv]:.4f} seconds"
            )

        return all_importance_scores, elapsed_times

    def save_importance(self):
        """
        Save the feature importance.
        """
        if self.importances is None:
            return
        # importance_path = self._get_importance_path()
        # importance_path.mkdir(parents=True, exist_ok=True)

        # for cv, importance_scores in self.importances.items():
        #     importance_file_name = importance_path / self._get_importance_file_name(cv)
        #     self.log.info(f"Saving file to {importance_file_name}")
        #     with importance_file_name.open("wb") as f:
        #         pkl.dump(importance_scores, f, protocol=pkl.HIGHEST_PROTOCOL)

    def load_importance(self):
        """
        Load the importance from the file.
        """
        importances = {}
        for cv in self.dataset.cv_to_use():
            importance_file_name = (
                self._get_importance_path() / self._get_importance_file_name(cv)
            )
            with importance_file_name.open("rb") as f:
                importance_scores = pkl.load(f)
            importances[cv] = importance_scores
        self.importances = importances

    def evaluate_simulated_importance(self, aggregate_methods) -> pd.DataFrame:
        """
        Run evaluation for importance for Simulated Data. The metrics are AUROC, AVPR, AUPRC,
        mean rank, mean rank (min) and positive ratios. Save the example boxes as well.

        Args:
            aggregate_methods:
                The aggregation method for WinIT.

        Returns:
            A DataFrame of shape (num_cv * aggregate_method, num_metric=6).
        """
        if not isinstance(self.dataset, SimulatedData):
            raise ValueError(
                "non simulated dataset does not have simulated importances."
            )

        if self.importances is None:
            raise ValueError(
                "No importances is loaded. Call load_importance or run_attribute first."
            )

        ground_truth_importance = self.dataset.load_ground_truth_importance()

        absolutize = isinstance(
            next(iter(self.explainers.values())),
            (
                LIMEExplainer,
                DeepLiftExplainer,
                IGExplainer,
                KernelShapExplainer,
                ShapleyValueExplainer,
                ShapleyValueTimeExplainer,
            ),
        )
        df = self._evaluate_importance_with_gt(
            ground_truth_importance, absolutize, aggregate_methods
        )
        self._plot_boxes(num_to_plot=20, aggregate_methods=aggregate_methods)
        return df

    def evaluate_performance_drop(
        self,
        maskers: List[Masker],
        use_last_time_only=True,
    ) -> pd.DataFrame:
        """
        Evaluate the importances on non simulated dataset by performance drop.
        """
        testset = list(self.dataset.test_loader.dataset)
        x_test = torch.stack(([x[0] for x in testset])).cpu().numpy()
        y_test = torch.stack(([x[1] for x in testset])).cpu().numpy()
        mask_test = torch.stack(([x[2] for x in testset])).cpu().numpy()
        static_test = torch.stack(([x[3] for x in testset])).cpu().numpy()
        delta_test = torch.stack(([x[4] for x in testset])).cpu().numpy()
        orig_preds = self.run_inference(
            x_test, mask_test, static_test, delta_test, return_all=False
        )

        dfs = {}
        for masker in maskers:
            self.log.info(f"Beginning performance drop for mask={masker.get_name()}")
            new_xs, new_masks, importance_masks = masker.mask(
                x_test, mask_test, self.importances
            )
            new_xs = {k: torch.from_numpy(v) for k, v in new_xs.items()}
            new_masks = {k: torch.from_numpy(v) for k, v in new_masks.items()}
            importance_masks = {
                k: torch.from_numpy(v) for k, v in importance_masks.items()
            }
            new_statics = {k: torch.from_numpy(static_test) for k in new_xs.keys()}
            new_deltas = {k: torch.from_numpy(delta_test) for k in new_xs.keys()}
            new_preds = self.run_inference(
                new_xs, new_masks, new_statics, new_deltas, return_all=False
            )

            # Create plotter
            plotter = BoxPlotter(
                self.dataset,
                pathlib.Path(self.plot_path),
                num_to_plot=1,
                explainer_name=self.get_explainer_name(),
            )

            # Plot combined visualization and timewise masking for each CV and sample
            for cv in self.dataset.cv_to_use():
                for i in range(plotter.num_to_plot):
                    # Plot combined visualization
                    plotter.plot_combined_visualization(
                        self.importances,
                        masker.aggregate_method,
                        x_test,
                        mask_test,
                        delta_test,
                        static_test,
                        new_xs,
                        new_masks,
                        importance_masks,
                        orig_preds,
                        new_preds,
                        y_test,
                        masker.get_name(),
                    )

                    # # Plot timewise masking right after
                    # plotter.plot_timewise_masking(
                    #     self.importances,
                    #     masker.aggregate_method,
                    #     x_test,
                    #     mask_test,
                    #     orig_preds,
                    #     new_preds,
                    #     feature_names=list(FEATURE_MAP.keys()),
                    #     cv=cv,
                    #     sample_idx=i,
                    # )

            # Rest of your existing evaluation code...

        return dfs

    def evaluate_performance_drop_cum(
        self,
        maskers: List[Masker],
        use_last_time_only=True,
    ) -> pd.DataFrame:
        """
        Evaluate the importances on non simulated dataset by cumulative performance drop
        and prediction preservation.
        """
        testset = list(self.dataset.test_loader.dataset)
        x_test = torch.stack(([x[0] for x in testset])).cpu().numpy()
        y_test = torch.stack(([x[1] for x in testset])).cpu().numpy()
        mask_test = torch.stack(([x[2] for x in testset])).cpu().numpy()
        static_test = torch.stack(([x[3] for x in testset])).cpu().numpy()
        delta_test = torch.stack(([x[4] for x in testset])).cpu().numpy()
        orig_preds = self.run_inference(
            x_test, mask_test, static_test, delta_test, return_all=False
        )

        dfs = {}
        for masker in maskers:
            self.log.info(
                f"Beginning performance drop for mask={masker.get_name()} in cumulative setting"
            )
            total = masker.top

            # For performance drop (highest attributions)
            all_preds_drop = []
            # For prediction preservation (lowest attributions)
            all_preds_preserve = []

            last_new_xs_drop = None
            last_new_masks_drop = None
            last_importance_masks_drop = None

            last_new_xs_preserve = None
            last_new_masks_preserve = None
            last_importance_masks_preserve = None

            # Collect all predictions first
            for i in range(total):
                # For performance drop (highest attributions)
                masker.top = i + 1
                masker.select_top = True  # Select highest attributions
                new_xs_drop, new_masks_drop, importance_masks_drop = masker.mask(
                    x_test, mask_test, self.importances
                )
                new_xs_drop = {k: torch.from_numpy(v) for k, v in new_xs_drop.items()}
                new_masks_drop = {
                    k: torch.from_numpy(v) for k, v in new_masks_drop.items()
                }
                new_statics_drop = {
                    k: torch.from_numpy(static_test) for k in new_xs_drop.keys()
                }
                new_deltas_drop = {
                    k: torch.from_numpy(delta_test) for k in new_xs_drop.keys()
                }
                new_preds_drop = self.run_inference(
                    new_xs_drop,
                    new_masks_drop,
                    new_statics_drop,
                    new_deltas_drop,
                    return_all=False,
                )
                all_preds_drop.append(new_preds_drop)

                # For prediction preservation (lowest attributions)
                masker.select_top = False  # Select lowest attributions
                new_xs_preserve, new_masks_preserve, importance_masks_preserve = (
                    masker.mask(x_test, mask_test, self.importances)
                )
                new_xs_preserve = {
                    k: torch.from_numpy(v) for k, v in new_xs_preserve.items()
                }
                new_masks_preserve = {
                    k: torch.from_numpy(v) for k, v in new_masks_preserve.items()
                }
                new_statics_preserve = {
                    k: torch.from_numpy(static_test) for k in new_xs_preserve.keys()
                }
                new_deltas_preserve = {
                    k: torch.from_numpy(delta_test) for k in new_xs_preserve.keys()
                }
                new_preds_preserve = self.run_inference(
                    new_xs_preserve,
                    new_masks_preserve,
                    new_statics_preserve,
                    new_deltas_preserve,
                    return_all=False,
                )
                all_preds_preserve.append(new_preds_preserve)

                if i == total - 1:  # Store last iteration values
                    last_new_xs_drop = new_xs_drop
                    last_new_masks_drop = new_masks_drop
                    last_importance_masks_drop = importance_masks_drop

                    last_new_xs_preserve = new_xs_preserve
                    last_new_masks_preserve = new_masks_preserve
                    last_importance_masks_preserve = importance_masks_preserve

            # Create plotter
            plotter = BoxPlotter(
                self.dataset,
                pathlib.Path(self.plot_path),
                num_to_plot=1,
                explainer_name=self.get_explainer_name(),
            )

            # Plot for both drop and preserve cases
            for cv in self.dataset.cv_to_use():
                for i in range(plotter.num_to_plot):
                    # Plot for performance drop
                    plotter.plot_combined_visualization(
                        self.importances,
                        masker.aggregate_method,
                        x_test,
                        mask_test,
                        delta_test,
                        static_test,
                        last_new_xs_drop,
                        last_new_masks_drop,
                        last_importance_masks_drop,
                        orig_preds,
                        all_preds_drop[-1],
                        y_test,
                        f"{masker.get_name()}_drop",
                    )

                    # # Plot timewise masking for drop
                    # plotter.plot_timewise_masking(
                    #     self.importances,
                    #     masker.aggregate_method,
                    #     x_test,
                    #     mask_test,
                    #     orig_preds,
                    #     all_preds_drop[-1],
                    #     feature_names=list(FEATURE_MAP.keys()),
                    #     cv=cv,
                    #     sample_idx=i,
                    # )

                    # Plot for prediction preservation
                    plotter.plot_combined_visualization(
                        self.importances,
                        masker.aggregate_method,
                        x_test,
                        mask_test,
                        delta_test,
                        static_test,
                        last_new_xs_preserve,
                        last_new_masks_preserve,
                        last_importance_masks_preserve,
                        orig_preds,
                        all_preds_preserve[-1],
                        y_test,
                        f"{masker.get_name()}_preserve",
                    )

                    # # Plot timewise masking for preserve
                    # plotter.plot_timewise_masking(
                    #     self.importances,
                    #     masker.aggregate_method,
                    #     x_test,
                    #     mask_test,
                    #     orig_preds,
                    #     all_preds_preserve[-1],
                    #     feature_names=list(FEATURE_MAP.keys()),
                    #     cv=cv,
                    #     sample_idx=i,
                    # )

            df = pd.DataFrame()
            for cv in self.dataset.cv_to_use():
                orig_pred = orig_preds[cv]
                orig_pred = orig_pred.reshape(-1)
                y_test_reshaped = y_test.reshape(-1)

                # Calculate original scores
                original_auc = metrics.roc_auc_score(
                    y_test_reshaped, orig_pred, average="macro"
                )
                original_auprc = metrics.average_precision_score(
                    y_test_reshaped, orig_pred, average="macro"
                )
                original_pred_binary = (orig_pred > 0.5).astype(int)
                original_f1 = metrics.f1_score(
                    y_test_reshaped, original_pred_binary, average="macro"
                )

                # For performance drop
                before_pred = orig_pred
                before_auc = original_auc
                before_auprc = original_auprc
                before_f1 = original_f1

                pred_change_list = []
                auc_change_list = []
                auprc_change_list = []
                f1_change_list = []

                # For prediction preservation
                pred_preserve_list = []
                auc_preserve_list = []
                auprc_preserve_list = []
                f1_preserve_list = []

                for i in range(total):
                    # Process performance drop metrics
                    current_pred = all_preds_drop[i][cv]
                    current_pred = current_pred.reshape(-1)

                    # Calculate current scores
                    current_auc = metrics.roc_auc_score(
                        y_test_reshaped, current_pred, average="macro"
                    )
                    current_auprc = metrics.average_precision_score(
                        y_test_reshaped, current_pred, average="macro"
                    )
                    current_pred_binary = (current_pred > 0.5).astype(int)
                    current_f1 = metrics.f1_score(
                        y_test_reshaped, current_pred_binary, average="macro"
                    )

                    # Calculate changes for drop (comparing with previous timestep)
                    avg_pred_diff = np.abs(before_pred - current_pred).mean().item()
                    auc_drop = before_auc - current_auc
                    auprc_drop = before_auprc - current_auprc
                    f1_drop = before_f1 - current_f1

                    # Store changes for drop
                    pred_change_list.append(avg_pred_diff)
                    auc_change_list.append(auc_drop)
                    auprc_change_list.append(auprc_drop)
                    f1_change_list.append(f1_drop)

                    # Update before values for next iteration
                    before_pred = current_pred
                    before_auc = current_auc
                    before_auprc = current_auprc
                    before_f1 = current_f1

                    # Process prediction preservation metrics
                    preserve_pred = all_preds_preserve[i][cv]
                    preserve_pred = preserve_pred.reshape(-1)

                    # Calculate preservation scores
                    preserve_auc = metrics.roc_auc_score(
                        y_test_reshaped, preserve_pred, average="macro"
                    )
                    preserve_auprc = metrics.average_precision_score(
                        y_test_reshaped, preserve_pred, average="macro"
                    )
                    preserve_pred_binary = (preserve_pred > 0.5).astype(int)
                    preserve_f1 = metrics.f1_score(
                        y_test_reshaped, preserve_pred_binary, average="macro"
                    )

                    # Calculate changes for preservation (comparing with previous timestep)
                    if i == 0:
                        pred_preserve = np.abs(orig_pred - preserve_pred).mean().item()
                        auc_preserve = original_auc - preserve_auc
                        auprc_preserve = original_auprc - preserve_auprc
                        f1_preserve = original_f1 - preserve_f1
                        # Store previous values for next iteration
                        prev_preserve_pred = preserve_pred
                        prev_preserve_auc = preserve_auc
                        prev_preserve_auprc = preserve_auprc
                        prev_preserve_f1 = preserve_f1
                    else:
                        pred_preserve = (
                            np.abs(prev_preserve_pred - preserve_pred).mean().item()
                        )
                        auc_preserve = prev_preserve_auc - preserve_auc
                        auprc_preserve = prev_preserve_auprc - preserve_auprc
                        f1_preserve = prev_preserve_f1 - preserve_f1
                        # Update previous values for next iteration
                        prev_preserve_pred = preserve_pred
                        prev_preserve_auc = preserve_auc
                        prev_preserve_auprc = preserve_auprc
                        prev_preserve_f1 = preserve_f1

                    # Store preservation metrics
                    pred_preserve_list.append(pred_preserve)
                    auc_preserve_list.append(auc_preserve)
                    auprc_preserve_list.append(auprc_preserve)
                    f1_preserve_list.append(f1_preserve)

                # Convert lists to arrays
                pred_change_list = np.array(pred_change_list)
                auc_change_list = np.array(auc_change_list)
                auprc_change_list = np.array(auprc_change_list)
                f1_change_list = np.array(f1_change_list)

                pred_preserve_list = np.array(pred_preserve_list)
                auc_preserve_list = np.array(auc_preserve_list)
                auprc_preserve_list = np.array(auprc_preserve_list)
                f1_preserve_list = np.array(f1_preserve_list)

                # Save arrays
                cum_array_path = self._get_cum_array_path()
                cum_array_path.mkdir(parents=True, exist_ok=True)
                array_prefix = f"{self.get_explainer_name()}_{masker.get_name()}"

                # Calculate final metrics
                avg_mask_count = (
                    masker.all_masked_count[cv].sum() / len(x_test)
                ).item()

                # Performance drop metrics (higher is better)
                cum_pred_diff = np.sum(pred_change_list)
                cum_auc_drop = np.sum(np.abs(auc_change_list))
                cum_auprc_drop = np.sum(np.abs(auprc_change_list))
                cum_f1_drop = np.sum(np.abs(f1_change_list))

                # Prediction preservation metrics (lower is better)
                cum_pred_preserve = np.sum(pred_preserve_list)
                cum_auc_preserve = np.sum(np.abs(auc_preserve_list))
                cum_auprc_preserve = np.sum(np.abs(auprc_preserve_list))
                cum_f1_preserve = np.sum(np.abs(f1_preserve_list))

                df[cv] = pd.Series(
                    {
                        # Original metrics
                        "auc_drop": original_auc - before_auc,
                        "auprc_drop": original_auprc - before_auprc,
                        "f1_drop": original_f1 - before_f1,
                        "avg_pred_diff": np.abs(orig_pred - before_pred).mean().item(),
                        "avg_masked_count": avg_mask_count,
                        # Cumulative performance drop metrics
                        "cum_pred_diff": cum_pred_diff,
                        "cum_auc_drop": cum_auc_drop,
                        "cum_auprc_drop": cum_auprc_drop,
                        "cum_f1_drop": cum_f1_drop,
                        # Cumulative prediction preservation metrics
                        "cum_pred_preserve": cum_pred_preserve,
                        "cum_auc_preserve": cum_auc_preserve,
                        "cum_auprc_preserve": cum_auprc_preserve,
                        "cum_f1_preserve": cum_f1_preserve,
                    }
                )

            df = df.transpose()
            df.index.name = "cv"
            dfs[masker.get_name()] = df

        dfs = pd.concat(dfs, axis=0)
        dfs.index.name = "mask method"

        return dfs

    def _plot_boxes(
        self,
        num_to_plot,
        aggregate_methods: List[str],
        x_other: List[Dict[int, torch.Tensor]] | None = None,
        mask_other: List[Dict[int, torch.Tensor]] | None = None,
        importance_mask_other: List[Dict[int, torch.Tensor]] | None = None,
        static_other: List[Dict[int, torch.Tensor]] | None = None,
        delta_other: List[Dict[int, torch.Tensor]] | None = None,
        mask_name: str = "",
    ) -> None:
        """
        Plot comprehensive visualization including original/masked inputs, masks, and importances.
        """
        explainer_name = self.get_explainer_name()
        plotter = BoxPlotter(self.dataset, self.plot_path, num_to_plot, explainer_name)

        if self.importances is not None and x_other is not None:
            for aggregate_method in aggregate_methods:
                # Get original data and predictions
                testset = list(self.dataset.test_loader.dataset)
                x_test = torch.stack([x[0] for x in testset]).cpu().numpy()
                y_test = torch.stack([x[1] for x in testset]).cpu().numpy()
                mask_test = torch.stack([x[2] for x in testset]).cpu().numpy()
                static_test = torch.stack([x[3] for x in testset]).cpu().numpy()
                delta_test = torch.stack([x[4] for x in testset]).cpu().numpy()
                orig_preds = self.run_inference(
                    torch.from_numpy(x_test),
                    torch.from_numpy(mask_test),
                    torch.from_numpy(static_test),
                    torch.from_numpy(delta_test),
                    return_all=False,
                )

                # Get new predictions
                new_preds = self.run_inference(
                    x_other[0],
                    mask_other[0],
                    static_other[0],
                    delta_other[0],
                    return_all=False,
                )

                plotter.plot_combined_visualization(
                    self.importances,
                    aggregate_method,
                    x_test,
                    mask_test,
                    delta_test,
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
        return self.plot_path / self.dataset.get_name() / "array"

    def _get_cum_array_path(self) -> pathlib.Path:
        return self.plot_path / self.dataset.get_name() / "cum_array"

    def _get_generator_array_path(self) -> pathlib.Path:
        return self.plot_path / self.dataset.get_name() / "generator_array"

    def get_explainer_name(self) -> str:
        if self.explainers is None:
            return ""
        return next(iter(self.explainers.values())).get_name()

    # def _init_explainers(self):
    #     """Initialize the explainers for each cross validation fold."""
    #     self.explainers = {}
    #     for cv in range(self.dataset.n_folds):
    #         # Common explainer kwargs
    #         explainer_kwargs = {
    #             "device": self.device,
    #             "plot_path": self.plot_path / self.dataset.get_name() / str(cv),
    #             "use_carryforward_baseline": self.args.use_carryforward,
    #         }

    #         # Create plot directory
    #         explainer_kwargs["plot_path"].mkdir(parents=True, exist_ok=True)

    #         if self.args.explainer == "intgrad":
    #             self.explainers[cv] = IntegratedGradientsExplainer(
    #                 n_steps=50, **explainer_kwargs
    #             )
    #         elif self.args.explainer == "lime":
    #             self.explainers[cv] = LIMEExplainer(n_samples=50, **explainer_kwargs)
    #         elif self.args.explainer == "carryforward":
    #             self.explainers[cv] = CarryForwardExplainer(**explainer_kwargs)
    #         elif self.args.explainer == "shapley":
    #             self.explainers[cv] = ShapleyExplainer(n_samples=50, **explainer_kwargs)
    #         else:
    #             raise ValueError(f"Unknown explainer: {self.args.explainer}")

    #         self.explainers[cv].set_model(self.model_trainers.model_trainers[cv].model)
