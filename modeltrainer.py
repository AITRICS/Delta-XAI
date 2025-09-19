from __future__ import annotations

import dataclasses
import logging
import pathlib
from typing import Dict
import pdb

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score,
    recall_score,
    precision_score,
    f1_score,
    average_precision_score,
)
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from data.dataloader import DeltaXAIDataset
from models.base import (
    TorchModel,
    PredictWrapper,
    EnsembleModel,
    PredictionDifferenceWrapper,
)
from models.state_classifier import StateClassifier
from models.lstm import LSTM
from models.lstm_vc import LSTMVC
# from models.cnn import ConvClassifier
from models.cnn import CNN
from models.transformer import Transformer
from models.mtand import mTAND
from models.seft import SeFT
from models.transformergrud import TransformerGRUD
from utils.utils import resolve_device


@dataclasses.dataclass(frozen=True)
class EpochResult:
    epoch_loss: float
    accuracy: float
    auc: float
    auprc: float
    f1: float
    precision: float
    recall: float

    def __str__(self):
        return f"Loss: {self.epoch_loss}, Acc: {100 * self.accuracy:.2f}%, Auc: {self.auc:.4f}"


class ModelTrainer:
    """
    A class for training one model.
    """

    def __init__(
        self,
        args,
        feature_size: int,
        num_timesteps: int,
        num_classes: int,
        batch_size: int,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        model_file_name: pathlib.Path,
        model_type: str = "GRU",
        device: str | torch.device | None = None,
        verbose_eval: int = 10,
        early_stopping: bool = True,
        num_ensemble: int = 10,
        multi_gpu: bool = True,
    ):
        """
        Constructor

        Args:
            feature_size:
               The number of features.
            num_classes:
               The number of classes (output nodes, i.e. num_states)
            batch_size:
               The batch size for training the model
            hidden_size:
               The hidden size for the model
            dropout:
               The dropout rate of the model in case of GRU or LSTM
            num_layers:
               The number of layers of the models in case of GRU or LSTM.
            model_file_name:
               The model file name (pathlib.Path)
            model_type:
               The model type. Can be "GRU", "LSTM" or "CONV"
            device:
               The torch device.
            verbose_eval:
               Training metrics is logged at every given verbose_eval epoch.
            early_stopping:
               Whether apply early stopping or not.
            multi_gpu:
               Whether to use multiple GPUs for the model.
        """
        self.args = args
        self.feature_size = feature_size
        self.num_timesteps = num_timesteps
        self.num_classes = num_classes
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.num_layers = num_layers
        self.model_type = model_type
        self.model: TorchModel | None = None
        self.num_ensemble = num_ensemble
        self.multi_gpu = multi_gpu
        self.log = logging.getLogger(ModelTrainer.__name__)

        # if model_type in ["GRU", "LSTM"] or model_type is None:
        if model_type == "GRU" or model_type is None:
            self.model = StateClassifier(
                feature_size=self.feature_size,
                num_states=self.num_classes,
                hidden_size=hidden_size,
                device=self.device,
                rnn=model_type,
                num_layers=num_layers,
                dropout=dropout,
            )
        elif model_type == "CNN":
            #self.model = ConvClassifier(
            #    feature_size=self.feature_size,
            #    num_states=self.num_classes,
            #    hidden_size=hidden_size,
            #    kernel_size=10,
            #    device=self.device,
            #)
                self.model = CNN(
                num_inputs=self.feature_size,
                num_classes=self.num_classes,
            )
        #elif model_type == "Transformer":
        elif model_type == "TRANSFORMER":
            nhead = 6
            # d_pe = 6
            d_pe = nhead - (feature_size % nhead) if feature_size % nhead != 0 else nhead
            # they use d_pe with even number. So, we need to ensure even in this stage
            # Also it can make problem with nhead, we also adjust nhead to 5 if feature size is 3
            d_pe = d_pe - (d_pe % 2)
            if feature_size == 3:
                nhead = 5
            
            print(f"Initializing Transformer with feature_size={feature_size}, d_pe={d_pe}, total dimension={feature_size + d_pe}")

            self.model = Transformer(
                d_inp=self.feature_size,
                max_len=self.num_timesteps,
                n_classes=self.num_classes,
                nhead=nhead,
                trans_dim_feedforward=hidden_size,
                trans_dropout=dropout,
                nlayers=num_layers,
                d_pe=d_pe,
                aggreg='mean'
            )
        elif model_type == "mTAND":
            self.model = mTAND(
                feature_size=self.feature_size,
                num_timesteps=self.num_timesteps,
                num_states=self.num_classes,
                device=self.device,
            )
        elif model_type == "SeFT":
            self.model = SeFT(
                feature_size=self.feature_size,
                num_timesteps=self.num_timesteps,
                num_states=self.num_classes,
                device=self.device,
            )
        elif model_type == "TransformerGRUD":
            self.model = TransformerGRUD()
        elif model_type == "LSTMVC":
            model_list = []
            num_ensemble = getattr(
                self, "num_ensemble", 1
            )  # Default number of ensemble models
            for _ in range(num_ensemble):
                model = LSTMVC(
                    feature_size=self.feature_size,
                    num_timesteps=self.num_timesteps,
                    num_states=1,
                    device=self.device,
                )
                model_list.append(model)
            self.model = EnsembleModel(
                model_list,
                feature_size=self.feature_size,
                num_timesteps=self.num_timesteps,
                num_states=1,
                device=self.device,
            )
        elif model_type == "LSTM":
            self.model = LSTM(
                num_inputs=self.feature_size,
                num_classes=self.num_classes,
            )
        else:
            raise ValueError(f"Invalid model type ({model_type}).")

        print(f"{model_file_name=}")

        self.verbose_eval = verbose_eval
        self.early_stopping = early_stopping
        self.model_file_name = model_file_name
        self.model_file_name.parent.mkdir(parents=True, exist_ok=True)

        # If using multi-GPU, determine which GPU to use for this trainer
        if self.multi_gpu and torch.cuda.device_count() > 1:
            # Extract device index if device is in format 'cuda:X'
            if isinstance(device, str) and ":" in device:
                device_idx = int(device.split(":")[1])
            else:
                device_idx = 0

            # Set the device for this trainer
            torch.cuda.set_device(device_idx)
            self.log.info(f"Setting CUDA device to {device_idx}")

    def _init_model(self):
        """Initialize the model and prepare it for multi-GPU if needed"""
        # Use the existing PredictWrapper from models.py
        self.model = self.model.to(self.device)

        # Wrap with DataParallel if multi_gpu is enabled
        if self.multi_gpu and torch.cuda.device_count() > 1:
            gpu_count = torch.cuda.device_count()
            self.log.info(f"Using {gpu_count} GPUs for model training")
            self.model = nn.DataParallel(self.model)
            self.model = PredictWrapper(self.model)

    def train_model(
        self,
        train_loader,
        valid_loader,
        test_loader,
        num_epochs,
        lr=0.001,
        weight_decay=0.001,
        use_all_times: bool = True,
    ) -> None:
        """
        Train the model on train loader, perform validation on valid loader. Evaluate
        the model on test loader after the model has been trained.

        Args:
            train_loader:
               DataLoader for training
            valid_loader:
               DataLoader for validation
            test_loader:
               DataLoader for testing
            num_epochs:
               Number of epochs of training
            lr:
               Learning rate
            weight_decay:
               Weight decay
            use_all_times:
               Use all the timestep for training. Otherwise, only use the last timestep.

        """
        # Initialize info print
        print(f"\n{'='*50}")
        print(f"Starting model training: {self.model_type}")
        print(f"Device: {self.device}")
        print(f"Feature size: {self.feature_size}, Timesteps: {self.num_timesteps}")
        print(f"Epochs: {num_epochs}, Learning rate: {lr}")
        print(f"{'='*50}\n")
        
        from utils.utils import set_seed
        set_seed(42)

        # Initialize model for multi-GPU if needed
        self._init_model()

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        train_results_trend = []
        valid_results_trend = []

        best_auc = 0
        for epoch in range(num_epochs):
            # print training info
            print(f"\nEpoch {epoch+1}/{num_epochs} - Training...")

            train_results = self._run_one_epoch(
                train_loader,
                run_train=True,
                optimizer=optimizer,
                use_all_times=use_all_times,
            )

            # print training info
            print(f"Epoch {epoch+1}/{num_epochs} - Validation...")
            valid_results = self._run_one_epoch(
                valid_loader,
                run_train=False,
                optimizer=None,
                use_all_times=use_all_times,
            )
            train_results_trend.append(train_results)
            valid_results_trend.append(valid_results)

            # print training info (always)
            print(f"Epoch {epoch + 1}/{num_epochs} Results:")
            print(f"  Train - Loss: {train_results.epoch_loss:.4f}, Acc: {100 * train_results.accuracy:.2f}%, AUC: {train_results.auc:.4f}")
            print(f"  Valid - Loss: {valid_results.epoch_loss:.4f}, Acc: {100 * valid_results.accuracy:.2f}%, AUC: {valid_results.auc:.4f}")


            if epoch % self.verbose_eval == 0:
                self.log.info(f"Epoch {epoch + 1}")
                self.log.info(f"Training   ===> {train_results}")
                self.log.info(f"Validation ===> {valid_results}")

            if self.early_stopping:
                if valid_results.auc > best_auc:
                    best_auc = valid_results.auc
                    # print training info always
                    print(f"  New best AUC: {best_auc:.4f} - Saving model")
                    torch.save({"model_state": self.model.state_dict()}, str(self.model_file_name))
                else:
                    print(f"  No improvement (Best AUC: {best_auc:.4f})")

        print(f"\n{'='*50}")
        print(f"Training completed. Loading best model...")

        if self.early_stopping:
            # retrieve best model
            self.load_model(train=True)
        else:
            # save the model at the end only
            torch.save(self.model.state_dict(), str(self.model_file_name))


        print(f"Running final evaluation on test set...")
        test_results = self._run_one_epoch(
            test_loader, run_train=False, optimizer=None, use_all_times=use_all_times
        )

        print(f"\nTest Results:")
        print(f"  Loss: {test_results.epoch_loss:.4f}")
        print(f"  Accuracy: {100 * test_results.accuracy:.2f}%")
        print(f"  AUC: {test_results.auc:.4f}")
        print(f"  AUPRC: {test_results.auprc:.4f}")
        print(f"  F1: {test_results.f1:.4f}")
        print(f"  Precision: {test_results.precision:.4f}")
        print(f"  Recall: {test_results.recall:.4f}")
        print(f"{'='*50}\n")
        self.log.info(f"Test ===> {test_results}")

    def load_model(self, train=False) -> None:
        """
        Load the model for the file.
        """
        if not os.path.exists(str(self.model_file_name)):
            print(f"[Warning] No checkpoint found at {self.model_file_name}, skipping model load.")
            return  # checkpoint가 없으면 그냥 넘어감

        checkpoint = torch.load(str(self.model_file_name), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model = self.model.to(self.device)

        if train:
            pass
        else:
            self.model = PredictionDifferenceWrapper(
                self.args, 
                self.model,
                self.num_timesteps, 
                self.args["time_difference"],
                self.feature_size,             
                self.num_classes, 
            )
        # if self.multi_gpu and torch.cuda.device_count() > 1:
        #     self.model = nn.DataParallel(self.model)
        #     self.model = PredictWrapper(self.model)

    def get_test_results(self, test_loader, use_all_times: bool) -> EpochResult:
        """
        Return the test results on the test set.

        Args:
            test_loader:
                The test loader
            use_all_times:
                Whether to output the test results only on the last timesteps.

        Returns:
            An EpochResult object containing all the test results.
        """
        test_results = self._run_one_epoch(
            test_loader, run_train=False, optimizer=None, use_all_times=use_all_times
        )
        return test_results

    def run_inference(
        self, data: DataLoader | torch.Tensor, with_activation=True, return_all=True
    ) -> np.ndarray:
        """
        Run inference.

        Args:
            data:
                The data to be run. Shape of the batch = (num_samples, num_features, num_times)
            with_activation:
                Whether activation should be used.
            return_all:
                Whether return all the timesteps or the last one.

        Returns:
            For binary classification (num_classes <= 2):
                A numpy array of shape (num_samples,) containing probabilities of positive class if with_activation=True,
                or logits if with_activation=False
            For multiclass (num_classes > 2):
                A numpy array of shape (num_samples, num_classes) containing class probabilities if with_activation=True,
                or logits if with_activation=False
        """
        self.model.eval()
        self.model.to(self.device)
        outputs = []

        for batch in data:
            x, mask = batch[0], batch[1]
            x, mask = x.to(self.device), mask.to(self.device)

            probs = self.model.predict(x, mask).detach().cpu().numpy()
            # logits = self.model(x, mask)
            # if self.num_classes <= 2:
            #     logits = logits.squeeze(-1)
            #     if with_activation:
            #         probs = torch.sigmoid(logits)
            # else:
            #     if with_activation:
            #         probs = torch.softmax(logits, dim=1)
            # probs = probs.detach().cpu().numpy()
            outputs.append(probs)
        return np.concatenate(outputs, axis=0)

    def _run_one_epoch(
        self,
        dataloader: DataLoader,
        run_train: bool = True,
        optimizer: Optimizer = None,
        use_all_times: bool = False,
    ) -> EpochResult:
        """
        Run one epoch of forward pass. Run backward and update if run_train is true.
        """
        # Treat num_classes=2 as binary classification
        multiclass = self.num_classes > 2
        self.model = self.model.to(self.device)
        
        mode = "train" if run_train else "eval"
        print(f"  Running in {mode} mode, {'using all times' if use_all_times else 'using last timestep only'}")
        

        if run_train:
            self.model.train()
        else:
            self.model.eval()
        epoch_loss = 0
        batch_count = 0
        total_samples = 0

        if multiclass:
            loss_criterion = torch.nn.CrossEntropyLoss()
            print(f"  Using CrossEntropyLoss for {self.num_classes} classes")
        else:
            loss_criterion = torch.nn.BCEWithLogitsLoss()
            print(f"  Using BCEWithLogitsLoss for binary classification")

        all_labels, all_probs = [], []

        print(f"  Processing {len(dataloader)} batches...")

        for batch in dataloader:
            
            x, mask, labels = batch[0], batch[1], batch[-1]
            x, mask, labels = x.to(self.device), mask.to(self.device), labels.to(self.device)
            
            x = x[:, -self.num_timesteps:]
            mask = mask[:, -self.num_timesteps:]

            # Update batch tracking
            batch_count += 1
            total_samples += x.shape[0]

            if run_train:
                optimizer.zero_grad()

            logits = self.model(x, mask)
            if not multiclass:
                logits = logits.squeeze(-1)
                loss = loss_criterion(logits, labels)
                probs_numpy = torch.sigmoid(logits).detach().cpu().numpy()
            else:
                if logits.dim() == 3:
                    logits = logits.squeeze(1)
                elif logits.dim() == 1:
                    logits = logits.unsqueeze(1)
                labels = labels.long().clamp(0, self.num_classes - 1)

                loss = loss_criterion(logits, labels)
                probs_numpy = torch.nn.functional.softmax(logits, dim=1).detach().cpu().numpy()
                prob_sums = np.sum(probs_numpy, axis=1)
                if not np.allclose(prob_sums, 1.0):
                    print(
                        f"Warning: Probabilities don't sum to 1! Range: {prob_sums.min():.4f} to {prob_sums.max():.4f}"
                    )
                    probs_numpy = probs_numpy / prob_sums[:, np.newaxis]

            epoch_loss += loss.item()
            if run_train:
                loss.backward()
                optimizer.step()

            all_probs.append(probs_numpy)
            all_labels.append(labels.detach().cpu().numpy())

        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"  Processed {total_samples} samples with average loss: {avg_loss:.4f}")

        all_labels = np.concatenate(all_labels).astype(int)
        all_probs = np.concatenate(all_probs)

        print(f"  Computing metrics...")
        print(f"  Labels shape: {all_labels.shape}, unique labels: {np.unique(all_labels)}")
        print(f"  Probs shape: {all_probs.shape}")
        
        # Remove the debug breakpoint
        # import pdb; pdb.set_trace()

        if multiclass:
            # Check if we have all classes represented
            unique_labels = np.unique(all_labels)
            if len(unique_labels) < self.num_classes:
                print(f"Warning: Only {len(unique_labels)} out of {self.num_classes} classes present in data")
                print(f"Present classes: {unique_labels}")
                
                # For ROC AUC, we need to handle missing classes
                # Use label_binarize to ensure consistent format
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(all_labels, classes=range(self.num_classes))
                if y_true_bin.shape[1] == 1:
                    # Binary case after binarization
                    auroc = roc_auc_score(y_true_bin, all_probs[:, 1])
                else:
                    auroc = roc_auc_score(y_true_bin, all_probs, multi_class="ovr")
            else:
                auroc = roc_auc_score(all_labels, all_probs, multi_class="ovr")
                
            auprc = average_precision_score(all_labels, all_probs, average="macro")
            all_preds = np.argmax(all_probs, axis=1)
            f1 = f1_score(all_labels, all_preds, average="macro")
            recall = recall_score(all_labels, all_preds, average="macro")
            precision = precision_score(all_labels, all_preds, average="macro")
            accuracy = float(np.mean(all_labels == all_preds))
        else:
            auroc = roc_auc_score(all_labels.reshape(-1), all_probs.reshape(-1))
            auprc = average_precision_score(all_labels.reshape(-1), all_probs.reshape(-1))

            thresholds = np.linspace(0.01, 0.99, 99)
            f1_scores = []
            for threshold in thresholds:
                preds = (all_probs.reshape(-1) >= threshold).astype(int)
                f1_scores.append(
                    f1_score(all_labels.reshape(-1), preds, zero_division=0)
                )
            optimal_cutoff = thresholds[np.argmax(f1_scores)]

            print(f"  Optimal cutoff: {optimal_cutoff:.4f}")

            all_preds = (all_probs.reshape(-1) >= optimal_cutoff).astype(int)
            f1 = f1_score(all_labels.reshape(-1), all_preds, zero_division=0)
            recall = recall_score(all_labels.reshape(-1), all_preds, zero_division=0)
            precision = precision_score(all_labels.reshape(-1), all_preds, zero_division=0)
            accuracy = float(np.mean(all_labels.reshape(-1) == all_preds))

        return EpochResult(
            epoch_loss=epoch_loss,
            accuracy=accuracy,
            auc=auroc,
            auprc=auprc,
            f1=f1,
            precision=precision,
            recall=recall,
        )

    def calculate_metrics(self, y_true, y_pred_proba, cutoff):
        """
        Calculate classification metrics for a given cutoff.

        Args:
            y_true: Array of true binary labels (0 or 1)
            y_pred_proba: Array of predicted probabilities
            cutoff: Classification cutoff between 0 and 1

        Returns:
            Dictionary with metrics (accuracy, precision, recall, f1)
        """
        y_pred = (y_pred_proba >= cutoff).astype(int)

        # Calculate confusion matrix
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))

        # Calculate metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        accuracy = (tp + tn) / len(y_true)
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        return {
            "cutoff": cutoff,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }


class ModelTrainerWithCv:
    """
    A class for training a separate model for each CV for a dataset.
    """

    def __init__(
        self,
        args,
        dataset: DeltaXAIDataset,
        ckpt_path: pathlib.Path,
        hidden_size: int,
        dropout: float,
        num_layers: int,
        model_type: str = "GRU",
        device: str | torch.device | None = None,
        verbose_eval: int = 10,
        early_stopping: bool = True,
        num_ensemble: int = 10,
        multi_gpu: bool = True,
    ):
        """
        Constructor

        Args:
            dataset:
                The specified dataset.
            hidden_size:
                The size of the hidden units of the models.
            dropout:
                The dropout rate of the models.
            num_layers:
                The number of layers of the models if model type is RNN or LSTM.
            model_type:
                The model type of the models. It can be "RNN", "LSTM" or "CONV".
            device:
                The torch device.
            verbose_eval:
               Training metrics is logged at every given verbose_eval epoch.
            early_stopping:
               Whether apply early stopping or not.
            ckpt_path:
               The ckeckpoint path.
        """
        self.args = args
        self.dataset = dataset
        self.model_path = ckpt_path
        self.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_args = {
            "batch_size": dataset.batch_size,
            "hidden_size": hidden_size,
            "dropout": dropout,
            "num_layers": num_layers,
            "model_type": model_type,
        }
        self.model_trainers: Dict[int, ModelTrainer] = {}
        self.log = logging.getLogger(ModelTrainerWithCv.__name__)

        for cv in self.dataset.cv_to_use():
            self.model_trainers[cv] = ModelTrainer(
                self.args,
                dataset.feature_size,
                dataset.num_timesteps,
                dataset.num_classes,
                dataset.batch_size,
                hidden_size,
                dropout,
                num_layers,
                self.model_path,
                model_type,
                device,
                verbose_eval,
                early_stopping,
                num_ensemble,
                multi_gpu,
            )

    def train_models(
        self, num_epochs, lr=0.001, weight_decay=0.001, use_all_times: bool = True
    ) -> None:
        """
        Train the models on the dataset for each CV. Evaluate the model on the test set afterwards.

        Args:
            num_epochs:
               Number of epochs of training
            lr:
               Learning rate
            weight_decay:
               Weight decay
            use_all_times:
               Use all the timestep for training. Otherwise, only use the last timestep.
        """
        for cv, model_trainer in self.model_trainers.items():
            self.log.info(f"Training model for cv={cv}")
            model_trainer.train_model(
                self.dataset.train_loaders[cv],
                self.dataset.valid_loaders[cv],
                self.dataset.test_loader,
                num_epochs,
                lr,
                weight_decay,
                use_all_times,
            )

    def load_model(self) -> None:
        """
        Load all the models from the disk.
        """
        for cv, model_trainer in self.model_trainers.items():
            model_trainer.load_model()

    def get_test_results(self, use_all_times: bool) -> Dict[int, EpochResult]:
        """
        Return the results of each model on the test sets.

        Args:
            use_all_times:
                Indicates whether we use all timesteps for test results.
        Returns:
            A dictionary from CV to EpochResult indicating the test results for each CV.
        """
        accuracies = {}
        for cv, model_trainer in self.model_trainers.items():
            accuracies[cv] = model_trainer.get_test_results(
                self.dataset.test_loader, use_all_times=use_all_times
            )
        return accuracies

    def run_inference(
        self,
        dataloader: DataLoader,
    ) -> Dict[int, np.ndarray]:
        """
        Run inference using a dataloader.

        Args:
            dataloader: DataLoader containing the data
            with_activation: Whether activation should be used
            return_all: Whether return all timesteps or last one

        Returns:
            Dictionary of CV to numpy arrays of predictions
        """
        return self.model_trainers[0].run_inference(dataloader)
