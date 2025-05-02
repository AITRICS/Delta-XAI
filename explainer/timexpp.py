from __future__ import annotations

import os
import sys
import contextlib
import io
import copy
import numpy as np
import torch
import torch.nn as nn
from pytorch_lightning.utilities.rank_zero import rank_zero_only

from explainer.base import BaseExplainer, ExplainerConfig

try:
    from txai.models.bc_model import (
        TimeXModel,
        AblationParameters,
        transformer_default_args,
    )
    from txai.utils.predictors.loss import Poly1CrossEntropyLoss
    from txai.utils.predictors.loss_cl import LabelConsistencyLoss, EmbedConsistencyLoss
    from txai.utils.predictors.select_models import simloss_on_val_wboth
except ImportError:
    raise ImportError(
        "TimeX++ dependencies not found. Please install the txai package: "
        "pip install git+https://github.com/mims-harvard/TimeX.git"
    )


class TimeXPP(BaseExplainer):
    """
    The explainer for TimeX++ method.

    TimeX++ is a self-explaining model for time series that generates explanations
    through a prototype-based approach with consistency regularization.

    Reference:
    Mujjiga, Vinod, et al. "TimeX++: Self-Explaining Deep Networks for Time Series Classification."
    https://arxiv.org/abs/2310.05337
    """

    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.model = None

        # Default parameters
        self.max_len = 100  # Maximum sequence length
        self.n_classes = 2  # Number of classes
        self.n_prototypes = 50  # Number of prototypes
        self.gsat_r = 0.5  # GSAT r parameter
        self.batch_size = 64  # Batch size for training
        self.lr = 1e-3  # Learning rate
        self.weight_decay = 1e-3  # Weight decay
        self.num_epochs = 50  # Number of training epochs
        self.archtype = (
            "transformer"  # Architecture type: 'transformer', 'lstm', or 'cnn'
        )
        self.d_model = 64  # Model dimension
        self.nhead = 4  # Number of attention heads
        self.nlayers = 1  # Number of transformer layers
        self.dropout = 0.1  # Dropout rate

        # Update parameters from config if available
        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        """Initialize the TimeX++ model"""
        # Set up transformer arguments
        targs = transformer_default_args.copy()
        targs["trans_dim_feedforward"] = 16
        targs["trans_dropout"] = self.dropout
        targs["nlayers"] = self.nlayers
        targs["norm_embedding"] = False

        # Set up ablation parameters
        abl_params = AblationParameters(
            equal_g_gt=False,
            g_pret_equals_g=False,
            label_based_on_mask=True,
            ptype_assimilation=True,
            side_assimilation=True,
            use_ste=True,
            archtype=self.archtype,
        )

        # Set up loss weights
        loss_weight_dict = {"gsat": 1.0, "connect": 1.0}

        # Calculate dataset statistics for mask token
        # Using zeros as default if not available
        X_train = getattr(self, "X_train", None)
        if X_train is not None:
            mu = X_train.mean(dim=1)
            std = X_train.std(unbiased=True, dim=1)
        else:
            mu = torch.zeros(self.d_model)
            std = torch.ones(self.d_model)

        # Initialize TimeX++ model
        self.model = TimeXModel(
            d_inp=self.d_model,
            max_len=self.max_len,
            n_classes=self.n_classes,
            n_prototypes=self.n_prototypes,
            gsat_r=self.gsat_r,
            transformer_args=targs,
            ablation_parameters=abl_params,
            loss_weight_dict=loss_weight_dict,
            masktoken_stats=(mu, std),
        )

        # Move model to device
        self.model.to(self.device)

    @contextlib.contextmanager
    def suppress_output(self):
        """Context manager to suppress all stdout and stderr output"""
        # Save original stdout/stderr
        old_stdout, old_stderr = sys.stdout, sys.stderr
        # Redirect to null device
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

        # Set environment variables to disable output
        os.environ["PYTORCH_ENABLE_PROGRESS_BAR"] = "0"

        # Save original rank_zero_only function
        original_rank_zero_only = rank_zero_only

        # Replace rank_zero_only with a version that does nothing
        def silent_rank_zero_only(fn):
            def wrapped_fn(*args, **kwargs):
                return None

            return wrapped_fn

        # Patch the rank_zero_only function
        rank_zero_only.__code__ = silent_rank_zero_only.__code__

        try:
            yield
        finally:
            # Restore stdout/stderr
            sys.stdout, sys.stderr = old_stdout, old_stderr
            # Restore original rank_zero_only
            rank_zero_only.__code__ = original_rank_zero_only.__code__

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the TimeX++ model on the provided data.

        Args:
            X_train: Training data of shape (batch_size, time_steps, features)
            y_train: Training labels
            X_val: Validation data (optional)
            y_val: Validation labels (optional)
        """
        self.setup_attribution()

        # Store training data for statistics calculation
        self.X_train = X_train.to(self.device)

        # Re-initialize the model with the correct input dimension
        self.d_model = X_train.shape[-1]
        self.max_len = X_train.shape[1]
        self._initialize_explainer()

        # Create times tensor (assuming uniform time steps)
        times_train = (
            torch.arange(X_train.shape[1])
            .unsqueeze(0)
            .repeat(X_train.shape[0], 1)
            .to(self.device)
        )

        # Initialize prototypes
        with self.suppress_output():
            self.model.init_prototypes(
                train=(X_train.to(self.device), times_train, y_train.to(self.device))
            )

        # Set up optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # Set up loss functions
        clf_criterion = Poly1CrossEntropyLoss(
            num_classes=self.n_classes, epsilon=1.0, weight=None, reduction="mean"
        )

        sim_criterion_label = LabelConsistencyLoss()
        sim_criterion_cons = EmbedConsistencyLoss()
        sim_criterion = [sim_criterion_cons, sim_criterion_label]

        # Create data loader
        train_dataset = torch.utils.data.TensorDataset(
            X_train.to(self.device), times_train, y_train.to(self.device)
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )

        # Set up validation data if provided
        val_tuple = None
        if X_val is not None and y_val is not None:
            times_val = (
                torch.arange(X_val.shape[1])
                .unsqueeze(0)
                .repeat(X_val.shape[0], 1)
                .to(self.device)
            )
            val_tuple = (X_val.to(self.device), times_val, y_val.to(self.device))

        # Import training function
        from txai.trainers.train_mv6_consistency import train_mv6_consistency

        # Train the model
        with self.suppress_output():
            selection_criterion = simloss_on_val_wboth(sim_criterion, lam=1.0)

            train_mv6_consistency(
                self.model,
                optimizer=optimizer,
                train_loader=train_loader,
                clf_criterion=clf_criterion,
                sim_criterion=sim_criterion,
                beta_exp=2.0,
                beta_sim=1.0,
                val_tuple=val_tuple,
                num_epochs=self.num_epochs,
                save_path=None,
                train_tuple=(
                    X_train.to(self.device),
                    times_train,
                    y_train.to(self.device),
                ),
                early_stopping=True,
                selection_criterion=selection_criterion,
                label_matching=True,
                embedding_matching=True,
                use_scheduler=True,
                simclr_training=False,
                num_negatives_simclr=32,
            )

        self.cleanup_attribution()

    def attribute(self, input) -> np.ndarray:
        """
        Generate TimeX++ attributions for time series data.

        Args:
            input: A tuple containing (x, mask, timesteps) where:
                - x: Input tensor of shape (batch_size, time_steps, features)
                - mask: Mask tensor of same shape as x
                - timesteps: Timestep information

        Returns:
            Attribution scores as numpy array of same shape as input x
        """
        self.setup_attribution()

        # Check if model is initialized
        if self.model is None:
            raise ValueError("Model not initialized. Call train() first.")

        # Unpack input
        x = input[0]
        x = x.to(self.device)

        # Create times tensor (assuming uniform time steps)
        times = (
            torch.arange(x.shape[1]).unsqueeze(0).repeat(x.shape[0], 1).to(self.device)
        )

        # Get attributions
        with torch.no_grad():
            self.model.eval()
            # TimeX++ returns attributions through the get_mask method
            attributions = self.model.get_mask(x, times)

        self.cleanup_attribution()

        return attributions.cpu().numpy()

    def _get_base_name(self) -> str:
        return "TimeXPP"
