import pathlib
import logging
from typing import Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tint.models import Net

from explainer.base import BaseExplainer
from utils.utils import create_cur_and_prev_input


class JointFeatureGenerator(nn.Module):
    def __init__(
        self,
        rnn_hidden_size: int = 100,
        dist_hidden_size: int = 10,
        latent_size: int = 100,
    ):
        super(JointFeatureGenerator, self).__init__()
        self.rnn_hidden_size = rnn_hidden_size
        self.dist_hidden_size = dist_hidden_size
        self.latent_size = latent_size

        self.register_module("rnn", None)
        self.register_module("dist_predictor", None)
        self.register_module("cov_generator", None)
        self.register_module("mean_generator", None)

        self.feature_size = None

    def init(self, feature_size):
        # Generates the parameters of the distribution
        self.rnn = nn.GRU(feature_size, self.rnn_hidden_size, batch_first=True)
        for layer_p in self.rnn._all_weights:
            for p in layer_p:
                if "weight" in p:
                    nn.init.normal_(self.rnn.__getattr__(p), 0.0, 0.02)

        self.dist_predictor = nn.Sequential(
            nn.Linear(self.rnn_hidden_size, self.dist_hidden_size),
            nn.Tanh(),
            nn.BatchNorm1d(num_features=self.dist_hidden_size),
            nn.Linear(self.dist_hidden_size, self.latent_size * 2),
            nn.Tanh(),
        )

        self.cov_generator = nn.Sequential(
            nn.Linear(self.latent_size, self.dist_hidden_size),
            nn.Tanh(),
            nn.BatchNorm1d(num_features=self.dist_hidden_size),
            nn.Linear(self.dist_hidden_size, feature_size**2),
            nn.ReLU(),
        )

        self.mean_generator = nn.Sequential(
            nn.Linear(self.latent_size, self.dist_hidden_size),
            nn.Tanh(),
            nn.BatchNorm1d(num_features=self.dist_hidden_size),
            nn.Linear(self.dist_hidden_size, feature_size),
        )

        self.feature_size = feature_size

    def likelihood_distribution(self, past: torch.Tensor):
        all_encoding, encoding = self.rnn(past)
        h = encoding.view(encoding.size(1), -1)

        # Find the distribution of the latent variable Z
        mu_std = self.dist_predictor(h)
        mu = mu_std[:, : mu_std.shape[1] // 2]
        std = mu_std[:, mu_std.shape[1] // 2 :]

        # sample Z from the distribution
        z = mu + std * torch.randn_like(mu)

        # Generate the distribution P(X|H,Z)
        mean = self.mean_generator(z)
        cov_noise = (
            torch.eye(self.feature_size).unsqueeze(0).repeat(len(z), 1, 1) * 1e-5
        ).to(z.device)
        a = self.cov_generator(z).view(
            -1, self.feature_size, self.feature_size
        )
        covariance = torch.bmm(a, torch.transpose(a, 1, 2)) + cov_noise
        return mean, covariance

    def forward(self, past: torch.Tensor):
        mean, covariance = self.likelihood_distribution(past)
        likelihood = torch.distributions.MultivariateNormal(
            loc=mean,
            covariance_matrix=covariance,
        )
        return likelihood.rsample()

    def forward_conditional(
        self,
        past: torch.Tensor,
        current: torch.Tensor,
        sig_inds: list,
    ):
        if current.shape[-1] == len(sig_inds):
            return current, current
        if len(current.shape) == 1:
            current = current.unsqueeze(0)

        # Compute mean and covariance of X_t given the past
        mean, covariance = self.likelihood_distribution(past)  # P(X_t|X_0:t-1)

        # Get explored and ignored features indices
        sig_inds_comp = list(set(range(past.shape[-1])) - set(sig_inds))
        ind_len = len(sig_inds)
        ind_len_not = len(sig_inds_comp)

        x_ind = current[:, sig_inds].view(-1, ind_len)
        mean_1 = mean[:, sig_inds_comp].view(-1, ind_len_not)
        cov_1_2 = covariance[:, sig_inds_comp, :][:, :, sig_inds].view(
            -1, ind_len_not, ind_len
        )
        cov_2_2 = covariance[:, sig_inds, :][:, :, sig_inds].view(
            -1, ind_len, ind_len
        )
        cov_1_1 = covariance[:, sig_inds_comp, :][:, :, sig_inds_comp].view(
            -1, ind_len_not, ind_len_not
        )

        mean_cond = mean_1 + torch.bmm(
            (torch.bmm(cov_1_2, torch.inverse(cov_2_2))),
            (x_ind - mean[:, sig_inds]).view(-1, ind_len, 1),
        ).squeeze(-1)
        covariance_cond = cov_1_1 - torch.bmm(
            torch.bmm(cov_1_2, torch.inverse(cov_2_2)), torch.transpose(cov_1_2, 2, 1)
        )

        # Add regularization to ensure positive definiteness
        eps = 1e-5
        reg_matrix = torch.eye(ind_len_not, device=covariance_cond.device).unsqueeze(0).repeat(covariance_cond.shape[0], 1, 1) * eps
        
        # Add regularization and ensure symmetry
        covariance_cond = covariance_cond + reg_matrix
        covariance_cond = 0.5 * (covariance_cond + covariance_cond.transpose(1, 2))

        # P(x_{-i,t}|x_{i,t})
        likelihood = torch.distributions.multivariate_normal.MultivariateNormal(
            loc=mean_cond.squeeze(-1), covariance_matrix=covariance_cond
        )
        sample = likelihood.rsample()

        full_sample = current.clone()
        full_sample[:, sig_inds_comp] = sample

        return full_sample, mean[:, sig_inds_comp]


class JointFeatureGeneratorNet(Net):
    def __init__(
        self,
        rnn_hidden_size: int = 100,
        dist_hidden_size: int = 10,
        latent_size: int = 100,
        optim: str = "adam",
        lr: float = 0.001,
        lr_scheduler: Union[dict, str] = None,
        lr_scheduler_args: dict = None,
        l2: float = 0.0,
        path: Union[str, pathlib.Path] = None,
    ):
        generator = JointFeatureGenerator(
            rnn_hidden_size=rnn_hidden_size,
            dist_hidden_size=dist_hidden_size,
            latent_size=latent_size,
        )

        super().__init__(
            layers=generator,
            loss=None,
            optim=optim,
            lr=lr,
            lr_scheduler=lr_scheduler,
            lr_scheduler_args=lr_scheduler_args,
            l2=l2,
        )
        
        # Store the path
        self.path = pathlib.Path(path) if path is not None else None

    def step(self, batch, batch_idx, stage, t):
        import logging
        logger = logging.getLogger("JointFeatureGeneratorNet.step")
        
        # Extract x from batch, with logging
        if isinstance(batch, list) and len(batch) > 0:
            x = batch[0]
        else:
            x = batch
        
        # Ensure x is on the correct device
        device = next(self.parameters()).device
        if isinstance(x, torch.Tensor):
            x = x.to(device)
        else:
            return torch.tensor(1.0, requires_grad=True, device=device)
        
        # Check if t is valid
        if len(x.shape) < 2 or t >= x.shape[1]:
            logger.error(f"Invalid t={t} for shape {x.shape}")
            if len(x.shape) >= 2:
                t = min(4, x.shape[1]-1)  # Use a safe t value
            else:
                logger.error("Cannot proceed with invalid tensor shape")
                return torch.tensor(1.0, requires_grad=True, device=device)
        
        # Try to compute mean and covariance
        try:
            mean, covariance = self.net.likelihood_distribution(x[:, :t, ...])
            # logger.info(f"Computed mean shape={mean.shape}, cov shape={covariance.shape}")
        except Exception as e:
            logger.error(f"Error in likelihood_distribution: {str(e)}")
            return torch.tensor(1.0, requires_grad=True, device=device)
        
        # Compute loss with simple regularization
        try:
            # Add regularization to covariance
            batch_size = mean.shape[0]
            feature_size = mean.shape[1]
            identity = torch.eye(feature_size, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            covariance = covariance + identity * 0.01
            
            # Create distribution
            dist = torch.distributions.MultivariateNormal(
                loc=mean,
                covariance_matrix=covariance
            )
            
            # Compute loss
            loss = -dist.log_prob(x[:, t, ...]).mean()
            # logger.info(f"Computed loss: {loss.item()}")
            return loss
        except Exception as e:
            logger.error(f"Error in loss computation: {str(e)}")
            return torch.tensor(1.0, requires_grad=True, device=device)

    def training_step(self, batch, batch_idx):
        # Debug information about the batch
        import logging
        logger = logging.getLogger("JointFeatureGeneratorNet")
        
        # Log batch type and structure
        logger.info(f"Batch type: {type(batch)}")
        if isinstance(batch, (list, tuple)):
            logger.info(f"Batch length: {len(batch)}")
            for i, item in enumerate(batch):
                logger.info(f"  Item {i} type: {type(item)}")
                if hasattr(item, 'shape'):
                    logger.info(f"  Item {i} shape: {item.shape}")
                elif isinstance(item, (list, tuple)):
                    logger.info(f"  Item {i} length: {len(item)}")
                    if len(item) > 0:
                        logger.info(f"    First element type: {type(item[0])}")
                        if hasattr(item[0], 'shape'):
                            logger.info(f"    First element shape: {item[0].shape}")
        
        # Simple implementation that handles tensor input directly
        # This avoids all the complex conversions that might be causing issues
        if isinstance(batch, tuple) and len(batch) > 0:
            # PyTorch DataLoader typically returns a tuple of tensors
            x = batch[0]
        elif isinstance(batch, list) and len(batch) > 0:
            # Handle list of tensors
            x = batch[0]
        else:
            # Assume batch is the tensor itself
            x = batch
        
        # Make sure x is a tensor
        if not isinstance(x, torch.Tensor):
            logger.error(f"Failed to extract tensor from batch: {type(x)}")
            # Create a dummy tensor to avoid crashing
            # This will produce a bad loss but at least we can see the logs
            device = next(self.parameters()).device
            x = torch.ones(1, 10, self.net.feature_size, device=device)
            t = 5
        else:
            # Get a valid time step
            if len(x.shape) >= 2 and x.shape[1] > 4:
                t = 4  # Use a fixed small index to avoid issues
            else:
                # If shape is too small, use a safe default
                t = 0
                logger.error(f"Input tensor has invalid shape: {x.shape}")
        
        # Try to pass the tensor to step function
        try:
            loss = self.step(batch=[x], batch_idx=batch_idx, stage="train", t=t)
            self.log("train_loss", loss)
            return loss
        except Exception as e:
            logger.error(f"Error in step function: {str(e)}")
            # Return a dummy loss to avoid crashing during debugging
            return torch.tensor(1.0, requires_grad=True, device=x.device)

    def validation_step(self, batch, batch_idx):
        """
        Validation step for the generator.
        
        Args:
            batch: A tuple or list containing the batch data
            batch_idx: Index of the current batch
        """
        import logging
        logger = logging.getLogger("JointFeatureGeneratorNet.validation_step")
        
        try:
            # Extract x from batch
            if isinstance(batch, (tuple, list)) and len(batch) > 0:
                x = batch[0]
            else:
                logger.error(f"Invalid batch format: {type(batch)}")
                return torch.tensor(0.0, device=self.device)
            
            # Ensure x is a tensor and on the correct device
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, device=self.device)
            
            # Get shape for random time step selection
            if len(x.shape) >= 2:
                t = torch.randint(low=4, high=x.shape[1], size=(1,)).item()
            else:
                logger.warning(f"Unexpected tensor shape: {x.shape}")
                t = 4  # Use the minimum value as fallback
            
            # Create a new batch with the tensor
            tensor_batch = [x]
            if isinstance(batch, (tuple, list)) and len(batch) > 1:
                for i in range(1, len(batch)):
                    if isinstance(batch[i], (list, tuple)):
                        tensor_batch.append(torch.tensor(batch[i], device=x.device))
                    else:
                        tensor_batch.append(batch[i])
            
            loss = self.step(batch=tensor_batch, batch_idx=batch_idx, stage="val", t=t)
            self.log("val_loss", loss)
            return loss
            
        except Exception as e:
            logger.error(f"Error in validation_step: {str(e)}")
            return torch.tensor(0.0, device=self.device)

    def test_step(self, batch, batch_idx):
        # Handle the case when batch is a list of lists instead of tensors
        if isinstance(batch[0], list):
            # Convert to tensor if it's a list
            x = torch.tensor(batch[0]) if isinstance(batch[0], list) else batch[0]
        else:
            x = batch[0]
        
        # Ensure x is on the correct device
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, device=self.device)
        
        # Get time step
        if len(x.shape) >= 2:
            t = x.shape[1] - 1
        else:
            # Fallback if shape is unexpected
            t = 4  # Use minimum value as fallback
        
        # Create a new batch with the tensor
        tensor_batch = [x]
        if len(batch) > 1:
            for i in range(1, len(batch)):
                if isinstance(batch[i], list):
                    tensor_batch.append(torch.tensor(batch[i], device=x.device))
                else:
                    tensor_batch.append(batch[i])
        
        loss = self.step(batch=tensor_batch, batch_idx=batch_idx, stage="test", t=t)
        self.log("test_loss", loss)

    def train_generator(self, train_loader, valid_loader, num_epochs):
        """
        Train the generator using the provided data loaders.
        
        Args:
            train_loader: List containing DataLoader for training data
            valid_loader: List containing DataLoader for validation data
            num_epochs: Number of epochs to train for
            
        Returns:
            GeneratorTrainingResults object containing training metrics
        """
        import logging
        logger = logging.getLogger("JointFeatureGeneratorNet.train_generator")
        
        # Initialize training metrics arrays
        train_loss_trends = np.zeros((1, num_epochs + 1))
        valid_loss_trends = np.zeros((1, num_epochs + 1))
        best_epochs = np.zeros(1, dtype=int)
        
        # Log the path if it exists
        if hasattr(self, 'path') and self.path is not None:
            logger.info(f"Model save path: {self.path / 'joint_generator'}")
        else:
            logger.warning("No save path provided, model checkpoints will not be saved")

        # Move model to device
        self.to(self.device)
        
        # Initialize optimizer
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.l2)
        
        best_loss = float('inf')
        best_epoch = -1
        
        # Get the actual DataLoader objects from the lists
        train_dataloader = train_loader[0] if isinstance(train_loader, list) else train_loader
        valid_dataloader = valid_loader[0] if isinstance(valid_loader, list) else valid_loader
        
        # Training loop
        for epoch in range(num_epochs + 1):
            # Training phase
            self.train()
            train_loss = 0
            batch_count = 0
            
            # Iterate over training data
            for batch_idx, batch in enumerate(train_dataloader):
                try:
                    # Extract x from batch
                    if isinstance(batch, (tuple, list)) and len(batch) > 0:
                        x = batch[0]
                    else:
                        logger.error(f"Invalid batch format: {type(batch)}")
                        continue
                    
                    # Ensure x is a tensor and on the correct device
                    if not isinstance(x, torch.Tensor):
                        x = torch.tensor(x, device=self.device)
                    else:
                        x = x.to(self.device)
                    
                    # Get shape for random time step selection
                    if len(x.shape) >= 2:
                        t = torch.randint(low=4, high=x.shape[1], size=(1,)).item()
                    else:
                        logger.warning(f"Unexpected tensor shape: {x.shape}")
                        t = 4  # Use the minimum value as fallback
                    
                    # Create a new batch with the tensor
                    tensor_batch = [x]
                    if isinstance(batch, (tuple, list)) and len(batch) > 1:
                        for i in range(1, len(batch)):
                            if isinstance(batch[i], (list, tuple)):
                                tensor_batch.append(torch.tensor(batch[i], device=x.device))
                            else:
                                tensor_batch.append(batch[i])
                    
                    optimizer.zero_grad()
                    loss = self.step(batch=tensor_batch, batch_idx=batch_idx, stage="train", t=t)
                    if isinstance(loss, torch.Tensor):
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item()
                        batch_count += 1
                except Exception as e:
                    logger.error(f"Error in training batch {batch_idx}: {str(e)}")
                    continue
            
            train_loss = train_loss / batch_count if batch_count > 0 else float('inf')
            train_loss_trends[0, epoch] = train_loss
            
            # Validation phase
            self.eval()
            valid_loss = 0
            batch_count = 0
            
            with torch.no_grad():
                # Iterate over validation data
                for batch_idx, batch in enumerate(valid_dataloader):
                    x = batch[0].to(self.device)
                    t = torch.randint(low=4, high=x.shape[1], size=(1,)).item()
                    loss = self.step(batch=x, batch_idx=batch_idx, stage="val", t=t)
                    valid_loss += loss.item()
                    batch_count += 1
            
            valid_loss = valid_loss / batch_count if batch_count > 0 else float('inf')
            valid_loss_trends[0, epoch] = valid_loss
            
            # Log progress
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}")
                logger.info(f"Training Loss: {train_loss:.6f}")
                logger.info(f"Validation Loss: {valid_loss:.6f}")
            
            # Update the model saving logic to check for path
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                if hasattr(self, 'path') and self.path is not None:
                    try:
                        # Save model state
                        save_path = self.path / "joint_generator"
                        save_path.mkdir(parents=True, exist_ok=True)
                        torch.save(self.net.state_dict(), str(save_path / f"len_{self.net.feature_size}.pt"))
                        logger.info(f"Saved checkpoint at epoch {epoch}")
                    except Exception as e:
                        logger.error(f"Error saving model: {str(e)}")
                else:
                    logger.warning("Skipping model save - no save path provided")
        
        best_epochs[0] = best_epoch
        
        # Return training results
        from models.generator import GeneratorTrainingResults
        return GeneratorTrainingResults(
            name="joint_generator",
            train_loss_trends=train_loss_trends,
            valid_loss_trends=valid_loss_trends,
            best_epochs=best_epochs
        )


def kl_multilabel(p1, p2, reduction="none"):
    # treats each column as separate class and calculates KL over the class,
    # sums it up and sends batched
    n_classes = p1.shape[1]
    total_kl = torch.zeros(p1.shape).to(p1.device)

    for n in range(n_classes):
        p2_tensor = torch.stack([p2[:, n], 1 - p2[:, n]], dim=1)
        p1_tensor = torch.stack([p1[:, n], 1 - p1[:, n]], dim=1)
        kl = F.kl_div(torch.log(p2_tensor), p1_tensor, reduction=reduction)
        total_kl[:, n] = torch.sum(kl, dim=1)

    return total_kl


class FIT(BaseExplainer):
    def __init__(
        self,
        config,
        device=None,
        feature_size=None,
        data_name=None,
        path=None,
        num_samples=10,
        counterfactual_strategy="generator",
        feature_strategies=None,
        distance_metric="kl",
        train_loader=None,
        valid_loader=None,
        **kwargs
    ):
        super().__init__(config)
        
        # Use either passed parameters or extract from config
        self.device = device if device is not None else getattr(config, "device", torch.device("cpu"))
        self.feature_size = feature_size if feature_size is not None else getattr(config, "feature_size", None)
        self.data_name = data_name if data_name is not None else getattr(config, "data_name", None)
        self.path = path if path is not None else getattr(config, "path", None)
        
        # Convert path to Path object if needed
        if self.path is not None and not isinstance(self.path, pathlib.Path):
            self.path = pathlib.Path(self.path)
        
        # Additional parameters
        self.n_samples = num_samples
        self.counterfactual_strategy = counterfactual_strategy  # Should always be "generator" 
        self.feature_strategies = feature_strategies
        self.distance_metric = distance_metric
        
        # Ensure path is set for generator
        if self.path is None:
            raise ValueError("Path must be provided for generator loading")
        
        # Set feature strategies
        if self.feature_strategies is None and self.feature_size is not None:
            self.feature_strategies = {
                i: self.counterfactual_strategy for i in range(self.feature_size)
            }
        
        # Setup logging
        self.log = logging.getLogger(FIT.__name__)
        
        # Initialize generator if needed
        self.generator = None
        if self.feature_size is not None:
            self._init_generators()
            # Automatically load generators
            self.load_generators(train_loader=train_loader, valid_loader=valid_loader)
        else:
            raise ValueError("feature_size must be provided for generator initialization")
        
        # Log any unused kwargs
        if len(kwargs) > 0:
            self.log.warning(f"Unused kwargs: {kwargs}")

    def _initialize_explainer(self) -> None:
        pass

    def _model_predict(self, x, mask=None, timesteps=None):
        p = self.base_model.single_model.predict(x, mask, timesteps, return_all=False)
        return p

    def _init_generators(self):
        gen_path = self.path / "joint_generator"
        gen_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize generator using the JointFeatureGeneratorNet class defined in this file
        self.generator = JointFeatureGeneratorNet(
            rnn_hidden_size=self.feature_size * 3,
            dist_hidden_size=self.feature_size * 2,
            latent_size=self.feature_size * 3,
            path=self.path,
        )
        
        # Initialize the generator with our feature size
        self.generator.net.init(feature_size=self.feature_size)
        
        # Ensure the generator is on the correct device
        self.generator.to(self.device)

    def train_generators(self, train_loader, valid_loader, num_epochs=300):
        """Train the joint feature generator"""
        if self.generator is None:
            self._init_generators()
        return self.generator.train_generator(train_loader, valid_loader, num_epochs)

    def test_generators(self, test_loader):
        """Test the joint feature generator"""
        if self.generator is None:
            self.log.warning("Generator not initialized for testing")
            return float('inf')
        
        # Test the generator
        test_losses = []
        for batch in test_loader:
            loss = self.generator.step(batch, 0, "test", self.feature_size-1)
            test_losses.append(loss.item())
        
        test_loss = np.mean(test_losses)
        self.log.info(f"Joint Generator Test Loss: {test_loss}")
        return test_loss

    def load_generators(self, train_loader=None, valid_loader=None, num_epochs=300):
        """
        Load joint feature generators or train if they don't exist
        
        Args:
            train_loader: Optional dataloader for training if generator doesn't exist
            valid_loader: Optional dataloader for validation if generator doesn't exist
            num_epochs: Number of epochs to train for if needed
        """
        # Ensure generator is initialized
        if self.generator is None:
            self._init_generators()
        
        # Make sure generator is on the correct device
        self.generator.to(self.device)
        
        # Create model save directory if it doesn't exist
        model_path = self.path / "joint_generator"
        model_path.mkdir(parents=True, exist_ok=True)
        
        # Get model filename based on feature size
        model_file = model_path / f"len_{self.feature_size}.pt"
        
        if model_file.exists():
            # Load the generator state dict
            self.log.info(f"Loading joint generator from {model_file}")
            state_dict = torch.load(model_file, map_location=self.device)
            self.generator.net.load_state_dict(state_dict)
            self.generator.eval()
            self.log.info("Successfully loaded pre-trained joint generator")
        else:
            if train_loader is not None and valid_loader is not None:
                self.log.info(f"Generator file {model_file} not found. Training a new joint generator...")
                self.train_generators(train_loader, valid_loader, num_epochs)
                
                # Save the trained generator
                torch.save(self.generator.net.state_dict(), model_file)
                self.log.info(f"Saved new joint generator to {model_file}")
            else:
                raise FileNotFoundError(
                    f"Generator file {model_file} not found and no data loaders provided for training! "
                    "Cannot proceed without generator."
                )

    def attribute(self, input):
        """
        Generate attributions using FIT method
        """
        x, mask = input[0], input[1]
        x, mask = x.to(self.device), mask.to(self.device)
        batch_size, t_len, n_features = x.shape
        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        score = torch.zeros_like(x)
        
        # Ensure generator is available
        if self.generator is None:
            raise ValueError("Generator is not initialized! Cannot generate attributions.")
        
        # Put generator in evaluation mode
        self.generator.net.eval()

        cur_x, prev_x = create_cur_and_prev_input(x, self.base_model.window_size, self.base_model.td)
        cur_mask, prev_mask = create_cur_and_prev_input(mask, self.base_model.window_size, self.base_model.td)
        
        p_y_t = self._model_predict(cur_x, cur_mask, timesteps)
        p_y_tm1 = self._model_predict(prev_x, prev_mask, timesteps)
        
        for t in range(t_len - self.base_model.td, t_len):
            for i in range(n_features):
                div_all = []
                
                for _ in range(self.n_samples):
                    x_hat = x.clone()
                    mask_t = mask.clone()
                    ts_t = timesteps.clone()

                    x_hat_t, _ = self.generator.net.forward_conditional(x[:, :t, :], x[:, t, :], [i])
                    x_hat[:, t, :] = x_hat_t
                    
                    y_hat_t = self._model_predict(x_hat, mask_t, ts_t)
                    
                    if self.distance_metric == "kl":
                        div = torch.sum(torch.nn.functional.kl_div(torch.log(p_y_tm1), p_y_t, reduction="none"), -1) - torch.sum(torch.nn.functional.kl_div(torch.log(y_hat_t), p_y_t, reduction="none"), -1)
                        div_all.append(div.cpu().detach())
                    elif self.distance_metric == "mean_divergence":
                        div = torch.abs(y_hat_t - p_y_t)
                        div_all.append(torch.mean(div.detach().cpu(), -1))
                
                e_div = torch.stack(div_all).mean(0)
                
                if self.distance_metric == "kl":
                    score[:, t, i] = 2.0 / (1 + torch.exp(-5 * e_div)) - 1
                elif self.distance_metric == "mean_divergence":
                    score[:, t, i] = 1 - e_div
        return score

    def get_name(self) -> str:
        return "FIT"
    
    def _get_base_name(self) -> str:
        return "FIT"
