import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Union, Any

class CNN(nn.Module):
    def __init__(self, num_inputs: int, num_classes: int, dim: int = 128) -> None:
        """
        Initialize CNN model designed for time series classification
        
        Args:
            num_inputs (int): Number of input features (feature size)
            num_classes (int): Number of output classes
            dim (int): Dimension of hidden layers (default: 128)
        """
        super().__init__()
        # Store number of classes (used by explainers)
        self.num_states = num_classes
        
        self.encoder = nn.Sequential(
            nn.Conv1d(num_inputs, out_channels=dim, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),  
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2), 
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), 
        )
        
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),  
            nn.ReLU(),
            nn.Linear(dim, num_classes), 
        )
        
        self.sigmoid = nn.Sigmoid()

    def forward(
        self, 
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        get_agg_embed: bool = False,
        captum_input: bool = False,
        show_sizes: bool = False,
        predict_mode = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass through the CNN model
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, time_steps, features)
            mask (torch.Tensor, optional): Padding mask (not used in CNN)
            timesteps (torch.Tensor, optional): Time information (not used in CNN)
            get_embedding (bool): Whether to return embeddings
            get_agg_embed (bool): Whether to return both aggregated and full embeddings
            captum_input (bool): Flag for captum compatibility
            show_sizes (bool): Whether to print shape information for debugging
            
        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]: 
                Model predictions or embeddings based on parameters
        """
        # Input x shape: (B, T, F)
        # Convert to (B, F, T) for Conv1d operations
        x = x.transpose(1, 2)
        
        # Add padding if sequence length is less than 8
        if x.shape[-1] < 8:
            # Pad to minimum length of 8 with zeros
            x = F.pad(x, (0, 8 - x.shape[-1]), mode="constant", value=0)

        if show_sizes:
            print(f"input {x.shape=}")

        # Extract features through encoder
        embedding = self.encoder(x)  # Output shape: (B, dim)

        if show_sizes:
            print(f"embedding {embedding.shape=}")

        # Apply classification through MLP
        out = self.mlp(embedding)  # Output shape: (B, n_classes)
        
        if show_sizes:
            print(f"{out.shape=}")
            
        if predict_mode:
            if self.num_states >= 2:
                out = torch.softmax(out, dim=-1)
            else:
                out = self.sigmoid(out)

        # Determine return type
        if get_embedding:
            return out, embedding
        elif get_agg_embed:
            # For compatibility with Transformer interface
            return out, embedding, embedding
        else:
            return out

    def predict(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        **kwargs: Any
    ) -> torch.Tensor:
        """
        Prediction method - called by explainers
        
        Args:
            x: Input data
            mask: Mask (optional)
            timesteps: Time information (optional)
            **kwargs: Additional arguments
            
        Returns:
            torch.Tensor: Model predictions
        """
        return self.forward(x, mask=mask, timesteps=timesteps, predict_mode=True, **kwargs)


# Wrapper class for backward compatibility with previous interface
class ConvClassifier(nn.Module):
    def __init__(
        self,
        feature_size: int,
        num_states: int,
        hidden_size: int = 128,
        kernel_size: int = 7,
        device: Optional[torch.device] = None
    ) -> None:
        """
        Initialize ConvClassifier - wrapper class for CNN model
        
        Args:
            feature_size (int): Number of input features
            num_states (int): Number of output classes
            hidden_size (int): Size of hidden layers (default: 128)
            kernel_size (int): Size of convolutional kernel (default: 7, not used currently)
            device (torch.device): Device to run model on (default: auto-detect)
        """
        super().__init__()
        self.feature_size = feature_size
        self.num_states = num_states
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create actual CNN model instance
        self.model = CNN(
            num_inputs=feature_size,
            num_classes=num_states,
            dim=hidden_size
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        **kwargs: Any
    ) -> torch.Tensor:
        """
        Forward function - passes input to internal CNN model
        
        Args:
            x (torch.Tensor): Input tensor
            mask (torch.Tensor, optional): Mask (not used in CNN)
            **kwargs: Additional arguments to pass to CNN model
            
        Returns:
            torch.Tensor: Model outputs
        """
        return self.model(x, mask, **kwargs)

    def predict(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Prediction function - calls forward on internal CNN model
        
        Args:
            x: Input data
            mask: Mask (optional)
            
        Returns:
            torch.Tensor: Model predictions
        """
        return self.model.predict(x, mask)
