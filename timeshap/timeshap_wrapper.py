# -------------------------
# Library Import
# -------------------------
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from timeshap.wrappers import TorchModelWrapper


# -------------------------
# Defining class for model wrapping
# -------------------------
class MultiInputModelWrapper(TorchModelWrapper):
    """ 
    Custom wrapper for PyTorch model to handle batch processing and predictions
    Extends TorchWrapper to add support for fixed age parameter and device management
    """
    def __init__(self, model, fixed_age, batch_budget=1000, device=None):
        super().__init__(model, batch_budget, device)
        self.device = next(model.parameters()).device   # load model device info
        self.fixed_age = fixed_age.to(self.device)
    
    def predict_last_hs(self, sequences:int, hidden_states=None)->bool:
        """
        Predicts the last hidden states for given sequences

        Args:
            - sequences: Input sequences to prcoess
            - hidden_states: Optional initial hidden states
        
        Returns:
            - Model predictions and optional hidden states
        """
        # Handle tuple input case
        if isinstance(sequences, tuple):
            sequences = sequences[0]
            
        # Convert np.array -> tensor
        if isinstance(sequences, np.ndarray):
            sequences = torch.from_numpy(sequences).float()
        
        # Calculate total size and initialize outputs
        total_size = sequences.size(0)
        outputs = []

        # Process in batches
        for i in range(0, total_size, self.batch_budget):
            batch_end = min(i + self.batch_budget, total_size)
            batch_sequences = sequences[i:batch_end].to(self.device)
            batch_size = batch_sequences.size(0)
            
            # Expand fixed age for batch size
            if len(self.fixed_age.shape) == 1:
                expanded_age = self.fixed_age[0].repeat(batch_size)
            else:
                expanded_age = self.fixed_age.repeat(batch_size)
            expanded_age = expanded_age.to(self.device)

            # Process each model in ensemble
            batch_outputs = []
            for single_model in self.model.model_list:
                single_model.eval()
                with torch.no_grad():
                    if hidden_states is not None:
                        batch_hidden_states = self._slice_hidden_states(hidden_states, i, batch_end)
                        output = single_model(batch_sequences, expanded_age)
                        output = output[0] if isinstance(output, tuple) else output
                    else:
                        output = single_model(batch_sequences, expanded_age)
                    
                    output = output.cpu()
                    batch_outputs.append(output)
            
            # Calculate mean of batch outputs
            batch_final = torch.mean(torch.stack(batch_outputs), dim=0)
            outputs.append(batch_final)

        # Combine all batch results
        final_output = torch.cat(outputs, dim=0)
        
        # Return results with hidden states if provided
        if hidden_states is not None:
            return final_output.numpy(), hidden_states
        else:
            return final_output.numpy()

    def _slice_hidden_states(self, hidden_states, start, end):
        """
        Slice hidden states according to batch indices

        Args:
            - hidden_states: Hidden states to slice
            - start: Start index
            - end: End index
        """
        if isinstance(hidden_states, tuple):
            if isinstance(hidden_states[0], tuple):
                return tuple(tuple(h[:, start:end] for h in hs) for hs in hidden_states)
            else:
                return tuple(h[:, start:end] for h in hidden_states)
        else:
            return hidden_states[:, start:end]
