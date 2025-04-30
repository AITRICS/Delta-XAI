import abc

import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchModel(nn.Module, abc.ABC):
    """
    Class extends torch.nn.Module. Mainly for user to specify the forward with a ``return_all``
    option. The model is supposed to accept inputs of shape (num_samples, num_features, num_times).
    If return_all is True, the output should be of shape (num_samples, num_states, num_times).
    Otherwise, the output should be of shape (num_samples, num_states)
    """

    def __init__(self, feature_size, num_states, hidden_size, device):
        """
        Constructor

        Args:
            feature_size:
               The number of features the model is accepting.
            num_states:
               The number of output nodes.
            hidden_size:
               The hidden size of the model
            device:
               The torch device the model is on.
        """
        super().__init__()
        self.feature_size = feature_size
        self.num_states = num_states
        self.hidden_size = hidden_size
        if self.num_states > 1:
            activation = torch.nn.Softmax(dim=1)
        else:
            activation = torch.nn.Sigmoid()
        self.activation = activation
        self.device = device

    @abc.abstractmethod
    def forward(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
        """
        Specify the forward function for this torch.nn.Module. The forward function should not
        include the activation function at the end. i.e. the output should be in logit space.

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the output of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_states, num_times) if return_all is True. Otherwise,
            a tensor of shape (num_samples, num_states) is returned.
        """

    @abc.abstractmethod
    def encoding(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
        """
        Only get encoding of time series. (Different for each model without CNN)

        Args:
            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the hidden state of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_times, hidden_size) if return_all is True. Otherwise,
            a tensor of shape (num_samples, hidden_size) is returned.
        """

    def predict(
        self, input, mask=None, static=None, delta=None, timesteps=None, return_all=True
    ):
        """
        Apply the activation after the forward function.

            input:
                Shape = (num_samples, num_features, num_times)
            return_all:
                True if we want to get the output of the model only at the last timestep.

        Returns:
            A tensor of shape (num_samples, num_states, num_times) if return_all is True. Otherwise,
            a tensor of shape (num_samples, num_states) is returned.
        """
        return self.activation(
            self.forward(input, mask, static, delta, timesteps, return_all)
        )


class PredictWrapper(nn.Module):
    """
    Wrapper that makes predict method work with DataParallel by redirecting through forward
    """

    def __init__(self, model):
        super(PredictWrapper, self).__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def predict(self, *args, **kwargs):
        kwargs["predict_mode"] = True
        return self.forward(*args, **kwargs)

    def __getattr__(self, name):
        """
        Forward attribute access to the wrapped model
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            # If the attribute doesn't exist in the wrapper, try to get it from the model
            if hasattr(self.model, name):
                return getattr(self.model, name)
            elif hasattr(self.model, "module") and hasattr(
                getattr(self.model, "module"), name
            ):
                return getattr(self.model.module, name)
            else:
                raise AttributeError(
                    f"Neither 'PredictWrapper' nor the wrapped model has attribute '{name}'"
                )


class PredictionDifferenceWrapper(TorchModel):
    def __init__(self, args, model):
        super().__init__(42, 1, 64, 'cuda')
        self.args = args
        self.model = model
        self.window_size = args.window_size  # look-back window size for predictions
        self.td = args.num_last_timesteps  # time difference between predictions

    def encoding(self, input, mask, static=None, delta=None, timesteps=None, return_all=False):
        return self.model.encoding(input, mask, static, delta, timesteps, return_all)

    def predict(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, input, mask, static=None, delta=None, timesteps=None, return_all=False):
        print(f"{input.shape=}")

        cur_input = input
        prev_input = input[:, :-self.td]
        if cur_input.shape[1] > self.window_size:
            cur_input = cur_input[:, -self.window_size:]
        else:
            padding = cur_input[:, 0:1].repeat(1, self.window_size - cur_input.shape[1], 1)
            cur_input = torch.cat([padding, cur_input], dim=1)
        if prev_input.shape[1] > self.window_size:
            prev_input = prev_input[:, :-self.window_size]
        else:
            padding = prev_input[:, 0:1].repeat(1, self.window_size - prev_input.shape[1], 1)
            prev_input = torch.cat([padding, prev_input], dim=1)

        cur_mask = mask
        prev_mask = mask[:, :-self.td]
        if cur_mask.shape[1] > self.window_size:
            cur_mask = cur_mask[:, -self.window_size:]
        else:
            padding = cur_mask[:, 0:1].repeat(1, self.window_size - cur_mask.shape[1], 1)
            cur_mask = torch.cat([padding, cur_mask], dim=1)
        if prev_mask.shape[1] > self.window_size:
            prev_mask = prev_mask[:, :-self.window_size]
        else:
            padding = prev_mask[:, 0:1].repeat(1, self.window_size - prev_mask.shape[1], 1)
            prev_mask = torch.cat([padding, prev_mask], dim=1)

        # Process timesteps if provided
        if timesteps is None:
            timesteps = torch.linspace(0, 1, input.shape[1]).unsqueeze(0).repeat(input.size(0), 1).to(input.device)
        timesteps = timesteps.unsqueeze(-1)
        
        cur_timesteps = timesteps
        prev_timesteps = timesteps[:, :-self.td]
        if cur_timesteps.shape[1] > self.window_size:
            cur_timesteps = cur_timesteps[:, -self.window_size:]
        else:
            padding = cur_timesteps[:, 0:1].repeat(1, self.window_size - cur_timesteps.shape[1], 1)
            cur_timesteps = torch.cat([padding, cur_timesteps], dim=1)
        if prev_timesteps.shape[1] > self.window_size:
            prev_timesteps = prev_timesteps[:, :-self.window_size]
        else:
            padding = prev_timesteps[:, 0:1].repeat(1, self.window_size - prev_timesteps.shape[1], 1)
            prev_timesteps = torch.cat([padding, prev_timesteps], dim=1)

        # import pdb; pdb.set_trace()

        # Stack current and previous data
        stacked_input = torch.cat([cur_input, prev_input], dim=0)
        stacked_mask = torch.cat([cur_mask, prev_mask], dim=0)
        stacked_timesteps = torch.cat([cur_timesteps, prev_timesteps], dim=0)

        # Forward through model in parallel
        stacked_prob = self.activation(self.model(stacked_input, stacked_mask, stacked_timesteps))

        # Split the output back into current and previous
        batch_size = cur_input.size(0)
        cur_prob = stacked_prob[:batch_size]
        prev_prob = stacked_prob[batch_size:]
        
        # Calculate the difference
        prob_diff = cur_prob - prev_prob
        return prob_diff


class EnsembleModel(TorchModel):
    def __init__(self, model_list, feature_size, num_timesteps, num_states, device):
        super().__init__(feature_size, num_states, 64, device)

        self.model_list = model_list

    def forward(
        self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
    ):
        temp_list = []
        for model in self.model_list:
            temp = model(x, mask, delta, age, timesteps, ignore_static, return_all)
            if len(temp.shape) > 1:
                temp = temp.squeeze(1)
            temp_list.append(temp)

        # Apply sigmoid after stacking
        stacked_outputs = torch.sigmoid(torch.stack(temp_list, 1))

        # Apply sigmoid after mean
        output = torch.sigmoid(torch.mean(stacked_outputs, 1, keepdim=True))
        return output

    def encoding(
        self, x, mask, delta, age, timesteps=None, ignore_static=False, return_all=False
    ):
        """
        Get encoding from ensemble model by averaging encodings from individual models.

        Args:
            x: Input tensor
            mask: Mask tensor
            delta: Delta tensor
            age: Age tensor
            timesteps: Optional timesteps
            ignore_static: Whether to ignore static features
            return_all: Whether to return all timesteps

        Returns:
            Averaged encoding from all models
        """
        encoding_list = []
        for model in self.model_list:
            encoding = model.encoding(
                x, mask, age, timesteps, ignore_static, return_all
            )
            encoding_list.append(encoding)

        # Average encodings from all models
        output = torch.mean(torch.stack(encoding_list, 1), 1, keepdim=True)
        return output
