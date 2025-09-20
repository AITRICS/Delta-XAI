import abc

import torch
import torch.nn as nn
import torch.nn.functional as F
import pdb

from utils.utils import create_cur_and_prev_input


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
    def __init__(self, args, model, window_size, time_difference, feature_size, num_states):
        super().__init__(feature_size, num_states, 64, 'cuda')
        self.args = args
        self.single_model = model
        self.window_size = window_size  # look-back window size for predictions
        self.td = time_difference  # time difference between predictions

    def forward(self, input, mask, static=None, delta=None, timesteps=None, return_all=False):
        B, _, F = input.shape
        
        # Preallocate tensors for stacking
        stacked_input = torch.zeros((2 * B, self.window_size, F), dtype=input.dtype, device=input.device)
        stacked_mask = torch.zeros((2 * B, self.window_size, F), dtype=mask.dtype, device=mask.device)
        
        cur_x, prev_x = create_cur_and_prev_input(input, self.window_size, self.td)
        cur_mask, prev_mask = create_cur_and_prev_input(mask, self.window_size, self.td)
        
        stacked_input[:B] = cur_x
        stacked_input[B:] = prev_x

        stacked_mask[:B] = cur_mask
        stacked_mask[B:] = prev_mask

        # Run prediction on stacked data
        stacked_prob = self.single_model.predict(stacked_input, stacked_mask)
        
        # Calculate difference
        cur_prob = stacked_prob[:B]
        prev_prob = stacked_prob[B:]
        
        prob_diff = cur_prob - prev_prob
        return prob_diff

    def predict(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def encoding(self, input, mask, static=None, delta=None, timesteps=None, return_all=False):
        return self.single_model.encoding(input, mask, static, delta, timesteps, return_all)


class TimeXPredictionDifferenceWrapper(TorchModel):
    def __init__(self, args, model):
        super().__init__(42, 1, 64, 'cuda')
        self.args = args
        self.single_model = model
        self.window_size = args.window_size  # look-back window size for predictions
        self.td = args.time_difference  # time difference between predictions

    def forward(self, input, time, captum_input=False, get_embedding=False, get_agg_embed=False):
        #if timesteps is None:
        #    timesteps = torch.linspace(0, 1, input.shape[1]).unsqueeze(0).repeat(input.size(0), 1).to(input.device)
        #timesteps = timesteps.unsqueeze(-1)

        cur_input = input[:, -self.window_size:].clone()
        #cur_timesteps = timesteps.clone()
        #if cur_input.shape[1] > self.window_size:
        #    cur_input = cur_input[:, -self.window_size:]
        #    cur_timesteps = cur_timesteps[:, -self.window_size:]

        prev_input = input[:, -(self.window_size+self.td):-self.td, :].clone()
        #prev_input = input.clone()
        #prev_input[:, self.td:, :] = input[:, :-self.td, :]
        #prev_timesteps = timesteps.clone()
        #prev_timesteps[:, self.td:, :] = timesteps[:, :-self.td, :]
        #if prev_input.shape[1] > self.window_size:
        #    prev_input = prev_input[:, :-self.window_size]
        #     prev_mask = prev_mask[:, :-self.window_size]
        #     prev_timesteps = prev_timesteps[:, :-self.window_size]
        stacked_input = torch.cat([cur_input, prev_input], dim=0)
        #stacked_timesteps = torch.cat([cur_timesteps, prev_timesteps], dim=0)

        #stacked_prob = self.single_model.predict(stacked_input, stacked_mask, stacked_timesteps)
        batch_size = cur_input.size(0)
        if get_embedding:
            pred, emb = self.single_model(stacked_input, None, get_embedding=get_embedding)
            if emb.shape[0] != batch_size * 2:
                emb = emb.transpose(0, 1)
            if len(emb.shape) != 2:
                emb = emb.reshape(emb.shape[0], -1)
                
            cur_emb = emb[:batch_size]
            prev_emb = emb[batch_size:]
            emb_diff = cur_emb - prev_emb
            #emb_diff = torch.cat([prev_emb, cur_emb], dim=1)
        elif get_agg_embed:
            pred, agg_emb, emb = self.single_model(stacked_input, None, get_agg_embed=get_agg_embed)
            cur_agg_emb = agg_emb[:batch_size]
            prev_agg_emb = agg_emb[batch_size:]
            agg_emb_diff = cur_agg_emb - prev_agg_emb
            emb = emb.transpose(1, 0)[:, :, :cur_input.size(2)]
            cur_emb = emb[:batch_size]
            prev_emb = emb[batch_size:]
            emb_diff = cur_emb - prev_emb
        else:
            pred = self.single_model(stacked_input, None, get_embedding=get_embedding)

        cur_pred = pred[:batch_size]
        prev_pred = pred[batch_size:]
        pred_diff = cur_pred - prev_pred

        if get_embedding:
            return pred_diff, emb_diff
        elif get_agg_embed:
            return pred_diff, agg_emb_diff, emb_diff
        else:
            return pred_diff

    def predict(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def encoding(self, input, mask, static=None, delta=None, timesteps=None, return_all=False):
        return self.single_model.encoding(input, mask, static, delta, timesteps, return_all)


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
