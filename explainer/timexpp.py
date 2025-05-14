from __future__ import annotations

import pdb
import os
import numpy as np
import logging
import torch
import torch.nn.functional as F
from types import MethodType

from explainer.base import BaseExplainer
from models.lstm import LSTM
from models.generator import GeneratorTrainingResults
from models.base import TimeXPredictionDifferenceWrapper
from tint.models import MLP
from models.cnn import CNN
from models.transformer import Transformer

try:
    from txai.models.bc_model import TimeXModel, transformer_default_args
    from txai.utils.predictors.loss import Poly1CrossEntropyLoss
    from txai.utils.predictors.loss_cl import LabelConsistencyLoss, EmbedConsistencyLoss
    from txai.utils.predictors.select_models import simloss_on_val_wboth, cosine_sim_for_simclr
    from txai.utils.functional import js_divergence
except ImportError:
    raise ImportError(
        "TimeX++ dependencies not found. Please install the txai package: "
        "pip install git+https://github.com/mims-harvard/TimeX.git"
    )


class TimeXPP(BaseExplainer):
    """
    The explainer for TimeX method.

    Reference:
    Mujjiga, Vinod, et al. "TimeX++: Self-Explaining Deep Networks for Time Series Classification."
    https://arxiv.org/abs/2310.05337
    """

    def __init__(
        self,
        config,
        device,
        pret_ckpt_path,
        ckpt_save_path,
        d_inp,
        max_len,
        n_classes,
        n_prototypes,
        gsat_r,
        transformer_args,
        ablation_parameters,
        loss_weight_dict,
        archtype,
        mu,
        std,
        tau = 1.0,
        **kwargs,
    ):
        super().__init__(config)

        self.log = logging.getLogger(TimeXPP.__name__)

        self.device = device
        self.pret_ckpt_path = pret_ckpt_path
        self.ckpt_save_path = ckpt_save_path
        if not os.path.exists(ckpt_save_path):
            os.makedirs(ckpt_save_path)
        self.d_inp = d_inp
        self.max_len = max_len
        self.n_classes = n_classes
        self.n_prototypes = n_prototypes
        self.gsat_r = gsat_r

        self.transformer_args = transformer_args
        self.ablation_parameters = ablation_parameters
        self.loss_weight_dict = loss_weight_dict

        self.window_size = config.window_size
        self.td = config.time_difference

        self.archtype = archtype
        #self.mu, self.std = mu[-(self.window_size+self.td):], std[-(self.window_size+self.td):]
        self.mu, self.std = mu, std

        self.model = TimeXModel(
            d_inp = d_inp,
            max_len = max_len,
            n_classes = n_classes,
            n_prototypes = n_prototypes,
            gsat_r = gsat_r,
            transformer_args = transformer_args,
            ablation_parameters = ablation_parameters,
            loss_weight_dict = loss_weight_dict,
            masktoken_stats = (self.mu, self.std)
        ).to(self.device)

        def multivariate_mask(self, src, ste_mask):
            mu, std = self.masktoken_stats
            baseline = torch.stack([torch.normal(mean = mu, std = std) for _ in range(src.shape[0])], dim = 0)
            ste_mask_rs = ste_mask.transpose(0,1)
            if len(ste_mask_rs.shape) == 2:
                ste_mask_rs = ste_mask_rs.unsqueeze(-1)
            src_masked_ref = src * ste_mask_rs + (1 - ste_mask_rs) * baseline.to(src.device)

            mask_connection_src = MLP([2, 32, 1], activations='elu', dropout=0.0).to(src.device)
            src_masked = mask_connection_src(torch.stack([src, ste_mask_rs], dim=-1)).squeeze(-1)

            return src_masked, src_masked_ref

        self.model.multivariate_mask = MethodType(multivariate_mask, self.model)

        if archtype == 'LSTM':
            self.model.encoder_main = TimeXPredictionDifferenceWrapper(config,
                LSTM(
                    num_inputs=d_inp,
                    num_classes=n_classes,
                )
            )
            self.model.encoder_t = TimeXPredictionDifferenceWrapper(config,
                LSTM(
                    num_inputs=d_inp,
                    num_classes=n_classes,
                )
            )
        elif archtype == 'CNN':
            self.model.encoder_main = TimeXPredictionDifferenceWrapper(config,
                CNN(
                    num_inputs=d_inp,
                    num_classes=n_classes,
                )
            )
            self.model.encoder_t = TimeXPredictionDifferenceWrapper(config,
                CNN(
                    num_inputs=d_inp,
                    num_classes=n_classes,
                )
            )
        elif archtype == 'Transformer':
            pretrained_model_args = config.additional_args["pretrained_model_args"]
            nhead = 6
            # d_pe = 6
            d_pe = nhead - (d_inp % nhead) if d_inp % nhead != 0 else nhead
            # they use d_pe with even number. So, we need to ensure even in this stage
            # Also it can make problem with nhead, we also adjust nhead to 5 if feature size is 3
            d_pe = d_pe - (d_pe % 2)
            if d_inp == 3:
                nhead = 5
                
            self.model.encoder_main = TimeXPredictionDifferenceWrapper(config, Transformer(
                    d_inp=d_inp,
                    max_len=self.window_size,
                    n_classes=self.n_classes,
                    nhead=nhead,
                    trans_dim_feedforward=pretrained_model_args["hidden_size"],
                    trans_dropout=pretrained_model_args["dropout"],
                    nlayers=pretrained_model_args["num_layers"],
                    d_pe=d_pe,
                    aggreg='mean'
                )
            )
            
            self.model.encoder_t = TimeXPredictionDifferenceWrapper(config, Transformer(
                    d_inp=d_inp,
                    max_len=self.window_size,
                    n_classes=self.n_classes,
                    nhead=nhead,
                    trans_dim_feedforward=pretrained_model_args["hidden_size"],
                    trans_dropout=pretrained_model_args["dropout"],
                    nlayers=pretrained_model_args["num_layers"],
                    d_pe=d_pe,
                    aggreg='mean'
                )
            )

        # Update parameters from config if available
        if hasattr(self.config, "additional_args") and self.config.additional_args:
            for key, value in self.config.additional_args.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input) -> torch.Tensor:
        self.model.zero_grad()
        self.model.eval()
        self.orig_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False

        x = input[0].to(self.device)
        B, T, _ = x.shape
        time = np.zeros((B, T, 1))
        for idx in range(B):
            tim = torch.linspace(0, T, T).reshape(-1, 1)
            time[idx] = tim
        time = torch.Tensor(time).to(self.device) / T
        time = time.squeeze()

        out_dict = self.model.get_saliency_explanation(x, time, captum_input=False)
        score = out_dict['mask_in']
        """
        x = input[0].to(self.device)
        prev_x = x[:, -self.window_size-self.td:-self.td]
        curr_x = x[:, -self.window_size:]
        time = np.zeros((x.shape[0], self.window_size, 1))
        for idx in range(x.shape[0]):
            tim = torch.linspace(0, self.window_size, self.window_size).reshape(-1, 1)
            time[idx] = tim
        time = torch.Tensor(time).to(self.device) / self.window_size
        time = time.squeeze()

        prev_out = self.model.get_saliency_explanation(prev_x, time, captum_input=False)['mask_in']
        curr_out = self.model.get_saliency_explanation(curr_x, time, captum_input=False)['mask_in']

        shared_score = (prev_out[:, self.td:] + curr_out[:, :-self.td]) / 2.
        score = torch.cat([prev_out[:, :self.td], shared_score, curr_out[:, -self.td:]], dim=1)
        """

        self.cleanup_attribution()
        return score

    def _get_base_name(self) -> str:
        return "TimeXPP"

    def get_name(self) -> str:
        return "TimeXPP"

    def train_generators(self, train_loader, valid_loader, num_epochs=300) -> GeneratorTrainingResults:
        clf_criterion = Poly1CrossEntropyLoss(
                            num_classes=self.n_classes+1,
                            epsilon=1.0,
                            weight=None,
                            reduction='mean',
                        )
        sim_criterion_label = LabelConsistencyLoss()
        sim_criterion_cons = EmbedConsistencyLoss()
        sim_criterion = [cosine_sim_for_simclr, sim_criterion_label]
        selection_criterion = simloss_on_val_wboth(sim_criterion, lam=1.0)

        pret_ckpt = torch.load(self.pret_ckpt_path)['model_state']
        new_ckpt = {f'single_model.{k}': v for k, v in pret_ckpt.items()}
        self.model.encoder_main.load_state_dict(new_ckpt)
        self.model.encoder_t.load_state_dict(new_ckpt)
        #self.model.encoder_main.load_state_dict(pret_ckpt)
        self.model.to(self.device)

        #self.model.encoder_t.load_state_dict(pret_ckpt)
        for param in self.model.encoder_main.parameters():
            param.requires_grad = False

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=0.001)

        result = self.train_concsistency(
                    optimizer=optimizer,
                    train_loader=train_loader,
                    val_loader=valid_loader,
                    num_epochs=num_epochs,
                    clf_criterion=clf_criterion,
                    sim_criterion=sim_criterion,
                    beta_exp=2.0,
                    beta_sim=1.0,
                    save_path=self.ckpt_save_path,
                    early_stopping=True,
                    selection_criterion=selection_criterion,
                 )

        return GeneratorTrainingResults(self.get_name(), result[0], result[1], result[2])

    def kl_divergence_gaussian(self, mean1, logvar1, mean2, logvar2):
        kl_div = 0.5 * torch.mean((logvar2 - logvar1 - 1 + (logvar1.exp() + (mean1 - mean2).pow(2)) / logvar2.exp()))
        return kl_div

    def train_concsistency(
        self,
        optimizer,
        train_loader,
        val_loader,
        num_epochs,
        clf_criterion,
        sim_criterion,
        beta_exp,
        beta_sim,
        lam_label=1.0,
        clip_norm=True,
        wait_for_scheduler=20,
        selection_criterion=None,
        save_path=None,
        early_stopping=True,
        num_negatives_simclr=64,
        bias_weight=0.1,
        ):

        best_epoch = 0
        best_val_metric = -1e9
        train_loss_trend = np.zeros((1, num_epochs + 1))
        val_loss_trend = np.zeros((1, num_epochs + 1))

        default_scheduler_args = {
            'mode': 'max',
            'factor': 0.1,
            'patience': 5,
            'threshold': 0.00001,
            'threshold_mode': 'rel',
            'cooldown': 0,
            'min_lr': 1e-8,
            'eps': 1e-08,
        }
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **default_scheduler_args)

        for epoch in range(num_epochs):
            self.model.train()
            cum_sparse, cum_exp_loss, cum_clf_loss, cum_sim_loss = [], [], [], []

            for (data, mask, pid, intv, label, ids) in train_loader:
                optimizer.zero_grad()

                data, label, ids = data.to(self.device), label.to(self.device).long(), ids.to(self.device)
                B, T, _ = data.shape
                time = np.zeros((B, T, 1))
                for idx in range(len(data)):
                    tim = torch.linspace(0, T, T).reshape(-1, 1)
                    time[idx] = tim
                time = torch.Tensor(time).to(self.device) / T
                time = time.squeeze()

                out_dict = self.model(data, time, captum_input=False)
                out = out_dict['pred']
                ste_mask = out_dict['ste_mask']

                if out.isnan().sum() > 0:
                    print('out', out.isnan().sum())
                    exit()

                pred_with_two_class = torch.cat([-out_dict['pred'], out_dict['pred']], dim=1)
                pred_mask_with_two_class = torch.cat([-out_dict['pred_mask'], out_dict['pred_mask']], dim=1)
                clf_loss = js_divergence(pred_mask_with_two_class.softmax(dim=-1), pred_with_two_class.softmax(dim=-1))

                org_div, emb_div = out_dict['all_z']
                reference_src, exp_src = out_dict['reference_z']
                sim_loss = self.kl_divergence_gaussian(emb_div[0], emb_div[1],
                                                       org_div[0].mean(0, keepdim=True),
                                                       org_div[1].mean(0, keepdim=True)) * bias_weight
                sim_loss += F.mse_loss(reference_src, exp_src)

                sim_loss = beta_sim * sim_loss
                exp_loss = beta_exp * self.model.compute_loss(out_dict)
                loss = clf_loss + exp_loss + sim_loss

                if clip_norm:
                    torch.nn.utils.clip_grad_norm(self.model.parameters(), 1.0)

                loss.backward()
                optimizer.step()

                cum_sparse.append(((ste_mask).sum() / ste_mask.flatten().shape[0]).item())
                cum_clf_loss.append(clf_loss.detach().item())
                cum_exp_loss.append([exp_loss.detach().clone().item()])
                cum_sim_loss.append(sim_loss.detach().item())

            train_loss_trend[0, epoch] = loss

            sparse = np.array(cum_sparse)
            sparse = sparse.mean()
            clf = sum(cum_clf_loss) / len(cum_clf_loss)
            exp = np.array(cum_exp_loss).mean(axis=0).flatten()
            sim = np.mean(cum_sim_loss)

            sim_s = f'{sim:.4f}'

            self.log.info(f"Epoch: {epoch}: Sparsity = {sparse:.4f} \t Exp Loss = {exp} \t Clf Loss = {clf:.4f} \t CL Loss = {sim_s}")

            self.model.eval()
            with torch.no_grad():
                val_loss_list = []
                for (data, mask, pid, intv, label) in val_loader:
                    data = data.to(self.device)
                    B, T, _ = data.shape
                    time = np.zeros((B, T, 1))
                    for idx in range(len(data)):
                        tim = torch.linspace(0, T, T).reshape(-1, 1)
                        time[idx] = tim
                    time = torch.Tensor(time).to(self.device) / T
                    time = time.squeeze()

                    out_dict = self.model(data, time, captum_input=False)
                    clf_loss = js_divergence(out_dict['pred_mask'].softmax(dim=-1), out_dict['pred'].softmax(dim=-1))
                    org_div, emb_div = out_dict['all_z']
                    reference_src, exp_src = out_dict['reference_z']
                    sim_loss = self.kl_divergence_gaussian(emb_div[0], emb_div[1],
                                                           org_div[0].mean(0, keepdim=True),
                                                           org_div[1].mean(0, keepdim=True))
                    sim_loss += F.mse_loss(reference_src, exp_src)

                    met = -1 * (clf_loss + sim_loss)
                    met = met.detach().item()
                    val_loss_list.append(met)

            val_loss = np.mean(np.array(val_loss_list))
            sparse = out_dict['ste_mask'].mean().item()
            cond = not early_stopping
            if early_stopping:
                if selection_criterion is None:
                    raise RuntimeError(
                        "criterion for best model selection is not provided."
                    )
                met = val_loss
                cond = (met > best_val_metric)

            val_loss_trend[0, epoch] = -1 * met

            if cond:
                best_val_metric = met
                if save_path is not None:
                    self.model.save_state(os.path.join(save_path, 'model.best.pth.tar'))
                best_epoch = epoch
                self.log.info(f"Save at epoch {epoch}: Metric={met:.4f}")

            if epoch > wait_for_scheduler:
                scheduler.step(met)
        self.log.info(f"Best Epoch: {best_epoch + 1} \t Val = {best_val_metric:.4f}")

        return train_loss_trend, val_loss_trend, np.array(best_epoch + 1, dtype=int)

    def test_generators(self, test_loader) -> float:
        self.load_generators()
        self.model.eval()

        with torch.no_grad():
            loss_list = []
            for (data, mask, pid, intv, label) in test_loader:
                data = data.to(self.device)
                B, T, _ = data.shape
                time = np.zeros((B, T, 1))
                for idx in range(len(data)):
                    tim = torch.linspace(0, T, T).reshape(-1, 1)
                    time[idx] = tim
                time = torch.Tensor(time).to(self.device) / T
                time = time.squeeze()
                
                data = data[:, -self.window_size:]
                time = time[:, -self.window_size:]

                out_dict = self.model(data, time, captum_input=False)
                clf_loss = js_divergence(out_dict['pred_mask'].softmax(dim=-1), out_dict['pred'].softmax(dim=-1))
                org_div, emb_div = out_dict['all_z']
                reference_src, exp_src = out_dict['reference_z']
                sim_loss = self.kl_divergence_gaussian(emb_div[0], emb_div[1],
                                                       org_div[0].mean(0, keepdim=True),
                                                       org_div[1].mean(0, keepdim=True))
                sim_loss += F.mse_loss(reference_src, exp_src)

                met = (clf_loss + sim_loss).detach().item()
                loss_list.append(met)
        loss = np.mean(np.array(loss_list))

        return loss

    def load_generators(self) -> None:
        # Add the necessary safe globals for unpickling
        try:
            from torch.serialization import add_safe_globals
            add_safe_globals([
                'txai.models.bc_model.AblationParameters',
                'txai.models.bc_model4.AblationParameters'
            ])
        except ImportError:
            # For older PyTorch versions that don't have add_safe_globals
            pass
            
        # Try loading with weights_only=False if available in this PyTorch version
        try:
            ckpt_data = torch.load(os.path.join(self.ckpt_save_path, 'model.best.pth.tar'), weights_only=False)
            ckpt = ckpt_data[0] if isinstance(ckpt_data, tuple) else ckpt_data
        except TypeError:  # For older PyTorch versions that don't have weights_only parameter
            ckpt_data = torch.load(os.path.join(self.ckpt_save_path, 'model.best.pth.tar'))
            ckpt = ckpt_data[0] if isinstance(ckpt_data, tuple) else ckpt_data
        
        del_list1 = list(filter(lambda x: x.startswith('mask_src_distribution'), list(ckpt.keys())))
        del_list2 = list(filter(lambda x: x.startswith('src_distribution'), list(ckpt.keys())))
        for del_item in del_list1+del_list2:
            del ckpt[del_item]
        
        # # Remap keys to match the current model structure
        # new_ckpt = {}
        # for k, v in ckpt.items():
        #     if k.startswith('encoder_main.'):
        #         new_key = k.replace('encoder_main.', 'encoder_main.single_model.')
        #         new_ckpt[new_key] = v
        #     elif k.startswith('encoder_t.'):
        #         new_key = k.replace('encoder_t.', 'encoder_t.single_model.')
        #         new_ckpt[new_key] = v
        #     else:
        #         new_ckpt[k] = v
        # """
        # new_ckpt = ckpt
        # """
        
        # Load the state dict with strict=False to ignore non-matching keys
        self.model.load_state_dict(ckpt, strict=False)
        self.log.info("Model loaded with remapped keys")
        self.model.to(self.device)
