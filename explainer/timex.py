from __future__ import annotations
import pdb

import os
import numpy as np
import logging
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn import MSELoss
from types import MethodType
import time as T

from explainer.base import BaseExplainer, ExplainerConfig
from models.lstm import LSTM
from models.cnn import CNN
from models.transformer import Transformer
from models.generator import GeneratorTrainingResults
from models.base import TimeXPredictionDifferenceWrapper

try:
    from txai.models.bc_model4 import TimeXModel, transformer_default_args
    from txai.utils.predictors.loss import Poly1CrossEntropyLoss
    from txai.utils.predictors.loss_cl import LabelConsistencyLoss, SimCLRLoss
    from txai.utils.predictors.select_models import simloss_on_val_wboth, cosine_sim_for_simclr
    from txai.utils.functional import transform_to_attn_mask
except ImportError:
    raise ImportError(
        "TimeX++ dependencies not found. Please install the txai package: "
        "pip install git+https://github.com/mims-harvard/TimeX.git"
    )


class TimeX(BaseExplainer):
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

        self.log = logging.getLogger(TimeX.__name__)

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
        )

        def multivariate_mask(self, src, ste_mask):
            mu, std = self.masktoken_stats
            baseline = torch.stack([torch.normal(mean = mu, std = std) for _ in range(src.shape[0])], dim = 0)
            ste_mask_rs = ste_mask.transpose(0,1)
            if len(ste_mask_rs.shape) == 2:
                ste_mask_rs = ste_mask_rs.unsqueeze(-1)
            src_masked = src * ste_mask_rs + (1 - ste_mask_rs) * baseline.to(src.device)

            attention_ste_mask = transform_to_attn_mask(ste_mask)

            return src_masked, attention_ste_mask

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

        self.cleanup_attribution()
        return score

    def _get_base_name(self) -> str:
        return "TimeX"

    def get_name(self) -> str:
        return "TimeX"

    def train_generators(self, train_loader, valid_loader, num_epochs=300) -> GeneratorTrainingResults:
        """
        clf_criterion = Poly1CrossEntropyLoss(
                            num_classes=self.n_classes+1,
                            epsilon=1.0,
                            weight=None,
                            reduction='mean',
                        )
        """
        clf_criterion = MSELoss()
        sim_criterion_label = LabelConsistencyLoss()
        sim_criterion_cons = SimCLRLoss()
        sim_criterion = [sim_criterion_cons, sim_criterion_label]
        selection_criterion = simloss_on_val_wboth([cosine_sim_for_simclr, sim_criterion_label], lam=1.0)

        pret_ckpt = torch.load(self.pret_ckpt_path)['model_state']
        new_ckpt = {f'single_model.{k}': v for k, v in pret_ckpt.items()}
        self.model.encoder_main.load_state_dict(new_ckpt)
        self.model.encoder_t.load_state_dict(new_ckpt)
        self.model.to(self.device)

        self.init_prototypes(train_loader)
        trainX = self.prepare_trainX(train_loader)

        self.model.encoder_t.load_state_dict(new_ckpt)
        for param in self.model.encoder_main.parameters():
            param.requires_grad = False

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0001, weight_decay=0.001)

        result = self.train_concsistency(
                    optimizer=optimizer,
                    train_loader=train_loader,
                    val_loader=valid_loader,
                    train_data = trainX,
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

    def init_prototypes(self, train_loader):
        total_proto_num = 0
        z_ps = []

        for (data, mask, pid, intv, label, ids) in train_loader:
            data = data.to(self.device)[:, -self.window_size-self.td:]
            _, z = self.model.encoder_main(data, None, get_embedding=True)
            z_ps.append(z)
            #prev_x = data[:, -(self.window_size+self.td):-self.td].to(self.device)
            #curr_x = data[:, -self.window_size:].to(self.device)
            #_, prev_z = self.model.encoder_main(prev_x, None, get_embedding=True)
            #_, curr_z = self.model.encoder_main(curr_x, None, get_embedding=True)
            #z_ps.append(curr_z - prev_z)
            total_proto_num += len(z_ps)
            if total_proto_num > self.n_prototypes:
                break
        z_ps = torch.cat(z_ps, 0)[:self.n_prototypes]
        self.model.prototypes = torch.nn.Parameter(z_ps.detach().clone())

    def prepare_trainX(self, train_loader):
        data_list = [data for (data, mask, pid, intv, label, ids) in train_loader]
        data_tensor = torch.cat(data_list, 0)
        return data_tensor

    def train_concsistency(
        self,
        optimizer,
        train_loader,
        val_loader,
        train_data,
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

        for data, _, _, _, _, _ in train_loader:
            batch_size = data.size(0)
            break
        inds_mask = torch.randn(batch_size, train_data.shape[0])
        for epoch in range(num_epochs):
            self.model.train()
            cum_sparse, cum_exp_loss, cum_clf_loss, cum_sim_loss = [], [], [], []
            label_sim_list, emb_sim_list = [], []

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
                out = out_dict['pred_mask']
                out_raw = out_dict['pred']
                ste_mask = out_dict['ste_mask']

                if out.isnan().sum() > 0:
                    print('out', out.isnan().sum())
                    exit()

                #out_with_two_class = torch.cat([-out, out], dim=1)
                #clf_loss = clf_criterion(out_with_two_class, label)
                clf_loss = clf_criterion(out, out_raw)

                org_embeddings, conc_embeddings = out_dict['all_z']

                inds_mask[torch.arange(data.shape[0]), ids] = -1e9
                inds = inds_mask.topk(k=num_negatives_simclr, dim=1)[1]
                neg_inds = inds
                n_inds_flat = neg_inds.flatten()
                inds_mask[torch.arange(data.shape[0]), ids] = torch.randn(len(ids))

                temp_X = train_data[n_inds_flat, :, :].to(self.device)
                batch_size = data.shape[0]

                temp_dataset = TensorDataset(temp_X)
                temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False)
                z_list = []
                with torch.no_grad():
                    for batch_X in temp_loader:
                        _, z = self.model.encoder_main(batch_X[0][:, -(self.window_size+self.td):], None, get_embedding=True)
                        z_list.append(z)
                        #prev_batch_X = batch_X[:, -(self.window_size+self.td):-self.td]
                        #curr_batch_X = batch_X[:, -self.window_size:]
                        #_, prev_z = self.model.encoder_main(prev_batch_X, None, get_embedding=True)
                        #_, curr_z = self.model.encoder_main(curr_batch_X, None, get_embedding=True)
                        #z_list.append(curr_z-prev_z)
                neg_embeddings = torch.cat(z_list, dim=0)

                try:
                    inds = torch.arange(data.shape[0])
                    inds_rep = torch.repeat_interleave(inds, num_negatives_simclr)
                    neg_embeddings = torch.stack([neg_embeddings[(inds_rep==j), :] for j in range(data.shape[0])], dim=0).transpose(1, 2)
                    emb_sim_loss = sim_criterion[0](conc_embeddings, org_embeddings, neg_embeddings)
                except:
                    emb_sim_loss = torch.zeros(1).to(self.device)

                pred_org = out_dict['pred']
                pred_mask = out_dict['pred_mask']
                #label_sim_loss = sim_criterion[1](pred_mask, pred_org)
                label_sim_loss = sim_criterion[1](torch.cat([-pred_mask, pred_mask], dim=1),
                                                  torch.cat([-pred_org, pred_org], dim=1))

                sim_loss = emb_sim_loss + lam_label * label_sim_loss
                label_sim_list.append(label_sim_loss.detach().clone().item())
                emb_sim_list.append(emb_sim_loss.detach().clone().item())

                sim_loss = beta_sim * sim_loss
                exp_loss = beta_exp * self.model.compute_loss(out_dict)
                loss = clf_loss + exp_loss + sim_loss
                #loss = exp_loss + sim_loss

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

            sim_s = ['{:.4f}'.format(np.mean(emb_sim_list)), '{:.4f}'.format(np.mean(label_sim_list))]

            self.log.info(f"Epoch: {epoch}: Sparsity = {sparse:.4f} \t Exp Loss = {exp} \t Clf Loss = {clf:.4f} \t CL Loss = {sim_s}")
            #self.log.info(f"Epoch: {epoch}: Sparsity = {sparse:.4f} \t Exp Loss = {exp} \t \t CL Loss = {sim_s}")

            self.model.eval()
            with torch.no_grad():
                val_loss_list = []
                for (data, mask, pid, intv, label) in val_loader:
                    data, label = data.to(self.device), label.to(self.device)
                    B, T, _ = data.shape
                    time = np.zeros((B, T, 1))
                    for idx in range(len(data)):
                        tim = torch.linspace(0, T, T).reshape(-1, 1)
                        time[idx] = tim
                    time = torch.Tensor(time).to(self.device) / T
                    time = time.squeeze()

                    out_dict = self.model(data, time, captum_input=False)
                    out = out_dict['pred_mask']
                    out_raw = out_dict['pred']
                    clf_loss = clf_criterion(out, out_raw)

                    sim_loss = sim_criterion[1](torch.cat([-out, out], dim=1),
                                                torch.cat([-out_raw, out_raw], dim=1))
                    sim_loss = beta_sim * sim_loss
                    met = -1 * (clf_loss + sim_loss).detach().item()
                    # met = -1 * selection_criterion(out_dict).detach().item()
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
            del out_dict
        self.log.info(f"Best Epoch: {best_epoch + 1} \t Val = {best_val_metric:.4f}")

        return train_loss_trend, val_loss_trend, np.array(best_epoch + 1, dtype=int)

    def test_generators(self, test_loader) -> float:
        self.load_generators()
        self.model.eval()

        sim_criterion_label = LabelConsistencyLoss()
        sim_criterion_cons = cosine_sim_for_simclr
        sim_criterion = [sim_criterion_cons, sim_criterion_label]
        selection_criterion = simloss_on_val_wboth(sim_criterion, lam=1.0)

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

                out_dict = self.model(data, time, captum_input=False)
                met = -1 * selection_criterion(out_dict).detach().item()
                loss_list.append(met)
        loss= np.mean(np.array(loss_list))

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
        
        # Delete prototypes before loading state dict
        if hasattr(self.model, 'prototypes') and 'prototypes' in ckpt:
            del self.model.prototypes
            del ckpt['prototypes']
        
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
        
        # Load the state dict with strict=False to ignore non-matching keys
        self.model.load_state_dict(ckpt, strict=False)
        self.log.info("Model loaded with remapped keys")
        self.model.to(self.device)
