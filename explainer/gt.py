import numpy as np
import torch

from explainer.base import BaseExplainer, ExplainerConfig


class GT(BaseExplainer):
    def __init__(self, config: ExplainerConfig):
        super().__init__(config)
        self.top = config.top if hasattr(config, "top") else 10

    def _initialize_explainer(self) -> None:
        pass

    def attribute(self, input) -> np.ndarray:
        self.base_model.eval()
        self.base_model.zero_grad()

        x, mask = input[0].clone(), input[1].clone()
        batch_size, t_len, n_features = x.shape
        timesteps = torch.linspace(0, 1, t_len, device=x.device).unsqueeze(0).repeat(batch_size, 1)

        score = torch.zeros_like(x, device=x.device)
        selected = torch.zeros_like(x, device=x.device)

        observed_points = mask[:, -self.config.num_last_timesteps:, :].sum(dim=(1, 2)).max().int().item()
        num_steps = min(int(self.top), observed_points)
        
        current_x = x.clone()
        current_mask = mask.clone()
        
        last_t_start = t_len - self.config.num_last_timesteps
        num_t_f_pairs = (t_len - last_t_start) * n_features
        
        # Pre-compute mappings from linear indices to t,f coordinates
        t_map = last_t_start + torch.arange(num_t_f_pairs, device=x.device) // n_features
        f_map = torch.arange(num_t_f_pairs, device=x.device) % n_features
        
        # Initial prediction (will be updated after each masking step)
        current_pred = self.base_model.predict(current_x, current_mask, timesteps)
        
        for rank in range(num_steps):
            valid_mask = (current_mask > 0) & (selected == 0)
            valid_mask[:, :last_t_start, :] = False
            if not valid_mask.any():
                break

            candidates_x = current_x.unsqueeze(0).repeat(num_t_f_pairs, 1, 1, 1)
            candidates_mask = current_mask.unsqueeze(0).repeat(num_t_f_pairs, 1, 1, 1)
            candidate_idx = 0
            
            for t in range(last_t_start, t_len):
                for f in range(n_features):
                    batch_mask = valid_mask[:, t, f]
                    
                    # Faster check for empty mask
                    if batch_mask.sum() == 0:
                        candidate_idx += 1
                        continue
                    
                    if t > 0:
                        prev_values = candidates_x[candidate_idx, batch_mask, t-1, f]
                        candidates_x[candidate_idx, batch_mask, t, f] = prev_values
                    else:
                        candidates_x[candidate_idx, batch_mask, t, f] = 0
                    candidates_mask[candidate_idx, batch_mask, t, f] = 0
                    candidate_idx += 1
            
            if candidate_idx == 0:
                break
                
            candidates_x_flat = candidates_x.reshape(-1, t_len, n_features)
            candidates_mask_flat = candidates_mask.reshape(-1, t_len, n_features)
            repeated_timesteps = timesteps.repeat(num_t_f_pairs, 1)
            
            with torch.no_grad():
                candidate_preds = self.base_model.predict(candidates_x_flat, candidates_mask_flat, repeated_timesteps)
                candidate_preds = candidate_preds.reshape(num_t_f_pairs, batch_size, -1)
            
            impacts = torch.full((num_t_f_pairs, batch_size), -1.0, device=x.device)
            
            candidate_idx = 0
            for t in range(last_t_start, t_len):
                for f in range(n_features):
                    batch_mask = valid_mask[:, t, f]
                    if batch_mask.sum() > 0:
                        impact = torch.abs(candidate_preds[candidate_idx, batch_mask] - current_pred[batch_mask]).sum(dim=1)
                        impacts[candidate_idx, batch_mask] = impact                    
                    candidate_idx += 1
            
            best_impacts, best_candidate_indices = impacts.max(dim=0)
            
            # Track if any masking was applied
            any_masking_applied = False
            
            for b in range(batch_size):
                if best_impacts[b] > 0:
                    best_idx = best_candidate_indices[b].item()
                    
                    # Use pre-computed mappings
                    t = t_map[best_idx].item()
                    f = f_map[best_idx].item()
                    
                    if valid_mask[b, t, f]:
                        if t > 0:
                            current_x[b, t, f] = current_x[b, t-1, f]
                        else:
                            current_x[b, t, f] = 0
                        
                        current_mask[b, t, f] = 0
                        selected[b, t, f] = 1
                        score[b, t, f] = 1.0 - (rank / num_steps)
                        any_masking_applied = True
            
            # Only update the prediction if changes were made
            if any_masking_applied:
                current_pred = self.base_model.predict(current_x, current_mask, timesteps)
            else:
                # If no masking was applied in this iteration, we can stop
                break
            
        return score.cpu().numpy()

    def _get_base_name(self) -> str:
        return "GT"