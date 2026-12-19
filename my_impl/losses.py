import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class CostMatrixLoss(nn.Module):
    """
    Risk-sensitive expected cost loss given a semantic / ordinal cost matrix C in R^{K x K}.
    L_cost = sum_{j=0}^{K-1} p_j * C_{y, j}
    where p_j is the predicted probability for class j, and y is ground truth index.
    """
    def __init__(self, cost_matrix=None):
        super().__init__()
        if cost_matrix is not None:
            if isinstance(cost_matrix, np.ndarray):
                cost_matrix = torch.from_numpy(cost_matrix).float()
            elif not isinstance(cost_matrix, torch.Tensor):
                cost_matrix = torch.tensor(cost_matrix, dtype=torch.float32)
            self.register_buffer('cost_matrix', cost_matrix)
        else:
            self.cost_matrix = None

    def forward(self, logits, targets):
        """
        logits: [B, K]
        targets: [B]
        """
        if self.cost_matrix is None:
            # Default ordinal 1D distance |i - j|
            num_classes = logits.shape[-1]
            idx = torch.arange(num_classes, device=logits.device, dtype=torch.float32)
            cost_mat = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))
        else:
            cost_mat = self.cost_matrix.to(logits.device)
            
        probs = F.softmax(logits, dim=-1)  # [B, K]
        batch_costs = cost_mat[targets]     # [B, K]
        loss = (probs * batch_costs).sum(dim=-1).mean()
        return loss


class SoftTargetKLLoss(nn.Module):
    """
    Soft-target KL divergence loss using semantic cost matrix as temperature-smoothed ground cost.
    q_j(y) = exp(-C_{y, j} / tau) / sum_k exp(-C_{y, k} / tau)
    L_KL = KL(q(y) || p)
    """
    def __init__(self, cost_matrix=None, tau_smooth=1.0):
        super().__init__()
        if cost_matrix is not None:
            if isinstance(cost_matrix, np.ndarray):
                cost_matrix = torch.from_numpy(cost_matrix).float()
            elif not isinstance(cost_matrix, torch.Tensor):
                cost_matrix = torch.tensor(cost_matrix, dtype=torch.float32)
            self.register_buffer('cost_matrix', cost_matrix)
        else:
            self.cost_matrix = None
        self.tau_smooth = tau_smooth

    def forward(self, logits, targets):
        if self.cost_matrix is None:
            num_classes = logits.shape[-1]
            idx = torch.arange(num_classes, device=logits.device, dtype=torch.float32)
            cost_mat = torch.abs(idx.unsqueeze(0) - idx.unsqueeze(1))
        else:
            cost_mat = self.cost_matrix.to(logits.device)

        batch_costs = cost_mat[targets]  # [B, K]
        soft_targets = F.softmax(-batch_costs / self.tau_smooth, dim=-1)  # [B, K]
        log_probs = F.log_softmax(logits, dim=-1)
        loss = F.kl_div(log_probs, soft_targets, reduction='batchmean')
        return loss


class SymmetricContrastiveLoss(nn.Module):
    """
    Symmetric InfoNCE image-to-text and text-to-image contrastive loss.
    """
    def __init__(self):
        super().__init__()

    def forward(self, image_features, text_features, targets, logit_scale):
        """
        image_features: [B, D] normalized
        text_features: [K, D] normalized
        targets: [B]
        logit_scale: scalar or tensor
        """
        if isinstance(logit_scale, torch.Tensor):
            scale = logit_scale.exp() if logit_scale.numel() == 1 else 100.0
        else:
            scale = float(logit_scale)

        # Image to text
        logits_i2t = scale * (image_features @ text_features.t())  # [B, K]
        loss_i2t = F.cross_entropy(logits_i2t, targets)

        # Text to image (handling multi-instance classes in batch)
        logits_t2i = logits_i2t.t()  # [K, B]
        K = text_features.size(0)
        target_mask = (targets.unsqueeze(0) == torch.arange(K, device=targets.device).unsqueeze(1)).float()
        row_sums = target_mask.sum(dim=1, keepdim=True)
        valid_classes = (row_sums.squeeze(1) > 0)

        if valid_classes.any():
            target_dist = target_mask[valid_classes] / row_sums[valid_classes]
            log_probs_t2i = F.log_softmax(logits_t2i[valid_classes], dim=-1)
            loss_t2i = F.kl_div(log_probs_t2i, target_dist, reduction='batchmean')
            return 0.5 * (loss_i2t + loss_t2i), logits_i2t
        
        return loss_i2t, logits_i2t


class PromptSRCLoss(nn.Module):
    """
    PromptSRC Regularization Loss:
    1. Self-Consistency Loss (SCL): KL divergence between zero-shot frozen predictions and tuned predictions.
    2. Text feature cosine regularization: 1 - cos(t_tuned, t_zs).
    3. Vision feature cosine regularization: 1 - cos(f_tuned, f_zs).
    """
    def __init__(self, temperature=2.0, weight_scl=1.0, weight_text=1.0, weight_vis=1.0):
        super().__init__()
        self.temperature = temperature
        self.weight_scl = weight_scl
        self.weight_text = weight_text
        self.weight_vis = weight_vis

    def forward(self, tuned_logits, zs_logits, tuned_text_feat, zs_text_feat, tuned_vis_feat=None, zs_vis_feat=None):
        # 1. SCL
        p_zs = F.softmax(zs_logits / self.temperature, dim=-1)
        log_p_tuned = F.log_softmax(tuned_logits / self.temperature, dim=-1)
        loss_scl = (self.temperature ** 2) * F.kl_div(log_p_tuned, p_zs, reduction='batchmean')

        # 2. Text Feature Regularization
        cos_sim_text = F.cosine_similarity(tuned_text_feat, zs_text_feat, dim=-1)
        loss_text = (1.0 - cos_sim_text).mean()

        # 3. Vision Feature Regularization
        loss_vis = torch.tensor(0.0, device=tuned_logits.device)
        if tuned_vis_feat is not None and zs_vis_feat is not None:
            cos_sim_vis = F.cosine_similarity(tuned_vis_feat, zs_vis_feat, dim=-1)
            loss_vis = (1.0 - cos_sim_vis).mean()

        total_loss = (self.weight_scl * loss_scl + 
                      self.weight_text * loss_text + 
                      self.weight_vis * loss_vis)
        
        metrics = {
            "scl": loss_scl.item(),
            "text_reg": loss_text.item(),
            "vis_reg": loss_vis.item()
        }
        return total_loss, metrics


class ClassResidualLoss(nn.Module):
    r"""
    L2 / Gaussian prior regularization loss on class token residuals \Delta e_k:
    L_delta = (1 / K) * sum_{k=1}^K (1 / L_k) * ||\Delta e_k||_F^2
    Anchors learned class tokens back to their pre-trained frozen CLIP base embeddings.
    """
    def __init__(self):
        super().__init__()

    def forward(self, class_deltas):
        """
        class_deltas: nn.ParameterList or list of tensors [L_k, ctx_dim]
        """
        if class_deltas is None:
            return None
        deltas = list(class_deltas) if isinstance(class_deltas, (list, nn.ParameterList)) else [class_deltas]
        if len(deltas) == 0:
            return None

        return sum((p.pow(2).sum() / (p.size(0) if p.ndim > 1 else 1)) for p in deltas) / len(deltas)


class CompositeCriterion(nn.Module):
    """
    Composite loss criterion combining base classification, optional ordinal cost, PromptSRC,
    kgCoOp (single-anchor mean OR multi-prompt closest-anchor min/softmin), and class residual regularization.
    """
    def __init__(self, 
                 base_loss_type='ce', 
                 use_ordinal=False, 
                 ordinal_type='expected_cost',
                 cost_matrix=None, 
                 lambda_ord=1.0, 
                 use_promptsrc=False, 
                 lambda_src=1.0, 
                 src_temp=2.0,
                 use_kgcoop=False,
                 lambda_kg=2.0,
                 anchor_mode='mean',
                 anchor_temp=0.05,
                 use_delta_reg=False,
                 lambda_delta=1.0):
        super().__init__()
        self.base_loss_type = base_loss_type
        self.use_ordinal = use_ordinal
        self.lambda_ord = lambda_ord
        self.use_promptsrc = use_promptsrc
        self.lambda_src = lambda_src
        self.use_kgcoop = use_kgcoop
        self.lambda_kg = lambda_kg
        self.anchor_mode = anchor_mode
        self.anchor_temp = float(anchor_temp)
        self.use_delta_reg = use_delta_reg
        self.lambda_delta = lambda_delta

        if base_loss_type == 'contrastive':
            self.base_criterion = SymmetricContrastiveLoss()
        else:
            self.base_criterion = nn.CrossEntropyLoss()

        if use_ordinal:
            if ordinal_type == 'soft_kl':
                self.ord_criterion = SoftTargetKLLoss(cost_matrix=cost_matrix)
            else:
                self.ord_criterion = CostMatrixLoss(cost_matrix=cost_matrix)
        else:
            self.ord_criterion = None

        if use_promptsrc:
            self.promptsrc_criterion = PromptSRCLoss(temperature=src_temp)
        else:
            self.promptsrc_criterion = None

        if use_delta_reg:
            self.delta_criterion = ClassResidualLoss()
        else:
            self.delta_criterion = None

    def compute_anchor_loss(self, text_features, zs_text_features=None, zs_text_bank=None, zs_text_mask=None):
        """
        Computes anchor regularization loss:
          - anchor_mode == 'mean': standard 1 - cos(w_k, f_k^(0))
          - anchor_mode == 'min':  hard closest-anchor min_m (1 - cos(w_k, f_{k,m}^(0)))
          - anchor_mode == 'softmin': smooth temperature-scaled closest-anchor via log-sum-exp
        """
        if self.anchor_mode in ('min', 'softmin') and zs_text_bank is not None:
            # text_features: [K, D], zs_text_bank: [K, M, D], zs_text_mask: [K, M] bool
            w = F.normalize(text_features.float(), dim=-1)             # [K, D]
            bank = F.normalize(zs_text_bank.float(), dim=-1)           # [K, M, D]
            sims = torch.einsum('kd,kmd->km', w, bank)                 # [K, M]
            if zs_text_mask is not None:
                mask = zs_text_mask.to(sims.device).bool()
            else:
                mask = torch.ones_like(sims, dtype=torch.bool)

            if self.anchor_mode == 'min':
                masked_sims = sims.masked_fill(~mask, -1e9)
                max_sim, _ = masked_sims.max(dim=-1)                   # [K]
                return (1.0 - max_sim).mean()
            else:
                # Smooth closest-anchor: 1 - gamma * logsumexp(sim / gamma) + gamma * log(1) -> bounded at 0 when max_sim=1
                # Using normalized soft-max weights over valid prompts gives exact upper-envelope smoothness:
                # soft_max_sim = gamma * log(sum_m exp(s_m / gamma)) - gamma * log(M_k) is shifted by gamma*log(M_k);
                # instead we use attention-weighted expected cosine similarity (equivalent to -d/dw of softmin)
                # OR direct logsumexp minus logsumexp(1/gamma) = gamma * log(mean_m exp((s_m - 1)/gamma)) so loss=0 iff all=1,
                # and better yet: softmin of (1 - s_m) via -gamma * logsumexp(-(1 - s_m)/gamma) + gamma * log(1) ->
                # Note: soft_min_dist = sum_m softmax(s_m / gamma) * (1 - s_m) is strictly in [0, 2] and 0 when matched!
                tau = max(self.anchor_temp, 1e-4)
                scaled = (sims / tau).masked_fill(~mask, -1e9)
                weights = F.softmax(scaled, dim=-1)                    # [K, M], concentrates on closest prompt
                soft_max_sim = (weights * sims).sum(dim=-1)            # [K]
                return (1.0 - soft_max_sim).mean()

        # Default: mean single-anchor cosine loss
        cos_sim_kg = F.cosine_similarity(text_features.float(), zs_text_features.float(), dim=-1)
        return (1.0 - cos_sim_kg).mean()

    def forward(self, 
                logits, 
                targets, 
                image_features=None, 
                text_features=None, 
                logit_scale=100.0,
                zs_logits=None, 
                zs_text_features=None, 
                zs_text_bank=None,
                zs_text_mask=None,
                zs_image_features=None,
                class_deltas=None):
        
        loss_dict = {}

        # 1. Base loss
        if self.base_loss_type == 'contrastive' and image_features is not None and text_features is not None:
            base_loss, _ = self.base_criterion(image_features, text_features, targets, logit_scale)
        elif self.base_loss_type == 'sigmoid':
            # SigLIP-style pairwise binary sigmoid loss over B x K logits
            num_classes = logits.size(-1)
            labels_one_hot = 2.0 * F.one_hot(targets, num_classes=num_classes).float() - 1.0
            base_loss = -F.logsigmoid(labels_one_hot * logits.float()).sum(dim=-1).mean()
        else:
            base_loss = self.base_criterion(logits, targets)
        loss_dict['base_loss'] = base_loss.item()
        total_loss = base_loss

        # 2. Ordinal loss
        if self.use_ordinal and self.ord_criterion is not None:
            ord_loss = self.ord_criterion(logits, targets)
            loss_dict['ord_loss'] = ord_loss.item()
            total_loss = total_loss + self.lambda_ord * ord_loss

        # 3. PromptSRC loss
        if self.use_promptsrc and self.promptsrc_criterion is not None and zs_logits is not None:
            src_loss, src_metrics = self.promptsrc_criterion(
                tuned_logits=logits,
                zs_logits=zs_logits,
                tuned_text_feat=text_features,
                zs_text_feat=zs_text_features,
                tuned_vis_feat=image_features,
                zs_vis_feat=zs_image_features
            )
            loss_dict['src_loss'] = src_loss.item()
            loss_dict.update(src_metrics)
            total_loss = total_loss + self.lambda_src * src_loss

        # 4. kgCoOp / Multi-Prompt Closest-Anchor loss
        if self.use_kgcoop and text_features is not None and (zs_text_features is not None or zs_text_bank is not None):
            kg_loss = self.compute_anchor_loss(
                text_features=text_features,
                zs_text_features=zs_text_features,
                zs_text_bank=zs_text_bank,
                zs_text_mask=zs_text_mask,
            )
            loss_dict['kg_loss'] = kg_loss.item()
            total_loss = total_loss + self.lambda_kg * kg_loss

        # 5. Class residual regularization loss: penalizes deviation from zero-shot base class token
        if self.use_delta_reg and self.delta_criterion is not None and class_deltas is not None:
            delta_loss = self.delta_criterion(class_deltas)
            if delta_loss is not None:
                loss_dict['delta_loss'] = delta_loss.item()
                total_loss = total_loss + self.lambda_delta * delta_loss

        loss_dict['total_loss'] = total_loss.item()
        return total_loss, loss_dict

