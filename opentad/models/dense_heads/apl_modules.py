"""APL modules (Zhou et al., 2024), independent of NPL.

Reference: Eq. (1)-(11) in Towards Adaptive Pseudo-label Learning for
Semi-Supervised Temporal Action Localization.

These are reusable neural components, NOT a complete APL training pipeline.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class ALQAQualityHead(nn.Module):
    """Independent prediction layers for tIoU and tND.

    For paper-exact sharing, pass the *regression tower output* (before its
    last reg layer), rather than constructing an independent convolutional tower.
    Both projections are one-channel conv heads with sigmoid activations.
    """
    def __init__(self, hidden_channels: int):
        super().__init__()
        self.tiou = nn.Conv1d(hidden_channels, 1, kernel_size=3, padding=1)
        self.tnd = nn.Conv1d(hidden_channels, 1, kernel_size=3, padding=1)
        for m in (self.tiou, self.tnd):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0.)

    def forward(self, regression_features):
        """Input [B,D,T] or list thereof; returns same structure of [B,T]."""
        if isinstance(regression_features, (list, tuple)):
            pairs = [self.forward(x) for x in regression_features]
            return [p[0] for p in pairs], [p[1] for p in pairs]
        return (self.tiou(regression_features).sigmoid().squeeze(1),
                self.tnd(regression_features).sigmoid().squeeze(1))


def temporal_diou_targets(pred, target, eps=1e-8):
    """Compute tIoU and normalized squared center distance, Eq. (1).

    `pred` and `target` contain matching [N, 2] temporal boundaries.
    """
    left = torch.maximum(pred[..., 0], target[..., 0])
    right = torch.minimum(pred[..., 1], target[..., 1])
    intersection = (right - left).clamp_min(0)
    plen = (pred[..., 1] - pred[..., 0]).clamp_min(0)
    glen = (target[..., 1] - target[..., 0]).clamp_min(0)
    tiou = intersection / (plen + glen - intersection).clamp_min(eps)
    center_distance = ((pred[..., 0] + pred[..., 1] - target[..., 0] - target[..., 1]) * .5).square()
    enclosing = (torch.maximum(pred[..., 1], target[..., 1]) -
                 torch.minimum(pred[..., 0], target[..., 0])).clamp_min(eps)
    tnd = center_distance / enclosing.square()
    return tiou.clamp(0, 1), tnd.clamp(0, 1)


def alqa_joint_scores(class_prob, predicted_tiou, predicted_tnd, eps=1e-6):
    """Eq. (4). class_prob [..., C], other inputs broadcastable to [..., 1]."""
    reliability = (predicted_tiou - predicted_tnd).clamp_min(eps)
    if reliability.ndim == class_prob.ndim - 1:
        reliability = reliability.unsqueeze(-1)
    return class_prob * reliability


def alqa_location_loss(predicted_tiou, predicted_tnd, true_tiou, true_tnd,
                       positive_mask=None):
    """Eq. (3), with optional positive-location mask."""
    mask = torch.ones_like(true_tiou, dtype=torch.bool) if positive_mask is None else positive_mask.bool()
    if not mask.any():
        return (predicted_tiou.sum() + predicted_tnd.sum()) * 0
    return (F.binary_cross_entropy(predicted_tiou[mask], true_tiou.detach()[mask]) +
            F.binary_cross_entropy(predicted_tnd[mask], true_tnd.detach()[mask]))


def alqa_soft_focal_loss(joint_prob, class_index, true_tiou, true_tnd,
                         valid_mask=None, gamma=2.0, alpha=0.25, eps=1e-6):
    """Eq. (5): DIoU soft targets with binary focal formulation.

    class_index [B,T] uses -1 for background; [B,T,C] input.
    """
    soft_target = torch.zeros_like(joint_prob)
    positive = class_index >= 0
    if valid_mask is not None:
        positive &= valid_mask.bool()
    value = (true_tiou - true_tnd).clamp(min=eps, max=1.0)
    if positive.any():
        indices = positive.nonzero(as_tuple=True)
        soft_target[indices[0], indices[1], class_index[positive].long()] = value[positive]
    prob = joint_prob.clamp(min=eps, max=1-eps)
    pt = prob * soft_target + (1-prob) * (1-soft_target)
    a = alpha * soft_target + (1-alpha) * (1-soft_target)
    focal = -a * (1-pt).pow(gamma) * (soft_target*prob.log() + (1-soft_target)*torch.log1p(-prob))
    if valid_mask is not None:
        focal = focal * valid_mask[..., None]
    return focal.sum() / positive.sum().clamp_min(1)


class InstanceConsistencyDiscriminator(nn.Module):
    """Eq. (9): learned similarity on concatenated max-pooled instance features.

    Not forced symmetric: original paper states MLP([Xi; Xj]).
    """
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2*feature_dim, hidden_dim), nn.ReLU(inplace=True),
                                 nn.Linear(hidden_dim, hidden_dim//2), nn.ReLU(inplace=True),
                                 nn.Linear(hidden_dim//2, 1))

    def forward(self, left, right):
        return self.mlp(torch.cat([left, right], dim=-1)).squeeze(-1).sigmoid()


def pool_instance_features(features, intervals):
    """MAP operation on FPN or projected [D,T] features.

    intervals are integer feature-index half-open intervals of shape [N,2].
    Callers must first map timestamps to the correct FPN time coordinates.
    """
    pooled = []
    for start, end in intervals.detach().cpu().tolist():
        start = max(0, min(int(start), features.shape[-1]-1))
        end = max(start+1, min(int(end), features.shape[-1]))
        pooled.append(features[:, start:end].amax(dim=-1))
    return torch.stack(pooled) if pooled else features.new_zeros((0, features.shape[0]))


def icd_balanced_pair_loss(discriminator, features, class_labels, max_pairs=2048):
    """Eq. (8): balanced same-class/different-class pairwise BCE.

    `features` [N,D] are max-pooled GT action instances from labeled videos.
    """
    n = features.shape[0]
    if n < 2:
        return features.sum() * 0
    inds = torch.triu_indices(n, n, offset=1, device=features.device)
    equal = class_labels[inds[0]] == class_labels[inds[1]]
    pos, neg = inds[:, equal], inds[:, ~equal]
    size = min(pos.shape[1], neg.shape[1], max_pairs//2)
    if size == 0:
        return features.sum() * 0
    pos = pos[:, torch.randperm(pos.shape[1], device=features.device)[:size]]
    neg = neg[:, torch.randperm(neg.shape[1], device=features.device)[:size]]
    pairs = torch.cat([pos, neg], dim=1)
    targets = torch.cat([features.new_ones(size), features.new_zeros(size)])
    return F.binary_cross_entropy(discriminator(features[pairs[0]], features[pairs[1]]), targets)


@torch.no_grad()
def adaptive_positive_threshold(scores, tau_neg=0.15, std_multiplier=1.0):
    """APL's adaptive positive/candidate partition (Eq. 6).

    The paper defines tau_pos through mean/std but does not give the exact
    coefficient in the main text; expose it rather than claim an exact value.
    """
    eligible = scores[scores > tau_neg]
    if eligible.numel() == 0:
        return float('inf')
    return (eligible.mean() + std_multiplier*eligible.std(unbiased=False)).item()


@torch.no_grad()
def refine_icd(positive, candidates, positive_similarities,
               candidate_similarities, tau_icd=0.3, varsigma_icd=0.7):
    """Eq. (10) and Sec. 3.2: filter positives and promote candidates."""
    return (positive[positive_similarities >= tau_icd],
            candidates[candidate_similarities >= varsigma_icd])
