"""Sparse-aware PseudoFormer adaptation of OpenTAD ActionFormerHead.

Does NOT modify the existing ActionFormerHead. The existing proposal decoder,
point generator, cls/reg towers and inherited target assignment are reused.
No new learnable parameters: Stage-1 state_dict loads strictly unchanged.

Uncertainty mask: applied to pseudo-loader temporal points (NOT automatically
restricted to newly generated pseudo instances). For exact pseudo-only masking,
pass pf_pseudo_segments per batch in the same coordinate system as gt_segments.
Snippet supervision: optional tensor pf_snippet_targets [B,T,C] on the first FPN
level, supplied by the caller; no synthetic or hidden 'attention' targets.
"""
import torch
import torch.nn.functional as F
from .actionformer_head import ActionFormerHead
from ..builder import HEADS


@HEADS.register_module()
class PseudoFormerActionFormerHead(ActionFormerHead):
    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels,
                      sample_valid_mask=None, update_loss_normalizer=True,
                      npl_mode='labeled', pf_enabled=False, pf_branch='labeled',
                      pf_mask_alpha=0.1, pf_mask_beta=0.0,
                      pf_att_weight=0.0, pf_att_threshold=0.8,
                      pf_snippet_targets=None, pf_pseudo_segments=None,
                      **kwargs):
        if not pf_enabled:
            return super().forward_train(
                feat_list, mask_list, gt_segments, gt_labels,
                sample_valid_mask=sample_valid_mask,
                update_loss_normalizer=update_loss_normalizer,
                npl_mode=npl_mode, **kwargs)
        if npl_mode != 'labeled':
            raise ValueError('PseudoFormer full-regression requires npl_mode=labeled')
        if pf_branch not in ('labeled', 'pseudo'):
            raise ValueError(f'Unsupported pf_branch={pf_branch}')
        cls_pred, reg_pred = [], []
        for level, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat, reg_feat = feat, feat
            for conv in self.cls_convs:
                cls_feat, _ = conv(cls_feat, mask)
            for conv in self.reg_convs:
                reg_feat, _ = conv(reg_feat, mask)
            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[level](self.reg_head(reg_feat))))
        points = self.prior_generator(feat_list)
        effective_masks = [m.clone() for m in mask_list]
        if pf_branch == 'pseudo':
            # All time coordinates are in ActionFormer input feature steps.
            segment_set = pf_pseudo_segments if pf_pseudo_segments is not None else gt_segments
            if len(segment_set) != len(gt_segments):
                raise ValueError('pf_pseudo_segments batch size mismatch')
            # If no per-instance origin data are supplied, this also masks
            # observed sparse GT merged into the pseudo loader. Caller warned.
            centers = torch.cat([p[:, 0] for p in points])
            keep = torch.ones((len(gt_segments), len(centers)),
                              dtype=torch.bool, device=centers.device)
            a, b = float(pf_mask_alpha), float(pf_mask_beta)
            if a < 0 or b < 0:
                raise ValueError('PseudoFormer mask alpha/beta must be >= 0')
            if a == 0 and b == 0:
                segment_set = [None] * len(gt_segments)
            for i, segs in enumerate(segment_set):
                if segs is None or len(segs) == 0:
                    continue
                segs = torch.as_tensor(segs, device=centers.device, dtype=centers.dtype)
                dur = (segs[:, 1] - segs[:, 0]).clamp_min(0)
                left = ((centers[:, None] >= segs[None, :, 0]-a*dur) &
                        (centers[:, None] <= segs[None, :, 0]+b*dur))
                right = ((centers[:, None] >= segs[None, :, 1]-b*dur) &
                         (centers[:, None] <= segs[None, :, 1]+a*dur))
                keep[i] = ~(left | right).any(dim=1)
            offset = 0
            for level, m in enumerate(effective_masks):
                end = offset + m.shape[1]
                effective_masks[level] = m & keep[:, offset:end]
                offset = end
        losses = self.losses(cls_pred, reg_pred, effective_masks, points,
                             gt_segments, gt_labels,
                             sample_valid_mask=sample_valid_mask,
                             update_loss_normalizer=update_loss_normalizer)
        # These keys are diagnostic mirrors, not additional terms in cost.
        losses['pf_masked_cls_loss'] = losses['cls_loss'].detach()
        losses['pf_masked_reg_loss'] = losses['reg_loss'].detach()
        # Real snippet loss requires weak-branch targets explicitly provided.
        att = cls_pred[0].sum() * 0.0
        if pf_att_weight > 0:
            if pf_snippet_targets is None:
                raise RuntimeError(
                    'pf_att_weight>0 needs aligned pf_snippet_targets [B,T,C]. '
                    'Stage2 proposal JSON alone does not contain snippet priors; '
                    'set --pf-att-weight 0 until Dataset/sidecar integration exists.')
            raw = cls_pred[0].transpose(1, 2)
            targets = torch.as_tensor(pf_snippet_targets, device=raw.device,
                                      dtype=raw.dtype)
            if targets.shape != raw.shape:
                raise ValueError(f'pf_snippet_targets shape {tuple(targets.shape)} '
                                 f'!= level-0 logits {tuple(raw.shape)}')
            selector = (targets > float(pf_att_threshold)) & mask_list[0].unsqueeze(-1)
            if selector.any():
                att = F.binary_cross_entropy_with_logits(raw[selector],
                                                         torch.ones_like(raw[selector]),
                                                         reduction='mean') * float(pf_att_weight)
        losses['pf_att_loss'] = att
        return losses
