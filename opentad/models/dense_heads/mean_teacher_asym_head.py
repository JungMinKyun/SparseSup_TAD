"""Positive regression asymmetry for the opt-in MT boundary experiment."""
import torch
import torch.nn.functional as F

from ..builder import HEADS
from .actionformer_head import ActionFormerHead
from .mean_teacher_matching import proposal_set_consistency


@HEADS.register_module()
class MeanTeacherAsymHead(ActionFormerHead):
    """Retain ActionFormer losses and add inward-vs-outward pseudo penalties."""
    def __init__(self, *args, inward_weight=2.0, outward_weight=0.25,
                 asym_loss_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.inward_weight = float(inward_weight)
        self.outward_weight = float(outward_weight)
        self.asym_loss_weight = float(asym_loss_weight)

    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels,
                      mt_is_pseudo=None, mt_teacher_proposals=None,
                      consistency_top_k=5, consistency_match_iou=.3,
                      consistency_min_cls_score=.02, gt_iou_floor=.9,
                      pseudo_iou_floor=.6, consistency_loss_weight=0.0, **kwargs):
        if any(kwargs.get(key) is not None for key in (
                'mt_teacher_segments', 'mt_teacher_mask', 'mt_teacher_iou_floor')):
            raise ValueError('Dense point targets are no longer supported; use per-annotation top-K teacher proposals')
        # Keep the established classification and regression objectives intact.
        losses = super().forward_train(feat_list, mask_list, gt_segments,
                                       gt_labels, **kwargs)
        cls_pred, reg_pred = [], []
        for level, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cf = rf = feat
            for conv in self.cls_convs:
                cf, _ = conv(cf, mask)
            for conv in self.reg_convs:
                rf, _ = conv(rf, mask)
            cls_pred.append(self.cls_head(cf))
            reg_pred.append(F.relu(self.scale[level](self.reg_head(rf))))
        points = self.prior_generator(feat_list)
        gt_cls, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)
        pos = torch.stack(gt_cls).sum(-1) > 0
        pred = self.get_refined_proposals(points, reg_pred)
        target = self.get_refined_proposals(
            points, torch.stack(gt_reg).permute(0, 2, 1).split(
                [x.shape[-1] for x in reg_pred], dim=-1))
        pseudo_pos = torch.zeros_like(pos)
        if mt_is_pseudo is not None:
            source_flags = [torch.as_tensor(x, device=pos.device, dtype=torch.bool)
                            for x in mt_is_pseudo]
            for b, flags in enumerate(source_flags):
                for j in flags.nonzero(as_tuple=True)[0].tolist():
                    seg = gt_segments[b][j]
                    same_target = ((target[b, :, 0] - seg[0]).abs() < 1e-4) & ((target[b, :, 1] - seg[1]).abs() < 1e-4)
                    pseudo_pos[b] |= same_target
        use = pos & pseudo_pos
        delta = pred - target
        weights = torch.where(torch.stack((delta[..., 0] > 0, delta[..., 1] < 0), dim=-1),
                              delta.new_tensor(self.inward_weight), delta.new_tensor(self.outward_weight))
        per_side = F.smooth_l1_loss(pred, target, reduction='none') * weights
        denom = use.sum().clamp(min=1) * 2
        losses['asym_reg_loss'] = per_side[use].sum() / denom * self.asym_loss_weight

        # Teacher and student choose their own top-K proposals per annotation.
        # Their FPN levels/point indices and candidate counts may differ.
        self.consistency_stats = {}
        if mt_teacher_proposals is not None and consistency_loss_weight > 0:
            valid = torch.cat(mask_list, dim=1)
            scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).float().sigmoid()
            centers = torch.cat(points, dim=0)[:, 0]
            consistency, self.consistency_stats = proposal_set_consistency(
                pred, scores, centers, valid, gt_segments, gt_labels,
                mt_teacher_proposals, source_flags=mt_is_pseudo,
                top_k=consistency_top_k, match_iou=consistency_match_iou,
                min_cls_score=consistency_min_cls_score, gt_floor=gt_iou_floor,
                pseudo_floor=pseudo_iou_floor)
            losses['teacher_tiou_loss'] = consistency * float(consistency_loss_weight)
        else:
            losses['teacher_tiou_loss'] = pred.sum() * 0.
        return losses
