"""Oracle-negative ActionFormer head.

Place in opentad/models/dense_heads/anchor_free_head_neg.py (alongside
anchor_free_head.py). Reuses the existing head's predictions, targets, losses,
and checkpoint parameter names. Full GT is used to identify missing annotations and provide extra
negative regression; sparse GT remains the sole positive supervision.
"""
import torch
import torch.nn.functional as F

from ..builder import HEADS
from .anchor_free_head import AnchorFreeHead


@HEADS.register_module()
class AnchorFreeHeadNeg(AnchorFreeHead):
    """Sparse-positive + full-GT-oracle-background training.

    Required train kwargs:
        oracle_gt_segments: list[Tensor[N_i,2]] in SAME temporal coordinates
            as gt_segments and the prior-generator points.
        oracle_cfg: dict(enabled=True, margin=0.0, margin_mode='absolute')

    Margin modes: 'absolute' (feature/point units) or 'relative' (fraction of
    each full-GT segment's duration). Margin expands the forbidden region.
    """

    def forward_train(
        self, feat_list, mask_list, gt_segments, gt_labels,
        oracle_gt_segments=None, oracle_gt_labels=None, oracle_cfg=None, npl_mode="labeled",
        **kwargs,
    ):
        if oracle_cfg is None or not oracle_cfg.get('enabled', False):
            raise ValueError('AnchorFreeHeadNeg requires oracle_cfg.enabled=True')
        if oracle_gt_segments is None:
            raise ValueError('oracle_gt_segments is required for Oracle training')
        if len(oracle_gt_segments) != len(gt_segments):
            raise ValueError('Oracle and sparse batch sizes do not match')
        if npl_mode != "labeled":
            raise ValueError("Oracle head supports labeled training, not NPL pseudo mode")

        self._oracle_segments_for_loss = oracle_gt_segments
        self._oracle_cfg_for_loss = oracle_cfg
        try:
            # Parent forward_train constructs predictions and calls self.losses().
            # Dynamic dispatch reaches our override below.
            return super().forward_train(
                feat_list, mask_list, gt_segments, gt_labels, npl_mode=npl_mode, **kwargs
            )
        finally:
            # Never leave per-batch GT on the model between iterations.
            self._oracle_segments_for_loss = None
            self._oracle_cfg_for_loss = None

    @torch.no_grad()
    def select_missing_segments(self, gt_segments, oracle_gt_segments, tolerance=1e-3):
        """Find full-GT instances absent from sparse GT, per video.

        Assumes retained sparse annotations have the same cropped boundaries
        as their full-GT counterparts. Raise if that assumption fails.
        """
        missing = []
        for sparse, full in zip(gt_segments, oracle_gt_segments):
            full = full.to(device=sparse.device, dtype=sparse.dtype)
            if full.numel() == 0:
                missing.append(full.reshape(0, 2))
                continue
            if sparse.numel() == 0:
                missing.append(full)
                continue
            # Each sparse GT must correspond to a full GT segment.
            diff = (sparse[:, None, :] - full[None, :, :]).abs().amax(dim=-1)
            matches = diff <= tolerance
            if not matches.any(dim=1).all():
                raise ValueError(
                    'Sparse GT does not match Oracle GT in crop coordinates. '
                    'Check GT loading/cropping and matching tolerance.'
                )
            # Mark a full instance as retained when it matches a sparse one.
            retained = matches.any(dim=0)
            missing.append(full[~retained])
        return missing

    @torch.no_grad()
    def build_oracle_valid_masks(self, points, mask_list, gt_segments, gt_labels,
                                 missing_segments, oracle_cfg):
        """Ignore only background-classified points inside missing actions.

        Retained sparse GT regions use exactly the original classification mask.
        """
        positions = torch.cat(points, dim=0)[:, 0]
        original_valid = torch.cat(mask_list, dim=1).bool()
        sparse_cls, _ = self.prepare_targets(points, gt_segments, gt_labels)
        sparse_positive = torch.stack(
            [target.sum(dim=-1) > 0 for target in sparse_cls], dim=0
        )
        margin_value = float(oracle_cfg.get('margin', 0.0))
        margin_mode = oracle_cfg.get('margin_mode', 'absolute')
        if margin_value < 0 or margin_mode not in ('absolute', 'relative'):
            raise ValueError('Invalid oracle margin or margin_mode')
        safe = original_valid.clone()
        for b, segments in enumerate(missing_segments):
            if segments.numel() == 0:
                continue
            duration = segments[:, 1] - segments[:, 0]
            margin = duration * margin_value if margin_mode == 'relative' else torch.full_like(duration, margin_value)
            inside_missing = (
                (positions[:, None] >= (segments[:, 0] - margin)[None, :]) &
                (positions[:, None] <= (segments[:, 1] + margin)[None, :])
            ).any(dim=1)
            safe[b] &= (~inside_missing | sparse_positive[b])
        return list(safe.split([p.shape[0] for p in points], dim=1))

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments,
               gt_labels, sample_valid_mask=None, update_loss_normalizer=True):
        oracle_segments = getattr(self, '_oracle_segments_for_loss', None)
        oracle_cfg = getattr(self, '_oracle_cfg_for_loss', None)
        if oracle_segments is None or oracle_cfg is None:
            raise RuntimeError('Oracle context missing in AnchorFreeHeadNeg.losses')

        missing_segments = self.select_missing_segments(gt_segments, oracle_segments)
        # Classification ignores uncertain, missing-GT regions only.
        # At 100% annotations, this mask is IDENTICAL to the original mask.
        cls_masks = self.build_oracle_valid_masks(
            points, mask_list, gt_segments, gt_labels, missing_segments, oracle_cfg
        )

        # Preserve the parent's sparse positive cls/reg AND sparse negative reg.
        losses = super().losses(
            cls_pred, reg_pred, cls_masks, points, gt_segments, gt_labels,
            sample_valid_mask=sample_valid_mask,
            update_loss_normalizer=update_loss_normalizer,
        )

        # The extra oracle loss is controlled independently by oracle_cfg.
        oracle_weight = float(oracle_cfg.get('extra_neg_reg_weight', self.neg_reg_weight))
        if oracle_weight < 0:
            raise ValueError('extra_neg_reg_weight must be nonnegative')
        if oracle_weight == 0:
            return losses

        missing_labels = [
            torch.zeros(seg.shape[0], dtype=torch.long, device=seg.device)
            for seg in missing_segments
        ]
        missing_cls, missing_reg = self.prepare_targets(points, missing_segments, missing_labels)
        missing_pos = torch.stack(
            [target.sum(dim=-1) > 0 for target in missing_cls], dim=0
        )
        valid = torch.cat(mask_list, dim=1).bool()
        missing_pos &= valid
        if sample_valid_mask is not None:
            sample_valid_mask = torch.as_tensor(
                sample_valid_mask, dtype=torch.bool, device=valid.device
            )
            missing_pos &= sample_valid_mask[:, None]

        pred_all = self.get_refined_proposals(points, reg_pred)
        split_sizes = [pred.shape[-1] for pred in reg_pred]
        missing_reg = torch.stack(missing_reg).permute(0, 2, 1).split(split_sizes, dim=-1)
        missing_target_all = self.get_refined_proposals(points, missing_reg)
        pred_pos = pred_all[missing_pos]
        target_pos = missing_target_all[missing_pos]

        if pred_pos.shape[0] == 0:
            extra_loss = pred_all.sum() * 0.0
        else:
            duration = (target_pos[:, 1] - target_pos[:, 0]).clamp(min=1e-6)
            margin_value = float(oracle_cfg.get('margin', 0.0))
            margin_mode = oracle_cfg.get('margin_mode', 'absolute')
            if margin_value < 0 or margin_mode not in ('absolute', 'relative'):
                raise ValueError('Invalid oracle margin or margin_mode')
            margin = duration * margin_value if margin_mode == 'relative' else torch.full_like(duration, margin_value)
            left_intrusion = F.relu(target_pos[:, 0] - margin - pred_pos[:, 0])
            right_intrusion = F.relu(pred_pos[:, 1] - target_pos[:, 1] - margin)
            extra_loss = ((left_intrusion + right_intrusion) / duration).sum()
            extra_loss = extra_loss / self.loss_normalizer.clamp(min=1)

        losses['oracle_neg_reg_loss'] = extra_loss * oracle_weight
        return losses
