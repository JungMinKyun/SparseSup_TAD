"""APL-specific ActionFormer head. No NPL loss branches are used.

Implements ALQA on shared regression-tower features. The original ActionFormer
supervised classification/regression terms remain as stabilizing auxiliaries;
this is an OpenTAD adaptation, not a verified exact reproduction of APL.
"""
import torch
import torch.nn.functional as F
from ..builder import HEADS
from .actionformer_head import ActionFormerHead
from .apl_modules import (ALQAQualityHead, temporal_diou_targets,
                          alqa_joint_scores, alqa_location_loss,
                          alqa_soft_focal_loss)


@HEADS.register_module()
class ActionFormerAPLHead(ActionFormerHead):
    def __init__(self, num_classes, in_channels, feat_channels,
                 alqa_quality_weight=1.0, alqa_cls_weight=1.0,
                 alqa_aux_cls_weight=1.0, alqa_aux_reg_weight=1.0,
                 **kwargs):
        super().__init__(num_classes=num_classes, in_channels=in_channels,
                         feat_channels=feat_channels, **kwargs)
        self.alqa_quality = ALQAQualityHead(feat_channels)
        self.alqa_quality_weight = float(alqa_quality_weight)
        self.alqa_cls_weight = float(alqa_cls_weight)
        self.alqa_aux_cls_weight = float(alqa_aux_cls_weight)
        self.alqa_aux_reg_weight = float(alqa_aux_reg_weight)

    def _predict(self, feat_list, mask_list):
        cls_preds, reg_preds, tiou_preds, tnd_preds, reg_features = [], [], [], [], []
        for level, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cf, rf = feat, feat
            for cls_conv, reg_conv in zip(self.cls_convs, self.reg_convs):
                cf, _ = cls_conv(cf, mask)
                rf, _ = reg_conv(rf, mask)
            cls_preds.append(self.cls_head(cf))
            reg_preds.append(F.relu(self.scale[level](self.reg_head(rf))))
            q_iou, q_nd = self.alqa_quality(rf)
            tiou_preds.append(q_iou)
            tnd_preds.append(q_nd)
            reg_features.append(rf)
        points = self.prior_generator(feat_list)
        return cls_preds, reg_preds, tiou_preds, tnd_preds, reg_features, points

    def forward_train(self, feat_list, mask_list, gt_segments, gt_labels,
                      sample_valid_mask=None, update_loss_normalizer=True,
                      apl_mode='labeled', **kwargs):
        if apl_mode not in ('labeled', 'pseudo'):
            raise ValueError(f'Invalid apl_mode: {apl_mode}')
        cls, reg, tiou, tnd, _, points = self._predict(feat_list, mask_list)
        masks = torch.cat(mask_list, dim=1).bool()
        if sample_valid_mask is not None:
            masks = masks & torch.as_tensor(sample_valid_mask, device=masks.device, dtype=torch.bool)[:, None]
        gt_cls_list, gt_reg_list = self.prepare_targets(points, gt_segments, gt_labels)
        gt_cls = torch.stack(gt_cls_list)
        pos_mask = (gt_cls.sum(-1) > 0) & masks
        chunks = [r.shape[-1] for r in reg]
        gt_reg = torch.stack(gt_reg_list).permute(0, 2, 1).split(chunks, dim=-1)
        decoded = self.get_refined_proposals(points, reg)
        decoded_gt = self.get_refined_proposals(points, gt_reg)
        with torch.no_grad():
            true_iou, true_nd = temporal_diou_targets(decoded.detach(), decoded_gt)
        pred_iou = torch.cat(tiou, dim=1)
        pred_nd = torch.cat(tnd, dim=1)
        # BCE on sigmoid probabilities must execute in FP32 under AMP.
        with torch.cuda.amp.autocast(enabled=False):
            quality_loss = alqa_location_loss(pred_iou.float(), pred_nd.float(),
                                              true_iou.float(), true_nd.float(), pos_mask)
            cls_prob = torch.cat(cls, dim=-1).permute(0, 2, 1).float().sigmoid()
            joint = alqa_joint_scores(cls_prob, pred_iou.float(), pred_nd.float())
            class_index = gt_cls.argmax(-1).long().masked_fill(~pos_mask, -1)
            alqa_cls = alqa_soft_focal_loss(joint, class_index, true_iou.float(),
                                            true_nd.float(), masks)
        # IMPORTANT: Use ordinary ActionFormer losses for stable auxiliary supervision.
        # No NPL pseudo loss or NPL consistency is called here.
        aux = self.losses(cls, reg, mask_list, points, gt_segments, gt_labels,
                          sample_valid_mask=sample_valid_mask,
                          update_loss_normalizer=update_loss_normalizer)
        return {
            'cls_loss': aux['cls_loss'] * self.alqa_aux_cls_weight,
            'reg_loss': aux['reg_loss'] * self.alqa_aux_reg_weight,
            'loss_alqa_quality': quality_loss * self.alqa_quality_weight,
            'loss_alqa_cls': alqa_cls * self.alqa_cls_weight,
        }

    def forward_test(self, feat_list, mask_list, return_apl_raw=False, **kwargs):
        cls, reg, tiou, tnd, reg_features, points = self._predict(feat_list, mask_list)
        proposals = self.get_refined_proposals(points, reg)
        cls_prob = torch.cat(cls, dim=-1).permute(0, 2, 1).sigmoid()
        quality_iou = torch.cat(tiou, dim=1)
        quality_nd = torch.cat(tnd, dim=1)
        features = torch.cat(reg_features, dim=-1).permute(0, 2, 1)
        mask = torch.cat(mask_list, dim=1).bool()
        if not return_apl_raw:
            scores = alqa_joint_scores(cls_prob, quality_iou, quality_nd)
            return ([x[m] for x, m in zip(proposals, mask)],
                    [x[m] for x, m in zip(scores, mask)])
        return {
            'proposals': [x[m] for x, m in zip(proposals, mask)],
            'cls_probs': [x[m] for x, m in zip(cls_prob, mask)],
            'tiou_probs': [x[m] for x, m in zip(quality_iou, mask)],
            'tnd_probs': [x[m] for x, m in zip(quality_nd, mask)],
            'instance_features': [x[m] for x, m in zip(features, mask)],
        }

    @torch.no_grad()
    def extract_gt_embeddings(self, feat_list, mask_list, gt_segments, gt_labels):
        """Return pooled regression-tower embeddings for GT segments.

        Uses the same FPN point coordinate system as predictions. Features from
        each level with points inside a GT segment are pooled independently,
        then pooled again across levels. This matches the embedding dimension
        of Stage2 per-proposal regression features (but pooling differs).
        """
        _, _, _, _, reg_feats, points = self._predict(feat_list, mask_list)
        centers = [p[:, 0] for p in points]
        all_embs, all_labels = [], []
        for b, (segments, labels) in enumerate(zip(gt_segments, gt_labels)):
            for segment, label in zip(segments, labels):
                feats = []
                for feat, centers_level, valid in zip(reg_feats, centers, mask_list):
                    use = (centers_level >= segment[0]) & (centers_level <= segment[1]) & valid[b].bool()
                    if use.any():
                        feats.append(feat[b, :, use].amax(-1))
                if feats:
                    all_embs.append(torch.stack(feats).amax(0))
                    all_labels.append(label.long())
        if not all_embs:
            return reg_feats[0].new_empty(0, self.feat_channels), torch.empty(0, device=reg_feats[0].device, dtype=torch.long)
        return torch.stack(all_embs), torch.stack(all_labels)
