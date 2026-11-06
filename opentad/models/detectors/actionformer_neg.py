"""Oracle-negative ActionFormer detector.

Place alongside the existing actionformer.py. This preserves the original
backbone/projection/neck/padding/inference and optimizer-group behavior.
"""
from ..builder import DETECTORS
from .actionformer import ActionFormer


@DETECTORS.register_module()
class ActionFormerNeg(ActionFormer):
    def __init__(
        self,
        projection,
        rpn_head,
        neck=None,
        backbone=None,
        oracle_cfg=None,
    ):
        super().__init__(
            projection=projection,
            rpn_head=rpn_head,
            neck=neck,
            backbone=backbone,
        )

        self.oracle_cfg = oracle_cfg
        
    def forward_train(
        self, inputs, masks, metas, gt_segments, gt_labels,
        oracle_gt_segments=None, oracle_gt_labels=None, oracle_cfg=None,
        **kwargs,
    ):
        if oracle_cfg is None:
            oracle_cfg = self.oracle_cfg

        if oracle_cfg is None or not oracle_cfg.get("enabled", False):
            raise ValueError("ActionFormerNeg requires oracle_cfg.enabled=True")
        if oracle_gt_segments is None:
            raise ValueError('Oracle dataset must provide oracle_gt_segments')
        if not hasattr(self.rpn_head, 'build_oracle_valid_masks'):
            raise TypeError('ActionFormerNeg requires AnchorFreeHeadNeg')

        x = self.backbone(inputs) if self.with_backbone else inputs
        x, masks = self.pad_data(x, masks)
        if self.with_projection:
            x, masks = self.projection(x, masks)
        if self.with_neck:
            x, masks = self.neck(x, masks)

        losses = self.rpn_head.forward_train(
            x, masks,
            gt_segments=gt_segments,
            gt_labels=gt_labels,
            oracle_gt_segments=oracle_gt_segments,
            oracle_gt_labels=oracle_gt_labels,
            oracle_cfg=oracle_cfg,
            **kwargs,
        )
        if not losses or any(not hasattr(v, 'shape') for v in losses.values()):
            raise TypeError('Head must return tensor-valued loss entries')
        losses['cost'] = sum(losses.values())
        return losses
