"""Independent APL detector, isolated from the NPL-specific ActionFormer path.

Place at opentad/models/detectors/actionformer_apl.py and import in
opentad/models/detectors/__init__.py.
"""
from ..builder import DETECTORS
from .actionformer import ActionFormer


@DETECTORS.register_module()
class ActionFormerAPL(ActionFormer):
    """Backbone/projection/neck identical to ActionFormer; APL-specific head.

    Stage 1: rpn_head.forward_train must include *trained* ALQA losses.
    Stage 2: `return_apl_raw=True` exposes aligned proposal, quality and
    instance-feature tensors to generate_weak_pseudo_apl.py.
    """

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels, **kwargs):
        if self.with_backbone:
            x = self.backbone(inputs)
        else:
            x = inputs
        x, masks = self.pad_data(x, masks)
        if self.with_projection:
            x, masks = self.projection(x, masks)
        if self.with_neck:
            x, masks = self.neck(x, masks)
        losses = self.rpn_head.forward_train(
            x, masks, gt_segments=gt_segments, gt_labels=gt_labels, **kwargs
        )
        if 'loss_alqa_quality' not in losses or 'loss_alqa_cls' not in losses:
            raise RuntimeError('APL Stage-1 requires a head that trains both ALQA objectives.')
        losses['cost'] = sum(v for k, v in losses.items() if k != 'cost')
        return losses

    def forward_test(self, inputs, masks, metas=None, infer_cfg=None,
                     return_apl_raw=False, **kwargs):
        if self.with_backbone:
            x = self.backbone(inputs)
        else:
            x = inputs
        x, masks = self.pad_data(x, masks)
        if self.with_projection:
            x, masks = self.projection(x, masks)
        if self.with_neck:
            x, masks = self.neck(x, masks)
        outputs = self.rpn_head.forward_test(
            x, masks, return_apl_raw=return_apl_raw, **kwargs
        )
        if return_apl_raw:
            required = ('proposals', 'cls_probs', 'tiou_probs',
                        'tnd_probs', 'instance_features')
            if not isinstance(outputs, dict) or any(k not in outputs for k in required):
                raise RuntimeError('APL head did not return the required trained raw outputs.')
        return outputs
