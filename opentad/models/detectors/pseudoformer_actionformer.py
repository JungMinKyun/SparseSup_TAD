"""OpenTAD detector variant for PseudoFormer sparse adaptation.

No learnable parameters are added; preserves strict Stage1 checkpoint loading.
"""
from ..builder import DETECTORS
from .actionformer import ActionFormer


@DETECTORS.register_module()
class PseudoFormerActionFormer(ActionFormer):
    def pf_forward_loss(self, *args, **kwargs):
        kwargs['pf_enabled'] = True
        return self.forward_train(*args, **kwargs)

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels,
                      pf_enabled=False, **kwargs):
        if not pf_enabled:
            return super().forward_train(inputs, masks, metas, gt_segments, gt_labels, **kwargs)
        if not hasattr(self.rpn_head, 'forward_train'):
            raise RuntimeError('PseudoFormer head missing')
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
            x, masks, gt_segments=gt_segments, gt_labels=gt_labels,
            pf_enabled=True, **kwargs)
        # Diagnostics are detached: do not include them in cost.
        losses['cost'] = sum(v for k, v in losses.items()
                             if k not in ('pf_masked_cls_loss', 'pf_masked_reg_loss'))
        return losses
