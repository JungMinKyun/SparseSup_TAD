"""ActionFormer variant adding point dropout only on explicit pseudo forwards."""
from ..builder import DETECTORS
from .actionformer import ActionFormer
from tools.mean_teacher_core import point_dropout


@DETECTORS.register_module()
class MeanTeacherActionFormer(ActionFormer):
    def __init__(self, *args, point_dropout_probability=.05,
                 point_dropout_levels=(0, 1, 2, 3, 4, 5), **kwargs):
        super().__init__(*args, **kwargs)
        # The legacy default constructs an integer buffer, but training updates
        # it to a floating average. Allocate float before load_state_dict so a
        # resumed normalizer is not silently truncated back to an integer.
        self.rpn_head.loss_normalizer = self.rpn_head.loss_normalizer.float()
        if not 0 <= point_dropout_probability < 1:
            raise ValueError('Invalid point dropout probability')
        self.point_dropout_probability = point_dropout_probability
        self.point_dropout_levels = tuple(point_dropout_levels)
        self.point_dropout_stats = {}

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels,
                      mt_pseudo_branch=False, **kwargs):
        x = self.backbone(inputs) if self.with_backbone else inputs
        x, masks = self.pad_data(x, masks)
        if self.with_projection:
            x, masks = self.projection(x, masks)
        if self.with_neck:
            x, masks = self.neck(x, masks)
        x, self.point_dropout_stats = point_dropout(
            x, masks, self.point_dropout_probability,
            training=self.training and mt_pseudo_branch, levels=self.point_dropout_levels)
        if 'gt_is_pseudo' in kwargs:
            kwargs['mt_is_pseudo'] = kwargs.pop('gt_is_pseudo')
        losses = self.rpn_head.forward_train(
            x, masks, gt_segments=gt_segments, gt_labels=gt_labels, **kwargs)
        losses['cost'] = sum(losses.values())
        return losses
