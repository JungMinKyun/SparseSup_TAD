"""ActionFormer with explicit clip-level event transport and configurable fusion."""
import copy
import torch
from torch.nn import functional as F
from ..builder import DETECTORS
from .actionformer import ActionFormer
from ..dense_heads.event_fusion import EventFusion


@DETECTORS.register_module()
class ActionFormerEvent(ActionFormer):
    def __init__(self, event_channels, event_stage="head", event_fusion=None,
                 event_clip_steps=16, **kwargs):
        # Do not leave unused branch-fusion parameters in DDP/optimizer groups.
        if event_stage != "head" and kwargs.get("rpn_head", {}).get("type") == "ActionFormerEventHead":
            kwargs["rpn_head"] = copy.deepcopy(kwargs["rpn_head"])
            kwargs["rpn_head"]["event_target"] = "none"
        super().__init__(**kwargs)
        if event_stage not in ("none", "pre_projection", "post_neck", "head"):
            raise ValueError("Unsupported event_stage")
        if event_clip_steps < 1:
            raise ValueError("event_clip_steps must be positive")
        self.event_channels = event_channels
        self.event_stage = event_stage
        self.event_clip_steps = event_clip_steps
        if event_stage == "head" and not hasattr(self.rpn_head, "fuse_branches"):
            raise ValueError("head fusion requires ActionFormerEventHead")
        self.event_fusion = None
        if event_stage in ("pre_projection", "post_neck"):
            channels = self.projection.in_channels if event_stage == "pre_projection" else self.rpn_head.in_channels
            # Projection implementations do not all expose in_channels.
            self.event_fusion = EventFusion(event_channels, channels, **dict(event_fusion or {}))

    def _extract_event_features(self, inputs, masks):
        packed = self.backbone(inputs) if self.with_backbone else inputs
        if packed.ndim != 3 or packed.shape[1] <= self.event_channels:
            raise ValueError("Expected packed [B, patch_channels + event_channels, T]")
        patch, event = packed[:, :-self.event_channels], packed[:, -self.event_channels:]
        if patch.shape[-1] != masks.shape[-1]:
            raise ValueError("Backbone output length and input mask must match")
        # Packing uses the unmodified BackboneWrapper pooling/interpolation pipeline.
        # Recover one event per clip before temporal convolution; never convolve
        # along the artificially repeated detector-resolution event sequence.
        steps = self.event_clip_steps
        if event.shape[-1] % steps:
            raise ValueError("Feature length must be divisible by event_clip_steps")
        b, d, _ = event.shape
        grouped_mask = masks.bool().reshape(b, -1, steps)
        weights = grouped_mask[:, None].to(event.dtype)
        event = (event.reshape(b, d, -1, steps) * weights).sum(-1) / weights.sum(-1).clamp_min(1)
        event_mask = grouped_mask.any(-1)
        if self.event_stage == "pre_projection":
            patch = self.event_fusion(patch, event, event_mask, masks)
        patch, masks = self.pad_data(patch, masks)
        if patch.shape[-1] % steps:
            raise ValueError("Padded detector length must be divisible by event_clip_steps")
        event_padding = patch.shape[-1] // steps - event.shape[-1]
        event = F.pad(event, (0, event_padding))
        event_mask = F.pad(event_mask, (0, event_padding))
        if self.with_projection:
            patch, masks = self.projection(patch, masks)
        if self.with_neck:
            patch, masks = self.neck(patch, masks)
        if self.event_stage == "post_neck":
            patch = tuple(self.event_fusion(p, event, event_mask, m) for p, m in zip(patch, masks))
        features = (event, event_mask) if self.event_stage == "head" else (None, None)
        return patch, masks, features

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels, **kwargs):
        x, masks, event = self._extract_event_features(inputs, masks)
        losses = self.rpn_head.forward_train(x, masks, gt_segments=gt_segments,
                                            gt_labels=gt_labels, event_features=event, **kwargs)
        losses["cost"] = sum(losses.values())
        return losses

    def forward_test(self, inputs, masks, metas=None, infer_cfg=None, return_npl_raw=False, **kwargs):
        x, masks, event = self._extract_event_features(inputs, masks)
        return self.rpn_head.forward_test(x, masks, event_features=event,
                                         return_npl_raw=return_npl_raw, **kwargs)
