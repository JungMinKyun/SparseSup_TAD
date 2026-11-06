"""Preserve clip identities while resizing packed patch/event features."""
import torch
from torch.nn import functional as F
from mmengine.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PackedEventInterpolate:
    def __init__(self, size, event_channels):
        self.size, self.event_channels = size, event_channels

    def __call__(self, results):
        features = results["feats"]
        patch = F.interpolate(features[:, :-self.event_channels], size=self.size,
                              mode="linear", align_corners=False)
        event = F.interpolate(features[:, -self.event_channels:], size=self.size,
                              mode="nearest")
        results["feats"] = torch.cat((patch, event), 1)
        return results
