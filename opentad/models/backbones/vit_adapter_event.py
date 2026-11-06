"""Expose final E without changing Cls1's joint [C, E, patch] computation."""
import torch
from mmengine.registry import MODELS
from .vit_adapter_cls import VisionTransformerAdapterCls1


@MODELS.register_module()
class VisionTransformerAdapterEvent(VisionTransformerAdapterCls1):
    """Cls1 with an extra output channel group carrying each clip's final E.

    All CLS tokens participate in every original ViT block. Adapters still
    process patches only. Parameter keys/shapes match the two-token Cls1.
    The detector separates the packed event channels before patch projection.
    """

    def __init__(self, event_index=1, detach_event=False, **kwargs):
        if kwargs.pop("num_cls_tokens", 2) != 2:
            raise ValueError("A two-token Cls1 checkpoint is required")
        if event_index not in (0, 1):
            raise ValueError("event_index must select one of the two CLS tokens")
        if not kwargs.get("return_feat_map", False):
            raise ValueError("Event transport requires return_feat_map=True")
        super().__init__(num_cls_tokens=2, **kwargs)
        self.event_index = event_index
        self.detach_event = detach_event

    def forward(self, x):
        # Match the original Cls1 forward up to and including final norm.
        self._freeze_layers()
        b, _, _, h, w = x.shape
        h, w = h // self.patch_size, w // self.patch_size
        patch_tokens = self.patch_embed(x)[0]
        patch_tokens = patch_tokens + self._get_patch_pos_embed(h, w, patch_tokens)
        cls_tokens = self.cls_token.expand(b, -1, -1).type_as(patch_tokens)
        x = torch.cat((cls_tokens, patch_tokens), dim=1)
        for block in self.blocks:
            x = block(x, h, w)
        x = self.norm(x)

        # The sole addition to Cls1 is preserving the final event activation.
        event = x[:, self.event_index:self.event_index + 1]
        if self.detach_event:
            event = event.detach()
        patch_tokens = x[:, self.num_cls_tokens:]
        patch_tokens = patch_tokens.reshape(b, -1, h, w, self.embed_dims)
        patch_tokens = patch_tokens.permute(0, 4, 1, 2, 3)
        event = event.transpose(1, 2).unsqueeze(-1).unsqueeze(-1).expand_as(patch_tokens)
        return torch.cat((patch_tokens, event), dim=1)
