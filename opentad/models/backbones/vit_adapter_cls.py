# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Union

import math
import torch
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from torch import Tensor, nn
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks import DropPath
from mmcv.cnn.bricks.transformer import FFN, PatchEmbed
from mmengine.registry import MODELS
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import constant_init, trunc_normal_init
from mmaction.utils import ConfigType, OptConfigType
from mmaction.models.backbones.vit_mae import get_sinusoid_encoding


class Adapter(BaseModule):
    """Original AdaTAD temporal adapter for PATCH tokens only."""

    def __init__(
        self,
        embed_dims: int,
        mlp_ratio: float = 0.25,
        kernel_size: int = 3,
        dilation: int = 1,
        temporal_size: int = 384,
    ) -> None:
        super().__init__()

        hidden_dims = int(embed_dims * mlp_ratio)

        self.temporal_size = temporal_size
        self.dwconv = nn.Conv1d(
            hidden_dims,
            hidden_dims,
            kernel_size=kernel_size,
            stride=1,
            padding=(kernel_size // 2) * dilation,
            dilation=dilation,
            groups=hidden_dims,
        )
        self.conv = nn.Conv1d(hidden_dims, hidden_dims, 1)
        self.dwconv.weight.data.normal_(mean=0.0, std=math.sqrt(2.0 / kernel_size))
        self.dwconv.bias.data.zero_()
        self.conv.weight.data.normal_(mean=0.0, std=math.sqrt(2.0 / hidden_dims))
        self.conv.bias.data.zero_()

        self.down_proj = nn.Linear(embed_dims, hidden_dims)
        self.act = nn.GELU()
        self.up_proj = nn.Linear(hidden_dims, embed_dims)
        self.gamma = nn.Parameter(torch.ones(1))
        trunc_normal_init(self.down_proj, std=0.02, bias=0)
        constant_init(self.up_proj, 0)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        inputs = x

        x = self.down_proj(x)
        x = self.act(x)

        B, N, C = x.shape
        expected_unit = self.temporal_size * h * w
        if (B * N) % expected_unit != 0:
            raise ValueError(
                "Patch tokens cannot be reshaped for the temporal adapter: "
                f"B={B}, N={N}, temporal_size={self.temporal_size}, "
                f"h={h}, w={w}."
            )

        attn = x.reshape(-1, self.temporal_size, h, w, C)
        attn = attn.permute(0, 2, 3, 4, 1).flatten(0, 2)
        attn = self.dwconv(attn)
        attn = self.conv(attn)
        attn = attn.unflatten(0, (-1, h, w)).permute(0, 4, 1, 2, 3)
        attn = attn.reshape(B, N, C)
        x = x + attn

        x = self.up_proj(x)
        return x * self.gamma + inputs


class AdapterCLSFusion(Adapter):
    """Version-3 adapter.

    PATCH tokens follow the original AdaTAD temporal adapter. Afterwards,
    the CLS token of each input clip is broadcast to that clip's PATCH tokens
    and added with a learnable scalar gate.

        P_adapt = Adapter(P)
        P_out   = P_adapt + alpha * CLS

    ``alpha`` is initialized to zero, so the adapter starts exactly from the
    PATCH-only AdaTAD behavior and learns how much CLS information to inject.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cls_scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        patch_tokens: Tensor,
        cls_tokens: Tensor,
        h: int,
        w: int,
    ) -> Tensor:
        patch_tokens = super().forward(patch_tokens, h, w)

        # Default setup uses one CLS token per clip.  For num_cls_tokens > 1,
        # use their mean as one clip-level global representation.
        cls_context = cls_tokens.mean(dim=1, keepdim=True)
        patch_tokens = patch_tokens + self.cls_scale * cls_context
        return patch_tokens


class AdapterCLSPlain(BaseModule):
    """Plain CLS adapter using pointwise 1D convolution.

    Each clip's CLS token is adapted independently:

        CLS -> down_proj -> GELU -> Conv1d(kernel_size=1)
            -> up_proj -> residual

    Since clips remain in the batch dimension, this module does NOT mix
    information across clips.
    """

    def __init__(
        self,
        embed_dims: int,
        mlp_ratio: float = 0.25,
        **kwargs,
    ) -> None:
        super().__init__()

        hidden_dims = int(embed_dims * mlp_ratio)

        self.down_proj = nn.Linear(embed_dims, hidden_dims)
        self.act = nn.GELU()

        self.conv = nn.Conv1d(
            hidden_dims,
            hidden_dims,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.up_proj = nn.Linear(hidden_dims, embed_dims)
        self.gamma = nn.Parameter(torch.ones(1))

        trunc_normal_init(self.down_proj, std=0.02, bias=0)
        self.conv.weight.data.normal_(
            mean=0.0,
            std=math.sqrt(2.0 / hidden_dims),
        )
        self.conv.bias.data.zero_()
        constant_init(self.up_proj, 0)

    def forward(self, cls_tokens: Tensor) -> Tensor:
        inputs = cls_tokens

        x = self.down_proj(cls_tokens)
        x = self.act(x)

        # [B_clip, K_cls, C] -> [B_clip, C, K_cls]
        # K_cls is normally 1, so clips in the batch stay independent.
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)

        x = self.up_proj(x)
        return x * self.gamma + inputs


class AdapterCLSPlainJoint(BaseModule):
    """PATCH temporal adapter + independent Plain CLS adapter.

    PATCH uses the original AdaTAD temporal adapter.
    CLS uses a pointwise Conv1d(kernel_size=1) adapter per clip, so there is
    no explicit cross-clip CLS interaction in this version.
    """

    def __init__(
        self,
        embed_dims: int,
        mlp_ratio: float = 0.25,
        kernel_size: int = 3,
        dilation: int = 1,
        temporal_size: int = 384,
    ) -> None:
        super().__init__()

        self.patch_adapter = Adapter(
            embed_dims=embed_dims,
            mlp_ratio=mlp_ratio,
            kernel_size=kernel_size,
            dilation=dilation,
            temporal_size=temporal_size,
        )
        self.cls_adapter = AdapterCLSPlain(
            embed_dims=embed_dims,
            mlp_ratio=mlp_ratio,
        )

    def forward(
        self,
        patch_tokens: Tensor,
        cls_tokens: Tensor,
        h: int,
        w: int,
    ) -> tuple[Tensor, Tensor]:
        patch_tokens = self.patch_adapter(patch_tokens, h, w)
        cls_tokens = self.cls_adapter(cls_tokens)
        return patch_tokens, cls_tokens


class AdapterCLSJoint(Adapter):
    """Version-4 joint PATCH/CLS temporal adapter.

    PATCH and CLS use the SAME adapter projection/Conv1D parameters, but are
    convolved on their natural temporal axes:

      * PATCH: tubelet-level sequence, length = ``temporal_size``.
      * CLS:   clip-level sequence, length = number of clips in the long input.

    For example, with total_frames=768, num_frames=16, tubelet_size=2:
      PATCH temporal length = 768 / 2 = 384
      CLS temporal length   = 768 / 16 = 48

    This avoids pretending that CLS has an (h, w) spatial location while still
    making CLS participate in the temporal Conv at every adapter-enabled block.
    """

    def _temporal_conv_cls(
        self,
        cls_hidden: Tensor,
        patch_tokens_per_clip: int,
    ) -> Tensor:
        B, K, C = cls_hidden.shape

        # temporal_size is measured in patch/tubelet time steps.  One clip
        # contributes patch_tokens_per_clip temporal steps at each (h, w).
        if self.temporal_size % patch_tokens_per_clip != 0:
            raise ValueError(
                "temporal_size must be divisible by patch temporal tokens per "
                f"clip, but got temporal_size={self.temporal_size}, "
                f"patch_tokens_per_clip={patch_tokens_per_clip}."
            )

        clips_per_video = self.temporal_size // patch_tokens_per_clip
        if B % clips_per_video != 0:
            raise ValueError(
                "CLS batch cannot be grouped into complete long-video sequences: "
                f"B={B}, clips_per_video={clips_per_video}."
            )

        num_videos = B // clips_per_video

        # [B, K, C] -> [num_videos*K, C, clips_per_video]
        cls_seq = cls_hidden.reshape(num_videos, clips_per_video, K, C)
        cls_seq = cls_seq.permute(0, 2, 3, 1).flatten(0, 1)

        cls_attn = self.dwconv(cls_seq)
        cls_attn = self.conv(cls_attn)
        cls_seq = cls_seq + cls_attn

        # Restore [B, K, C].
        cls_seq = cls_seq.unflatten(0, (num_videos, K))
        cls_seq = cls_seq.permute(0, 3, 1, 2).reshape(B, K, C)
        return cls_seq

    def forward(
        self,
        patch_tokens: Tensor,
        cls_tokens: Tensor,
        h: int,
        w: int,
    ) -> tuple[Tensor, Tensor]:
        patch_inputs = patch_tokens
        cls_inputs = cls_tokens

        # Shared adapter down projection.
        patch_hidden = self.act(self.down_proj(patch_tokens))
        cls_hidden = self.act(self.down_proj(cls_tokens))

        # ---- PATCH temporal Conv (identical to the AdaTAD baseline) ----
        B, N, C = patch_hidden.shape
        expected_unit = self.temporal_size * h * w
        if (B * N) % expected_unit != 0:
            raise ValueError(
                "Patch tokens cannot be reshaped for the temporal adapter: "
                f"B={B}, N={N}, temporal_size={self.temporal_size}, "
                f"h={h}, w={w}."
            )

        patch_attn = patch_hidden.reshape(-1, self.temporal_size, h, w, C)
        patch_attn = patch_attn.permute(0, 2, 3, 4, 1).flatten(0, 2)
        patch_attn = self.dwconv(patch_attn)
        patch_attn = self.conv(patch_attn)
        patch_attn = patch_attn.unflatten(0, (-1, h, w)).permute(0, 4, 1, 2, 3)
        patch_attn = patch_attn.reshape(B, N, C)
        patch_hidden = patch_hidden + patch_attn

        # ---- CLS temporal Conv with the same Conv parameters ----
        spatial_tokens = h * w
        if N % spatial_tokens != 0:
            raise ValueError(
                f"N={N} is not divisible by h*w={spatial_tokens}; cannot infer "
                "the temporal patch length of one clip."
            )
        patch_tokens_per_clip = N // spatial_tokens
        cls_hidden = self._temporal_conv_cls(
            cls_hidden,
            patch_tokens_per_clip=patch_tokens_per_clip,
        )

        # Shared adapter up projection / residual scaling.
        patch_out = self.up_proj(patch_hidden) * self.gamma + patch_inputs
        cls_out = self.up_proj(cls_hidden) * self.gamma + cls_inputs
        return patch_out, cls_out


class Attention(BaseModule):
    """Multi-head self-attention."""

    def __init__(
        self,
        embed_dims: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        attn_drop_rate: float = 0.0,
        drop_rate: float = 0.0,
        init_cfg: OptConfigType = None,
        **kwargs,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        head_embed_dims = embed_dims // num_heads
        self.scale = qk_scale or head_embed_dims**-0.5

        if qkv_bias:
            self._init_qv_bias()

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=False)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(drop_rate)

    def _init_qv_bias(self) -> None:
        self.q_bias = nn.Parameter(torch.zeros(self.embed_dims))
        self.v_bias = nn.Parameter(torch.zeros(self.embed_dims))

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape

        if hasattr(self, "q_bias"):
            k_bias = torch.zeros_like(self.v_bias, requires_grad=False)
            qkv_bias = torch.cat((self.q_bias, k_bias, self.v_bias))
            qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        else:
            qkv = self.qkv(x)

        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p)
        x = x.transpose(1, 2).reshape(B, N, -1)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class _BlockBase(BaseModule):
    """Shared ViT block setup for the three CLS-adapter variants."""

    adapter_cls = Adapter

    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        mlp_ratio: int = 4.0,
        qkv_bias: bool = True,
        qk_scale: Optional[float] = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        act_cfg: ConfigType = dict(type="GELU"),
        norm_cfg: ConfigType = dict(type="LN", eps=1e-6),
        init_cfg: OptConfigType = None,
        with_cp: bool = False,
        use_adapter: bool = False,
        adapter_mlp_ratio: float = 0.25,
        temporal_size: int = 384,
        num_cls_tokens: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(init_cfg=init_cfg)

        self.with_cp = with_cp
        self.use_adapter = use_adapter
        self.num_cls_tokens = int(num_cls_tokens)

        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = Attention(
            embed_dims,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            drop_rate=drop_rate,
        )

        self.drop_path = nn.Identity()
        if drop_path_rate > 0.0:
            self.drop_path = DropPath(drop_path_rate)
        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]

        mlp_hidden_dim = int(embed_dims * mlp_ratio)
        self.mlp = FFN(
            embed_dims=embed_dims,
            feedforward_channels=mlp_hidden_dim,
            act_cfg=act_cfg,
            ffn_drop=drop_rate,
            add_identity=False,
        )

        if self.use_adapter:
            self.adapter = self.adapter_cls(
                embed_dims=embed_dims,
                kernel_size=3,
                dilation=1,
                temporal_size=temporal_size,
                mlp_ratio=adapter_mlp_ratio,
            )

    def _vit_forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class BlockAdapterCls1(_BlockBase):
    """Version 2: ViT sees [CLS+PATCH], Adapter sees PATCH only."""

    adapter_cls = Adapter

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        def _inner_forward(x):
            x = self._vit_forward(x)

            if self.use_adapter:
                cls_tokens = x[:, : self.num_cls_tokens, :]
                patch_tokens = x[:, self.num_cls_tokens :, :]

                # CLS bypasses the adapter and waits for PATCH adaptation.
                patch_tokens = self.adapter(patch_tokens, h, w)
                x = torch.cat((cls_tokens, patch_tokens), dim=1)
            return x

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)


class BlockAdapterCLS2(_BlockBase):
    """Version 3: PATCH Adapter + learnable CLS-to-PATCH residual fusion."""

    adapter_cls = AdapterCLSFusion

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        def _inner_forward(x):
            x = self._vit_forward(x)

            if self.use_adapter:
                cls_tokens = x[:, : self.num_cls_tokens, :]
                patch_tokens = x[:, self.num_cls_tokens :, :]

                patch_tokens = self.adapter(
                    patch_tokens,
                    cls_tokens,
                    h,
                    w,
                )
                x = torch.cat((cls_tokens, patch_tokens), dim=1)
            return x

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)


class BlockAdapterCLS3(_BlockBase):
    """Version 4: PATCH temporal adapter + independent Plain CLS adapter."""

    adapter_cls = AdapterCLSPlainJoint

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        def _inner_forward(x):
            x = self._vit_forward(x)

            if self.use_adapter:
                cls_tokens = x[:, : self.num_cls_tokens, :]
                patch_tokens = x[:, self.num_cls_tokens :, :]

                patch_tokens, cls_tokens = self.adapter(
                    patch_tokens,
                    cls_tokens,
                    h,
                    w,
                )
                x = torch.cat((cls_tokens, patch_tokens), dim=1)
            return x

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)


class BlockAdapterCLS4(_BlockBase):
    """Version 5: PATCH and CLS are both temporally adapted."""

    adapter_cls = AdapterCLSJoint

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        def _inner_forward(x):
            x = self._vit_forward(x)

            if self.use_adapter:
                cls_tokens = x[:, : self.num_cls_tokens, :]
                patch_tokens = x[:, self.num_cls_tokens :, :]

                patch_tokens, cls_tokens = self.adapter(
                    patch_tokens,
                    cls_tokens,
                    h,
                    w,
                )
                x = torch.cat((cls_tokens, patch_tokens), dim=1)
            return x

        if self.with_cp and x.requires_grad:
            return cp.checkpoint(_inner_forward, x)
        return _inner_forward(x)


class _VisionTransformerAdapterCLSBase(BaseModule):
    """Shared backbone for CLS-aware AdaTAD variants.

    Token construction follows ``VisionTransformerCPCls`` exactly:

      PatchEmbed
        -> add sinusoidal positional encoding to PATCH tokens only
        -> prepend checkpoint-compatible learnable CLS token(s)
        -> run Transformer blocks jointly on [CLS, PATCH]
        -> remove CLS before returning to the TAD head

    Thus all four public variants keep the original patch-only downstream
    ActionFormer/TAD interface.
    """

    block_cls = BlockAdapterCls1

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dims: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: int = 4.0,
        qkv_bias: bool = True,
        qk_scale: int = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_cfg: ConfigType = dict(type="LN", eps=1e-6),
        num_frames: int = 16,
        tubelet_size: int = 2,
        use_mean_pooling: int = True,
        pretrained: Optional[str] = None,
        return_feat_map: bool = False,
        with_cp: bool = False,
        adapter_mlp_ratio: float = 0.25,
        total_frames: int = 768,
        adapter_index: list = [3, 5, 7, 11],
        num_cls_tokens: int = 1,
        init_cfg: Optional[Union[Dict, List[Dict]]] = [
            dict(type="TruncNormal", layer="Linear", std=0.02, bias=0.0),
            dict(type="Constant", layer="LayerNorm", val=1.0, bias=0.0),
        ],
        **kwargs,
    ) -> None:
        # Keep the same constructor convention as the supplied backbones.
        if pretrained:
            init_cfg = dict(type="Pretrained", checkpoint=pretrained)
        super().__init__(init_cfg=init_cfg)

        self.with_cp = with_cp
        self.embed_dims = embed_dims
        self.patch_size = patch_size
        self.num_frames = num_frames
        self.tubelet_size = tubelet_size
        self.total_frames = total_frames

        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            embed_dims=embed_dims,
            conv_type="Conv3d",
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
            padding=(0, 0, 0),
            dilation=(1, 1, 1),
        )

        grid_size = img_size // patch_size
        num_patches = grid_size**2 * (num_frames // tubelet_size)
        self.grid_size = (grid_size, grid_size)

        # Same CLS parameter/key convention as VisionTransformerCPCls.
        self.num_cls_tokens = int(num_cls_tokens)
        self.cls_token = nn.Parameter(
            torch.zeros(1, self.num_cls_tokens, embed_dims)
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # IMPORTANT: PE is for PATCH tokens only. CLS receives no PE.
        pos_embed = get_sinusoid_encoding(num_patches, embed_dims)
        self.register_buffer("pos_embed", pos_embed)

        # Kept for config/state compatibility, intentionally unused in forward,
        # matching the supplied VisionTransformerCPCls behavior.
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        temporal_size = total_frames // tubelet_size

        self.blocks = ModuleList(
            [
                self.block_cls(
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[i],
                    norm_cfg=norm_cfg,
                    with_cp=with_cp,
                    init_cfg=init_cfg,
                    use_adapter=i in adapter_index,
                    adapter_mlp_ratio=adapter_mlp_ratio,
                    temporal_size=temporal_size,
                    num_cls_tokens=self.num_cls_tokens,
                )
                for i in range(depth)
            ]
        )

        if use_mean_pooling:
            self.norm = nn.Identity()
            self.fc_norm = build_norm_layer(norm_cfg, embed_dims)[1]
        else:
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
            self.fc_norm = None

        self.return_feat_map = return_feat_map

        num_vit_param = sum(
            p.numel()
            for name, p in self.named_parameters()
            if "adapter" not in name
        )
        num_adapter_param = sum(
            p.numel()
            for name, p in self.named_parameters()
            if "adapter" in name
        )
        ratio = num_adapter_param / num_vit_param * 100
        print(
            "ViT's param: {}, Adapter's params: {}, ratio: {:2.1f}%".format(
                num_vit_param,
                num_adapter_param,
                ratio,
            )
        )

    def _get_patch_pos_embed(self, h: int, w: int, x: Tensor) -> Tensor:
        if (h, w) != self.grid_size:
            pos_embed = self.pos_embed.reshape(
                -1,
                *self.grid_size,
                self.embed_dims,
            )
            pos_embed = pos_embed.permute(0, 3, 1, 2)
            pos_embed = F.interpolate(
                pos_embed,
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )
            pos_embed = pos_embed.permute(0, 2, 3, 1).flatten(1, 2)
            pos_embed = pos_embed.reshape(1, -1, self.embed_dims)
        else:
            pos_embed = self.pos_embed

        return pos_embed.type_as(x).to(x.device)

    def forward(self, x: Tensor) -> Tensor:
        self._freeze_layers()

        b, _, _, h, w = x.shape
        h //= self.patch_size
        w //= self.patch_size

        # [B, L_patch, C]
        patch_tokens = self.patch_embed(x)[0]

        # Follow VisionTransformerCPCls/post-training token construction:
        # PATCH PE first, then prepend CLS without a CLS positional embedding.
        patch_tokens = patch_tokens + self._get_patch_pos_embed(
            h,
            w,
            patch_tokens,
        )
        cls_tokens = self.cls_token.expand(b, -1, -1).type_as(patch_tokens)
        x = torch.cat((cls_tokens, patch_tokens), dim=1)

        for blk in self.blocks:
            x = blk(x, h, w)

        x = self.norm(x)

        # All requested versions send PATCH only to the downstream TAD head.
        patch_tokens = x[:, self.num_cls_tokens :, :]

        if self.return_feat_map:
            patch_tokens = patch_tokens.reshape(
                b,
                -1,
                h,
                w,
                self.embed_dims,
            )
            patch_tokens = patch_tokens.permute(0, 4, 1, 2, 3)
            return patch_tokens

        if self.fc_norm is not None:
            return self.fc_norm(patch_tokens.mean(1))

        return patch_tokens[:, 0]

    def _freeze_layers(self):
        """Freeze the pretrained backbone; keep Adapter parameters trainable."""

        self.patch_embed.eval()
        for m in self.patch_embed.modules():
            for param in m.parameters():
                param.requires_grad = False

        # CLS comes from the pretrained/post-trained backbone and follows the
        # AdaTAD rule: backbone representation parameters are frozen.
        self.cls_token.requires_grad = False

        for block in self.blocks:
            for name, module in block.named_children():
                # Any module named 'adapter' remains trainable. drop_path has no
                # learnable parameters and is left untouched as in the baseline.
                if "adapter" not in name and name != "drop_path":
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False


@MODELS.register_module()
class VisionTransformerAdapterCls1(_VisionTransformerAdapterCLSBase):
    """Version 2.

    ViT       : CLS + PATCH
    Adapter   : PATCH only; CLS bypasses the adapter at adapter-enabled blocks
    TAD head  : PATCH only
    """

    block_cls = BlockAdapterCls1


@MODELS.register_module()
class VisionTransformerAdapterCLS2(_VisionTransformerAdapterCLSBase):
    """Version 3.

    ViT       : CLS + PATCH
    Adapter   : PATCH temporal adapter, then learnable CLS residual sum to PATCH
    TAD head  : PATCH only
    """

    block_cls = BlockAdapterCLS2


@MODELS.register_module()
class VisionTransformerAdapterCLS3(_VisionTransformerAdapterCLSBase):
    """Version 4.

    ViT       : CLS + PATCH
    Adapter   : PATCH uses the original AdaTAD temporal Adapter.
                CLS uses an independent Plain 1D Conv adapter
                (kernel_size=1), with NO explicit inter-clip CLS mixing.
    TAD head  : PATCH only
    """

    block_cls = BlockAdapterCLS3


@MODELS.register_module()
class VisionTransformerAdapterCLS4(_VisionTransformerAdapterCLSBase):
    """Version 5.

    ViT       : CLS + PATCH
    Adapter   : PATCH and CLS both receive temporal Conv adaptation.
                PATCH is adapted on the tubelet-level long temporal axis,
                while CLS is adapted across the clip-level temporal axis.
    TAD head  : PATCH only
    """

    block_cls = BlockAdapterCLS4