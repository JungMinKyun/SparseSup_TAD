import copy
import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm
import torch.utils.checkpoint as cp

import numpy as np

from mmengine.dataset import Compose
from mmengine.registry import MODELS as MM_BACKBONES
from mmengine.runner import load_checkpoint

BACKBONES = MM_BACKBONES

class BackboneWrapper(nn.Module):
    def __init__(self, cfg):
        super(BackboneWrapper, self).__init__()
        custom_cfg = cfg.custom
        model_cfg = copy.deepcopy(cfg)
        model_cfg.pop("custom")

        # build the backbone
        self.model = BACKBONES.build(model_cfg)

        # custom settings: pretrained checkpoint, post_processing_pipeline, norm_eval, freeze_backbone
        # 1. load the pretrained model
        if hasattr(custom_cfg, "pretrain") and custom_cfg.pretrain is not None:
            if hasattr(torch.serialization, "add_safe_globals"):
                torch.serialization.add_safe_globals(
                    [np.core.multiarray.scalar]
                )

            load_checkpoint(
                self.model,
                custom_cfg.pretrain,
                map_location="cpu",
            )
        else:
            print(
                "Warning: no pretrain path is provided, the backbone will be randomly initialized, "
                "unless you have initialized the weights in the model.py."
            )

        # 2. pre_processing_pipeline
        if hasattr(custom_cfg, "pre_processing_pipeline"):
            self.pre_processing_pipeline = Compose(custom_cfg.pre_processing_pipeline)
        else:
            self.pre_processing_pipeline = None

        # 3. post_processing_pipeline for pooling and other operations
        if hasattr(custom_cfg, "post_processing_pipeline"):
            self.post_processing_pipeline = Compose(custom_cfg.post_processing_pipeline)
        else:
            self.post_processing_pipeline = None

        # 4. norm_eval: set all norm layers to eval mode
        self.norm_eval = getattr(custom_cfg, "norm_eval", True)

        # 5. freeze_backbone: whether to freeze the backbone, default is False
        self.freeze_backbone = getattr(custom_cfg, "freeze_backbone", False)

        print("freeze_backbone: {}, norm_eval: {}".format(self.freeze_backbone, self.norm_eval))
        
        ############ Window Augmentation Code (Frame-wise) ############
        # # 6. temporal compression before ViT
        # self.temporal_compress_cfg = getattr(custom_cfg, "temporal_compress", None)

        # if self.temporal_compress_cfg is not None:
        #     self.use_temporal_compress = getattr(self.temporal_compress_cfg, "enable", False)
        #     self.temporal_compress_target_size = getattr(self.temporal_compress_cfg, "target_size", None)
        #     self.temporal_compress_method = getattr(self.temporal_compress_cfg, "method", "avg_pool")

        #     assert self.temporal_compress_target_size is not None, \
        #         "target_size should be provided when using temporal_compress"

        #     assert self.temporal_compress_method in [
        #         "avg_pool",
        #         "max_pool",
        #         "uniform_sample",
        #         "linear",
        #     ], f"Unsupported temporal_compress method: {self.temporal_compress_method}"

        # else:
        #     self.use_temporal_compress = False
        #     self.temporal_compress_target_size = None
        #     self.temporal_compress_method = None
        ############ Window Augmentation Code (Frame-wise) ############
        
        ############ Window Augmentation Code (Clip-wise) ############
        # 6. clip-level compression before ViT
        # NOTE:
        # We reuse custom_cfg.temporal_compress from the config.
        # target_size means effective total frames, e.g. 384.
        # Internally, we convert it to target number of clips: 384 // clip_len = 24.

        self.temporal_compress_cfg = getattr(custom_cfg, "temporal_compress", None)

        if self.temporal_compress_cfg is not None:
            self.use_temporal_compress = getattr(self.temporal_compress_cfg, "enable", False)
            self.temporal_compress_target_size = getattr(self.temporal_compress_cfg, "target_size", None)
            self.temporal_compress_method = getattr(self.temporal_compress_cfg, "method", "avg_pool")

            assert self.temporal_compress_target_size is not None, \
                "target_size should be provided when using temporal_compress"

            assert self.temporal_compress_method in [
                "avg_pool",
                "max_pool",
                "uniform_sample",
                "linear",
            ], f"Unsupported temporal_compress method: {self.temporal_compress_method}"

        else:
            self.use_temporal_compress = False
            self.temporal_compress_target_size = None
            self.temporal_compress_method = None


        # clip-level compression settings
        # model_cfg.backbone.num_frames is 16 in your config.
        self.clip_len = getattr(model_cfg.backbone, "num_frames", 16)

        # Reuse temporal_compress switch for clip_compress.
        self.use_clip_compress = self.use_temporal_compress

        if self.use_clip_compress:
            assert self.temporal_compress_target_size % self.clip_len == 0, \
                f"temporal_compress.target_size should be divisible by clip_len. " \
                f"Got target_size={self.temporal_compress_target_size}, clip_len={self.clip_len}"

            # e.g. 384 // 16 = 24 clips
            self.clip_compress_target_size = self.temporal_compress_target_size // self.clip_len
            self.clip_compress_method = self.temporal_compress_method
        else:
            self.clip_compress_target_size = None
            self.clip_compress_method = None
        ############ Window Augmentation Code (Clip-wise) ############

        # 6. whether to use temporal activation checkpointing
        self.use_temporal_checkpointing = getattr(custom_cfg, "temporal_checkpointing", False)
        if self.use_temporal_checkpointing:
            assert hasattr(
                custom_cfg, "temporal_checkpointing_chunk_num"
            ), "temporal_checkpointing_chunk_num should be provided when using temporal checkpointing"
            assert hasattr(
                custom_cfg, "temporal_checkpointing_chunk_dim"
            ), "temporal_checkpointing_chunk_dim should be provided when using temporal checkpointing"
            self.temporal_checkpointing_chunk_num = custom_cfg.temporal_checkpointing_chunk_num
            self.temporal_checkpointing_chunk_dim = custom_cfg.temporal_checkpointing_chunk_dim

    def forward(self, frames, masks=None):
        # two types: snippet or frame

        # snippet: 3D backbone, [bs, T, 3, clip_len, H, W]
        # frame: 3D backbone, [bs, 1, 3, T, H, W]

        # set all normalization layers
        self.set_norm_layer()

        # data preprocessing: normalize mean and std
        frames, _ = self.model.data_preprocessor.preprocess(
            self.tensor_to_list(frames),  # need list input
            data_samples=None,
            training=False,  # for blending, which is not used in openTAD
        )

        ############ Window Augmentation Code (Frame-wise) ############
        # temporal compression: [B, N, C, T, H, W] -> [B, N, C, K, H, W]
        # if self.use_temporal_compress:
        #     frames = self.temporal_compress(
        #         frames,
        #         target_size=self.temporal_compress_target_size,
        #         method=self.temporal_compress_method,
        #     )
        ############ Window Augmentation Code (Frame-wise) ############
        
        ############ Window Augmentation Code (Clip-wise) ############
        # clip-level compression:
        # [B, N, C, Total_T, H, W]
        # -> [B, target_clip_num, C, clip_len, H, W]
        if self.use_clip_compress:
            frames = self.clip_compress(
                frames,
                clip_len=self.clip_len,
                target_size=self.clip_compress_target_size,
                method=self.clip_compress_method,
            )
            # [B, K, C, clip_len, H, W]

            B, K, C, T, H, W = frames.shape

            # make it compatible with the existing post_processing_pipeline
            # [B, K, C, T, H, W] -> [B*K, 1, C, T, H, W]
            frames = frames.view(B * K, 1, C, T, H, W).contiguous()

            apply_pre_processing = False
        else:
            apply_pre_processing = True
        ############ Window Augmentation Code (Clip-wise) ############
        
        # pre_processing_pipeline:
        # if self.pre_processing_pipeline is not None:
        if apply_pre_processing and self.pre_processing_pipeline is not None:
            frames = self.pre_processing_pipeline(dict(frames=frames))["frames"]

        # flatten the batch dimension and num_segs dimension
        batches, num_segs = frames.shape[0:2]
        frames = frames.flatten(0, 1).contiguous()  # [bs*num_seg, ...]

        # go through the video backbone
        if self.freeze_backbone:  # freeze everything even in training
            with torch.no_grad():
                if self.use_temporal_checkpointing:
                    features = self.temporal_checkpointing(
                        frames,
                        self.temporal_checkpointing_chunk_num,
                        self.temporal_checkpointing_chunk_dim,
                    )
                else:
                    features = self.model.backbone(frames)

        else:  # let the model.train() or model.eval() decide whether to freeze
            if self.use_temporal_checkpointing:
                features = self.temporal_checkpointing(
                    frames,
                    self.temporal_checkpointing_chunk_num,
                    self.temporal_checkpointing_chunk_dim,
                )
            else:
                features = self.model.backbone(frames)

        # unflatten and pool the features
        if isinstance(features, (tuple, list)):
            features = torch.cat([self.unflatten_and_pool_features(f, batches, num_segs) for f in features], dim=1)
        else:
            features = self.unflatten_and_pool_features(features, batches, num_segs)

        # apply mask
        if masks is not None and features.dim() == 3:
            features = features * masks.unsqueeze(1).detach().float()

        # make sure detector has the float32 input
        features = features.to(torch.float32)
        return features

    def tensor_to_list(self, tensor):
        return [t for t in tensor]

    def unflatten_and_pool_features(self, features, batches, num_segs):
        # unflatten the batch dimension and num_segs dimension
        features = features.unflatten(dim=0, sizes=(batches, num_segs))  # [bs, num_seg, ...]

        # convert the feature to [B,C,T]: pooling and other operations
        if self.post_processing_pipeline is not None:
            features = self.post_processing_pipeline(dict(feats=features))["feats"]
        return features

    def set_norm_layer(self):
        if self.norm_eval:
            for m in self.modules():
                if isinstance(m, (nn.LayerNorm, nn.GroupNorm, _BatchNorm)):
                    m.eval()

                    for param in m.parameters():
                        param.requires_grad = False

    def temporal_checkpointing(self, frames, chunk_num, chunk_dim):
        """Temporal Checkpointing for Video Backbone.

        Temporal checkpointing will 1) split the video frames along the temporal dimension and sequentially forward each chunk with
        no gradients. 2) The backward pass will recompute the intermediate activations and compute each chunk's gradient. 3) Backbone's
        gradients will be accumulated along different chunks.

        Args:
            frames (Tensor): input frames, [B*N,3,T,H,W]
            chunk_num (int): number of chunks to split the temporal dimension
            chunk_dim (int): input shape is [B*N,3,T,H,W], so either dim=0 or 2 is fine
        """

        def _inner_forward(frames):
            return self.model.backbone(frames)

        video_feat = []
        for mini_frames in torch.chunk(frames, chunk_num, dim=chunk_dim):  # B*N is chunked
            # we can use torch.cp.checkpoint to implement an efficient temporal checkpointing mechanism
            mini_feat = cp.checkpoint(
                _inner_forward,
                mini_frames,
                use_reentrant=False,
            )
            video_feat.append(mini_feat)

        if isinstance(video_feat[0], (tuple, list)):
            video_feat = [torch.cat([f[idx] for f in video_feat], dim=chunk_dim) for idx in range(len(video_feat[0]))]
        else:
            video_feat = torch.cat(video_feat, dim=chunk_dim)
        return video_feat

    ############ Window Augmentation Code (Frame-wise) ############
    def temporal_compress(self, frames, target_size, method="avg_pool"):
        """
        Compress temporal dimension before ViT.

        Args:
            frames: Tensor, [B, N, C, T, H, W]
            target_size: int, target temporal length K
            method: str, avg_pool / max_pool / uniform_sample / linear

        Returns:
            Tensor, [B, N, C, K, H, W]
        """
        assert frames.dim() == 6, \
            f"Expected frames with shape [B,N,C,T,H,W], but got {frames.shape}"

        B, N, C, T, H, W = frames.shape

        if target_size == T:
            return frames

        assert target_size < T, \
            f"target_size should be smaller than input T. Got target_size={target_size}, T={T}"

        if method in ["avg_pool", "max_pool"]:
            assert T % target_size == 0, \
                f"For {method}, T should be divisible by target_size. Got T={T}, target_size={target_size}"

            ratio = T // target_size
            frames = frames.view(B, N, C, target_size, ratio, H, W)

            if method == "avg_pool":
                frames = frames.mean(dim=4)
            elif method == "max_pool":
                frames = frames.max(dim=4).values

            return frames.contiguous()

        elif method == "uniform_sample":
            indices = torch.linspace(
                0, T - 1, steps=target_size, device=frames.device
            ).long()
            frames = frames.index_select(dim=3, index=indices)
            return frames.contiguous()

        elif method == "linear":
            # interpolate temporal dimension
            frames = frames.permute(0, 1, 3, 2, 4, 5).contiguous()
            # [B, N, T, C, H, W]
            frames = frames.view(B * N, T, C * H * W)
            frames = frames.transpose(1, 2)
            # [B*N, C*H*W, T]

            frames = torch.nn.functional.interpolate(
                frames,
                size=target_size,
                mode="linear",
                align_corners=False,
            )

            frames = frames.transpose(1, 2)
            frames = frames.view(B, N, target_size, C, H, W)
            frames = frames.permute(0, 1, 3, 2, 4, 5).contiguous()
            # [B, N, C, K, H, W]
            return frames

        else:
            raise ValueError(f"Unsupported temporal compression method: {method}")
        ############ Window Augmentation Code (Frame-wise) ############
        
    ############ Window Augmentation Code (Clip-wise) ############
    def clip_compress(self, frames, clip_len, target_size, method="avg_pool"):
        """
        Clip-level compression before ViT.

        Args:
            frames: Tensor, [B, N, C, Total_T, H, W]
                    Usually [B, 1, C, 768, H, W]
            clip_len: int, number of frames per clip, e.g., 16
            target_size: int, target number of clips, e.g., 24
            method: str, avg_pool / max_pool / uniform_sample / linear

        Returns:
            Tensor, [B, target_size, C, clip_len, H, W]
        """
        assert frames.dim() == 6, \
            f"Expected frames with shape [B,N,C,T,H,W], but got {frames.shape}"

        B, N, C, Total_T, H, W = frames.shape

        assert N == 1, \
            f"clip_compress assumes input before chunking: [B,1,C,T,H,W]. Got N={N}"

        assert Total_T % clip_len == 0, \
            f"Total_T should be divisible by clip_len. Got Total_T={Total_T}, clip_len={clip_len}"

        num_clips = Total_T // clip_len

        if target_size == num_clips:
            return frames.view(B, num_clips, C, clip_len, H, W).contiguous()

        assert target_size < num_clips, \
            f"target_size should be smaller than num_clips. Got target_size={target_size}, num_clips={num_clips}"

        # [B, 1, C, Total_T, H, W]
        # -> [B, num_clips, C, clip_len, H, W]
        frames = frames.view(B, N, C, num_clips, clip_len, H, W)
        frames = frames.squeeze(1)  # [B, num_clips, C, clip_len, H, W]
        frames = frames.permute(0, 1, 2, 3, 4, 5).contiguous()

        if method in ["avg_pool", "max_pool"]:
            assert num_clips % target_size == 0, \
                f"For {method}, num_clips should be divisible by target_size. " \
                f"Got num_clips={num_clips}, target_size={target_size}"

            ratio = num_clips // target_size

            # [B, num_clips, C, clip_len, H, W]
            # -> [B, target_size, ratio, C, clip_len, H, W]
            frames = frames.view(B, target_size, ratio, C, clip_len, H, W)

            if method == "avg_pool":
                frames = frames.mean(dim=2)
            elif method == "max_pool":
                frames = frames.max(dim=2).values

            return frames.contiguous()

        elif method == "uniform_sample":
            indices = torch.linspace(
                0, num_clips - 1, steps=target_size, device=frames.device
            ).long()

            frames = frames.index_select(dim=1, index=indices)
            return frames.contiguous()

        elif method == "linear":
            # Interpolate along clip dimension.
            # [B, num_clips, C, clip_len, H, W]
            # -> [B, C*clip_len*H*W, num_clips]
            frames = frames.permute(0, 2, 3, 4, 5, 1).contiguous()
            frames = frames.view(B, C * clip_len * H * W, num_clips)

            frames = torch.nn.functional.interpolate(
                frames,
                size=target_size,
                mode="linear",
                align_corners=False,
            )

            # [B, C*clip_len*H*W, target_size]
            # -> [B, target_size, C, clip_len, H, W]
            frames = frames.view(B, C, clip_len, H, W, target_size)
            frames = frames.permute(0, 5, 1, 2, 3, 4).contiguous()

            return frames

        else:
            raise ValueError(f"Unsupported clip compression method: {method}")
        
        ############ Window Augmentation Code (Clip-wise) ############