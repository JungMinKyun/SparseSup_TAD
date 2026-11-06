import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bricks import ConvModule, TransformerBlock
from ..builder import PROJECTIONS


@PROJECTIONS.register_module()
class Conv1DTransformerProj(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        arch=(2, 2, 5),  # (#convs, #stem transformers, #branch transformers)
        conv_cfg=None,  # kernel_size proj_pdrop
        norm_cfg=None,
        attn_cfg=None,  # n_head n_mha_win_size attn_pdrop
        path_pdrop=0.0,  # dropout rate for drop path
        use_abs_pe=False,  # use absolute position embedding
        max_seq_len=2304,
        input_pdrop=0.0,  # drop out the input feature

        # ------------------------------------------------------------
        # Optional branch-wise downsampling strides.
        #
        # None:
        #   Original behavior.
        #   Every branch uses stride=2.
        #
        # Example:
        #   branch_strides=[2, 2, 2, 2]
        # ------------------------------------------------------------
        branch_strides=None,

        # ------------------------------------------------------------
        # If True, duplicate the LAST pyramid level using an
        # independent TransformerBlock.
        #
        # Important:
        #   This is NOT:
        #
        #       L4 -> refine -> L4
        #
        #   Instead:
        #
        #                   -> L4-A
        #       L3 ---------|
        #                   -> L4-B
        #
        #   Both L4-A and L4-B receive the SAME L3 input,
        #   but have independent Transformer parameters.
        #
        # Default False keeps the original behavior exactly.
        # ------------------------------------------------------------
        duplicate_last_level=False,
    ):
        super().__init__()
        assert len(arch) == 3

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.arch = arch

        self.kernel_size = conv_cfg["kernel_size"]
        self.proj_pdrop = conv_cfg["proj_pdrop"]

        self.scale_factor = 2  # original default branch downsampling factor

        self.n_mha_win_size = attn_cfg["n_mha_win_size"]
        self.n_head = attn_cfg["n_head"]
        self.attn_pdrop = 0.0  # as default

        self.path_pdrop = path_pdrop
        self.with_norm = norm_cfg is not None
        self.use_abs_pe = use_abs_pe
        self.max_seq_len = max_seq_len

        self.duplicate_last_level = duplicate_last_level

        self.input_pdrop = (
            nn.Dropout1d(p=input_pdrop)
            if input_pdrop > 0
            else None
        )

        # ============================================================
        # Branch stride configuration
        # ============================================================
        num_branch = arch[2]

        if branch_strides is None:
            # Original behavior:
            # every branch downsamples by 2
            self.branch_strides = [
                self.scale_factor
            ] * num_branch
        else:
            assert isinstance(
                branch_strides,
                (list, tuple),
            ), (
                "branch_strides must be None, list, or tuple."
            )

            assert len(branch_strides) == num_branch, (
                f"Length of branch_strides "
                f"({len(branch_strides)}) must match "
                f"the number of branch transformers "
                f"({num_branch})."
            )

            assert all(
                isinstance(s, int) and s >= 1
                for s in branch_strides
            ), (
                "Each branch stride must be "
                "an integer >= 1."
            )

            self.branch_strides = list(branch_strides)

        # duplicate requires at least one branch
        if self.duplicate_last_level:
            assert num_branch >= 1, (
                "duplicate_last_level=True requires "
                "at least one branch transformer."
            )

        # ============================================================
        # Attention window size
        # ============================================================
        if isinstance(self.n_mha_win_size, int):
            self.mha_win_size = [
                self.n_mha_win_size
            ] * (1 + arch[-1])

        else:
            assert len(self.n_mha_win_size) == (
                1 + arch[-1]
            )

            self.mha_win_size = self.n_mha_win_size

        # ============================================================
        # Feature projection
        # ============================================================
        if isinstance(self.in_channels, (list, tuple)):
            assert (
                isinstance(self.out_channels, (list, tuple))
                and len(self.in_channels)
                == len(self.out_channels)
            )

            self.proj = nn.ModuleList([])

            for n_in, n_out in zip(
                self.in_channels,
                self.out_channels,
            ):
                self.proj.append(
                    ConvModule(
                        n_in,
                        n_out,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                    )
                )

            in_channels = out_channels = sum(
                self.out_channels
            )

        else:
            self.proj = None

        # ============================================================
        # Position embedding
        # ============================================================
        if self.use_abs_pe:
            pos_embed = (
                get_sinusoid_encoding(
                    self.max_seq_len,
                    out_channels,
                )
                / (out_channels**0.5)
            )

            self.register_buffer(
                "pos_embed",
                pos_embed,
                persistent=False,
            )

        # ============================================================
        # Embedding network using convs
        # ============================================================
        self.embed = nn.ModuleList()

        for i in range(arch[0]):
            self.embed.append(
                ConvModule(
                    in_channels
                    if i == 0
                    else out_channels,
                    out_channels,
                    kernel_size=self.kernel_size,
                    stride=1,
                    padding=self.kernel_size // 2,
                    norm_cfg=norm_cfg,
                    act_cfg=dict(type="relu"),
                )
            )

        # ============================================================
        # Stem transformer
        # ============================================================
        self.stem = nn.ModuleList()

        for idx in range(arch[1]):
            self.stem.append(
                TransformerBlock(
                    out_channels,
                    self.n_head,
                    n_ds_strides=(1, 1),
                    attn_pdrop=self.attn_pdrop,
                    proj_pdrop=self.proj_pdrop,
                    path_pdrop=self.path_pdrop,
                    mha_win_size=self.mha_win_size[0],
                )
            )

        # ============================================================
        # Sequential pyramid branches
        # ============================================================
        self.branch = nn.ModuleList()

        for idx in range(arch[2]):
            branch_stride = self.branch_strides[idx]

            self.branch.append(
                TransformerBlock(
                    out_channels,
                    self.n_head,
                    n_ds_strides=(
                        branch_stride,
                        branch_stride,
                    ),
                    attn_pdrop=self.attn_pdrop,
                    proj_pdrop=self.proj_pdrop,
                    path_pdrop=self.path_pdrop,
                    mha_win_size=self.mha_win_size[
                        1 + idx
                    ],
                )
            )

        # ============================================================
        # Optional duplicate LAST level
        #
        # It uses exactly the SAME input as the last normal branch,
        # but has its OWN parameters.
        #
        # Example with arch=(2,2,4):
        #
        # L0 -> L1 -> L2 -> L3
        #                    |--> normal L4
        #                    `--> duplicate L4
        #
        # Both use the same stride as the normal last branch.
        # ============================================================
        if self.duplicate_last_level:
            duplicate_stride = self.branch_strides[-1]

            self.duplicate_last_branch = TransformerBlock(
                out_channels,
                self.n_head,
                n_ds_strides=(
                    duplicate_stride,
                    duplicate_stride,
                ),
                attn_pdrop=self.attn_pdrop,
                proj_pdrop=self.proj_pdrop,
                path_pdrop=self.path_pdrop,

                # Use the same attention-window configuration
                # as the normal last branch.
                mha_win_size=self.mha_win_size[-1],
            )

        else:
            self.duplicate_last_branch = None

        # ============================================================
        # Init weights
        # ============================================================
        self.apply(self.__init_weights__)

    def __init_weights__(self, module):
        # set nn.Linear/nn.Conv1d bias term to 0
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            if module.bias is not None:
                torch.nn.init.constant_(
                    module.bias,
                    0.0,
                )

    def forward(self, x, mask):
        # x:
        #   [batch_size, feature_channel, sequence_length]
        #
        # mask:
        #   [batch_size, sequence_length]

        # ============================================================
        # Feature projection
        # ============================================================
        if self.proj is not None:
            x = torch.cat(
                [
                    proj(s, mask)[0]
                    for proj, s in zip(
                        self.proj,
                        x.split(
                            self.in_channels,
                            dim=1,
                        ),
                    )
                ],
                dim=1,
            )

        # ============================================================
        # Input dropout
        # ============================================================
        if self.input_pdrop is not None:
            x = self.input_pdrop(x)

        # ============================================================
        # Embedding network
        # ============================================================
        for idx in range(len(self.embed)):
            x, mask = self.embed[idx](x, mask)

        # ============================================================
        # Position embedding - training
        # ============================================================
        if self.use_abs_pe and self.training:
            assert (
                x.shape[-1] <= self.max_seq_len
            ), "Reached max length."

            pe = self.pos_embed

            x = (
                x
                + pe[:, :, : x.shape[-1]]
                * mask.unsqueeze(1).to(x.dtype)
            )

        # ============================================================
        # Position embedding - inference
        # ============================================================
        if self.use_abs_pe and (not self.training):
            if x.shape[-1] >= self.max_seq_len:
                pe = F.interpolate(
                    self.pos_embed,
                    x.shape[-1],
                    mode="linear",
                    align_corners=False,
                )
            else:
                pe = self.pos_embed

            x = (
                x
                + pe[:, :, : x.shape[-1]]
                * mask.unsqueeze(1).to(x.dtype)
            )

        # ============================================================
        # Stem transformer
        # ============================================================
        for idx in range(len(self.stem)):
            x, mask = self.stem[idx](x, mask)

        # Stem output = FPN Level 0
        out_feats = (x,)
        out_masks = (mask,)

        # ============================================================
        # Main sequential pyramid branches
        # ============================================================
        for idx in range(len(self.branch)):

            # --------------------------------------------------------
            # For the final branch, save its INPUT if we need
            # a parallel duplicate level.
            #
            # Example:
            #
            # x_before_last = L3
            #
            # L3 -> normal branch    -> L4-A
            # L3 -> duplicate branch -> L4-B
            # --------------------------------------------------------
            if (
                self.duplicate_last_level
                and idx == len(self.branch) - 1
            ):
                duplicate_input = x
                duplicate_mask = mask

            # Normal sequential branch
            x, mask = self.branch[idx](x, mask)

            out_feats += (x,)
            out_masks += (mask,)

            # --------------------------------------------------------
            # Parallel duplicate last level
            # --------------------------------------------------------
            if (
                self.duplicate_last_level
                and idx == len(self.branch) - 1
            ):
                x_dup, mask_dup = (
                    self.duplicate_last_branch(
                        duplicate_input,
                        duplicate_mask,
                    )
                )

                out_feats += (x_dup,)
                out_masks += (mask_dup,)

        return out_feats, out_masks


def get_sinusoid_encoding(n_position, d_hid):
    """Sinusoid position encoding table"""

    def get_position_angle_vec(position):
        return [
            position
            / np.power(
                10000,
                2 * (hid_j // 2) / d_hid,
            )
            for hid_j in range(d_hid)
        ]

    sinusoid_table = np.array(
        [
            get_position_angle_vec(pos_i)
            for pos_i in range(n_position)
        ]
    )

    sinusoid_table[:, 0::2] = np.sin(
        sinusoid_table[:, 0::2]
    )

    sinusoid_table[:, 1::2] = np.cos(
        sinusoid_table[:, 1::2]
    )

    return (
        torch.FloatTensor(sinusoid_table)
        .unsqueeze(0)
        .transpose(1, 2)
    )