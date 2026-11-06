import math
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..builder import HEADS, build_prior_generator, build_loss
from ..bricks import ConvModule, Scale


@HEADS.register_module()
class AnchorFreeHead(nn.Module):
    def __init__(
        self,
        num_classes,
        in_channels,
        feat_channels,
        num_convs=3,
        prior_generator=None,
        loss=None,
        loss_normalizer=100,
        loss_normalizer_momentum=0.9,
        center_sample="radius",
        center_sample_radius=1.5,
        label_smoothing=0,
        cls_prior_prob=0.01,
        loss_weight=1.0,
        filter_similar_gt=True,
        
        pos_reg_weight=1.0,
        neg_cls_weight=0.0,
        neg_reg_weight=0.0,
        neg_reg_margin=0.0,
        
        pseudo_neg_reg_weight=0.0,
        pseudo_neg_reg_margin=0.0,
    ):
        super(AnchorFreeHead, self).__init__()

        self.num_classes = num_classes
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.num_convs = num_convs
        self.cls_prior_prob = cls_prior_prob
        self.label_smoothing = label_smoothing
        self.filter_similar_gt = filter_similar_gt
        
        self.pos_reg_weight = float(pos_reg_weight)
        self.neg_cls_weight = float(neg_cls_weight)
        self.neg_reg_weight = float(neg_reg_weight)
        self.neg_reg_margin = float(neg_reg_margin)
        
        self.pseudo_neg_reg_weight = float(pseudo_neg_reg_weight)
        self.pseudo_neg_reg_margin = float(pseudo_neg_reg_margin)

        self.loss_weight = loss_weight
        self.center_sample = center_sample
        self.center_sample_radius = center_sample_radius
        self.loss_normalizer_momentum = loss_normalizer_momentum
        self.register_buffer("loss_normalizer", torch.tensor(loss_normalizer))  # save in the state_dict

        # point generator
        self.prior_generator = build_prior_generator(prior_generator)

        self._init_layers()

        self.cls_loss = build_loss(loss.cls_loss)
        self.reg_loss = build_loss(loss.reg_loss)

    def _init_layers(self):
        """Initialize layers of the head."""
        self._init_cls_convs()
        self._init_reg_convs()
        self._init_heads()

    def _init_cls_convs(self):
        """Initialize classification conv layers of the head."""
        self.cls_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.cls_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=dict(type="LN"),
                    act_cfg=dict(type="relu"),
                )
            )

    def _init_reg_convs(self):
        """Initialize bbox regression conv layers of the head."""
        self.reg_convs = nn.ModuleList([])
        for i in range(self.num_convs):
            self.reg_convs.append(
                ConvModule(
                    self.in_channels if i == 0 else self.feat_channels,
                    self.feat_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm_cfg=dict(type="LN"),
                    act_cfg=dict(type="relu"),
                )
            )

    def _init_heads(self):
        """Initialize predictor layers of the head."""
        self.cls_head = nn.Conv1d(self.feat_channels, self.num_classes, kernel_size=3, padding=1)
        self.reg_head = nn.Conv1d(self.feat_channels, 2, kernel_size=3, padding=1)
        self.scale = nn.ModuleList([Scale() for _ in range(len(self.prior_generator.strides))])

        # use prior in model initialization to improve stability
        # this will overwrite other weight init
        if self.cls_prior_prob > 0:
            bias_value = -(math.log((1 - self.cls_prior_prob) / self.cls_prior_prob))
            nn.init.constant_(self.cls_head.bias, bias_value)

    # def forward_train(self, feat_list, mask_list, gt_segments, gt_labels, **kwargs):
    #     cls_pred = []
    #     reg_pred = []

    #     for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
    #         cls_feat = feat
    #         reg_feat = feat

    #         for i in range(self.num_convs):
    #             cls_feat, mask = self.cls_convs[i](cls_feat, mask)
    #             reg_feat, mask = self.reg_convs[i](reg_feat, mask)

    #         cls_pred.append(self.cls_head(cls_feat))
    #         reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))

    #     points = self.prior_generator(feat_list)

    #     losses = self.losses(cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels)
    #     return losses
    # def forward_train(
    #     self,
    #     feat_list,
    #     mask_list,
    #     gt_segments,
    #     gt_labels,
    #     sample_valid_mask=None,
    #     update_loss_normalizer=True,
    #     **kwargs,
    # ):
    #     cls_pred = []
    #     reg_pred = []

    #     for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
    #         cls_feat = feat
    #         reg_feat = feat

    #         for i in range(self.num_convs):
    #             cls_feat, mask = self.cls_convs[i](cls_feat, mask)
    #             reg_feat, mask = self.reg_convs[i](reg_feat, mask)

    #         cls_pred.append(self.cls_head(cls_feat))
    #         reg_pred.append(
    #             F.relu(self.scale[l](self.reg_head(reg_feat)))
    #         )

    #     points = self.prior_generator(feat_list)

    #     losses = self.losses(
    #         cls_pred,
    #         reg_pred,
    #         mask_list,
    #         points,
    #         gt_segments,
    #         gt_labels,
    #         sample_valid_mask=sample_valid_mask,
    #         update_loss_normalizer=update_loss_normalizer,
    #     )

    #     return losses

    def forward_train(
        self,
        feat_list,
        mask_list,
        gt_segments,
        gt_labels,
        sample_valid_mask=None,
        update_loss_normalizer=True,
        npl_mode="labeled",
        **kwargs,
    ):
        
        npl_cfg = kwargs.get("npl_cfg", None)
        
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(
                self.cls_head(cls_feat)
            )

            reg_pred.append(
                F.relu(
                    self.scale[l](
                        self.reg_head(reg_feat)
                    )
                )
            )

        points = self.prior_generator(feat_list)

        # ========================================================
        # NPL pseudo / unlabeled branch
        #
        # L_u = L_cls + L_cons
        # NO pseudo regression supervision
        # ========================================================

        if npl_mode == "pseudo":
            return self.losses_npl_pseudo(
                cls_pred=cls_pred,
                reg_pred=reg_pred,
                mask_list=mask_list,
                points=points,
                gt_segments=gt_segments,
                gt_labels=gt_labels,
                npl_cfg=npl_cfg,
            )

        # ========================================================
        # Normal supervised branch
        #
        # L_s = L_cls + L_reg
        # ========================================================

        return self.losses(
            cls_pred,
            reg_pred,
            mask_list,
            points,
            gt_segments,
            gt_labels,
            sample_valid_mask=sample_valid_mask,
            update_loss_normalizer=update_loss_normalizer,
        )

    def forward_test(self, feat_list, mask_list, return_npl_raw=False, **kwargs):
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat = feat
            reg_feat = feat

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))

        points = self.prior_generator(feat_list)

        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]

        if not return_npl_raw:
            return proposals, scores

        return {"proposals": proposals,
                "scores": scores,
                "cls_pred": cls_pred,
                "reg_pred": reg_pred,
                "points": points,
                "mask_list": mask_list}
        # return proposals, scores

    def get_refined_proposals(self, points, reg_pred):
        points = torch.cat(points, dim=0)  # [T,4]
        reg_pred = torch.cat(reg_pred, dim=-1).permute(0, 2, 1)  # [B,T,2]

        start = points[:, 0][None] - reg_pred[:, :, 0] * points[:, 3][None]
        end = points[:, 0][None] + reg_pred[:, :, 1] * points[:, 3][None]
        proposals = torch.stack((start, end), dim=-1)  # [B,T,2]
        return proposals

    def get_valid_proposals_scores(self, points, reg_pred, cls_pred, mask_list):
        # apply regression to get refined proposals
        proposals = self.get_refined_proposals(points, reg_pred)  # [B,T,2]
        # proposal scores
        scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).sigmoid()  # [B,T,num_classes]

        # mask out invalid, and return a list with batch size
        masks = torch.cat(mask_list, dim=1)  # [B,T]
        new_proposals, new_scores = [], []
        for proposal, score, mask in zip(proposals, scores, masks):
            new_proposals.append(proposal[mask])  # [T,2]
            new_scores.append(score[mask])  # [T,num_classes]
        return new_proposals, new_scores

    # def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels):
    #     gt_cls, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)
    #     # positive mask
    #     gt_cls = torch.stack(gt_cls)
    #     valid_mask = torch.cat(mask_list, dim=1)
    #     pos_mask = torch.logical_and((gt_cls.sum(-1) > 0), valid_mask)
    #     num_pos = pos_mask.sum().item()

    #     # maintain an EMA of foreground to stabilize the loss normalizer
    #     # useful for small mini-batch training
    #     if self.training:
    #         self.loss_normalizer = self.loss_normalizer_momentum * self.loss_normalizer + (
    #             1 - self.loss_normalizer_momentum
    #         ) * max(num_pos, 1)
    #         loss_normalizer = self.loss_normalizer
    #     else:
    #         loss_normalizer = max(num_pos, 1)

    #     # 1. classification loss
    #     cls_pred = [x.permute(0, 2, 1) for x in cls_pred]
    #     cls_pred = torch.cat(cls_pred, dim=1)[valid_mask]
    #     gt_target = gt_cls[valid_mask]

    #     # optional label smoothing
    #     gt_target *= 1 - self.label_smoothing
    #     gt_target += self.label_smoothing / (self.num_classes + 1)

    #     cls_loss = self.cls_loss(cls_pred, gt_target, reduction="sum")
    #     cls_loss /= loss_normalizer

    #     # 2. regression using IoU/GIoU/DIOU loss (defined on positive samples)
    #     split_size = [reg.shape[-1] for reg in reg_pred]
    #     gt_reg = torch.stack(gt_reg).permute(0, 2, 1).split(split_size, dim=-1)  # [B,2,T]
    #     pred_segments = self.get_refined_proposals(points, reg_pred)[pos_mask]
    #     gt_segments = self.get_refined_proposals(points, gt_reg)[pos_mask]
    #     if num_pos == 0:
    #         reg_loss = pred_segments.sum() * 0
    #     else:
    #         # giou loss defined on positive samples
    #         reg_loss = self.reg_loss(pred_segments, gt_segments, reduction="sum")
    #         reg_loss /= loss_normalizer

    #     if self.loss_weight > 0:
    #         loss_weight = self.loss_weight
    #     else:
    #         loss_weight = cls_loss.detach() / max(reg_loss.item(), 0.01)

    #     return {"cls_loss": cls_loss, "reg_loss": reg_loss * loss_weight}

    def losses(
        self,
        cls_pred,
        reg_pred,
        mask_list,
        points,
        gt_segments,
        gt_labels,
        sample_valid_mask=None,
        update_loss_normalizer=True,
    ):
        gt_cls, gt_reg = self.prepare_targets(
            points,
            gt_segments,
            gt_labels,
        )

        # -------------------------------------------------
        # valid temporal locations
        # -------------------------------------------------
        gt_cls = torch.stack(gt_cls)

        valid_mask = torch.cat(
            mask_list,
            dim=1,
        )

        # -------------------------------------------------
        # SPOT semi-supervised extension
        # Ignore samples that have no reliable pseudo GT
        # -------------------------------------------------
        if sample_valid_mask is not None:

            sample_valid_mask = torch.as_tensor(
                sample_valid_mask,
                dtype=torch.bool,
                device=valid_mask.device,
            )

            # optional sanity check
            assert sample_valid_mask.numel() == valid_mask.shape[0], (
                f"sample_valid_mask has {sample_valid_mask.numel()} samples, "
                f"but batch size is {valid_mask.shape[0]}"
            )

            valid_mask = (
                valid_mask
                &
                sample_valid_mask[:, None]
            )

        # -------------------------------------------------
        # positive mask
        # -------------------------------------------------
        pos_mask = torch.logical_and(
            gt_cls.sum(-1) > 0,
            valid_mask,
        )

        num_pos = pos_mask.sum().item()

        # -------------------------------------------------
        # Entire local batch is ignored
        # -------------------------------------------------
        if valid_mask.sum().item() == 0:

            zero_cls = sum(
                x.sum() * 0.0
                for x in cls_pred
            )

            zero_reg = sum(
                x.sum() * 0.0
                for x in reg_pred
            )

            return {
                "cls_loss": zero_cls,
                "reg_loss": zero_reg,
            }

        # -------------------------------------------------
        # loss normalizer
        # -------------------------------------------------
        if self.training:
            if update_loss_normalizer:
                self.loss_normalizer = (
                    self.loss_normalizer_momentum
                    * self.loss_normalizer
                    + (1 - self.loss_normalizer_momentum)
                    * max(num_pos, 1)
                )

            loss_normalizer = self.loss_normalizer

        else:
            loss_normalizer = max(num_pos, 1)

        # -------------------------------------------------
        # classification loss
        # -------------------------------------------------
        cls_pred = [
            x.permute(0, 2, 1)
            for x in cls_pred
        ]

        # [B, total_T, C]
        cls_pred = torch.cat(
            cls_pred,
            dim=1,
        )

        # Keep full predictions for negative classification
        cls_pred_all = cls_pred

        # Original valid predictions
        cls_pred_valid = cls_pred_all[
            valid_mask
        ]

        gt_target = gt_cls[
            valid_mask
        ]

        # optional label smoothing
        gt_target *= (
            1 - self.label_smoothing
        )

        gt_target += (
            self.label_smoothing
            / (self.num_classes + 1)
        )

        cls_loss = self.cls_loss(
            cls_pred_valid,
            gt_target,
            reduction="sum",
        )

        cls_loss /= loss_normalizer
        
        # -------------------------------------------------
        # negative classification loss
        # -------------------------------------------------
        if self.neg_cls_weight > 0.0:

            # Valid points that are not assigned to any action class
            neg_mask = torch.logical_and(
                gt_cls.sum(-1) == 0,
                valid_mask,
            )

            if neg_mask.any():

                neg_pred = cls_pred_all[
                    neg_mask
                ]

                # Background = all action classes are zero
                neg_target = torch.zeros_like(
                    neg_pred
                )

                neg_cls_loss = self.cls_loss(
                    neg_pred,
                    neg_target,
                    reduction="sum",
                )

                neg_cls_loss /= loss_normalizer

            else:

                neg_cls_loss = (
                    cls_pred_all.sum() * 0.0
                )

        else:

            neg_cls_loss = (
                cls_pred_all.sum() * 0.0
            )

        # -------------------------------------------------
        # regression loss
        # -------------------------------------------------
        split_size = [
            reg.shape[-1]
            for reg in reg_pred
        ]

        gt_reg = (
            torch.stack(gt_reg)
            .permute(0, 2, 1)
            .split(split_size, dim=-1)
        )

        pred_segments = self.get_refined_proposals(
            points,
            reg_pred,
        )[pos_mask]

        gt_segments = self.get_refined_proposals(
            points,
            gt_reg,
        )[pos_mask]

        if num_pos == 0:

            reg_loss = (
                pred_segments.sum() * 0.0
            )

            neg_reg_loss = (
                pred_segments.sum() * 0.0
            )

        else:

            # ========================================================
            # Original ActionFormer regression loss
            # ========================================================
            if getattr(self, "_spread_weights", None) is not None:
                reg_loss = self.weighted_regression_loss(pred_segments, gt_segments)
            else:
                reg_loss = self.reg_loss(
                    pred_segments,
                    gt_segments,
                    reduction="sum",
                )

            reg_loss /= loss_normalizer

            # ========================================================
            # Negative regression loss
            #
            # Penalize prediction that extends outside GT boundaries.
            # Full-annotation oracle version.
            # ========================================================
            if self.neg_reg_weight > 0.0:

                # GT duration
                gt_duration = (
                    gt_segments[:, 1]
                    - gt_segments[:, 0]
                ).clamp(min=1e-6)

                # -------------------------------------------------
                # Unknown margin around GT boundaries
                #
                # neg_reg_margin = 0.0 -> exact GT boundary
                # neg_reg_margin = 0.1 -> 10% of GT duration
                # neg_reg_margin = 0.2 -> 20% of GT duration
                # -------------------------------------------------
                margin = (
                    gt_duration
                    * self.neg_reg_margin
                )

                # Negative region starts outside the unknown margin
                left_negative_boundary = (
                    gt_segments[:, 0]
                    - margin
                )

                right_negative_boundary = (
                    gt_segments[:, 1]
                    + margin
                )

                # Penalize only when prediction enters
                # the reliable negative region
                left_intrusion = F.relu(
                    left_negative_boundary
                    - pred_segments[:, 0]
                )

                right_intrusion = F.relu(
                    pred_segments[:, 1]
                    - right_negative_boundary
                )

                neg_reg_loss = (
                    (
                        left_intrusion
                        + right_intrusion
                    )
                    / gt_duration
                ).sum()

                neg_reg_loss /= loss_normalizer

            else:

                neg_reg_loss = (
                    pred_segments.sum() * 0.0
                )

        if self.loss_weight > 0:
            loss_weight = self.loss_weight

        else:
            loss_weight = (
                cls_loss.detach()
                / max(reg_loss.item(), 0.01)
            )

        losses = {
            "cls_loss": cls_loss,
            "reg_loss": reg_loss * loss_weight * self.pos_reg_weight,
        }

        if self.neg_cls_weight > 0.0:
            losses["neg_cls_loss"] = (
                neg_cls_loss
                * self.neg_cls_weight
            )

        if self.neg_reg_weight > 0.0:
            losses["neg_reg_loss"] = (
                neg_reg_loss
                * self.neg_reg_weight
            )

        return losses
    

    @torch.no_grad()
    def prepare_targets(self, points, gt_segments, gt_labels):
        concat_points = torch.cat(points, dim=0)
        num_pts = concat_points.shape[0]
        gt_cls, gt_reg = [], []

        for gt_segment, gt_label in zip(gt_segments, gt_labels):
            num_gts = gt_segment.shape[0]

            # corner case where current sample does not have actions
            if num_gts == 0:
                gt_cls.append(gt_segment.new_full((num_pts, self.num_classes), 0))
                gt_reg.append(gt_segment.new_zeros((num_pts, 2)))
                continue

            # compute the lengths of all segments -> F T x N
            lens = gt_segment[:, 1] - gt_segment[:, 0]
            lens = lens[None, :].repeat(num_pts, 1)

            # compute the distance of every point to each segment boundary
            # auto broadcasting for all reg target-> F T x N x2
            gt_segs = gt_segment[None].expand(num_pts, num_gts, 2)
            left = concat_points[:, 0, None] - gt_segs[:, :, 0]
            right = gt_segs[:, :, 1] - concat_points[:, 0, None]
            reg_targets = torch.stack((left, right), dim=-1)

            if self.center_sample == "radius":
                # center of all segments F T x N
                center_pts = 0.5 * (gt_segs[:, :, 0] + gt_segs[:, :, 1])
                # center sampling based on stride radius
                # compute the new boundaries:
                # concat_points[:, 3] stores the stride
                t_mins = center_pts - concat_points[:, 3, None] * self.center_sample_radius
                t_maxs = center_pts + concat_points[:, 3, None] * self.center_sample_radius
                # prevent t_mins / maxs from over-running the action boundary
                # left: torch.maximum(t_mins, gt_segs[:, :, 0])
                # right: torch.minimum(t_maxs, gt_segs[:, :, 1])
                # F T x N (distance to the new boundary)
                cb_dist_left = concat_points[:, 0, None] - torch.maximum(t_mins, gt_segs[:, :, 0])
                cb_dist_right = torch.minimum(t_maxs, gt_segs[:, :, 1]) - concat_points[:, 0, None]
                # F T x N x 2
                center_seg = torch.stack((cb_dist_left, cb_dist_right), -1)
                # F T x N
                inside_gt_seg_mask = center_seg.min(-1)[0] > 0
            else:
                # inside an gt action
                inside_gt_seg_mask = reg_targets.min(-1)[0] > 0

            # limit the regression range for each location
            max_regress_distance = reg_targets.max(-1)[0]
            # F T x N
            inside_regress_range = torch.logical_and(
                (max_regress_distance >= concat_points[:, 1, None]), (max_regress_distance <= concat_points[:, 2, None])
            )

            # if there are still more than one actions for one moment
            # pick the one with the shortest duration (easiest to regress)
            lens.masked_fill_(inside_gt_seg_mask == 0, float("inf"))
            lens.masked_fill_(inside_regress_range == 0, float("inf"))
            # F T x N -> F T
            min_len, min_len_inds = lens.min(dim=1)

            # corner case: multiple actions with very similar durations (e.g., THUMOS14)
            if self.filter_similar_gt:
                min_len_mask = torch.logical_and((lens <= (min_len[:, None] + 1e-3)), (lens < float("inf")))
            else:
                min_len_mask = lens < float("inf")
            min_len_mask = min_len_mask.to(reg_targets.dtype)

            # cls_targets: F T x C; reg_targets F T x 2
            gt_label_one_hot = F.one_hot(gt_label.long(), self.num_classes).to(reg_targets.dtype)
            cls_targets = min_len_mask @ gt_label_one_hot
            # to prevent multiple GT actions with the same label and boundaries
            cls_targets.clamp_(min=0.0, max=1.0)
            # OK to use min_len_inds
            reg_targets = reg_targets[range(num_pts), min_len_inds]
            # normalization based on stride
            reg_targets /= concat_points[:, 3, None]

            gt_cls.append(cls_targets)
            gt_reg.append(reg_targets)
        return gt_cls, gt_reg


    @torch.no_grad()
    def prepare_targets_npl(
        self,
        points,
        gt_segments,
        gt_labels,
    ):
        """
        Prepare targets for NPL pseudo-supervised branch.

        Returns:
            gt_cls:
                classification targets for every temporal point

            gt_assign:
                pseudo-instance index assigned to every temporal point

                -1 = background / invalid
                0 = pseudo instance #0
                1 = pseudo instance #1
                ...
        """

        concat_points = torch.cat(
            points,
            dim=0,
        )

        num_pts = concat_points.shape[0]

        gt_cls = []
        gt_assign = []

        for gt_segment, gt_label in zip(
            gt_segments,
            gt_labels,
        ):
            num_gts = gt_segment.shape[0]

            # ====================================================
            # No pseudo annotation in this cropped sample
            # ====================================================

            if num_gts == 0:

                cls_targets = gt_segment.new_zeros(
                    (
                        num_pts,
                        self.num_classes,
                    )
                )

                assign_targets = torch.full(
                    (num_pts,),
                    -1,
                    dtype=torch.long,
                    device=gt_segment.device,
                )

                gt_cls.append(cls_targets)
                gt_assign.append(assign_targets)

                continue

            # ====================================================
            # Duration of each pseudo instance
            # ====================================================

            lens = (
                gt_segment[:, 1]
                - gt_segment[:, 0]
            )

            lens = (
                lens[None, :]
                .repeat(
                    num_pts,
                    1,
                )
            )

            # ====================================================
            # Distance from point to pseudo boundaries
            # ====================================================

            gt_segs = (
                gt_segment[None]
                .expand(
                    num_pts,
                    num_gts,
                    2,
                )
            )

            left = (
                concat_points[:, 0, None]
                - gt_segs[:, :, 0]
            )

            right = (
                gt_segs[:, :, 1]
                - concat_points[:, 0, None]
            )

            reg_targets = torch.stack(
                (
                    left,
                    right,
                ),
                dim=-1,
            )

            # ====================================================
            # Center sampling
            #
            # Same rule as original ActionFormer target assignment.
            # ====================================================

            if self.center_sample == "radius":

                center_pts = (
                    0.5
                    * (
                        gt_segs[:, :, 0]
                        + gt_segs[:, :, 1]
                    )
                )

                t_mins = (
                    center_pts
                    - concat_points[:, 3, None]
                    * self.center_sample_radius
                )

                t_maxs = (
                    center_pts
                    + concat_points[:, 3, None]
                    * self.center_sample_radius
                )

                cb_dist_left = (
                    concat_points[:, 0, None]
                    - torch.maximum(
                        t_mins,
                        gt_segs[:, :, 0],
                    )
                )

                cb_dist_right = (
                    torch.minimum(
                        t_maxs,
                        gt_segs[:, :, 1],
                    )
                    - concat_points[:, 0, None]
                )

                center_seg = torch.stack(
                    (
                        cb_dist_left,
                        cb_dist_right,
                    ),
                    dim=-1,
                )

                inside_gt_seg_mask = (
                    center_seg.min(-1)[0] > 0
                )

            else:

                inside_gt_seg_mask = (
                    reg_targets.min(-1)[0] > 0
                )

            # ====================================================
            # Regression range constraint
            # ====================================================

            max_regress_distance = (
                reg_targets.max(-1)[0]
            )

            inside_regress_range = (
                torch.logical_and(
                    max_regress_distance
                    >= concat_points[:, 1, None],

                    max_regress_distance
                    <= concat_points[:, 2, None],
                )
            )

            # ====================================================
            # Same assignment policy as original ActionFormer
            # ====================================================

            lens.masked_fill_(
                inside_gt_seg_mask == 0,
                float("inf"),
            )

            lens.masked_fill_(
                inside_regress_range == 0,
                float("inf"),
            )

            min_len, min_len_inds = (
                lens.min(dim=1)
            )

            # ====================================================
            # Classification target
            # ====================================================

            if self.filter_similar_gt:

                min_len_mask = torch.logical_and(
                    lens
                    <= (
                        min_len[:, None]
                        + 1e-3
                    ),

                    lens
                    < float("inf"),
                )

            else:

                min_len_mask = (
                    lens < float("inf")
                )

            min_len_mask_float = (
                min_len_mask.to(
                    reg_targets.dtype
                )
            )

            gt_label_one_hot = (
                F.one_hot(
                    gt_label.long(),
                    self.num_classes,
                )
                .to(
                    reg_targets.dtype
                )
            )

            cls_targets = (
                min_len_mask_float
                @ gt_label_one_hot
            )

            cls_targets.clamp_(
                min=0.0,
                max=1.0,
            )

            # ====================================================
            # NPL pseudo-instance assignment
            #
            # min_len_inds already tells us which pseudo segment
            # each temporal point belongs to.
            # ====================================================

            assign_targets = (
                min_len_inds.clone()
            )

            positive_mask = (
                min_len
                < float("inf")
            )

            # Background / invalid point
            assign_targets[
                ~positive_mask
            ] = -1

            gt_cls.append(
                cls_targets
            )

            gt_assign.append(
                assign_targets
            )

        return (
            gt_cls,
            gt_assign,
        )

    def npl_consistency_loss(
        self,
        points,
        reg_pred,
        mask_list,
        gt_assign,
    ):
        """
        NPL temporal boundary consistency.

        1. Decode regression predictions into absolute boundaries.
        2. Compare only adjacent points within the same FPN level.
        3. Compare only points assigned to the same pseudo instance.
        4. Average consistency inside each pseudo instance.
        5. Then average across pseudo instances.
        """

        # ========================================================
        # Decode predicted boundaries
        # ========================================================

        pred_segments = self.get_refined_proposals(
            points,
            reg_pred,
        )
        # [B, total_T, 2]

        gt_assign = torch.stack(
            gt_assign,
            dim=0,
        )
        # [B, total_T]

        # ========================================================
        # Split by FPN level
        # ========================================================

        split_sizes = [
            pred.shape[-1]
            for pred in reg_pred
        ]

        pred_levels = pred_segments.split(
            split_sizes,
            dim=1,
        )

        assign_levels = gt_assign.split(
            split_sizes,
            dim=1,
        )

        # ========================================================
        # Collect losses by (batch_idx, pseudo_instance_id)
        # ========================================================

        instance_loss_dict = {}

        for (
            pred_level,
            assign_level,
            mask_level,
        ) in zip(
            pred_levels,
            assign_levels,
            mask_list,
        ):

            for b in range(
                pred_level.shape[0]
            ):

                pred_b = pred_level[b]
                assign_b = assign_level[b]
                valid_b = mask_level[b]

                if pred_b.shape[0] < 2:
                    continue

                # ------------------------------------------------
                # Adjacent decoded boundary difference
                # ------------------------------------------------

                boundary_diff = torch.abs(
                    pred_b[1:]
                    - pred_b[:-1]
                ).sum(dim=-1)

                # ------------------------------------------------
                # Pseudo instances present in this FPN level
                # ------------------------------------------------

                instance_ids = torch.unique(
                    assign_b[
                        assign_b >= 0
                    ]
                )

                for instance_id in instance_ids:

                    # Adjacent points must:
                    # 1) both belong to same pseudo instance
                    # 2) both be valid temporal locations

                    pair_mask = (
                        (assign_b[:-1] == instance_id)
                        &
                        (assign_b[1:] == instance_id)
                        &
                        valid_b[:-1]
                        &
                        valid_b[1:]
                    )

                    if not pair_mask.any():
                        continue

                    pair_losses = (
                        boundary_diff[
                            pair_mask
                        ]
                    )

                    # Unique key for one pseudo instance
                    key = (
                        b,
                        int(instance_id.item()),
                    )

                    if key not in instance_loss_dict:
                        instance_loss_dict[key] = []

                    instance_loss_dict[key].append(
                        pair_losses
                    )

        # ========================================================
        # No valid adjacent pseudo pairs
        # ========================================================

        if len(instance_loss_dict) == 0:

            return (
                pred_segments.sum()
                * 0.0
            )

        # ========================================================
        # Average within each pseudo instance
        # ========================================================

        instance_losses = []

        for pair_loss_list in (
            instance_loss_dict.values()
        ):

            all_pair_losses = torch.cat(
                pair_loss_list,
                dim=0,
            )

            instance_loss = (
                all_pair_losses.mean()
            )

            instance_losses.append(
                instance_loss
            )

        # ========================================================
        # Average across pseudo instances
        # ========================================================

        cons_loss = torch.stack(
            instance_losses
        ).mean()

        return cons_loss

    def losses_npl_pseudo(
        self,
        cls_pred,
        reg_pred,
        mask_list,
        points,
        gt_segments,
        gt_labels,
        npl_cfg=None,
    ):
        """
        NPL pseudo-supervised loss.

        L_u = L_u_cls + L_u_cons

        IMPORTANT:
            pseudo regression supervision is NOT used.
        """

        # ========================================================
        # Prepare pseudo classification target
        # + pseudo-instance assignment
        # ========================================================

        (
            gt_cls,
            gt_assign,
        ) = self.prepare_targets_npl(
            points,
            gt_segments,
            gt_labels,
        )

        gt_cls = torch.stack(
            gt_cls,
            dim=0,
        )

        valid_mask = torch.cat(
            mask_list,
            dim=1,
        )

        # ========================================================
        # Number of positive points
        # ========================================================

        pos_mask = torch.logical_and(
            gt_cls.sum(-1) > 0,
            valid_mask,
        )

        num_pos = (
            pos_mask.sum().item()
        )

        # ========================================================
        # Loss normalizer
        #
        # Do NOT update the shared EMA normalizer again here.
        #
        # Labeled branch already updated it once in this iteration.
        # ========================================================

        if self.training:

            loss_normalizer = (
                self.loss_normalizer
            )

        else:

            loss_normalizer = max(
                num_pos,
                1,
            )

        # ========================================================
        # Pseudo classification loss
        # ========================================================

        cls_pred_flat = [
            x.permute(
                0,
                2,
                1,
            )
            for x in cls_pred
        ]

        cls_pred_flat = torch.cat(
            cls_pred_flat,
            dim=1,
        )

        cls_pred_flat = (
            cls_pred_flat[
                valid_mask
            ]
        )

        gt_target = (
            gt_cls[
                valid_mask
            ]
        )

        # Same label smoothing rule as supervised branch
        gt_target *= (
            1
            - self.label_smoothing
        )

        gt_target += (
            self.label_smoothing
            / (
                self.num_classes
                + 1
            )
        )

        cls_loss = self.cls_loss(
            cls_pred_flat,
            gt_target,
            reduction="sum",
        )

        cls_loss /= (
            loss_normalizer
        )

        # ========================================================
        # NPL temporal boundary consistency
        # ========================================================

        cons_loss = (
            self.npl_consistency_loss(
                points=points,
                reg_pred=reg_pred,
                mask_list=mask_list,
                gt_assign=gt_assign,
            )
        )
        
        # ========================================================
        # Pseudo bounded negative regression
        #
        # No positive regression toward pseudo boundaries.
        # Only penalize predictions that extend beyond the
        # pseudo segment + unknown margin.
        # ========================================================

        if self.pseudo_neg_reg_weight > 0.0:

            pred_segments_all = self.get_refined_proposals(
                points,
                reg_pred,
            )
            # [B, total_T, 2]

            gt_assign_tensor = torch.stack(
                gt_assign,
                dim=0,
            )
            # [B, total_T]

            pseudo_neg_reg_loss = (
                pred_segments_all.sum() * 0.0
            )

            num_pseudo_neg = 0

            for b in range(pred_segments_all.shape[0]):

                pred_b = pred_segments_all[b]
                assign_b = gt_assign_tensor[b]
                valid_b = valid_mask[b]

                pseudo_segments_b = gt_segments[b]

                # points assigned to a pseudo instance
                pos_b = (
                    (assign_b >= 0)
                    & valid_b
                )

                if not pos_b.any():
                    continue

                pred_pos = pred_b[pos_b]
                assign_pos = assign_b[pos_b]

                target_pseudo = pseudo_segments_b[
                    assign_pos
                ]

                pseudo_duration = (
                    target_pseudo[:, 1]
                    - target_pseudo[:, 0]
                ).clamp(min=1e-6)

                margin = (
                    pseudo_duration
                    * self.pseudo_neg_reg_margin
                )

                left_negative_boundary = (
                    target_pseudo[:, 0]
                    - margin
                )

                right_negative_boundary = (
                    target_pseudo[:, 1]
                    + margin
                )

                left_intrusion = F.relu(
                    left_negative_boundary
                    - pred_pos[:, 0]
                )

                right_intrusion = F.relu(
                    pred_pos[:, 1]
                    - right_negative_boundary
                )

                instance_loss = (
                    left_intrusion
                    + right_intrusion
                ) / pseudo_duration

                pseudo_neg_reg_loss = (
                    pseudo_neg_reg_loss
                    + instance_loss.sum()
                )

                num_pseudo_neg += instance_loss.numel()

            if num_pseudo_neg > 0:
                pseudo_neg_reg_loss = (
                    pseudo_neg_reg_loss
                    / loss_normalizer
                )

        else:

            pseudo_neg_reg_loss = (
                sum(x.sum() * 0.0 for x in reg_pred)
            )
        
        if npl_cfg is None:
            consistency_weight = 1.0
        else:
            consistency_weight = float(getattr(npl_cfg, "consistency_weight", 1.0))
        
        cons_loss = consistency_weight * cons_loss

        # ========================================================
        # NO REGRESSION LOSS HERE
        # ========================================================

        losses = {
            "cls_loss": cls_loss,
            "cons_loss": cons_loss,
        }

        if self.pseudo_neg_reg_weight > 0.0:
            losses["pseudo_neg_reg_loss"] = (
                pseudo_neg_reg_loss
                * self.pseudo_neg_reg_weight
            )

        return losses