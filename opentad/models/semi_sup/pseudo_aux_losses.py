import torch
import torch.nn.functional as F


def _temporal_iou_matrix(
    proposals,
    target_segments,
):
    """
    proposals:       [K, 2]
    target_segments: [N, 2]

    return:
        iou: [K, N]
    """

    if proposals.numel() == 0 or target_segments.numel() == 0:
        return proposals.new_zeros(
            (proposals.shape[0], target_segments.shape[0])
        )

    p_start = proposals[:, 0:1]
    p_end = proposals[:, 1:2]

    t_start = target_segments[:, 0][None, :]
    t_end = target_segments[:, 1][None, :]

    inter_start = torch.maximum(
        p_start,
        t_start,
    )
    inter_end = torch.minimum(
        p_end,
        t_end,
    )

    inter = torch.clamp(
        inter_end - inter_start,
        min=0.0,
    )

    p_len = torch.clamp(
        p_end - p_start,
        min=1e-6,
    )

    t_len = torch.clamp(
        t_end - t_start,
        min=1e-6,
    )

    union = p_len + t_len - inter

    return inter / torch.clamp(
        union,
        min=1e-6,
    )


def _soft_segment_mask(
    segments,
    temporal_grid,
    temperature=2.0,
):
    """
    Convert predicted segments into differentiable soft masks.

    segments:
        [K, 2]

    temporal_grid:
        [T]

    return:
        [K, T]
    """

    if segments.numel() == 0:
        return segments.new_zeros(
            (0, temporal_grid.numel())
        )

    start = segments[:, 0:1]
    end = segments[:, 1:2]

    t = temporal_grid[None, :]

    left_prob = torch.sigmoid(
        (t - start) / temperature
    )

    right_prob = torch.sigmoid(
        (end - t) / temperature
    )

    occupancy = left_prob * right_prob

    return occupancy


def _build_local_mask_target(
    segment,
    temporal_grid,
    negative_margin_ratio=0.25,
):
    """
    Three-state target:

        foreground = 1
        local boundary background = 0
        all other temporal locations = ignore

    Returns:
        target: [T]
        valid:  [T] bool
    """

    start = segment[0]
    end = segment[1]

    duration = torch.clamp(
        end - start,
        min=1.0,
    )

    margin = duration * negative_margin_ratio

    outer_start = start - margin
    outer_end = end + margin

    positive = (
        (temporal_grid >= start)
        & (temporal_grid <= end)
    )

    local_region = (
        (temporal_grid >= outer_start)
        & (temporal_grid <= outer_end)
    )

    target = torch.zeros_like(
        temporal_grid,
        dtype=torch.float32,
    )

    target[positive] = 1.0

    # Only pseudo + local boundary region contributes to loss.
    valid = local_region

    return target, valid


def _dice_loss(
    pred,
    target,
    eps=1e-6,
):
    """
    pred / target: [N]
    """

    numerator = (
        2.0 * (pred * target).sum()
        + eps
    )

    denominator = (
        pred.sum()
        + target.sum()
        + eps
    )

    return 1.0 - numerator / denominator


def compute_pseudo_aux_losses(
    raw_predictions,
    pseudo_targets,
    cfg,
):
    """
    Additional pseudo consistency losses.

    raw_predictions:
        (
            proposals,   # list[B], each [K,2]
            scores,      # list[B], each [K,C]
        )

    pseudo_targets:
        list[B] of
        {
            "gt_segments": [N,2],
            "gt_labels": [N],
        }

    Important:
        raw_predictions MUST be produced with gradients enabled.
        pseudo_targets should come from the detached / no_grad
        NMS pseudo generation branch.

    Returns:
        {
            "aux_cls_loss":  scalar,
            "aux_mask_loss": scalar,
        }
    """

    proposals_list, scores_list = raw_predictions

    support_iou_thr = float(
        getattr(cfg, "support_iou_thr", 0.3)
    )

    mask_temperature = float(
        getattr(cfg, "mask_temperature", 2.0)
    )

    negative_margin_ratio = float(
        getattr(cfg, "negative_margin_ratio", 0.25)
    )

    dice_weight = float(
        getattr(cfg, "dice_weight", 1.0)
    )

    bce_weight = float(
        getattr(cfg, "bce_weight", 1.0)
    )

    # Use ActionFormer training coordinates.
    temporal_length = int(
        getattr(cfg, "temporal_length", 768)
    )

    total_cls_loss = None
    total_mask_loss = None

    num_cls_terms = 0
    num_mask_terms = 0

    for proposals, scores, target in zip(
        proposals_list,
        scores_list,
        pseudo_targets,
    ):
        pseudo_segments = target["gt_segments"]
        pseudo_labels = target["gt_labels"]

        if pseudo_segments.numel() == 0:
            continue

        if proposals.numel() == 0:
            continue

        device = proposals.device
        dtype = proposals.dtype

        temporal_grid = torch.arange(
            temporal_length,
            device=device,
            dtype=dtype,
        )

        # -------------------------------------------------
        # IMPORTANT:
        # IoU is used only to choose supporting predictions.
        # Do not optimize through this hard assignment.
        # -------------------------------------------------
        iou_matrix = _temporal_iou_matrix(
            proposals.detach(),
            pseudo_segments.detach(),
        )

        for pseudo_idx in range(
            pseudo_segments.shape[0]
        ):
            pseudo_segment = pseudo_segments[
                pseudo_idx
            ]

            pseudo_label = int(
                pseudo_labels[pseudo_idx].item()
            )

            support_iou = iou_matrix[
                :,
                pseudo_idx,
            ]

            support_mask = (
                support_iou >= support_iou_thr
            )

            # if support_mask.sum() == 0:
            #     # Fallback:
            #     # choose the prediction with maximum IoU.
            #     best_idx = torch.argmax(
            #         support_iou
            #     )

            #     support_mask = torch.zeros_like(
            #         support_iou,
            #         dtype=torch.bool,
            #     )

            #     support_mask[best_idx] = True
            
            ###
            if support_mask.sum() == 0:

                best_iou, best_idx = torch.max(
                    support_iou,
                    dim=0,
                )

                fallback_iou_thr = float(
                    getattr(
                        cfg,
                        "fallback_iou_thr",
                        0.05,
                    )
                )

                # Nothing meaningfully supports this pseudo.
                if best_iou < fallback_iou_thr:
                    continue

                support_mask = torch.zeros_like(
                    support_iou,
                    dtype=torch.bool,
                )

                support_mask[best_idx] = True

                ###
                
            support_proposals = proposals[
                support_mask
            ]

            support_scores = scores[
                support_mask
            ]

            support_iou_selected = support_iou[
                support_mask
            ].detach()

            # =============================================
            # 1) AUXILIARY CLASS CONSISTENCY LOSS
            # =============================================
            #
            # Positive-only supervision.
            #
            # Do NOT force all other classes to zero because
            # unlabeled videos may contain hidden actions.
            #

            # =============================================
            # 1) AUXILIARY CLASSIFICATION LOSS
            # =============================================

            support_scores_safe = support_scores.clamp(
                min=1e-6,
                max=1.0 - 1e-6,
            )

            num_classes = support_scores_safe.shape[-1]

            # One-hot pseudo class target.
            class_target = torch.zeros_like(
                support_scores_safe
            )

            class_target[
                :,
                pseudo_label
            ] = 1.0

            # Per-proposal multi-class BCE.
            #
            # [num_support, num_classes]
            cls_bce = F.binary_cross_entropy(
                support_scores_safe,
                class_target,
                reduction="none",
            )

            # Average across classes.
            cls_bce = cls_bce.mean(dim=-1)

            # Predictions having larger overlap with the
            # NMS-selected pseudo segment receive larger weight.
            proposal_weights = (
                support_iou_selected
                / (
                    support_iou_selected.sum()
                    + 1e-6
                )
            )

            cls_loss = (
                proposal_weights
                * cls_bce
            ).sum()
            ######

            if total_cls_loss is None:
                total_cls_loss = cls_loss
            else:
                total_cls_loss = (
                    total_cls_loss
                    + cls_loss
                )

            num_cls_terms += 1

            # =============================================
            # 2) AUXILIARY TEMPORAL MASK LOSS
            # =============================================

            soft_masks = _soft_segment_mask(
                support_proposals,
                temporal_grid,
                temperature=mask_temperature,
            )

            # Weight masks using confidence for pseudo class.
            mask_weights = support_scores[
                :,
                pseudo_label,
            ].detach().clamp(
                min=1e-6,
            )

            mask_weights = (
                mask_weights
                / (
                    mask_weights.sum()
                    + 1e-6
                )
            )

            predicted_mask = (
                soft_masks
                * mask_weights[:, None]
            ).sum(dim=0)

            predicted_mask = predicted_mask.clamp(
                min=1e-6,
                max=1.0 - 1e-6,
            )

            target_mask, valid_mask = (
                _build_local_mask_target(
                    pseudo_segment.detach(),
                    temporal_grid,
                    negative_margin_ratio=
                    negative_margin_ratio,
                )
            )

            if valid_mask.sum() == 0:
                continue

            pred_valid = predicted_mask[
                valid_mask
            ]

            target_valid = target_mask[
                valid_mask
            ]

            bce = F.binary_cross_entropy(
                pred_valid,
                target_valid,
                reduction="mean",
            )

            dice = _dice_loss(
                pred_valid,
                target_valid,
            )

            mask_loss = (
                bce_weight * bce
                + dice_weight * dice
            )

            if total_mask_loss is None:
                total_mask_loss = mask_loss
            else:
                total_mask_loss = (
                    total_mask_loss
                    + mask_loss
                )

            num_mask_terms += 1

    # -----------------------------------------------------
    # Make differentiable zero if no valid pseudo exists.
    # -----------------------------------------------------

    if total_cls_loss is None:
        zero = None

        for scores in scores_list:
            if scores.numel() > 0:
                zero = scores.sum() * 0.0
                break

        if zero is None:
            zero = torch.tensor(
                0.0,
                device=proposals_list[0].device,
            )

        total_cls_loss = zero

    elif num_cls_terms > 0:
        total_cls_loss = (
            total_cls_loss
            / float(num_cls_terms)
        )

    if total_mask_loss is None:
        zero = None

        for proposals in proposals_list:
            if proposals.numel() > 0:
                zero = proposals.sum() * 0.0
                break

        if zero is None:
            zero = torch.tensor(
                0.0,
                device=proposals_list[0].device,
            )

        total_mask_loss = zero

    elif num_mask_terms > 0:
        total_mask_loss = (
            total_mask_loss
            / float(num_mask_terms)
        )

    return {
        "aux_cls_loss": total_cls_loss,
        "aux_mask_loss": total_mask_loss,
    }