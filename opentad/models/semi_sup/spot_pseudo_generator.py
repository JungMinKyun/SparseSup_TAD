import torch


def _temporal_iou_one_to_many(segment, segments):
    """
    Temporal IoU between one segment [2] and N segments [N,2].
    """
    inter_start = torch.maximum(
        segment[0],
        segments[:, 0],
    )
    inter_end = torch.minimum(
        segment[1],
        segments[:, 1],
    )

    inter = torch.clamp(
        inter_end - inter_start,
        min=0,
    )

    len_a = torch.clamp(
        segment[1] - segment[0],
        min=1e-6,
    )
    len_b = torch.clamp(
        segments[:, 1] - segments[:, 0],
        min=1e-6,
    )

    union = len_a + len_b - inter

    return inter / torch.clamp(
        union,
        min=1e-6,
    )


def temporal_nms(
    segments,
    scores,
    labels,
    iou_threshold=0.6,
    class_aware=True,
):
    """
    Hard temporal NMS.

    Args:
        segments: [N,2]
        scores:   [N]
        labels:   [N]

    Returns:
        keep indices [K], ordered by descending confidence.
    """
    if segments.numel() == 0:
        return torch.empty(
            (0,),
            dtype=torch.long,
            device=segments.device,
        )

    if class_aware:
        unique_labels = torch.unique(labels).tolist()
    else:
        unique_labels = [None]

    kept = []

    for cls in unique_labels:

        if cls is None:
            idx = torch.arange(
                scores.numel(),
                device=scores.device,
            )
        else:
            idx = torch.nonzero(
                labels == cls,
                as_tuple=False,
            ).squeeze(1)

        if idx.numel() == 0:
            continue

        order = torch.argsort(
            scores[idx],
            descending=True,
        )
        idx = idx[order]

        while idx.numel() > 0:

            current = idx[0]
            kept.append(current)

            if idx.numel() == 1:
                break

            remaining = idx[1:]

            iou = _temporal_iou_one_to_many(
                segments[current],
                segments[remaining],
            )

            idx = remaining[
                iou <= iou_threshold
            ]

    if len(kept) == 0:
        return torch.empty(
            (0,),
            dtype=torch.long,
            device=segments.device,
        )

    kept = torch.stack(kept)

    # Sort final class-wise NMS results globally by confidence.
    kept = kept[
        torch.argsort(
            scores[kept],
            descending=True,
        )
    ]

    return kept


def generate_pseudo_targets(
    raw_predictions,
    pseudo_cfg,
):
    """
    Convert raw ActionFormer predictions directly into pseudo GT.

    raw_predictions is the exact output of ActionFormer.forward_test():

        (
            rpn_proposals,  # list[B], each Tensor [Ki,2]
            rpn_scores,     # list[B], each Tensor [Ki,C], sigmoid scores
        )

    No conversion to seconds is performed. The proposals stay in the same
    temporal coordinate system used by ActionFormer training GT.

    Expected pseudo_cfg:
        score_thr:       confidence threshold
        pre_nms_topk:    top-K candidates before NMS
        nms_thr:         temporal IoU threshold
        max_seg_num:     maximum pseudo segments per sample after NMS
        min_duration:    optional minimum proposal duration
        class_aware_nms: optional, default True
    """

    score_thr = float(
        getattr(
            pseudo_cfg,
            "score_thr",
            0.7,
        )
    )

    pre_nms_topk = int(
        getattr(
            pseudo_cfg,
            "pre_nms_topk",
            2000,
        )
    )

    nms_thr = float(
        getattr(
            pseudo_cfg,
            "nms_thr",
            0.6,
        )
    )

    max_seg_num = int(
        getattr(
            pseudo_cfg,
            "max_seg_num",
            100,
        )
    )

    min_duration = float(
        getattr(
            pseudo_cfg,
            "min_duration",
            0.0,
        )
    )

    class_aware_nms = bool(
        getattr(
            pseudo_cfg,
            "class_aware_nms",
            True,
        )
    )

    if (
        not isinstance(raw_predictions, (tuple, list))
        or len(raw_predictions) != 2
    ):
        raise TypeError(
            "raw_predictions must be the output of "
            "ActionFormer.forward_test(): "
            "(rpn_proposals, rpn_scores)"
        )

    rpn_proposals, rpn_scores = raw_predictions

    if len(rpn_proposals) != len(rpn_scores):
        raise ValueError(
            "rpn_proposals and rpn_scores must have the same batch size."
        )

    pseudo_targets = []
    all_kept_scores = []

    for proposals, class_scores in zip(
        rpn_proposals,
        rpn_scores,
    ):
        proposals = proposals.detach()
        class_scores = class_scores.detach()

        if proposals.ndim != 2 or proposals.shape[-1] != 2:
            raise ValueError(
                f"Expected proposals [K,2], got {tuple(proposals.shape)}"
            )

        if class_scores.ndim != 2:
            raise ValueError(
                f"Expected class_scores [K,C], got {tuple(class_scores.shape)}"
            )

        if proposals.shape[0] != class_scores.shape[0]:
            raise ValueError(
                "Proposal count and score count do not match: "
                f"{proposals.shape[0]} vs {class_scores.shape[0]}"
            )

        num_classes = class_scores.shape[-1]

        # -----------------------------------------------------
        # 1) ActionFormer-style proposal/class flattening
        # -----------------------------------------------------
        # A temporal proposal may survive for multiple classes,
        # matching SingleStageDetector.post_processing().
        pred_prob = class_scores.flatten()  # [K*C]

        keep = pred_prob >= score_thr
        pred_prob = pred_prob[keep]

        flat_indices = keep.nonzero(
            as_tuple=True
        )[0]

        # No confident candidate in this sample.
        if pred_prob.numel() == 0:
            pseudo_targets.append(
                {
                    "gt_segments": proposals.new_empty((0, 2)),
                    "gt_labels": torch.empty(
                        (0,),
                        dtype=torch.long,
                        device=proposals.device,
                    ),
                }
            )
            continue

        # -----------------------------------------------------
        # 2) Pre-NMS top-k, following ActionFormer inference
        # -----------------------------------------------------
        if pre_nms_topk > 0:
            num_topk = min(
                pre_nms_topk,
                pred_prob.numel(),
            )

            pred_prob, order = torch.sort(
                pred_prob,
                descending=True,
            )

            pred_prob = pred_prob[:num_topk]
            flat_indices = flat_indices[
                order[:num_topk]
            ]

        # Recover proposal index and class index.
        proposal_idx = torch.div(
            flat_indices,
            num_classes,
            rounding_mode="floor",
        )

        labels = torch.fmod(
            flat_indices,
            num_classes,
        ).long()

        segments = proposals[
            proposal_idx
        ]

        # -----------------------------------------------------
        # 3) Remove invalid / too-short pseudo segments
        # -----------------------------------------------------
        duration = (
            segments[:, 1]
            - segments[:, 0]
        )

        keep = duration > min_duration

        segments = segments[keep]
        pred_prob = pred_prob[keep]
        labels = labels[keep]

        # -----------------------------------------------------
        # 4) Class-aware temporal NMS
        # -----------------------------------------------------
        if segments.numel() > 0:

            keep_idx = temporal_nms(
                segments=segments,
                scores=pred_prob,
                labels=labels,
                iou_threshold=nms_thr,
                class_aware=class_aware_nms,
            )

            if max_seg_num > 0:
                keep_idx = keep_idx[
                    :max_seg_num
                ]

            segments = segments[
                keep_idx
            ]
            pred_prob = pred_prob[
                keep_idx
            ]
            labels = labels[
                keep_idx
            ]

        # -----------------------------------------------------
        # 5) Build pseudo GT in TRAINING coordinate system
        # -----------------------------------------------------
        pseudo_targets.append(
            {
                "gt_segments": segments.detach(),
                "gt_labels": labels.detach().long(),
            }
        )

        if pred_prob.numel() > 0:
            all_kept_scores.append(
                pred_prob.detach()
            )

    num_pseudo = sum(
        item["gt_segments"].shape[0]
        for item in pseudo_targets
    )

    if len(all_kept_scores) > 0:
        mean_score = torch.cat(
            all_kept_scores
        ).mean().item()
    else:
        mean_score = 0.0

    stats = {
        "num_pseudo": int(num_pseudo),
        "mean_score": float(mean_score),
    }

    return pseudo_targets, stats