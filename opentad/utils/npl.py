# opentad/utils/npl.py

import torch


@torch.no_grad()
def compute_npl_ranking_score(
    reg_pred,
    cls_pred,
    points,
    mask_list,
    neighbor_radius=2,
    eps=1e-6,
):
    """
    Compute NPL ranking scores before NMS.

    Returns:
        proposals_per_batch
        cls_scores_per_batch
        rank_scores_per_batch
    """
    all_proposals = []
    all_cls_scores = []
    all_rank_scores = []

    batch_size = reg_pred[0].shape[0]

    for b in range(batch_size):
        proposals_levels = []
        cls_levels = []
        rank_levels = []

        for reg_l, cls_l, pts_l, mask_l in zip(
            reg_pred, cls_pred, points, mask_list
        ):
            # reg_l: [B, 2, T]
            # cls_l: [B, C, T]
            # pts_l: [T, 4]
            # mask_l: [B, T]

            reg = reg_l[b].permute(1, 0)          # [T, 2]
            cls = cls_l[b].permute(1, 0).sigmoid()  # [T, C]
            mask = mask_l[b]

            start = pts_l[:, 0] - reg[:, 0] * pts_l[:, 3]
            end = pts_l[:, 0] + reg[:, 1] * pts_l[:, 3]

            proposals = torch.stack([start, end], dim=-1)
            duration = (end - start).clamp(min=eps)

            ambiguity = torch.full_like(duration, float("inf"))

            for t in range(len(duration)):
                if not mask[t]:
                    continue

                left = max(0, t - neighbor_radius)
                right = min(len(duration), t + neighbor_radius + 1)

                local_mask = mask[left:right]

                local_start = start[left:right][local_mask]
                local_end = end[left:right][local_mask]

                if local_start.numel() == 0:
                    continue

                var_start = local_start.var(
                    unbiased=False
                )
                var_end = local_end.var(
                    unbiased=False
                )

                ambiguity[t] = (
                    var_start / duration[t]
                    + var_end / duration[t]
                )

            rank_score = cls / (
                ambiguity[:, None] + eps
            )

            # remove invalid padded temporal locations
            proposals_levels.append(proposals[mask])
            cls_levels.append(cls[mask])
            rank_levels.append(rank_score[mask])

        all_proposals.append(
            torch.cat(proposals_levels, dim=0)
        )
        all_cls_scores.append(
            torch.cat(cls_levels, dim=0)
        )
        all_rank_scores.append(
            torch.cat(rank_levels, dim=0)
        )

    return (
        all_proposals,
        all_cls_scores,
        all_rank_scores,
    )

@torch.no_grad()
def npl_filter(
    segments,
    labels,
    ranking_scores,
    n_pos=15,
):
    """
    NPL Noisy Label Filtering after NMS.

    K_adp^c = (N_c / N_v) * N_pos
    """

    if len(segments) == 0:
        return segments, labels, ranking_scores

    num_total = len(labels)
    keep_indices = []

    unique_classes = torch.unique(labels)

    for cls_id in unique_classes:
        cls_indices = torch.where(
            labels == cls_id
        )[0]

        num_cls = len(cls_indices)

        k = int(round(
            num_cls / num_total * n_pos
        ))
        
        k = min(k, num_cls)

        if k == 0:
            continue

        cls_scores = ranking_scores[
            cls_indices
        ]

        order = torch.argsort(
            cls_scores,
            descending=True,
        )

        keep_indices.append(
            cls_indices[order[:k]]
        )

    keep_indices = torch.cat(keep_indices)

    return (
        segments[keep_indices],
        labels[keep_indices],
        ranking_scores[keep_indices],
    )