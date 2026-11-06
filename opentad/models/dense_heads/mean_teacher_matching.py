"""Per-annotation proposal selection and detached teacher/student set matching."""
from collections import Counter

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pairwise_tiou(first, second):
    """Pairwise tIoU in float32, including under AMP; supports empty sets."""
    first, second = first.float(), second.float()
    intersection = (torch.minimum(first[:, None, 1], second[None, :, 1]) -
                    torch.maximum(first[:, None, 0], second[None, :, 0])).clamp(min=0)
    duration_first = (first[:, 1] - first[:, 0]).clamp(min=0)
    duration_second = (second[:, 1] - second[:, 0]).clamp(min=0)
    union = duration_first[:, None] + duration_second[None, :] - intersection
    return intersection / union.clamp(min=1e-6)


@torch.no_grad()
def select_topk_indices(boxes, scores, centers, reference, label, top_k,
                        match_iou=.3, min_cls_score=.02):
    """Select independently per model: source tIoU first, class score breaks ties.

    All inputs share the crop-local feature-grid coordinate system. Only point
    centers inside the source interval participate. Selection is discrete; the
    caller gathers from the original student tensor to preserve its gradients.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError('consistency_top_k must be a positive integer')
    if not 0 <= match_iou <= 1 or not 0 <= min_cls_score <= 1:
        raise ValueError('Proposal selection thresholds must be in [0, 1]')
    if boxes.shape != (len(centers), 2) or scores.shape[0] != len(boxes):
        raise ValueError('Proposal boxes, scores and point centers must align')
    reference = reference.to(device=boxes.device, dtype=torch.float32)
    if not torch.isfinite(reference).all() or reference[1] <= reference[0]:
        return torch.empty(0, device=boxes.device, dtype=torch.long)
    probabilities = scores[:, int(label)].float()
    overlap = pairwise_tiou(boxes.detach(), reference[None]).squeeze(1)
    valid = (torch.isfinite(boxes).all(-1) & torch.isfinite(probabilities) &
             (boxes[:, 1] > boxes[:, 0]) & (centers >= reference[0]) &
             (centers <= reference[1]) & (overlap > 0) &
             (overlap >= match_iou) & (probabilities >= min_cls_score))
    indices = valid.nonzero(as_tuple=True)[0]
    # Stable sorts preserve a deterministic point-order tie break.
    indices = indices[torch.argsort(probabilities[indices], descending=True, stable=True)]
    indices = indices[torch.argsort(overlap[indices], descending=True, stable=True)]
    return indices[:top_k]


def matched_tiou_loss(student, teacher, floor):
    """Maximum-total-tIoU bipartite assignment; gradients only through student."""
    if not 0 <= floor <= 1:
        raise ValueError('Consistency tIoU floor must be in [0, 1]')
    if len(student) == 0 or len(teacher) == 0:
        return student.sum() * 0., 0
    teacher = teacher.detach().to(device=student.device, dtype=torch.float32)
    overlap = pairwise_tiou(student, teacher)
    row, column = linear_sum_assignment(-overlap.detach().cpu().numpy())
    row = torch.as_tensor(row, device=student.device, dtype=torch.long)
    column = torch.as_tensor(column, device=student.device, dtype=torch.long)
    return F.relu(float(floor) - overlap[row, column]).mean(), len(row)


def proposal_set_consistency(student_boxes, student_scores, centers, valid_mask,
                             gt_segments, gt_labels, teacher_sets, source_flags=None,
                             top_k=5, match_iou=.3, min_cls_score=.02,
                             gt_floor=.9, pseudo_floor=.6):
    """Select student top-K per source and compare only within the same source.

    teacher_sets is a ragged list [sample][annotation] of detached [K_i,2]
    tensors; no dense FPN mask or identical proposal count is required.
    Each source contributes one pair-mean loss, preventing large K_i sources
    from dominating. Unmatched/empty sources contribute no consistency loss.
    """
    if not 0 <= pseudo_floor <= gt_floor <= 1:
        raise ValueError('Require 0 <= pseudo_iou_floor <= gt_iou_floor <= 1')
    if len(teacher_sets) != len(gt_segments):
        raise ValueError('Teacher target batch does not align with source annotations')
    losses, stats = [], Counter()
    for b, references in enumerate(gt_segments):
        if len(teacher_sets[b]) != len(references):
            raise ValueError('Teacher target count does not align with source annotations')
        if source_flags is not None and len(source_flags[b]) != len(references):
            raise ValueError('GT/pseudo provenance does not align with source annotations')
        valid = valid_mask[b].bool()
        boxes, scores = student_boxes[b][valid], student_scores[b][valid]
        times = centers[valid]
        for j, reference in enumerate(references):
            pseudo = bool(source_flags[b][j]) if source_flags is not None else False
            kind = 'pseudo' if pseudo else 'gt'
            teacher = teacher_sets[b][j]
            stats[kind + '_sources'] += 1
            stats[kind + '_teacher_proposals'] += len(teacher)
            indices = select_topk_indices(boxes, scores, times, reference, gt_labels[b][j],
                                          top_k, match_iou, min_cls_score)
            stats[kind + '_student_proposals'] += len(indices)
            if not len(indices) or not len(teacher):
                stats[kind + '_skipped_sources'] += 1
                continue
            loss, pairs = matched_tiou_loss(boxes[indices], teacher,
                                            pseudo_floor if pseudo else gt_floor)
            losses.append(loss)
            stats[kind + '_matched_sources'] += 1
            stats[kind + '_matched_pairs'] += pairs
            stats[kind + '_loss_sum'] += float(loss.detach())
    if not losses:
        return student_boxes.sum() * 0., dict(stats)
    return torch.stack(losses).mean(), dict(stats)
