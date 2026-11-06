"""Student-only pseudo regression controls, orthogonal to sparse teacher guidance."""
from collections import Counter

import torch

from ..builder import HEADS
from .sparse_teacher_head import SparseTeacherHead


def aligned_iou(pred, target):
    inter = (torch.minimum(pred[..., 1], target[..., 1]) -
             torch.maximum(pred[..., 0], target[..., 0])).clamp_min(0)
    union = ((pred[..., 1] - pred[..., 0]).clamp_min(0) +
             (target[..., 1] - target[..., 0]).clamp_min(0) - inter)
    return inter / union.clamp_min(1e-6)


@HEADS.register_module()
class StudentProposalHead(SparseTeacherHead):
    """Keep classification/GT supervision; gate only true pseudo regression.

    The optional teacher objective is inherited unchanged and supplied only on
    the labeled branch by train_engine_sparse_teacher. Reference boundaries
    for the new objectives are detached predictions from the current student.
    """

    STAT_KEYS = (
        'pseudo_total', 'pseudo_measurable', 'consensus_instances',
        'dispersed_instances', 'intermediate_instances', 'insufficient_instances',
        'pseudo_positive_points', 'reg_off_points', 'gt_protected_points',
        'consistency_instances', 'consistency_points', 'level_instances',
        'level_follower_levels', 'level_follower_points', 'level_violating_points',
        'anchor_assigned_points', 'consensus_pair_fraction_sum',
        'consensus_conflict_instances', 'consensus_aligned_instances',
        'consensus_reg_off_points', 'level_reg_off_instances', 'level_reg_off_points',
    )

    def __init__(self, *args, student_consensus='keep', student_level_guide=False,
                 student_score_threshold=.3, student_pool_topk=10,
                 student_min_candidates=3, student_pair_iou=.7,
                 student_consensus_fraction=.8, student_disperse_fraction=.5,
                 student_consistency_weight=.1, student_level_weight=.1,
                 student_level_floor=.7, student_consensus_requires_conflict=False,
                 student_pseudo_conflict_iou=.5, student_level_reg_off=False, **kwargs):
        super().__init__(*args, **kwargs)
        if student_consensus not in ('keep', 'reg_off', 'reg_off_cons'):
            raise ValueError('Invalid student_consensus')
        if not 2 <= student_min_candidates <= student_pool_topk:
            raise ValueError('Invalid student candidate counts')
        if not 0 <= student_disperse_fraction < student_consensus_fraction <= 1:
            raise ValueError('Invalid consensus/dispersed thresholds')
        if not all(0 <= x <= 1 for x in (student_score_threshold, student_pair_iou,
                                        student_level_floor, student_pseudo_conflict_iou)):
            raise ValueError('Invalid confidence/IoU threshold')
        if min(student_consistency_weight, student_level_weight) < 0:
            raise ValueError('Student loss weights must be nonnegative')
        if self.neg_reg_weight != 0 or self.pseudo_neg_reg_weight != 0:
            raise ValueError('StudentProposalHead requires negative regression disabled')
        if self.loss_weight <= 0:
            raise ValueError('Use a fixed positive loss_weight to preserve GT/cls scaling')
        self.student_consensus = student_consensus
        self.student_level_guide = student_level_guide
        self.student_score_threshold = student_score_threshold
        self.student_pool_topk = student_pool_topk
        self.student_min_candidates = student_min_candidates
        self.student_pair_iou = student_pair_iou
        self.student_consensus_fraction = student_consensus_fraction
        self.student_disperse_fraction = student_disperse_fraction
        self.student_consistency_weight = student_consistency_weight
        self.student_level_weight = student_level_weight
        self.student_level_floor = student_level_floor
        # Legacy generated configs retain their original behavior. The v2 grid
        # explicitly enables both switches and uses a new output signature.
        self.student_consensus_requires_conflict = student_consensus_requires_conflict
        self.student_pseudo_conflict_iou = student_pseudo_conflict_iou
        self.student_level_reg_off = student_level_reg_off
        self._student_sources = None
        self._student_reg_weights = None
        self.student_totals = Counter()
        self.student_stats = {}

    def forward_train(self, *args, gt_is_pseudo=None, mt_is_pseudo=None, **kwargs):
        self._student_sources = gt_is_pseudo if gt_is_pseudo is not None else mt_is_pseudo
        try:
            return super().forward_train(*args, **kwargs)
        finally:
            self._student_sources = None

    def weighted_regression_loss(self, pred, target):
        values = self.reg_loss(pred, target, reduction='none')
        if values.ndim != 1 or len(values) != len(self._student_reg_weights):
            raise RuntimeError('Pseudo regression mask lost assignment alignment')
        return (values * self._student_reg_weights).sum()

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels, **kwargs):
        sources = self._student_sources
        # No pseudo provenance on the labeled branch: exact existing GT/teacher loss.
        if sources is None:
            return super().losses(cls_pred, reg_pred, mask_list, points,
                                  gt_segments, gt_labels, **kwargs)
        flags = [torch.as_tensor(f, device=s.device, dtype=torch.bool)
                 for f, s in zip(sources, gt_segments)]
        if len(flags) != len(gt_segments) or any(len(f) != len(s) for f, s in zip(flags, gt_segments)):
            raise ValueError('Pseudo provenance lost alignment')
        pred = self.get_refined_proposals(points, reg_pred).float()
        valid = torch.cat(mask_list, dim=1).bool()
        if kwargs.get('sample_valid_mask') is not None:
            valid = valid & torch.as_tensor(kwargs['sample_valid_mask'], device=valid.device,
                                            dtype=torch.bool)[:, None]
        centers = torch.cat(points)[:, 0]
        level_ids = torch.cat([torch.full((len(p),), i, device=pred.device, dtype=torch.long)
                               for i, p in enumerate(points)])
        with torch.no_grad():
            probability = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).float().sigmoid()
            detached = pred.detach()
            target_cls, _ = self.prepare_targets(points, gt_segments, gt_labels)
            positive = torch.stack(target_cls).sum(-1) > 0
            positive &= valid
            # Same shortest-duration and range/center assignment as FullReg.
            _, assignments = self.prepare_targets_npl(points, gt_segments, gt_labels)
            observed_cls, _ = self.prepare_targets(
                points, [s[~f] for s, f in zip(gt_segments, flags)],
                [l[~f] for l, f in zip(gt_labels, flags)])
            protected = (torch.stack(observed_cls).sum(-1) > 0) & valid
        weights = pred.new_ones(positive.shape)
        consensus_terms, level_terms = [], []
        stats = Counter({k: 0 for k in self.STAT_KEYS})
        stats['gt_protected_points'] = int(protected.sum())
        for b, (segments, labels, source) in enumerate(zip(gt_segments, gt_labels, flags)):
            for j in source.nonzero(as_tuple=True)[0].tolist():
                stats['pseudo_total'] += 1
                label = int(labels[j])
                segment = segments[j]
                followers = positive[b] & (assignments[b] == j) & ~protected[b]
                stats['pseudo_positive_points'] += int(followers.sum())
                with torch.no_grad():
                    pool = (valid[b] & ~protected[b] & (centers >= segment[0]) &
                            (centers <= segment[1]) &
                            (probability[b, :, label] >= self.student_score_threshold) &
                            torch.isfinite(detached[b]).all(-1) &
                            (detached[b, :, 1] > detached[b, :, 0]))
                    ids = pool.nonzero(as_tuple=True)[0]
                    if len(ids) < self.student_min_candidates:
                        stats['insufficient_instances'] += 1
                        continue
                    ids = ids[probability[b, ids, label].argsort(descending=True, stable=True)
                              [:self.student_pool_topk]]
                    boxes = detached[b, ids]
                    pair = aligned_iou(boxes[:, None], boxes[None])
                    upper = torch.triu_indices(len(ids), len(ids), offset=1, device=pred.device)
                    fraction = float((pair[upper[0], upper[1]] >= self.student_pair_iou).float().mean())
                    stats['pseudo_measurable'] += 1
                    stats['consensus_pair_fraction_sum'] += fraction
                    agreed = fraction >= self.student_consensus_fraction
                    dispersed = fraction <= self.student_disperse_fraction
                    if agreed:
                        anchor_id = ids[pair.mean(1).argmax()]
                    else:
                        anchor_id = ids[0]  # highest confidence, already score-sorted
                    target = detached[b, anchor_id]
                if agreed:
                    stats['consensus_instances'] += 1
                    conflicts = float(aligned_iou(target, segment)) < self.student_pseudo_conflict_iou
                    stats['consensus_conflict_instances' if conflicts else 'consensus_aligned_instances'] += 1
                    if self.student_consensus_requires_conflict and not conflicts:
                        continue
                    if self.student_consensus != 'keep':
                        weights[b, followers] = 0
                        stats['reg_off_points'] += int(followers.sum())
                        stats['consensus_reg_off_points'] += int(followers.sum())
                    if self.student_consensus == 'reg_off_cons':
                        follow_ids = followers.nonzero(as_tuple=True)[0]
                        follow_ids = follow_ids[follow_ids != anchor_id]
                        if len(follow_ids):
                            # DIoU also supplies boundary gradients for disjoint predictions.
                            target_boxes = target.expand(len(follow_ids), -1)
                            consensus_terms.append(self.reg_loss(pred[b, follow_ids], target_boxes,
                                                                  reduction='mean'))
                            stats['consistency_instances'] += 1
                            stats['consistency_points'] += len(follow_ids)
                elif dispersed:
                    stats['dispersed_instances'] += 1
                    if not self.student_level_guide:
                        continue
                    anchor_level = level_ids[anchor_id]
                    stats['anchor_assigned_points'] += int(followers[anchor_id])
                    terms = []
                    any_violation = False
                    for level in level_ids[followers].unique():
                        if level == anchor_level:
                            continue
                        ids_level = (followers & (level_ids == level)).nonzero(as_tuple=True)[0]
                        target_boxes = target.expand(len(ids_level), -1)
                        overlap = aligned_iou(pred[b, ids_level].detach(), target_boxes)
                        active = overlap < self.student_level_floor
                        values = self.reg_loss(pred[b, ids_level], target_boxes, reduction='none')
                        # Equal weight per follower level; points above IoU floor have zero loss.
                        terms.append((values * active).mean())
                        stats['level_follower_levels'] += 1
                        stats['level_follower_points'] += len(ids_level)
                        stats['level_violating_points'] += int(active.sum())
                        any_violation = any_violation or bool(active.any())
                    if terms:
                        level_terms.append(torch.stack(terms).mean())
                        stats['level_instances'] += 1
                        if (self.student_level_reg_off and any_violation and
                                self.student_level_weight > 0):
                            # Replace contradictory pseudo-boundary supervision
                            # for the entire assigned instance, including its
                            # anchor level. Real-GT positives remain protected.
                            weights[b, followers] = 0
                            count = int(followers.sum())
                            stats['reg_off_points'] += count
                            stats['level_reg_off_points'] += count
                            stats['level_reg_off_instances'] += 1
                else:
                    stats['intermediate_instances'] += 1
        # Classification and its normalizer still count all original positives.
        # Reg-off only removes terms; remaining GT/pseudo terms are NOT upweighted.
        self._student_reg_weights = weights[positive]
        self._spread_weights = self._student_reg_weights if stats['reg_off_points'] else None
        try:
            losses = super().losses(cls_pred, reg_pred, mask_list, points,
                                     gt_segments, gt_labels, **kwargs)
        finally:
            self._spread_weights = None
            self._student_reg_weights = None
        zero = pred.sum() * 0
        losses['student_consensus_loss'] = ((torch.stack(consensus_terms).mean() if consensus_terms else zero)
                                             * self.student_consistency_weight)
        losses['student_level_loss'] = ((torch.stack(level_terms).mean() if level_terms else zero)
                                         * self.student_level_weight)
        self.student_stats = dict(stats)
        self.student_totals.update(stats)
        return losses
