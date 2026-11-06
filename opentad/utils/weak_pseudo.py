"""Utilities for detector-based weak-pseudo generation on THUMOS annotations.

No full GT is read. Separate raw proposals from selected pseudo annotations.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from opentad.utils.npl import compute_npl_ranking_score, npl_filter as _npl_filter

MODES = ('sparse', 'unlabeled', 'all')


def database_of(payload):
    return payload['database'] if isinstance(payload, dict) and 'database' in payload else payload


def valid_gt(info):
    return [a for a in info.get('annotations', []) if a.get('label') != 'Ambiguous']


def select_inference_videos(sparse_path, mode='sparse', unlabeled_path=None):
    """Return metadata-preserving JSON, target video->observed-GT mapping and counts.

    sparse_path must contain TRAINING annotations available in this experiment.
    In semi-sup splits, --unlabeled-ann-file may supply the complementary video
    metadata. Missing videos are not inferred from full ground truth.
    """
    if mode not in MODES:
        raise ValueError(f'Invalid pseudo-target: {mode}')
    with open(sparse_path, encoding='utf-8') as f:
        source = json.load(f)
    src_db = database_of(source)
    if not isinstance(src_db, dict):
        raise TypeError('Sparse annotation database must be a mapping')
    combined = copy.deepcopy(src_db)
    if unlabeled_path:
        with open(unlabeled_path, encoding='utf-8') as f:
            other = database_of(json.load(f))
        for vid, info in other.items():
            if vid in combined:
                if len(valid_gt(combined[vid])) == 0 and len(valid_gt(info)) > 0:
                    raise ValueError(f'Unexpected GT in unlabeled file for {vid}')
                continue
            if valid_gt(info):
                raise ValueError(f'Unlabeled split contains observed GT for {vid}')
            combined[vid] = copy.deepcopy(info)
    chosen, observed = {}, {}
    counts = {'available_sparse': 0, 'available_unlabeled': 0, 'selected_sparse': 0, 'selected_unlabeled': 0}
    for vid, info in combined.items():
        if info.get('subset', 'training') != 'training':
            continue
        gt = valid_gt(info)
        kind = 'sparse' if gt else 'unlabeled'
        counts[f'available_{kind}'] += 1
        if mode != 'all' and mode != kind:
            continue
        chosen[vid] = copy.deepcopy(info)
        observed[vid] = gt
        counts[f'selected_{kind}'] += 1
    if not chosen:
        raise ValueError(f'No videos found for --pseudo-target={mode}')
    # Inference loader must not use observed GT as model inputs, but metadata
    # stays available in the selected annotation file.
    return {'database': chosen}, observed, counts


def interval_intersection(a, b):
    return max(0., min(float(a[1]), float(b[1])) - max(float(a[0]), float(b[0])))


def overlap_stats(pred, gt):
    intersection = interval_intersection(pred, gt)
    p_len = max(float(pred[1]) - float(pred[0]), 1e-8)
    g_len = max(float(gt[1]) - float(gt[0]), 1e-8)
    return intersection / max(p_len + g_len - intersection, 1e-8), intersection / p_len


def filter_observed_gt(annotations, gt, tiou_thr=0.3, pred_ioa_thr=0.5):
    """Reject predicted segments that substantially overlap ANY observed GT.

    No splitting/subtraction is performed, preventing synthetic GT-boundaries.
    """
    kept, rejected = [], []
    for a in annotations:
        seg = a['segment']
        if float(seg[1]) <= float(seg[0]):
            rejected.append(a)
            continue
        maximum_tiou, maximum_ioa = 0., 0.
        for g in gt:
            t, ioa = overlap_stats(seg, g['segment'])
            maximum_tiou = max(maximum_tiou, t)
            maximum_ioa = max(maximum_ioa, ioa)
        if maximum_tiou >= tiou_thr or maximum_ioa >= pred_ioa_thr:
            rejected.append(a)
        else:
            kept.append(a)
    return kept, rejected


def filter_by_score_and_gt(annotations, gt, min_score=None, tiou_thr=0.3, pred_ioa_thr=0.5, max_per_video=0):
    scored = sorted(annotations, key=lambda x: x.get('npl_score', 0.), reverse=True)
    if min_score is not None:
        scored = [a for a in scored if a.get('npl_score', float('-inf')) >= min_score]
    kept, rejected = filter_observed_gt(scored, gt, tiou_thr, pred_ioa_thr)
    if max_per_video > 0:
        rejected.extend(kept[max_per_video:])
        kept = kept[:max_per_video]
    return kept, rejected


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


@torch.no_grad()
def npl_filter(segments, labels, ranking_scores, n_pos=15):
    """Compatibility wrapper; original NPL filter fails for empty kept classes."""
    if len(segments) == 0 or n_pos <= 0:
        return segments[:0], labels[:0], ranking_scores[:0]
    # Original npl_filter uses torch.cat(keep_indices) and raises if every
    # class receives a rounded quota of zero; guard that edge case.
    count = len(labels)
    if all(round(int((labels == c).sum().item()) / count * n_pos) == 0
           for c in torch.unique(labels)):
        return segments[:0], labels[:0], ranking_scores[:0]
    return _npl_filter(segments, labels, ranking_scores, n_pos=n_pos)
