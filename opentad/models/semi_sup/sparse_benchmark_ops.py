"""Pure CPU-testable operators for the ActivityNet sparse adaptations.

Labels absent from sparse GT are unknown, never video-level negatives.
All proposal coordinates in this module are feature steps, not seconds.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def interval_iou(a, b):
    inter = (torch.minimum(a[..., 1], b[..., 1]) -
             torch.maximum(a[..., 0], b[..., 0])).clamp_min(0)
    return inter / ((a[..., 1]-a[..., 0]) + (b[..., 1]-b[..., 0])-inter).clamp_min(1e-8)


def pool_intervals(features, intervals):
    """Same max-pool for GT references AND predicted ICD queries [D,T]."""
    result = []
    for s, e in intervals.detach().cpu().tolist():
        start = max(0, min(features.shape[-1]-1, math.floor(s)))
        end = max(start+1, min(features.shape[-1], math.ceil(e)))
        result.append(features[:, start:end].amax(-1))
    return torch.stack(result) if result else features.new_empty((0, features.shape[0]))


def filter_observed(proposals, observed, tiou=.3, ioa=.5):
    """Never remove or overwrite observed GT; reject overlapping pseudo only."""
    kept = []
    for p in proposals:
        s, e = p['segment']
        if not math.isfinite(s+e) or e <= s:
            continue
        reject = False
        for g in observed:
            a, b = g['segment']
            inter = max(0., min(e, b)-max(s, a))
            if inter/max(e-s+b-a-inter, 1e-8) >= tiou or inter/(e-s) >= ioa:
                reject = True
                break
        if not reject:
            kept.append(p)
    return kept


def soft_nms(proposals, sigma=.7, threshold=.001, limit=100):
    pool = [dict(p) for p in proposals]
    result = []
    while pool and (limit <= 0 or len(result) < limit):
        pool.sort(key=lambda p: p['score'], reverse=True)
        best = pool.pop(0)
        if best['score'] < threshold:
            break
        result.append(best)
        for p in pool:
            if p['label'] == best['label']:
                a, b = p['segment'], best['segment']
                inter = max(0., min(a[1], b[1])-max(a[0], b[0]))
                iou = inter/max(a[1]-a[0]+b[1]-b[0]-inter, 1e-8)
                p['score'] *= math.exp(-iou*iou/sigma)
    return result


def multithreshold(scores, thresholds=(.1, .2, .3, .4, .5), outer=.25, limit=1000):
    """OIC proposals from [T,C] foreground probabilities, no hidden class mask."""
    scores = np.asarray(scores)
    proposals = []
    for c in range(scores.shape[1]):
        for threshold in thresholds:
            edges = np.diff(np.r_[0, (scores[:, c] >= threshold).astype(int), 0])
            for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
                radius = max(1, math.ceil((e-s)*outer))
                context = np.r_[scores[max(0, s-radius):s, c], scores[e:e+radius, c]]
                q = float(scores[s:e, c].mean()-(context.mean() if len(context) else 0.))
                if q > 0:
                    proposals.append(dict(segment=[float(s), float(e)], label=c, score=q))
    return sorted(proposals, key=lambda p:p['score'], reverse=True)[:limit]


def ricker_fusion(proposals, length):
    result = []
    centers = np.arange(length, dtype=float)+.5
    for c in sorted({p['label'] for p in proposals}):
        wave = np.zeros(length)
        for p in proposals:
            if p['label'] != c:
                continue
            s, e = p['segment']; width = max((e-s)/2, 1e-6)
            u = (centers-(s+e)/2)/width
            wave += p['score']*2/(np.sqrt(3*width)*np.pi**.25)*(1-u*u)*np.exp(-u*u/2)
        edges = np.diff(np.r_[0, (wave > 0).astype(int), 0])
        for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            # Preserve source confidence scale; wave amplitude depends on duration.
            supporting = [p['score'] for p in proposals if p['label'] == c and
                          min(e, p['segment'][1]) > max(s, p['segment'][0])]
            result.append(dict(segment=[float(s), float(e)], label=c, score=max(supporting)))
    return result


def gaussian_fusion(proposals, iou_threshold=.5, temperature=.1):
    pool = list(proposals); result = []
    while pool:
        best = max(pool, key=lambda p:p['score'])
        group = []
        for p in pool:
            a, b = p['segment'], best['segment']
            inter = max(0., min(a[1], b[1])-max(a[0], b[0]))
            iou = inter/max(a[1]-a[0]+b[1]-b[0]-inter, 1e-8)
            if p is best or (p['label'] == best['label'] and iou > iou_threshold):
                group.append(p)
        ids = {id(p) for p in group}; pool = [p for p in pool if id(p) not in ids]
        q = np.array([p['score'] for p in group]); w = np.exp((q-q.max())/temperature); w /= w.sum()
        result.append(dict(segment=(w @ np.array([p['segment'] for p in group])).tolist(),
                           label=best['label'], score=float(w @ q)))
    return result


def linpro(proposals, length, classes, outer=.25):
    """Eq. 5-6: min 1^T g s.t. Wg=q, g>=0; fail on infeasible constraints.

    No least-squares fallback: incompatible proposals must be diagnosed.
    """
    from scipy.optimize import linprog
    target = np.zeros((length, classes), dtype=np.float64)
    centers = np.arange(length)+.5
    residuals = {}
    for c in range(classes):
        items = [p for p in proposals if p['label'] == c]
        if not items:
            continue
        W = np.zeros((len(items), length)); q = np.array([p['score'] for p in items])
        for j, p in enumerate(items):
            s, e = p['segment']; r = outer*(e-s)
            W[j, (centers >= s) & (centers < e)] = 1
            W[j, ((centers >= s-r) & (centers < s)) | ((centers >= e) & (centers < e+r))] = -1
        solved = linprog(np.ones(length), A_eq=W, b_eq=q, bounds=(0, None), method='highs')
        if not solved.success:
            raise RuntimeError(f'LinPro class={c}: {solved.message}; no relaxed targets were substituted')
        g = solved.x
        _, inverse = np.unique(W.T, axis=0, return_inverse=True)
        for group in np.unique(inverse):
            indices = np.where(inverse == group)[0]; g[indices] = g[indices].mean()
        residual = float(np.max(np.abs(W @ g-q)))
        if residual > 1e-5:
            raise RuntimeError(f'LinPro constraint residual {residual}')
        target[:, c] = g; residuals[c] = residual
    return target.astype(np.float32), residuals


def density_filter(proposals, confidence=.15, density=.05):
    """FuSTAL Eq. 7-8: support from ALL original proposals, excluding self."""
    if not proposals:
        return []
    seg = torch.tensor([p['segment'] for p in proposals])
    matrix = interval_iou(seg[:, None], seg[None, :]); matrix.fill_diagonal_(0)
    support = matrix.sum(1)
    return [dict(p, density=float(s)) for p, s in zip(proposals, support)
            if p['score'] >= confidence and s >= density]


def delta_loss(logits, current, previous):
    """Signed delta targets; do NOT clamp negative confidence changes away."""
    delta = (current-previous).detach()
    return -(delta*F.log_softmax(logits, dim=-1)[..., :delta.shape[-1]]).sum(-1).mean()


class WeakGenerator(nn.Module):
    def __init__(self, channels, classes, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(channels, hidden, 3, padding=1), nn.ReLU(),
                                     nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.classifier = nn.Conv1d(hidden, classes+1, 1)
        self.attention = nn.Conv1d(hidden, 1, 1)

    def forward(self, features):
        encoded = self.encoder(features)
        logits = self.classifier(encoded).transpose(1, 2)
        attention = self.attention(encoded).sigmoid().transpose(1, 2)
        return encoded, logits, logits.softmax(-1)*attention


def sampled_icd_loss(discriminator, features, labels, max_pairs=2048):
    """Balanced ICD BCE sampled in O(pairs), with distinct positive instances."""
    groups = [torch.where(labels == c)[0] for c in labels.unique()]
    positive_groups = [g for g in groups if len(g) >= 2]
    if len(groups) < 2 or not positive_groups:
        raise ValueError('ICD needs semantic same/different class pairs')
    count = max_pairs//2
    table = torch.nn.utils.rnn.pad_sequence(groups, batch_first=True)
    sizes = torch.tensor([len(g) for g in groups], device=labels.device)
    eligible = torch.where(sizes >= 2)[0]
    pc = eligible[torch.randint(len(eligible), (count,), device=labels.device)]
    first = (torch.rand(count, device=labels.device)*sizes[pc]).long()
    offset = 1+(torch.rand(count, device=labels.device)*(sizes[pc]-1)).long()
    second = (first+offset) % sizes[pc]
    nc1 = torch.randint(len(groups), (count,), device=labels.device)
    nc2 = (nc1+torch.randint(1, len(groups), (count,), device=labels.device)) % len(groups)
    ni1 = (torch.rand(count, device=labels.device)*sizes[nc1]).long()
    ni2 = (torch.rand(count, device=labels.device)*sizes[nc2]).long()
    left = torch.cat([table[pc, first], table[nc1, ni1]])
    right = torch.cat([table[pc, second], table[nc2, ni2]])
    target = torch.cat([features.new_ones(count), features.new_zeros(count)])
    return F.binary_cross_entropy(discriminator(features[left], features[right]), target)


def sparse_generator_loss(logits, suppressed, annotations):
    """Positive-only MIL + observed temporal positives. Unknown != background."""
    values = []
    for b, observed in enumerate(annotations):
        if not observed:
            continue
        classes = sorted({a['label'] for a in observed})
        k = max(1, math.ceil(logits.shape[1]/8))
        raw = logits[b].softmax(-1)
        values.extend([-raw.topk(k, dim=0).values.mean(0)[classes].clamp_min(1e-7).log().mean(),
                       -suppressed[b].topk(k, dim=0).values.mean(0)[classes].clamp_min(1e-7).log().mean()])
        # A video-level background prior and sparse attention regularizer,
        # without assigning any unobserved region a dense negative GT label.
        raw_bg = raw[:, -1].topk(k).values.mean()
        suppressed_bg = suppressed[b, :, -1].topk(k).values.mean()
        values.append(.1*(-raw_bg.clamp_min(1e-7).log()-torch.log1p(-suppressed_bg.clamp(max=1-1e-7))))
        values.append(.01*suppressed[b].sum(-1).mean())
        for a in observed:
            s, e = a['segment']; s = max(0, math.floor(s)); e = min(logits.shape[1], math.ceil(e))
            if e > s:
                values.append(-suppressed[b, s:e, a['label']].clamp_min(1e-7).log().mean())
    return torch.stack(values).mean() if values else logits.sum()*0


def contrastive_generator_loss(encoded, suppressed, annotations, temperature=.07, return_parts=False):
    """FuSTAL in/cross-video easy-hard InfoNCE with sparse semantic matching.

    Low actionness snippets are model-selected background candidates, never GT.
    Only observed class intersections authorize cross-video positive pairing.
    """
    feature = F.normalize(encoded.transpose(1, 2), dim=-1)
    actionness = suppressed[..., :-1].sum(-1).detach()
    banks = []
    for b in range(len(feature)):
        a = actionness[b]; k = max(1, len(a)//8)
        binary = (a >= .5).float()[None, None]
        dilate = F.max_pool1d(binary, 5, stride=1, padding=2)[0, 0]
        erode = 1-F.max_pool1d(1-binary, 5, stride=1, padding=2)[0, 0]
        hard_action = torch.where((binary[0, 0] > 0) & (erode == 0))[0]
        hard_bg = torch.where((dilate > 0) & (binary[0, 0] == 0))[0]
        # Cold-start fallback is model uncertainty, not an asserted GT negative.
        if not len(hard_action): hard_action = (a-.5).abs().argsort()[:k]
        if not len(hard_bg): hard_bg = (a-.5).abs().argsort()[:k]
        banks.append((feature[b, a.topk(k).indices], feature[b, (-a).topk(k).indices],
                      feature[b, hard_action[:k]], feature[b, hard_bg[:k]]))
    in_video, cross_video = [], []
    def term(queries, positives, negatives):
        positive = queries @ positives.T/temperature; negative = queries @ negatives.T/temperature
        return -(torch.logsumexp(positive, -1)-torch.logsumexp(torch.cat([positive, negative], -1), -1)).mean()
    for i, (ea, eb, ha, hb) in enumerate(banks):
        in_video.append(term(ha, ea, eb)+term(hb, eb, ea))
        labels = {a['label'] for a in annotations[i]}
        for j, (ja, jb, _, _) in enumerate(banks):
            if i != j and labels.intersection(a['label'] for a in annotations[j]):
                cross_video.append(term(ha, ja, jb)+term(hb, jb, ja))
    iv = torch.stack(in_video).mean() if in_video else encoded.sum()*0
    cv = torch.stack(cross_video).mean() if cross_video else encoded.sum()*0
    return dict(in_video=iv, cross_video=cv) if return_parts else iv+cv
