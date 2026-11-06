"""Method-specific losses around the unchanged, class-agnostic detector.

New path only: legacy trainers/checkpoints retain their original behavior.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .sparse_benchmark_ops import (interval_iou, WeakGenerator, sparse_generator_loss,
                                   contrastive_generator_loss, delta_loss)
from ..dense_heads.apl_modules import InstanceConsistencyDiscriminator


def binary_focal(logits, targets):
    prob = logits.sigmoid()
    pt = prob*targets+(1-prob)*(1-targets)
    weight = .25*targets+.75*(1-targets)
    return weight*(1-pt).square()*F.binary_cross_entropy_with_logits(logits, targets, reduction='none')


class SparseBenchmarkModel(nn.Module):
    def __init__(self, detector, method, input_channels, semantic_classes):
        super().__init__()
        self.detector = detector
        self.method = method
        self.generator = WeakGenerator(input_channels, semantic_classes)
        channels = detector.rpn_head.feat_channels
        # Attention supervision is before pyramid downsampling, C semantic + BG.
        self.snippet_head = nn.Conv1d(channels, semantic_classes+1, 1)
        self.icd = InstanceConsistencyDiscriminator(channels)

    def encode(self, inputs, masks):
        x, masks = self.detector.pad_data(inputs, masks)
        features, mask_list = self.detector.projection(x, masks)
        pre_pyramid = features[0]
        if self.detector.with_neck:
            features, mask_list = self.detector.neck(features, mask_list)
        return features, mask_list, pre_pyramid

    def predictions(self, inputs, masks):
        features, mask_list, pre = self.encode(inputs, masks)
        head = self.detector.rpn_head
        if self.method == 'apl':
            raw = head.forward_test(features, mask_list, return_apl_raw=True)
        else:
            raw = head.forward_test(features, mask_list, return_npl_raw=True)
        return raw, features, mask_list, pre

    def pseudoformer_loss(self, inputs, masks, segments, labels, pseudo_only,
                          observed, snippet_targets, mask_alpha):
        features, mask_list, pre = self.encode(inputs, masks)
        head = self.detector.rpn_head
        cls, reg = [], []
        for level, (x, mask) in enumerate(zip(features, mask_list)):
            cf, rf = x, x
            for conv in head.cls_convs: cf, _ = conv(cf, mask)
            for conv in head.reg_convs: rf, _ = conv(rf, mask)
            cls.append(head.cls_head(cf)); reg.append(F.relu(head.scale[level](head.reg_head(rf))))
        points = head.prior_generator(features)
        targets, offsets = head.prepare_targets(points, segments, labels)
        targets = torch.stack(targets)
        sizes = [p.shape[0] for p in points]
        offsets = torch.stack(offsets).transpose(1, 2).split(sizes, dim=-1)
        decoded = head.get_refined_proposals(points, reg)
        gt_decoded = head.get_refined_proposals(points, offsets)
        valid = torch.cat(mask_list, dim=1).bool()
        p = torch.cat(points)
        for b, pseudo in enumerate(pseudo_only):
            for s, e in pseudo:
                duration = e-s
                # Apply only to scales eligible for this duration, preserving GT.
                eligible = (duration/2 >= p[:, 1]) & (duration/2 <= p[:, 2])
                boundary = ((p[:, 0]-s).abs() <= mask_alpha*duration) | ((p[:, 0]-e).abs() <= mask_alpha*duration)
                valid[b] &= ~(eligible & boundary)
            for s, e in observed[b]:
                valid[b] |= (p[:, 0] >= s) & (p[:, 0] <= e) & torch.cat(mask_list, 1)[b].bool()
        pos = (targets.sum(-1) > 0) & valid; neg = ~pos & valid
        logits = torch.cat(cls, -1).transpose(1, 2)
        iou = interval_iou(decoded, gt_decoded)
        focal = binary_focal(logits, targets).sum(-1)
        cls_loss = (focal[pos]*iou.detach()[pos]).sum()/pos.sum().clamp_min(1)
        cls_loss = cls_loss+focal[neg].sum()/neg.sum().clamp_min(1)
        reg_loss = (1-iou[pos]).sum()/pos.sum().clamp_min(1)
        att_logits = self.snippet_head(pre)[..., :inputs.shape[-1]].transpose(1, 2)
        if att_logits.shape != snippet_targets.shape:
            raise ValueError('Snippet targets must align to pre-pyramid semantic+background logits')
        confident = snippet_targets > .8
        logprob = att_logits.log_softmax(-1); prob = logprob.exp()
        att_loss = (-((1-prob).square())*logprob)[confident].sum()/confident.sum().clamp_min(1)
        return dict(cls_loss=cls_loss, reg_loss=reg_loss, snippet_loss=.2*att_loss)

    def forward(self, inputs, masks, segments, labels, *, branch='gt',
                pseudo_only=None, observed=None, snippet_targets=None,
                semantic_annotations=None, linpro_current=None, linpro_previous=None,
                mask_alpha=.1):
        if branch == 'calibrate':
            if self.method == 'apl':
                result = self.detector.forward_train(inputs, masks, [], segments, labels)
                return {k:v for k,v in result.items() if k != 'cost'}
            encoded, logits, suppressed = self.generator(inputs)
            loss = sparse_generator_loss(logits, suppressed, semantic_annotations)
            result = dict(generator_sparse_loss=loss)
            if self.method == 'fustal':
                parts = contrastive_generator_loss(encoded, suppressed, semantic_annotations, return_parts=True)
                result['generator_in_video_loss'] = .01*parts['in_video']
                result['generator_cross_video_loss'] = .002*parts['cross_video']
            return result
        if branch == 'gt':
            result = self.detector.forward_train(inputs, masks, [], segments, labels)
            return {k:v for k,v in result.items() if k != 'cost'}
        if self.method == 'pseudoformer':
            return self.pseudoformer_loss(inputs, masks, segments, labels, pseudo_only,
                                          observed, snippet_targets, mask_alpha)
        result = self.detector.forward_train(inputs, masks, [], segments, labels,
                    **({'npl_mode':'pseudo'} if self.method == 'npl' else {}))
        result = {k:v for k,v in result.items() if k != 'cost'}
        if self.method == 'fustal':
            raw, _, _, _ = self.predictions(inputs, masks)
            # Class-agnostic MIL, positives only from observed/pseudo proposals.
            scores = torch.cat(raw['cls_pred'], -1).sigmoid().amax(1)
            selected = torch.tensor([bool(len(s)) for s in segments], device=scores.device)
            result['mil_loss'] = (-scores[selected].topk(max(1, scores.shape[-1]//8), -1).values.mean(-1).clamp_min(1e-7).log().mean()
                                  if selected.any() else scores.sum()*0)
        if self.method == 'gaufuse':
            _, logits, suppressed = self.generator(inputs)
            result['generator_sparse_loss'] = sparse_generator_loss(logits, suppressed, semantic_annotations)
            result['delta_loss'] = delta_loss(logits, linpro_current, linpro_previous)
        return result
