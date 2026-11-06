"""Opt-in pseudo regression weighting from within-level boundary IQR. No teacher."""
import math
import torch
from ..builder import HEADS
from .actionformer_head import ActionFormerHead


@HEADS.register_module()
class BoundarySpreadHead(ActionFormerHead):
    def __init__(self, *args, spread_levels=(3, 4), spread_threshold=.2,
                 reliable_weight=1.5, unreliable_weight=.25, spread_mode='weighted',
                 spread_topk=10, spread_min_points=5, spread_consistency_weight=1.,
                 stage3_start_epoch=40, spread_schedule='constant', spread_warmup_epochs=4, spread_ramp_epochs=6, **kwargs):
        super().__init__(*args, **kwargs)
        if spread_mode not in ('weighted', 'cons_only', 'reduced_cons'):
            raise ValueError(spread_mode)
        if spread_threshold <= 0 or spread_min_points < 2 or spread_topk < spread_min_points:
            raise ValueError('Invalid spread threshold / candidate counts')
        if min(reliable_weight, unreliable_weight, spread_consistency_weight) < 0:
            raise ValueError('Loss weights must be nonnegative')
        if spread_schedule not in ('constant', 'linear', 'cosine'):
            raise ValueError(spread_schedule)
        if spread_warmup_epochs < 0 or spread_ramp_epochs <= 0:
            raise ValueError('Invalid spread schedule duration')
        self.stage3_start_epoch = stage3_start_epoch
        self.spread_schedule = spread_schedule
        self.spread_warmup_epochs = spread_warmup_epochs
        self.spread_ramp_epochs = spread_ramp_epochs
        self.schedule_strength = 1. if spread_schedule == 'constant' else 0.
        self.spread_levels = tuple(spread_levels)
        self.spread_threshold = spread_threshold
        self.reliable_weight, self.unreliable_weight = reliable_weight, unreliable_weight
        self.spread_mode, self.spread_topk = spread_mode, spread_topk
        self.spread_min_points = spread_min_points
        self.spread_consistency_weight = spread_consistency_weight

    def set_spread_progress(self, stage3_epoch):
        if self.spread_schedule == 'constant':
            self.schedule_strength = 1.
            return
        progress = min(1., max(0., (stage3_epoch - self.spread_warmup_epochs) / self.spread_ramp_epochs))
        self.schedule_strength = progress if self.spread_schedule == 'linear' else .5 * (1. - math.cos(math.pi * progress))

    def forward_train(self, *args, gt_is_pseudo=None, **kwargs):
        self._sources = gt_is_pseudo
        try:
            return super().forward_train(*args, **kwargs)
        finally:
            self._sources = None

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels, **kwargs):
        pred = self.get_refined_proposals(points, reg_pred)
        valid = torch.cat(mask_list, dim=1).bool()
        centers = torch.cat(points)[:, 0]
        scores = torch.cat(cls_pred, dim=-1).permute(0, 2, 1).detach()
        sizes = [x.shape[-1] for x in reg_pred]
        level_ids = torch.cat([torch.full((n,), l, device=pred.device) for l,n in enumerate(sizes)])
        gt_cls, gt_reg = self.prepare_targets(points, gt_segments, gt_labels)
        pos = (torch.stack(gt_cls).sum(-1)>0) & valid
        targets = self.get_refined_proposals(points, torch.stack(gt_reg).permute(0,2,1).split(sizes,dim=-1))
        weights = pred.new_ones(pos.shape)
        assignments = [torch.full((pred.shape[1],), -1, device=pred.device, dtype=torch.long) for _ in gt_segments]
        spreads=[]; uncertain=0
        if self._sources is not None:
            for b, flags in enumerate(self._sources):
                for j in torch.as_tensor(flags).nonzero(as_tuple=True)[0].tolist():
                    seg=gt_segments[b][j]; duration=(seg[1]-seg[0]).clamp_min(1e-6)
                    label=int(gt_labels[b][j]); estimates=[]
                    with torch.no_grad():
                        for lev in self.spread_levels:
                            ids=((centers>=seg[0]) & (centers<=seg[1]) & valid[b] &
                                 (level_ids==lev) & (scores[b].argmax(-1)==label)).nonzero(as_tuple=True)[0]
                            if ids.numel()<self.spread_min_points: continue
                            ids=ids[scores[b,ids,label].topk(min(self.spread_topk,len(ids))).indices]
                            q=torch.quantile(pred[b,ids].detach().float(), pred.new_tensor([.25,.75]).float(),dim=0)
                            estimates.append(((q[1]-q[0])/duration).mean())
                        if not estimates: continue
                        spread=torch.stack(estimates).mean()
                        high=bool(spread>=self.spread_threshold)
                        spreads.append(spread); uncertain+=int(high)
                        weight=(0. if self.spread_mode=='cons_only' else self.unreliable_weight) if high else self.reliable_weight
                        # Match the actual regression assignment; never weight observed GT.
                        assigned=pos[b] & ((targets[b]-seg).abs().amax(-1)<1e-4)
                        weights[b,assigned]=1. + self.schedule_strength * (weight - 1.)
                        if high and self.spread_mode!='weighted': assignments[b][assigned]=j
        self._spread_weights=weights[pos]
        try:
            losses=super().losses(cls_pred,reg_pred,mask_list,points,gt_segments,gt_labels,**kwargs)
        finally:
            self._spread_weights=None
        if self.spread_mode!='weighted':
            losses['spread_cons_loss']=self.npl_consistency_loss(points,reg_pred,mask_list,assignments)*self.spread_consistency_weight
        self.spread_stats=dict(instances=len(spreads),uncertain=uncertain,
                               mean_spread=float(torch.stack(spreads).mean()) if spreads else 0.)
        return losses

    def weighted_regression_loss(self, pred, target):
        losses=self.reg_loss(pred,target,reduction='none')
        if losses.ndim!=1: raise RuntimeError('Expected one regression loss per positive point')
        return (losses*self._spread_weights).sum()
