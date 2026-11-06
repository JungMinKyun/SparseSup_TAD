"""Hold out uncertain pseudo supervision, never relabel its assigned points as background."""
import torch
from ..builder import HEADS
from .boundary_spread_head import BoundarySpreadHead
from .actionformer_head import ActionFormerHead


@HEADS.register_module()
class BoundaryIgnoreHead(BoundarySpreadHead):
    def __init__(self, *args, hard_ignore_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.hard_ignore_enabled = hard_ignore_enabled
        self.ignore_totals = {}

    def prepare_targets(self, points, segments, labels):
        cls, reg = super().prepare_targets(points, segments, labels)
        # Observed annotations always win over pseudo annotations at eligible points.
        flags = getattr(self, '_target_sources', None)
        if flags is not None and self.hard_ignore_enabled and self.schedule_strength > 0:
            for b, source in enumerate(flags):
                observed = ~source
                c, r = super().prepare_targets(points, [segments[b][observed]], [labels[b][observed]])
                use = c[0].sum(-1)>0
                cls[b][use] = c[0][use]; reg[b][use] = r[0][use]
        return cls, reg

    def losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels, **kwargs):
        flags = getattr(self, '_sources', None)
        if flags is None:
            return ActionFormerHead.losses(self, cls_pred, reg_pred, mask_list, points, gt_segments, gt_labels, **kwargs)
        flags = [torch.as_tensor(f, device=s.device, dtype=torch.bool) for f,s in zip(flags,gt_segments)]
        valid = torch.cat(mask_list,dim=1).bool()
        sizes=[r.shape[-1] for r in reg_pred]
        centers=torch.cat(points)[:,0]
        level_ids=torch.cat([torch.full((n,), l, device=centers.device) for l,n in enumerate(sizes)])
        rejected=[]; total=measurable=excluded=0
        with torch.no_grad():
            pred=self.get_refined_proposals(points,reg_pred).detach().float()
            scores=torch.cat(cls_pred,dim=-1).permute(0,2,1).detach()
            for b,(segments,labels,source) in enumerate(zip(gt_segments,gt_labels,flags)):
                reject=torch.zeros_like(source)
                for j in source.nonzero(as_tuple=True)[0].tolist():
                    total+=1; s,e=segments[j]; estimates=[]; label=int(labels[j])
                    for lev in self.spread_levels:
                        ids=((centers>=s)&(centers<=e)&valid[b]&(level_ids==lev)&(scores[b].argmax(-1)==label)).nonzero(as_tuple=True)[0]
                        if len(ids)<self.spread_min_points: continue
                        ids=ids[scores[b,ids,label].topk(min(self.spread_topk,len(ids))).indices]
                        q=torch.quantile(pred[b,ids],pred.new_tensor([.25,.75]),dim=0)
                        estimates.append(((q[1]-q[0])/(e-s).clamp_min(1e-6)).mean())
                    if estimates:
                        measurable+=1
                        if (self.hard_ignore_enabled and self.schedule_strength > 0 and
                            torch.stack(estimates).mean()>self.spread_threshold / self.schedule_strength):
                            reject[j]=True; excluded+=1
                rejected.append(reject)
            # Determine which originally-positive points would lose all positive supervision.
            original_cls,_=super().prepare_targets(points,gt_segments,gt_labels)
            original_pos=torch.stack(original_cls).sum(-1)>0
            kept_segments=[s[~r] for s,r in zip(gt_segments,rejected)]
            kept_labels=[s[~r] for s,r in zip(gt_labels,rejected)]
            self._target_sources=[s[~r] for s,r in zip(flags,rejected)]
            kept_cls,_=self.prepare_targets(points,kept_segments,kept_labels)
            kept_pos=torch.stack(kept_cls).sum(-1)>0
            ignore=original_pos & ~kept_pos & valid
            usable=valid & ~ignore
        try:
            losses=ActionFormerHead.losses(self,cls_pred,reg_pred,list(usable.split(sizes,dim=1)),points,kept_segments,kept_labels,**kwargs)
        finally:
            self._target_sources=None
        stats=dict(pseudo_total=total,pseudo_measurable=measurable,pseudo_excluded=excluded,
                   positive_original=int((original_pos&valid).sum()),positive_ignored=int(ignore.sum()))
        self.spread_stats=stats
        for k,v in stats.items(): self.ignore_totals[k]=self.ignore_totals.get(k,0)+v
        return losses
