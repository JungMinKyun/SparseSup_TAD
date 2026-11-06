"""Student full-reg supervision plus detached sparse-only teacher proposal guidance."""
import math
from collections import Counter
from .teacher_fpn_selection import select_teacher_fpn
import torch
import torch.nn.functional as F
from ..builder import HEADS
from .actionformer_head import ActionFormerHead


@HEADS.register_module()
class SparseTeacherHead(ActionFormerHead):
    def __init__(self, *args, teacher_objective='tiou', teacher_loss_weight=.2,
                 teacher_score_threshold=.3, teacher_topk=5, teacher_iou_floor=.7,
                 teacher_cls_weight=1., teacher_selection='original', teacher_levels=(3,4),
                 teacher_spread_limit=.2, teacher_cross_floor=.7, teacher_fpn_fallback=True,
                 teacher_min_points=5, teacher_pool_topk=10, teacher_measure_score=None, teacher_fraction=0., **kwargs):
        for key in ('spread_levels','spread_mode','spread_threshold','reliable_weight',
                    'unreliable_weight','spread_consistency_weight','spread_schedule',
                    'spread_warmup_epochs','spread_ramp_epochs','stage3_start_epoch'):
            kwargs.pop(key, None)
        super().__init__(*args, **kwargs)
        if teacher_objective not in ('tiou','floor','boundary','tiou_cls'):
            raise ValueError(teacher_objective)
        if teacher_topk<1 or not 0<=teacher_score_threshold<=1 or not 0<=teacher_iou_floor<=1:
            raise ValueError('Invalid teacher selection settings')
        if teacher_selection not in ('original','restricted','intra','cross'):
            raise ValueError(teacher_selection)
        if len(teacher_levels) == 0 or (teacher_selection=='cross' and len(teacher_levels)!=2):
            raise ValueError('Invalid selection levels')
        if teacher_min_points<2 or teacher_pool_topk<teacher_min_points:
            raise ValueError('Invalid FPN candidate counts')
        self.teacher_fraction=teacher_fraction
        if not 0<=teacher_fraction<=1: raise ValueError('Invalid teacher fraction')
        self.teacher_measure_score = teacher_score_threshold if teacher_measure_score is None else teacher_measure_score
        if not 0<=self.teacher_measure_score<=1: raise ValueError('Invalid measurement confidence')
        self.teacher_selection=teacher_selection
        self.teacher_levels=tuple(teacher_levels)
        self.teacher_spread_limit=teacher_spread_limit
        self.teacher_cross_floor=teacher_cross_floor
        self.teacher_fpn_fallback=teacher_fpn_fallback
        self.teacher_min_points=teacher_min_points
        self.teacher_pool_topk=teacher_pool_topk
        self.teacher_objective=teacher_objective
        self.teacher_loss_weight=teacher_loss_weight
        self.teacher_score_threshold=teacher_score_threshold
        self.teacher_topk=teacher_topk
        self.teacher_iou_floor=teacher_iou_floor
        self.teacher_cls_weight=teacher_cls_weight

    def forward_train(self,*args,sparse_teacher_raw=None,**kwargs):
        self._teacher_raw=sparse_teacher_raw
        try:
            return super().forward_train(*args,**kwargs)
        finally:
            self._teacher_raw=None

    def losses(self,cls_pred,reg_pred,mask_list,points,gt_segments,gt_labels,**kwargs):
        losses=super().losses(cls_pred,reg_pred,mask_list,points,gt_segments,gt_labels,**kwargs)
        teacher=getattr(self,'_teacher_raw',None)
        if teacher is None:return losses
        student=self.get_refined_proposals(points,reg_pred).float()
        student_logits=torch.cat(cls_pred,dim=-1).permute(0,2,1).float()
        with torch.no_grad():
            target=self.get_refined_proposals(teacher['points'],teacher['reg_pred']).float()
            target_prob=torch.cat(teacher['cls_pred'],dim=-1).permute(0,2,1).float().sigmoid()
            valid=torch.cat(mask_list,dim=1).bool() & torch.cat(teacher['mask_list'],dim=1).bool()
            centers=torch.cat(points)[:,0]
        levels=torch.cat([torch.full((p.shape[0],),l,device=student.device,dtype=torch.long) for l,p in enumerate(points)])
        selection_stats=Counter()
        terms=[];selected=0
        for b,segments in enumerate(gt_segments):
            for j,reference in enumerate(segments):
                label=int(gt_labels[b][j])
                with torch.no_grad():
                    ids=(valid[b] & (centers>=reference[0]) & (centers<=reference[1]) &
                         (target_prob[b,:,label]>=self.teacher_score_threshold) &
                         (target[b,:,1]>target[b,:,0])).nonzero(as_tuple=True)[0]
                    selection_stats['total_instances']+=1
                    if not len(ids):
                        selection_stats['no_high_confidence_guidance']+=1
                        continue
                    selection_stats['eligible_instances']+=1
                    guidance_ids=ids
                    if self.teacher_selection in ('intra','cross'):
                        measurement_ids=(valid[b] & (centers>=reference[0]) & (centers<=reference[1]) &
                            (target_prob[b,:,label]>=self.teacher_measure_score) &
                            (target[b,:,1]>target[b,:,0])).nonzero(as_tuple=True)[0]
                    else:
                        measurement_ids=ids
                    ids,status=select_teacher_fpn(
                        measurement_ids,target[b],target_prob[b,:,label],levels,reference[1]-reference[0],
                        mode=self.teacher_selection,levels=self.teacher_levels,topk=self.teacher_topk,
                        min_points=self.teacher_min_points,pool_topk=self.teacher_pool_topk,
                        spread_limit=self.teacher_spread_limit,cross_floor=self.teacher_cross_floor,
                        fallback=self.teacher_fpn_fallback)
                    if status=='fallback':
                        ids=guidance_ids[target_prob[b,guidance_ids,label].topk(min(self.teacher_topk,len(guidance_ids))).indices]
                    else:
                        ids=ids[target_prob[b,ids,label]>=self.teacher_score_threshold]
                    if self.teacher_fraction>0 and len(ids):
                        # For intra, the selected level is identified by measured candidates;
                        # use the full eligible guidance population in that level for top-half selection.
                        population=guidance_ids
                        if status=='intra': population=population[levels[population]==levels[ids[0]]]
                        count=max(1, int(math.ceil(len(population)*self.teacher_fraction)))
                        ids=population[target_prob[b,population,label].topk(count).indices]
                    selection_stats[status]+=1
                    if not len(ids):
                        selection_stats['no_guidance_after_selection']+=1
                        continue
                    if status in ('intra','cross'): selection_stats['applied_'+status]+=1
                s,t=student[b,ids],target[b,ids].detach()
                inter=(torch.minimum(s[:,1],t[:,1])-torch.maximum(s[:,0],t[:,0])).clamp_min(0)
                union=(s[:,1]-s[:,0]).clamp_min(0)+(t[:,1]-t[:,0]).clamp_min(0)-inter
                overlap=inter/union.clamp_min(1e-6)
                if self.teacher_objective=='floor':term=F.relu(self.teacher_iou_floor-overlap).mean()
                elif self.teacher_objective=='boundary':
                    scale=(reference[1]-reference[0]).clamp_min(1e-6)
                    term=F.smooth_l1_loss(s/scale,t/scale)
                else:
                    term=(1-overlap).mean()
                    if self.teacher_objective=='tiou_cls':
                        # Bernoulli KL, zero when teacher and student probabilities agree.
                        p=target_prob[b,ids].detach().clamp(1e-5,1-1e-5)
                        entropy=-(p*p.log()+(1-p)*(1-p).log())
                        term=term+self.teacher_cls_weight*(F.binary_cross_entropy_with_logits(student_logits[b,ids],p,reduction='none')-entropy).mean()
                terms.append(term);selected+=len(ids)
        loss=torch.stack(terms).mean() if terms else student.sum()*0.
        losses['sparse_teacher_loss']=loss*self.teacher_loss_weight
        if not hasattr(self,'teacher_selection_totals'):self.teacher_selection_totals=Counter()
        self.teacher_selection_totals.update(selection_stats)
        self.teacher_stats=dict(selected_proposals=selected,active_instances=len(terms),selection=dict(selection_stats))
        return losses
