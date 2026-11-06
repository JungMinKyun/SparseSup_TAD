"""GT-only teacher target approval across windows and nearby student top-K alignment."""
from collections import Counter
import torch
from ..builder import HEADS
from .sparse_teacher_head import SparseTeacherHead
from .actionformer_head import ActionFormerHead
from .mean_teacher_matching import pairwise_tiou

@HEADS.register_module()
class WindowTeacherHead(SparseTeacherHead):
    def __init__(self,*args,student_match_topk=3,window_validation=False,window_iou=.7,**kwargs):
        super().__init__(*args,**kwargs)
        if student_match_topk not in (3,5):raise ValueError('Student K must be 3 or 5')
        self.student_match_topk=student_match_topk;self.window_validation=window_validation;self.window_iou=window_iou
    def losses(self,cls_pred,reg_pred,mask_list,points,gt_segments,gt_labels,**kwargs):
        losses=ActionFormerHead.losses(self,cls_pred,reg_pred,mask_list,points,gt_segments,gt_labels,**kwargs)
        raw=getattr(self,'_teacher_raw',None)
        if raw is None:return losses
        student=self.get_refined_proposals(points,reg_pred).float()
        centers=torch.cat(points)[:,0];valid=torch.cat(mask_list,dim=1).bool()
        classes=torch.cat(cls_pred,dim=-1).permute(0,2,1).detach().argmax(-1)
        views=[raw]+raw.get('window_views',[])
        decoded=[]
        with torch.no_grad():
            for view in views:
                boxes=self.get_refined_proposals(view['points'],view['reg_pred']).float()
                times=torch.cat(view['points'])[:,0][None].expand(boxes.shape[0],-1)
                offset=view.get('student_offset',boxes.new_zeros(boxes.shape[0])).reshape(-1,1)
                boxes=boxes-offset[:,:,None];times=times-offset
                score=torch.cat(view['cls_pred'],dim=-1).permute(0,2,1).float().sigmoid()
                decoded.append((boxes,times,score,torch.cat(view['mask_list'],dim=1).bool()))
        stats=dict(total_instances=0,teacher_eligible=0,window_approved=0,active_instances=0,student_matches=0)
        terms=[];overlaps=[]
        for b,segments in enumerate(gt_segments):
            for j,gt in enumerate(segments):
                stats['total_instances']+=1;label=int(gt_labels[b][j])
                with torch.no_grad():
                    candidates=[]
                    for boxes,times,scores,masks in decoded:
                        use=masks[b] & (times[b]>=gt[0]) & (times[b]<=gt[1]) & (scores[b,:,label]>=self.teacher_score_threshold) & (boxes[b,:,1]>boxes[b,:,0])
                        candidates.append(use.nonzero(as_tuple=True)[0])
                    ids=candidates[0]
                    if not len(ids):continue
                    stats['teacher_eligible']+=1
                    ids=ids[decoded[0][2][b,ids,label].argsort(descending=True)]
                    chosen=None
                    for idx in ids:
                        base=decoded[0][0][b,idx:idx+1]
                        if self.window_validation:
                            if len(decoded)!=3 or any(not len(c) for c in candidates[1:]):continue
                            matched=[base]
                            for view,cand in zip(decoded[1:],candidates[1:]):
                                bs=view[0][b,cand];best=pairwise_tiou(base,bs).argmax()
                                matched.append(bs[best:best+1])
                            if any(float(pairwise_tiou(matched[a],matched[c])[0,0])<self.window_iou for a,c in [(0,1),(0,2),(1,2)]):continue
                        chosen=base.detach();break
                    if chosen is None:continue
                    stats['window_approved']+=1
                    # A target outside the student's actual observed extent is not forced.
                    observed=centers[valid[b]]
                    if not len(observed) or chosen[0,0]<observed.min() or chosen[0,1]>observed.max():continue
                    use=valid[b] & (centers>=gt[0]) & (centers<=gt[1]) & (classes[b]==label) & (student[b,:,1].detach()>student[b,:,0].detach())
                    sid=use.nonzero(as_tuple=True)[0]
                    if not len(sid):continue
                    match=pairwise_tiou(student[b,sid].detach(),chosen).squeeze(1)
                    sid=sid[match.topk(min(self.student_match_topk,len(sid))).indices]
                overlap=pairwise_tiou(student[b,sid],chosen).squeeze(1)
                terms.append((1-overlap).mean());overlaps.append(overlap.detach().mean())
                stats['active_instances']+=1;stats['student_matches']+=len(sid)
        loss=torch.stack(terms).mean() if terms else student.sum()*0.
        losses['sparse_teacher_loss']=loss*self.teacher_loss_weight
        stats['mean_match_iou']=float(torch.stack(overlaps).mean()) if overlaps else 0.
        if not hasattr(self,'teacher_selection_totals'):self.teacher_selection_totals=Counter()
        self.teacher_selection_totals.update({k:v for k,v in stats.items() if k!='mean_match_iou'})
        self.teacher_stats=stats
        return losses
