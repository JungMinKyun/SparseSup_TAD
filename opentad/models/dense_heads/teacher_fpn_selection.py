"""Detached selection of existing teacher proposals; no target boundary synthesis."""
import torch


@torch.no_grad()
def select_teacher_fpn(ids, boxes, probabilities, level_ids, duration, mode='original',
                       levels=(3,4), topk=5, min_points=5, pool_topk=10,
                       spread_limit=.2, cross_floor=.7, fallback=True):
    def ranked(indices,k):
        return indices[probabilities[indices].topk(min(k,len(indices))).indices] if len(indices) else indices
    original=ranked(ids,topk)
    if mode=='original':return original,'original'
    restricted=ids[torch.isin(level_ids[ids],level_ids.new_tensor(levels))]
    if mode=='restricted':
        if len(restricted):return ranked(restricted,topk),'restricted'
        return (original,'fallback') if fallback else (ids[:0],'insufficient')
    groups=[]
    for level in levels:
        pool=ids[level_ids[ids]==level]
        if len(pool)<min_points:continue
        pool=ranked(pool,pool_topk)
        q=torch.quantile(boxes[pool].float(),boxes.new_tensor([.25,.75]).float(),dim=0)
        spread=((q[1]-q[0])/duration.clamp_min(1e-6)).mean()
        groups.append((spread,pool,torch.quantile(boxes[pool].float(),.5,dim=0)))
    required=2 if mode=='cross' else 1
    if len(groups)<required:
        return (original,'fallback') if fallback else (ids[:0],'insufficient')
    if mode=='intra':
        spread,pool,_=min(groups,key=lambda x:float(x[0]))
        return (ranked(pool,topk),'intra') if spread<=spread_limit else (ids[:0],'spread_rejected')
    if mode!='cross':raise ValueError(mode)
    if any(g[0]>spread_limit for g in groups):return ids[:0],'spread_rejected'
    a,b=groups[0][2],groups[1][2]
    inter=(torch.minimum(a[1],b[1])-torch.maximum(a[0],b[0])).clamp_min(0)
    union=(a[1]-a[0])+(b[1]-b[0])-inter
    if inter/union.clamp_min(1e-6)<cross_floor:return ids[:0],'cross_rejected'
    return ranked(torch.cat([g[1] for g in groups]),topk),'cross'
