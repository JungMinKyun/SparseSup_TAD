import copy
import torch
from mmengine.dataset import Compose


def set_teacher_window(model,window):
    custom=model._window_custom
    pre=copy.deepcopy(custom.pre_processing_pipeline)
    post=copy.deepcopy(custom.post_processing_pipeline)
    for step in list(pre)+list(post):
        if 't1' in step:step['t1']=window//16
        if step.get('type')=='Interpolate':step['size']=window
    model.backbone.pre_processing_pipeline=Compose(pre)
    model.backbone.post_processing_pipeline=Compose(post)
    model.max_seq_len=window
    model.projection.max_seq_len=window


@torch.no_grad()
def extra_teacher_views(model,batch):
    context=torch.stack(batch['teacher_context'])
    masks=torch.stack(batch['teacher_context_mask']).bool()
    offsets=torch.cat([x.reshape(-1) for x in batch['teacher_student_offset']]).long()
    views=[]
    try:
        for window in [1024,1536]:
            start=(offsets-128).clamp(0,512) if window==1024 else torch.zeros_like(offsets)
            frames=torch.stack([x[:,:,int(st):int(st)+window] for x,st in zip(context,start)])
            mask=torch.stack([x[int(st):int(st)+window] for x,st in zip(masks,start)])
            set_teacher_window(model,window)
            raw=model.forward_test(frames,mask,metas=batch['metas'],return_npl_raw=True)
            raw['student_offset']=(offsets-start).float()
            views.append(raw)
    finally:
        set_teacher_window(model,768)
    return views
