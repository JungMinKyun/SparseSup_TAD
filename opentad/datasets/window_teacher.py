"""Decode real surrounding frames while preserving the student's original random crop."""
import numpy as np
import torch
from .builder import PIPELINES
from .transforms.end_to_end import LoadFrames

@PIPELINES.register_module()
class LoadWindowTeacherFrames(LoadFrames):
    def random_trunc(self,*args,**kwargs):
        output=super().random_trunc(*args,**kwargs)
        self.crop_start=int(output[-2]);return output
    def __call__(self,results):
        if self.method!='random_trunc' or self.scale_factor!=1 or self.trunc_len!=768:
            raise ValueError('Window teacher requires random_trunc, scale=1, student window=768')
        results=super().__call__(results)
        start=self.crop_start;context_start=max(0,start-384)
        grid=np.arange(context_start,context_start+1536)
        stride=results['snippet_stride'];frames=grid*stride
        results['clip_len']=1536
        results['frame_inds']=np.clip(frames,0,results['total_frames']-1).round().astype(int)
        results['teacher_context_mask']=torch.as_tensor(frames<results['total_frames'])
        results['teacher_student_offset']=start-context_start
        return results

@PIPELINES.register_module()
class SplitWindowTeacherFrames:
    def __call__(self,results):
        imgs=results['imgs']
        if imgs.ndim!=5 or imgs.shape[2]!=1536:
            raise ValueError(f'Expected formatted [N,C,1536,H,W], got {imgs.shape}')
        offset=results['teacher_student_offset']
        results['teacher_context']=imgs
        results['imgs']=imgs[:,:,offset:offset+768].copy()
        # Preserve the original student's short-crop edge padding, not future frames.
        valid_len=int(results['masks'].sum())
        if 0<valid_len<768:
            results['imgs'][:,:,valid_len:]=results['imgs'][:,:,valid_len-1:valid_len]
        return results
