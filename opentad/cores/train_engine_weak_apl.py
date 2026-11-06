"""Independent dual-loader APL Stage3 engine (no NPL flags/consistency)."""
import torch
import torch.distributed as dist
from opentad.utils.misc import AverageMeter, reduce_loss


def move(value, device):
    if torch.is_tensor(value): return value.to(device, non_blocking=True)
    if isinstance(value,dict): return {k:move(v,device) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return type(value)(move(v,device) for v in value)
    return value


def next_batch(loader, iterator):
    try:return next(iterator), iterator
    except StopIteration:
        iterator=iter(loader)
        return next(iterator),iterator


def train_one_epoch_weak_apl(labeled_loader,pseudo_loader,model,optimizer,scheduler,
                             curr_epoch,logger,alpha=1.0,model_ema=None,
                             clip_grad_l2norm=-1,logging_interval=200,scaler=None):
    if not len(labeled_loader) or not len(pseudo_loader):
        raise ValueError('APL labeled and pseudo loaders must be nonempty')
    raw = model.module if hasattr(model,'module') else model
    device=next(raw.parameters()).device
    model.train()
    it_l,it_p=iter(labeled_loader),iter(pseudo_loader)
    meters={}
    num_iters=max(len(labeled_loader),len(pseudo_loader))
    for index in range(num_iters):
        labeled,it_l=next_batch(labeled_loader,it_l)
        pseudo,it_p=next_batch(pseudo_loader,it_p)
        labeled=move(labeled,device);pseudo=move(pseudo,device)
        # mmaction normalizer may hold tensors outside registered buffers.
        pre=getattr(getattr(raw.backbone,'model',None),'data_preprocessor',None)
        if pre is not None:
            for key in ('mean','std'):
                v=getattr(pre,key,None)
                if v is not None and v.device!=device: setattr(pre,key,v.to(device))
        optimizer.zero_grad(set_to_none=True)

        # =====================================================
        # 1. Supervised Forward + Backward
        # =====================================================
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            sup = model(
                **labeled,
                return_loss=True,
                apl_mode='labeled',
            )

            sup_cost = sup['cost']

        if not torch.isfinite(sup_cost).all():
            raise FloatingPointError('Nonfinite supervised loss')

        if scaler is None:
            sup_cost.backward()
        else:
            scaler.scale(sup_cost).backward()


        # =====================================================
        # 2. Pseudo Forward + Backward
        # =====================================================
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            unsup = model(
                **pseudo,
                return_loss=True,
                apl_mode='pseudo',
            )

            pseudo_cost = float(alpha) * unsup['cost']

        if not torch.isfinite(pseudo_cost).all():
            raise FloatingPointError('Nonfinite pseudo loss')

        if scaler is None:
            pseudo_cost.backward()
        else:
            scaler.scale(pseudo_cost).backward()


        # =====================================================
        # 3. Logging
        # =====================================================
        total = sup_cost.detach() + pseudo_cost.detach()
        if clip_grad_l2norm>0:
            if scaler is not None:scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),clip_grad_l2norm)
        if scaler is None:optimizer.step()
        else:scaler.step(optimizer);scaler.update()
        scheduler.step()
        if model_ema is not None:model_ema.update(model)
        stats={'cost':total.detach(),'sup':sup['cost'].detach(),'pseudo':unsup['cost'].detach()}
        for name,value in sup.items():
            if name!='cost': stats['sup_'+name]=value.detach()
        for name,value in unsup.items():
            if name!='cost': stats['pseudo_'+name]=value.detach()
        if dist.is_available() and dist.is_initialized():stats=reduce_loss(stats)
        for name,v in stats.items():
            meters.setdefault(name,AverageMeter()).update(v.item())
        if index==num_iters-1 or (logging_interval>0 and index>0 and index%logging_interval==0):
            logger.info('[APL Stage3] epoch=%d iter=%d/%d %s',curr_epoch,index+1,num_iters,
                        ' '.join(f'{k}={m.avg:.4f}' for k,m in meters.items()))
