"""FuSTAL Stage-3 dual-loader training engine for OpenTAD.

Baseline mode is compatible with the supplied train_weak_sup_fullreg engine.
Full mode requires detector forward support for PseudoFormer-specific losses;
this engine does NOT itself implement FPN uncertainty masks or refinement.
"""

from contextlib import nullcontext

import torch
import torch.distributed as dist
from opentad.utils.misc import AverageMeter, reduce_loss


def _move_to_device(data, device):
    if torch.is_tensor(data):
        return data.to(device, non_blocking=True)
    if isinstance(data, dict):
        return {k: _move_to_device(v, device) for k, v in data.items()}
    if isinstance(data, list):
        return [_move_to_device(v, device) for v in data]
    if isinstance(data, tuple):
        return tuple(_move_to_device(v, device) for v in data)
    return data


def _fix_data_preprocessor_device(model, device):
    raw = model.module if hasattr(model, "module") else model
    preproc = getattr(getattr(getattr(raw, "backbone", None), "model", None),
                      "data_preprocessor", None)
    if preproc is None:
        return
    for name in ("mean", "std"):
        value = getattr(preproc, name, None)
        if torch.is_tensor(value) and value.device != device:
            setattr(preproc, name, value.to(device))


def _next_batch(loader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _assert_losses(losses, branch, full=False):
    if not isinstance(losses, dict):
        raise TypeError(f"{branch}: detector must return a loss dict")
    for key in ("cost", "cls_loss", "reg_loss"):
        if key not in losses:
            raise RuntimeError(f"{branch}: missing {key}; got {list(losses)}")
    if "cons_loss" in losses:
        raise RuntimeError(f"{branch}: unexpected NPL consistency loss")
    if full:
        required = ("pf_att_loss", "pf_masked_cls_loss", "pf_masked_reg_loss")
        absent = [k for k in required if k not in losses]
        if absent:
            raise RuntimeError(
                f"{branch}: full PseudoFormer head did not return {absent}. "
                "Implement attention/masked anchor losses in the detector/head first."
            )
    if not torch.is_tensor(losses["cost"]) or not torch.isfinite(losses["cost"]).all():
        raise FloatingPointError(f"{branch}: non-finite or non-tensor loss")


def train_one_epoch_fustal(
    labeled_loader, pseudo_loader, model, optimizer, scheduler,
    curr_epoch, logger, alpha=1.0, model_ema=None,
    clip_grad_l2norm=-1, logging_interval=200, scaler=None,
):
    """Sparse GT and GT-preserving pseudo branch, full cls+reg loss.

    Teacher receives a weight-only EMA update after successful optimizer steps.
    Pseudo labels are frozen inside an epoch and replaced by the caller every N epochs.
    """
    if not len(labeled_loader) or not len(pseudo_loader):
        raise ValueError('Both loaders must be nonempty')
    raw = model.module if hasattr(model, 'module') else model
    device = next(raw.parameters()).device
    use_amp = scaler is not None and device.type == 'cuda'
    model.train()
    if model_ema is None:
        raise ValueError('FuSTAL requires EMA teacher')
    model_ema.module.eval()
    num_iters = max(len(labeled_loader), len(pseudo_loader))
    labeled_iter, pseudo_iter = iter(labeled_loader), iter(pseudo_loader)
    meters = {}
    logger.info(f'[FuSTAL] epoch={curr_epoch} iterations={num_iters} alpha={alpha}')
    for step in range(num_iters):
        labeled, labeled_iter = _next_batch(labeled_loader, labeled_iter)
        pseudo, pseudo_iter = _next_batch(pseudo_loader, pseudo_iter)
        labeled, pseudo = _move_to_device(labeled, device), _move_to_device(pseudo, device)
        _fix_data_preprocessor_device(model, device)
        optimizer.zero_grad(set_to_none=True)
        def context():
            return torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp) if use_amp else nullcontext()
        with context():
            sup = model(**labeled, return_loss=True, npl_mode='labeled')
            _assert_losses(sup, 'sparse')
            ls = sup['cost']
        (scaler.scale(ls) if use_amp else ls).backward()
        with context():
            unsup = model(**pseudo, return_loss=True, npl_mode='labeled')
            _assert_losses(unsup, 'pseudo')
            lp = float(alpha) * unsup['cost']
        (scaler.scale(lp) if use_amp else lp).backward()
        if clip_grad_l2norm > 0:
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_l2norm)
        if use_amp:
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            did_step = scaler.get_scale() >= old_scale
        else:
            optimizer.step()
            did_step = True
        if did_step:
            scheduler.step()
            model_ema.update(model)
        for key, val in {'cost':ls.detach()+lp.detach(),
                         'sparse':ls.detach(), 'pseudo':lp.detach()}.items():
            meters.setdefault(key, AverageMeter()).update(float(val.item()))
        if step + 1 == num_iters or (logging_interval > 0 and (step+1)%logging_interval==0):
            logger.info(f'[FuSTAL][{curr_epoch:03d}][{step+1}/{num_iters}] '
                        f'loss={meters["cost"].avg:.4f} sparse={meters["sparse"].avg:.4f} '
                        f'pseudo={meters["pseudo"].avg:.4f}')
    return {k:v.avg for k,v in meters.items()}
