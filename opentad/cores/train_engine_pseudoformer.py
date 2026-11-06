"""PseudoFormer Stage-3 dual-loader training engine for OpenTAD.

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


def train_one_epoch_pseudoformer(
    labeled_loader, pseudo_loader, model, optimizer, scheduler,
    curr_epoch, logger, alpha=1.0, npl_cfg=None, model_ema=None,
    clip_grad_l2norm=-1, logging_interval=200, scaler=None,
    pf_mode="baseline", pf_warmup_epochs=10, pf_att_weight=0.2,
    pf_att_threshold=0.8, pf_mask_alpha=0.1, pf_mask_beta=0.0,
    pf_max_epoch=20,
):
    """One epoch of combined sparse-GT and pseudo-GT full-regression training.

    Note: pseudo_loader annotations are already merged with observed sparse GT
    by the launcher. A separate per-instance origin mask is needed to apply
    uncertainty exclusively to pseudo segments in full mode.
    """
    if pf_mode not in ("baseline", "full"):
        raise ValueError(f"Invalid pf_mode: {pf_mode}")
    if not len(labeled_loader) or not len(pseudo_loader):
        raise ValueError("Both labeled and pseudo loaders must be nonempty")
    if pf_mode == "full" and not (0 <= pf_att_threshold <= 1):
        raise ValueError("pf_att_threshold must lie in [0,1]")

    raw_model = model.module if hasattr(model, "module") else model
    device = next(raw_model.parameters()).device
    use_amp = scaler is not None and device.type == "cuda"
    # Linear boundary-mask decay begins after warm-up; no mask in baseline mode.
    progress = max(0.0, min(1.0,
        (curr_epoch - pf_warmup_epochs) / max(1, pf_max_epoch - pf_warmup_epochs - 1)))
    pf_kwargs = {} if pf_mode == "baseline" else {
        "pf_enabled": True,
        "pf_epoch": curr_epoch,
        "pf_mask_alpha": float(pf_mask_alpha) * (1.0 - progress),
        "pf_mask_beta": float(pf_mask_beta) * (1.0 - progress),
        "pf_att_weight": float(pf_att_weight),
        "pf_att_threshold": float(pf_att_threshold),
    }
    if pf_mode == "full":
        raise NotImplementedError(
            "PseudoFormer full mode is not implemented in the supplied ActionFormer "
            "Detector/Head. Implement anchor uncertainty masks and snippet attention "
            "loss in the detector before enabling full mode. Use pf_mode=baseline "
            "to verify the existing Stage3 full-regression training path."
        )

    model.train()
    num_iters = max(len(labeled_loader), len(pseudo_loader))
    labeled_iter, pseudo_iter = iter(labeled_loader), iter(pseudo_loader)
    meters = {}
    logger.info(f"[PseudoFormer] epoch={curr_epoch} mode={pf_mode} "
                f"steps={num_iters} alpha={alpha} mask_decay={1.0-progress:.3f}")

    for step in range(num_iters):
        labeled, labeled_iter = _next_batch(labeled_loader, labeled_iter)
        pseudo, pseudo_iter = _next_batch(pseudo_loader, pseudo_iter)
        labeled = _move_to_device(labeled, device)
        pseudo = _move_to_device(pseudo, device)
        _fix_data_preprocessor_device(model, device)
        optimizer.zero_grad()

        # Backward each DDP forward before launching the next one.
        # This follows the original dual-loader engine and avoids multiple
        # unfinished DDP forwards sharing one reducer state.
        def amp_context():
            return (torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp)
                    if device.type == "cuda" else nullcontext())

        with amp_context():
            supervised = model(**labeled, return_loss=True, npl_mode="labeled", **pf_kwargs)
            _assert_losses(supervised, "sparse", full=(pf_mode == "full"))
            supervised_cost = supervised["cost"]
        if use_amp:
            scaler.scale(supervised_cost).backward()
        else:
            supervised_cost.backward()

        with amp_context():
            pseudo_losses = model(**pseudo, return_loss=True, npl_mode="labeled", **pf_kwargs)
            _assert_losses(pseudo_losses, "pseudo", full=(pf_mode == "full"))
            pseudo_cost = float(alpha) * pseudo_losses["cost"]
        if not torch.isfinite(pseudo_cost).all():
            raise FloatingPointError("Weighted pseudo cost is not finite")
        if use_amp:
            scaler.scale(pseudo_cost).backward()
        else:
            pseudo_cost.backward()
        total_loss = supervised_cost.detach() + pseudo_cost.detach()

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

        # Do not update EMA / LR scheduler when an AMP overflow skipped the step.
        if did_step:
            scheduler.step()
            if model_ema is not None:
                model_ema.update(model)

        log = {"cost": total_loss.detach(),
               "loss_sup": supervised["cost"].detach(),
               "loss_unsup": pseudo_losses["cost"].detach()}
        for prefix, losses in (("sup", supervised), ("unsup", pseudo_losses)):
            for key, val in losses.items():
                if key != "cost" and torch.is_tensor(val) and val.numel() == 1:
                    log[f"{prefix}_{key}"] = val.detach()
        if dist.is_available() and dist.is_initialized():
            log = reduce_loss(log)
        for name, value in log.items():
            meters.setdefault(name, AverageMeter()).update(float(value.item()))

        if (step + 1 == num_iters or
            (logging_interval > 0 and step > 0 and step % logging_interval == 0)):
            def avg(key):
                return meters[key].avg if key in meters else float("nan")
            lrs = scheduler.get_last_lr()
            mem = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                   if device.type == "cuda" else 0.0)
            logger.info(
                f"[PseudoFormer][{curr_epoch:03d}][{step+1:05d}/{num_iters:05d}] "
                f"Loss={avg('cost'):.4f} Ls={avg('loss_sup'):.4f} "
                f"Lu={avg('loss_unsup'):.4f} "
                f"sup_cls={avg('sup_cls_loss'):.4f} sup_reg={avg('sup_reg_loss'):.4f} "
                f"unsup_cls={avg('unsup_cls_loss'):.4f} "
                f"unsup_reg={avg('unsup_reg_loss'):.4f} "
                f"lr={lrs[-1]:.2e} mem={mem:.0f}MB"
            )
    return {key: meter.avg for key, meter in meters.items()}


# Optional compatibility alias for scripts that import the original function name.
train_one_epoch_weak_sup = train_one_epoch_pseudoformer
