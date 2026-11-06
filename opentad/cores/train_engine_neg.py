"""Oracle-negative training loop; existing OpenTAD engines remain unchanged.

Contract: a paired dataset returns normal model kwargs plus `oracle_gt_segments`
(and optionally `oracle_gt_labels`). The detector/head MUST consume these and
implement the oracle negative mask. This engine does not modify loss targets.
"""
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
    raw = model.module if hasattr(model, 'module') else model
    backbone = getattr(raw, 'backbone', None)
    mmaction_model = getattr(backbone, 'model', None)
    preprocessor = getattr(mmaction_model, 'data_preprocessor', None)
    if preprocessor is None:
        return
    for name in ('mean', 'std'):
        tensor = getattr(preprocessor, name, None)
        if torch.is_tensor(tensor) and tensor.device != device:
            setattr(preprocessor, name, tensor.to(device))


def train_one_epoch_neg(
    train_loader, model, optimizer, scheduler, curr_epoch, logger,
    oracle_cfg=None, model_ema=None, clip_grad_l2norm=-1,
    logging_interval=200, scaler=None,
):
    """One forward per paired video batch, with oracle supervision in model loss."""
    raw = model.module if hasattr(model, 'module') else model
    device = next(raw.parameters()).device
    use_amp = scaler is not None
    num_iters = len(train_loader)
    if num_iters == 0:
        raise ValueError('Oracle train_loader is empty')
    if logging_interval <= 0:
        raise ValueError('logging_interval must be positive')
    if oracle_cfg is None or not oracle_cfg.get('enabled', False):
        raise ValueError('Oracle mode must be explicitly enabled in cfg.oracle_negative')
    model.train()
    losses_tracker = {}
    logger.info('[Train-OracleNeg]: Epoch %d started, batches=%d', curr_epoch, num_iters)

    for iter_idx, data_dict in enumerate(train_loader):
        if not isinstance(data_dict, dict):
            raise TypeError('Oracle dataset must return a dict')
        if 'oracle_gt_segments' not in data_dict:
            raise KeyError('Paired Oracle Dataset must provide oracle_gt_segments; '
                           'the existing Sparse Dataset alone is not sufficient.')
        if 'gt_segments' not in data_dict or 'gt_labels' not in data_dict:
            raise KeyError('Paired Oracle Dataset must also return sparse gt_segments/gt_labels')
        data_dict = _move_to_device(data_dict, device)
        _fix_data_preprocessor_device(model, device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp):
            try:
                losses = model(**data_dict, return_loss=True,
                               oracle_cfg=oracle_cfg)
            except TypeError as exc:
                raise TypeError('Detector forward must accept oracle_gt_segments '
                                'and oracle_cfg, and pass them to an Oracle-aware head. '
                                'No oracle loss has been implemented in this engine.') from exc
            if not isinstance(losses, dict) or 'cost' not in losses:
                raise ValueError('Oracle model forward must return a dict containing cost')
            # Prevent silent ordinary sparse training if the model ignores oracle_cfg.
            if 'oracle_applied' not in losses:
                raise RuntimeError('Oracle head must return oracle_applied=True as a '
                                   'diagnostic flag; refusing to train without confirmation')
            flag = losses['oracle_applied']
            if torch.is_tensor(flag):
                flag = bool(flag.detach().all().item())
            if flag is not True:
                raise RuntimeError('Oracle head reports that oracle masking was not applied')
            losses = {k: v for k, v in losses.items() if k != 'oracle_applied'}
            cost = losses['cost']
        if use_amp:
            scaler.scale(cost).backward()
        else:
            cost.backward()
        if clip_grad_l2norm > 0:
            if use_amp:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_l2norm)
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        if model_ema is not None:
            model_ema.update(model)
        log_losses = {k: v.detach() for k, v in losses.items()
                      if torch.is_tensor(v) and v.numel() == 1}
        if dist.is_available() and dist.is_initialized():
            log_losses = reduce_loss(log_losses)
        for key, value in log_losses.items():
            losses_tracker.setdefault(key, AverageMeter()).update(value.item())
        if ((iter_idx != 0 and iter_idx % logging_interval == 0)
                or iter_idx + 1 == num_iters):
            parts = [f'[Train-OracleNeg]: [{curr_epoch:03d}]'
                     f'[{iter_idx:05d}/{num_iters-1:05d}]']
            parts.extend(f'{k}={v.avg:.4f}' for k, v in losses_tracker.items())
            lrs = scheduler.get_last_lr()
            parts.append(f'lr_det={lrs[-1]:.1e}')
            if getattr(getattr(raw, 'backbone', None), 'freeze_backbone', True) is False:
                parts.append(f'lr_backbone={lrs[0]:.1e}')
            parts.append(f'mem={torch.cuda.max_memory_allocated(device)/1024**2:.0f}MB')
            logger.info('  '.join(parts))
