import torch
import torch.distributed as dist

from opentad.utils.misc import AverageMeter, reduce_loss

def _move_to_device(data, device):
    """
    Recursively move all tensors in a nested structure
    to the target device.

    Non-tensor objects such as strings, ints, metadata
    are left unchanged.
    """
    if torch.is_tensor(data):
        return data.to(
            device,
            non_blocking=True,
        )

    if isinstance(data, dict):
        return {
            key: _move_to_device(value, device)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [
            _move_to_device(value, device)
            for value in data
        ]

    if isinstance(data, tuple):
        return tuple(
            _move_to_device(value, device)
            for value in data
        )

    return data

def _fix_data_preprocessor_device(model, device):
    raw_model = (
        model.module
        if hasattr(model, "module")
        else model
    )

    if not hasattr(raw_model, "backbone"):
        return

    backbone = raw_model.backbone

    if not hasattr(backbone, "model"):
        return

    mmaction_model = backbone.model

    if not hasattr(
        mmaction_model,
        "data_preprocessor",
    ):
        return

    data_preprocessor = (
        mmaction_model.data_preprocessor
    )

    if (
        hasattr(data_preprocessor, "mean")
        and data_preprocessor.mean is not None
    ):
        if data_preprocessor.mean.device != device:
            data_preprocessor.mean = (
                data_preprocessor.mean.to(device)
            )

    if (
        hasattr(data_preprocessor, "std")
        and data_preprocessor.std is not None
    ):
        if data_preprocessor.std.device != device:
            data_preprocessor.std = (
                data_preprocessor.std.to(device)
            )


def _next_batch(loader, iterator):
    """
    Get next batch.
    If the loader is exhausted, create a fresh iterator.
    """
    try:
        batch = next(iterator)
    except StopIteration:
        iterator = iter(loader)
        batch = next(iterator)

    return batch, iterator


def train_one_epoch_weak_sup(
    labeled_loader,
    pseudo_loader,
    model,
    optimizer,
    scheduler,
    curr_epoch,
    logger,
    alpha=1.0,
    npl_cfg=None,
    pseudo_pos_reg=False,
    negative_reg=False,
    model_ema=None,
    clip_grad_l2norm=-1,
    logging_interval=200,
    scaler=None,
):
    """
    Stage3 ablation: labeled hard targets + pseudo NPL consistency and selectable regression.

    Each optimization step uses:

        L_total = L_supervised + alpha * L_unsupervised

    labeled:
        classification + regression

    pseudo:
        classification + regression (no NPL consistency)
    """
    raw_model = model.module if hasattr(model, "module") else model
    model_device = next(raw_model.parameters()).device

    logger.info(
        f"[Train-Weak]: Epoch {curr_epoch:d} started"
    )

    logger.info(
        f"[Train-Weak]: "
        f"labeled_batches={len(labeled_loader)}, "
        f"pseudo_batches={len(pseudo_loader)}, "
        f"alpha={alpha}"
    )

    losses_tracker = {}

    if len(labeled_loader) == 0 or len(pseudo_loader) == 0:
        raise ValueError("Both labeled and pseudo loaders must contain at least one batch")

    num_iters = max(
        len(labeled_loader),
        len(pseudo_loader),
    )

    use_amp = scaler is not None

    model.train()

    labeled_iter = iter(labeled_loader)
    pseudo_iter = iter(pseudo_loader)

    for iter_idx in range(num_iters):

        labeled_batch, labeled_iter = _next_batch(
            labeled_loader,
            labeled_iter,
        )

        pseudo_batch, pseudo_iter = _next_batch(
            pseudo_loader,
            pseudo_iter,
        )

        # ====================================================
        # Move Stage-3 batches to the actual model device
        # ====================================================
        labeled_batch = _move_to_device(
            labeled_batch,
            model_device,
        )

        pseudo_batch = _move_to_device(
            pseudo_batch,
            model_device,
        )

        # Keep mmaction normalization tensors on the same GPU.
        _fix_data_preprocessor_device(
            model,
            model_device,
        )

        if iter_idx == 0:
            data_preprocessor = raw_model.backbone.model.data_preprocessor
            logger.info(
                "[Weak device check] "
                f"model={model_device}, "
                f"labeled_input={labeled_batch['inputs'].device}, "
                f"pseudo_input={pseudo_batch['inputs'].device}, "
                f"mean={data_preprocessor.mean.device}, "
                f"std={data_preprocessor.std.device}"
            )

        optimizer.zero_grad()

        # ====================================================
        # Current learning rate
        # ====================================================

        curr_backbone_lr = None

        if hasattr(raw_model, "backbone"):
            if raw_model.backbone.freeze_backbone is False:
                curr_backbone_lr = scheduler.get_last_lr()[0]

        curr_det_lr = scheduler.get_last_lr()[-1]

        # ====================================================
        # Forward
        # ====================================================

        # ====================================================
        # Supervised branch
        # ====================================================

        with torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        ):
            supervised_losses = model(
                **labeled_batch,
                return_loss=True,
                npl_mode="labeled",
            )

            supervised_cost = supervised_losses["cost"]

        if not torch.isfinite(supervised_cost).all():
            raise FloatingPointError("Non-finite supervised loss")

        if use_amp:
            scaler.scale(supervised_cost).backward()
        else:
            supervised_cost.backward()


        # ====================================================
        # Pseudo branch: NPL cls+cons. Optional hard regression
        # is obtained from a separate labeled-mode forward.
        # ====================================================
        with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp):
            pseudo_cons_losses = model(
                **pseudo_batch, return_loss=True,
                npl_mode="pseudo", npl_cfg=npl_cfg,
            )
            if 'cls_loss' not in pseudo_cons_losses or 'cons_loss' not in pseudo_cons_losses:
                raise RuntimeError(
                    'NPL pseudo forward must expose cls_loss and cons_loss; '
                    f'got {list(pseudo_cons_losses)}. Check ActionFormerHead npl_mode.'
                )
            unexpected = {'reg_loss', 'neg_reg_loss'} & set(pseudo_cons_losses)
            if unexpected:
                raise RuntimeError('Pseudo NPL mode already includes regression: '
                                   f'{unexpected}; revise engine to avoid double counting')
            pseudo_reg = torch.zeros_like(pseudo_cons_losses['cost'].detach())
            pseudo_extra_losses = {}
            # Backward now, before a second DDP forward of the same model.
            # This avoids multiple outstanding forwards on DDP's reducer.
            weighted_cons_cost = float(alpha) * pseudo_cons_losses['cost']
            if not torch.isfinite(weighted_cons_cost).all():
                raise FloatingPointError('Non-finite NPL consistency branch')
            if use_amp:
                scaler.scale(weighted_cons_cost).backward()
            else:
                weighted_cons_cost.backward()
            if pseudo_pos_reg or negative_reg:
                # For CONS + NEG without POS, temporarily disable the
                # head's positive reg weight *only* for this pseudo forward.
                # Sparse-supervised branch retains its regular positive reg.
                if not hasattr(raw_model, 'rpn_head'):
                    raise RuntimeError('Cannot locate raw_model.rpn_head')
                head = raw_model.rpn_head
                if not hasattr(head, 'pos_reg_weight'):
                    if not pseudo_pos_reg:
                        raise RuntimeError(
                            'Cannot disable pseudo positive regression safely: '
                            'head.pos_reg_weight attribute unavailable. '
                            'Supply the ActionFormer head implementation.'
                        )
                original_pos_w = getattr(head, 'pos_reg_weight', None)
                try:
                    if not pseudo_pos_reg:
                        head.pos_reg_weight = 0.0
                    pseudo_hard_losses = model(
                        **pseudo_batch, return_loss=True, npl_mode='labeled')
                finally:
                    if not pseudo_pos_reg:
                        head.pos_reg_weight = original_pos_w
                if 'reg_loss' not in pseudo_hard_losses:
                    raise RuntimeError('Labeled pseudo forward lacks reg_loss: '
                                       f'{list(pseudo_hard_losses)}')
                if 'cons_loss' in pseudo_hard_losses:
                    raise RuntimeError('Unexpected cons_loss in labeled hard forward')
                if 'cls_loss' not in pseudo_hard_losses:
                    raise RuntimeError('Hard forward must expose cls_loss for safe decomposition')
                # Exact hard regression contribution is cost minus classification.
                # This avoids accidentally double-counting neg_reg_loss when
                # a head reports it both in reg_loss and as a diagnostic key.
                pseudo_reg = pseudo_hard_losses['cost'] - pseudo_hard_losses['cls_loss']
                if 'neg_reg_loss' in pseudo_hard_losses and not negative_reg:
                    raise RuntimeError('Head emitted neg_reg_loss despite disabled setting')
                if not torch.isfinite(pseudo_reg).all():
                    raise FloatingPointError('Non-finite pseudo hard regression branch')
                if use_amp:
                    scaler.scale(float(alpha) * pseudo_reg).backward()
                else:
                    (float(alpha) * pseudo_reg).backward()
                pseudo_extra_losses = {
                    'hard_reg_loss': pseudo_hard_losses['reg_loss'],
                }
                if 'neg_reg_loss' in pseudo_hard_losses:
                    pseudo_extra_losses['neg_reg_loss'] = pseudo_hard_losses['neg_reg_loss']

            pseudo_cost = pseudo_cons_losses['cost'] + pseudo_reg
            weighted_pseudo_cost = float(alpha) * pseudo_cost

        pseudo_losses = {
            'cost': pseudo_cost,
            'cls_loss': pseudo_cons_losses['cls_loss'],
            'cons_loss': pseudo_cons_losses['cons_loss'],
            'reg_loss': pseudo_reg,
        }
        for key, value in pseudo_extra_losses.items():
            pseudo_losses[key] = value
        if iter_idx == 0:
            logger.info('ABLATION forward pseudo_pos_reg=%s negative_reg=%s; '
                        'NPL keys=%s hard keys=%s, costs NPL=%.6f extra_reg=%.6f',
                        pseudo_pos_reg, negative_reg,
                        list(pseudo_cons_losses),
                        list(pseudo_extra_losses),
                        pseudo_cons_losses['cost'].detach().item(),
                        pseudo_reg.detach().item())
        # ====================================================
        # Gradient clipping
        # ====================================================

        if clip_grad_l2norm > 0.0:

            if use_amp:
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                clip_grad_l2norm,
            )

        # ====================================================
        # Optimizer
        # ====================================================

        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        scheduler.step()

        # ====================================================
        # EMA
        # ====================================================

        if model_ema is not None:
            model_ema.update(model)

        # ====================================================
        # Logging
        # ====================================================

        # Make a separate log dictionary.
        total_cost_log = (
            supervised_cost.detach()
            + float(alpha) * pseudo_cost.detach()
        )

        log_losses = {
            "cost": total_cost_log,
            "loss_sup": supervised_cost.detach(),
            "loss_unsup": pseudo_cost.detach(),
        }

        for key, value in supervised_losses.items():
            if key == "cost":
                continue

            log_losses[f"sup_{key}"] = value.detach()

        for key, value in pseudo_losses.items():
            if key == "cost":
                continue

            log_losses[f"unsup_{key}"] = value.detach()

        if dist.is_available() and dist.is_initialized():
            log_losses = reduce_loss(log_losses)

        for key, value in log_losses.items():

            if key not in losses_tracker:
                losses_tracker[key] = AverageMeter()

            losses_tracker[key].update(
                value.item()
            )

        # ====================================================
        # Print
        # ====================================================

        if (
            (
                iter_idx != 0
                and iter_idx % logging_interval == 0
            )
            or
            (
                iter_idx + 1 == num_iters
            )
        ):

            block1 = (
                "[Train-Weak]: "
                "[{:03d}]"
                "[{:05d}/{:05d}]"
            ).format(
                curr_epoch,
                iter_idx,
                num_iters - 1,
            )

            block2 = (
                "Loss={:.4f}  "
                "Ls={:.4f}  "
                "Lu={:.4f}  "
                "sup_cls={:.4f}  "
                "sup_reg={:.4f}  "
                "unsup_cls={:.4f}  "
                "unsup_reg={:.4f}  "
                "unsup_cons={:.4f}"
            ).format(
                losses_tracker["cost"].avg,
                losses_tracker["loss_sup"].avg,
                losses_tracker["loss_unsup"].avg,
                losses_tracker["sup_cls_loss"].avg,
                losses_tracker["sup_reg_loss"].avg,
                losses_tracker["unsup_cls_loss"].avg,
                losses_tracker["unsup_reg_loss"].avg,
                losses_tracker["unsup_cons_loss"].avg,
            )

            block3 = (
                "Ls={:.4f} Lu={:.4f}"
            ).format(
                losses_tracker["loss_sup"].avg,
                losses_tracker["loss_unsup"].avg,
            )

            block4 = "lr_det={:.1e}".format(
                curr_det_lr
            )

            if curr_backbone_lr is not None:
                block4 = (
                    "lr_backbone={:.1e}".format(
                        curr_backbone_lr
                    )
                    + "  "
                    + block4
                )

            block5 = "mem={:.0f}MB".format(
                torch.cuda.max_memory_allocated()
                / 1024.0
                / 1024.0
            )

            logger.info(
                "  ".join(
                    [
                        block1,
                        block2,
                        block3,
                        block4,
                        block5,
                    ]
                )
            )