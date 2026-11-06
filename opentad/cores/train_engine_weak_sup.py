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
    model_ema=None,
    clip_grad_l2norm=-1,
    logging_interval=200,
    scaler=None,
    step_scheduler=True,
):
    """
    Weak Stage-3 training (NPL-style dual branch).

    Each optimization step uses:

        L_total = L_supervised + alpha * L_unsupervised

    labeled:
        classification + regression

    pseudo:
        classification + consistency
        no pseudo regression loss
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

        # with torch.cuda.amp.autocast(
        #     dtype=torch.float16,
        #     enabled=use_amp,
        # ):

        #     # ----------------------------------------------
        #     # Supervised branch
        #     # L_s = cls + reg
        #     # ----------------------------------------------

        #     supervised_losses = model(
        #         **labeled_batch,
        #         return_loss=True,
        #         npl_mode="labeled",
        #     )

        #     # ----------------------------------------------
        #     # Pseudo branch
        #     # L_u = cls + consistency
        #     # ----------------------------------------------

        #     pseudo_losses = model(
        #         **pseudo_batch,
        #         return_loss=True,
        #         npl_mode="pseudo",
        #     )

        #     supervised_cost = supervised_losses["cost"]
        #     pseudo_cost = pseudo_losses["cost"]

        #     total_cost = (
        #         supervised_cost
        #         + alpha * pseudo_cost
        #     )

        # # ====================================================
        # # Backward
        # # ====================================================

        # if use_amp:
        #     scaler.scale(total_cost).backward()
        # else:
        #     total_cost.backward()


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
        # Pseudo branch
        # ====================================================

        with torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        ):
            pseudo_losses = model(
                **pseudo_batch,
                return_loss=True,
                npl_mode="pseudo",
                npl_cfg=npl_cfg,
            )

            pseudo_cost = pseudo_losses["cost"]

            weighted_pseudo_cost = (
                float(alpha)
                * pseudo_cost
            )

        if not torch.isfinite(weighted_pseudo_cost).all():
            raise FloatingPointError("Non-finite pseudo loss")

        if use_amp:
            scaler.scale(
                weighted_pseudo_cost
            ).backward()
        else:
            weighted_pseudo_cost.backward()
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

        if step_scheduler:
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
                "unsup_cons={:.4f}"
            ).format(
                losses_tracker["cost"].avg,
                losses_tracker["loss_sup"].avg,
                losses_tracker["loss_unsup"].avg,
                losses_tracker["sup_cls_loss"].avg,
                losses_tracker["sup_reg_loss"].avg,
                losses_tracker["unsup_cls_loss"].avg,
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
