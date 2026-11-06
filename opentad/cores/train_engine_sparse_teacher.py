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
    sparse_teacher=None,
    teacher_optimizer=None,
    teacher_scheduler=None,
):
    """
    Weak Stage-3 full regression: supervised + pseudo labels.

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
    from collections import Counter
    raw_model.rpn_head.teacher_selection_totals = Counter()
    teacher_mode = getattr(npl_cfg, 'teacher_update', 'supervised')
    if (teacher_mode == 'none') != (sparse_teacher is None):
        raise ValueError('Teacher mode and supplied teacher disagree')
    if sparse_teacher is not None:
        sparse_teacher.train()
    if hasattr(raw_model.rpn_head, 'student_totals'):
        raw_model.rpn_head.student_totals.clear()
    if hasattr(raw_model.rpn_head, 'ignore_totals'):
        raw_model.rpn_head.ignore_totals = {}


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
        if hasattr(raw_model.rpn_head, 'student_totals') and 'gt_is_pseudo' not in pseudo_batch:
            raise ValueError('Student pseudo controls require annotation provenance')

        if hasattr(raw_model.rpn_head, 'set_spread_progress'):
            start_epoch = int(getattr(raw_model.rpn_head, 'stage3_start_epoch', 40))
            progress = curr_epoch - start_epoch + iter_idx / num_iters
            raw_model.rpn_head.set_spread_progress(progress)
            if iter_idx == 0:
                logger.info(f"[Spread schedule] progress={progress:.3f} strength={raw_model.rpn_head.schedule_strength:.4f}")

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

        teacher_mode = getattr(npl_cfg, 'teacher_update', 'supervised')
        if teacher_mode == 'supervised':
            teacher_optimizer.zero_grad(set_to_none=True)
            teacher_loss = sparse_teacher(**labeled_batch, return_loss=True, npl_mode='labeled')['cost']
            if not torch.isfinite(teacher_loss):
                raise FloatingPointError('Non-finite sparse teacher loss')
            teacher_loss.backward()
            if clip_grad_l2norm > 0:
                torch.nn.utils.clip_grad_norm_(sparse_teacher.parameters(), clip_grad_l2norm)
            teacher_optimizer.step()
            teacher_scheduler.step()
        else:
            teacher_loss = next(raw_model.parameters()).new_zeros(())
        if sparse_teacher is not None:
            sparse_teacher.eval()
        teacher_raw_model = sparse_teacher.module if hasattr(sparse_teacher, 'module') else sparse_teacher
        gt_only = getattr(npl_cfg, 'teacher_scope', 'merged') == 'gt_only'
        teacher_batch = labeled_batch if gt_only else pseudo_batch
        progress = (curr_epoch - int(getattr(npl_cfg,'teacher_start_epoch',40)) + iter_idx/num_iters) / max(1,int(getattr(npl_cfg,'teacher_duration',20)))
        initial_weight=float(getattr(npl_cfg,'teacher_initial_weight',raw_model.rpn_head.teacher_loss_weight))
        final_weight=float(getattr(npl_cfg,'teacher_final_weight',initial_weight))
        raw_model.rpn_head.teacher_loss_weight=initial_weight+(final_weight-initial_weight)*min(1.,max(0.,progress))
        if iter_idx==0:
            logger.info(f"[GT teacher] scope={'gt_only' if gt_only else 'merged'} update={teacher_mode} consistency_weight={raw_model.rpn_head.teacher_loss_weight:.6f}")
        teacher_raw = None
        if teacher_raw_model is not None:
            with torch.no_grad():
                teacher_raw = teacher_raw_model.forward_test(
                    teacher_batch['inputs'], teacher_batch['masks'], metas=teacher_batch['metas'], return_npl_raw=True)
        if teacher_mode == 'supervised':
            sparse_teacher.train()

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
                sparse_teacher_raw=teacher_raw if gt_only else None,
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
                sparse_teacher_raw=None if gt_only else teacher_raw,
                return_loss=True,
                # Pseudo annotations are merged with Sparse GT by the launcher.
                # Treat them as standard supervised temporal segments.
                npl_mode="labeled",
            )

            # Fail loudly rather than silently training classification-only.
            if "reg_loss" not in pseudo_losses:
                raise RuntimeError(
                    "Full-regression Stage3 requires reg_loss from npl_mode=labeled; "
                    f"returned keys={list(pseudo_losses)}. Inspect detector/head loss path."
                )

            if iter_idx % 20 == 0:
                logger.info(f"[Sparse teacher] loss={float(teacher_loss.detach()):.5f} {getattr(raw_model.rpn_head, 'teacher_stats', {})}")
                if hasattr(raw_model.rpn_head, 'student_stats'):
                    logger.info(f"[Student proposal] {raw_model.rpn_head.student_stats}")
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

        step_succeeded = True
        if use_amp:
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            step_succeeded = scaler.get_scale() >= previous_scale
        else:
            optimizer.step()

        scheduler.step()
        if teacher_mode == 'ema' and step_succeeded:
            decay = float(getattr(npl_cfg, 'teacher_ema_decay', .999))
            with torch.no_grad():
                for target, source in zip(teacher_raw_model.parameters(), raw_model.parameters()):
                    if source.requires_grad:
                        target.mul_(decay).add_(source.detach(), alpha=1.-decay)
                    else:
                        target.copy_(source.detach())
                for target, source in zip(teacher_raw_model.buffers(), raw_model.buffers()):
                    if target.is_floating_point():
                        target.mul_(decay).add_(source.detach(), alpha=1.-decay)
                    else:
                        target.copy_(source.detach())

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
                "unsup_reg={:.4f}"
            ).format(
                losses_tracker["cost"].avg,
                losses_tracker["loss_sup"].avg,
                losses_tracker["loss_unsup"].avg,
                losses_tracker["sup_cls_loss"].avg,
                losses_tracker["sup_reg_loss"].avg,
                losses_tracker["unsup_cls_loss"].avg,
                losses_tracker["unsup_reg_loss"].avg,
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
    if hasattr(raw_model.rpn_head, 'ignore_totals'):
        keys=['pseudo_total','pseudo_measurable','pseudo_excluded','positive_original','positive_ignored']
        counts=torch.tensor([raw_model.rpn_head.ignore_totals.get(k,0) for k in keys],device=model_device,dtype=torch.float64)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts)
        totals=dict(zip(keys,counts.tolist()))
        totals['measurable_fraction']=totals['pseudo_measurable']/max(totals['pseudo_total'],1)
        totals['excluded_fraction']=totals['pseudo_excluded']/max(totals['pseudo_total'],1)
        totals['ignored_positive_fraction']=totals['positive_ignored']/max(totals['positive_original'],1)
        logger.info(f"[Hard ignore epoch {curr_epoch}] {totals}")

    if hasattr(raw_model.rpn_head, 'student_totals'):
        import json
        keys = raw_model.rpn_head.STAT_KEYS
        counts = torch.tensor([raw_model.rpn_head.student_totals.get(k, 0) for k in keys],
                              device=model_device, dtype=torch.float64)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        totals = dict(zip(keys, counts.tolist()))
        totals['measurable_fraction'] = totals['pseudo_measurable'] / max(totals['pseudo_total'], 1)
        totals['reg_off_fraction'] = totals['reg_off_points'] / max(totals['pseudo_positive_points'], 1)
        totals['level_application_fraction'] = totals['level_instances'] / max(totals['dispersed_instances'], 1)
        totals['mean_pair_agreement'] = totals['consensus_pair_fraction_sum'] / max(totals['pseudo_measurable'], 1)
        logger.info(f"[Student proposal epoch {curr_epoch}] {json.dumps(totals, sort_keys=True)}")

    keys=['total_instances','eligible_instances','no_high_confidence_guidance','original','fallback',
          'restricted','intra','cross','spread_rejected','cross_rejected','insufficient',
          'no_guidance_after_selection','applied_intra','applied_cross']
    counts=torch.tensor([raw_model.rpn_head.teacher_selection_totals.get(k,0) for k in keys],device=model_device,dtype=torch.float64)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(counts)
    totals=dict(zip(keys,counts.tolist()))
    totals['intra_application_rate']=totals['applied_intra']/max(totals['total_instances'],1)
    logger.info(f"[Teacher selection epoch {curr_epoch}] {totals}")
