import copy
import torch

from opentad.utils.misc import AverageMeter, reduce_loss
from opentad.models.semi_sup.spot_pseudo_generator import generate_pseudo_targets

def _ensure_backbone_preprocessor_device(
    core_model,
    inputs,
):
    """
    When forward_test() is called directly for online pseudo-label
    generation, make sure the MMACTION data-preprocessor statistics
    live on the same device as the current unlabeled input.

    This only affects the SPOT raw-inference path.
    """

    device = inputs.device

    backbone = getattr(
        core_model,
        "backbone",
        None,
    )

    if backbone is None:
        return

    wrapped_model = getattr(
        backbone,
        "model",
        None,
    )

    if wrapped_model is None:
        return

    data_preprocessor = getattr(
        wrapped_model,
        "data_preprocessor",
        None,
    )

    if data_preprocessor is None:
        return

    # MMACTION ActionDataPreprocessor
    for name in ("mean", "std"):

        value = getattr(
            data_preprocessor,
            name,
            None,
        )

        if (
            torch.is_tensor(value)
            and value.device != device
        ):
            setattr(
                data_preprocessor,
                name,
                value.to(
                    device=device,
                    non_blocking=True,
                ),
            )

def _clone_batch(data_dict):
    """
    Shallow-copy only the batch container.

    The image/features tensors are intentionally reused so that pseudo-label
    generation and pseudo-supervised training use exactly the same unlabeled
    sample/window.
    """
    return copy.copy(data_dict)


def _attach_pseudo_targets(data_dict, pseudo_targets, device):
    """
    Attach pseudo gt_segments / gt_labels and a sample_valid_mask.

    pseudo_targets:
        list[dict], one item per local batch sample
        {
            "gt_segments": Tensor [Ni, 2],
            "gt_labels":   Tensor [Ni]
        }

    sample_valid_mask:
        True  -> at least one reliable pseudo segment exists
        False -> ignore this sample entirely in the unsupervised loss
    """
    pseudo_data = _clone_batch(data_dict)

    pseudo_data["gt_segments"] = [
        item["gt_segments"] for item in pseudo_targets
    ]
    pseudo_data["gt_labels"] = [
        item["gt_labels"] for item in pseudo_targets
    ]

    pseudo_data["sample_valid_mask"] = torch.tensor(
        [
            item["gt_segments"].shape[0] > 0
            for item in pseudo_targets
        ],
        dtype=torch.bool,
        device=device,
    )

    return pseudo_data


def _get_core_model(model):
    """Return the underlying detector whether model is DDP-wrapped or not."""
    return model.module if hasattr(model, "module") else model


def train_one_epoch_spot_semi(
    labeled_loader,
    unlabeled_loader,
    model,
    optimizer,
    scheduler,
    epoch,
    logger,
    pseudo_cfg,
    pseudo_aux_cfg=None,
    unsup_weight=1.0,
    model_ema=None,
    clip_grad_l2norm=-1,
    logging_interval=200,
    scaler=None,
):
    """
    One DDP-safe SPOT-style semi-supervised training epoch.

    Per iteration:
        1) labeled batch -> supervised forward -> backward
        2) same current model, eval/no_grad -> raw ActionFormer proposals/scores
        3) threshold + class-aware temporal NMS -> pseudo GT
        4) SAME unlabeled batch + pseudo GT -> unsupervised forward -> backward
        5) one optimizer step

    Important DDP behavior:
        Every rank always executes both supervised and unsupervised DDP forwards.
        Samples with zero surviving pseudo labels are ignored through
        sample_valid_mask instead of being treated as background-only videos.
    """

    logger.info(f"[Train-SPOT]: Epoch {epoch:d} started")

    use_amp = scaler is not None
    core_model = _get_core_model(model)
    device = next(model.parameters()).device

    model.train()

    num_iters = len(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)

    losses_tracker = {}
    pseudo_count_tracker = AverageMeter()
    pseudo_score_tracker = AverageMeter()
    pseudo_valid_ratio_tracker = AverageMeter()

    for iter_idx, labeled_data in enumerate(labeled_loader):

        # ---------------------------------------------------------
        # Get one unlabeled batch.
        # Cycle if the unlabeled loader is shorter.
        # ---------------------------------------------------------

        try:
            unlabeled_data = next(unlabeled_iter)

        except StopIteration:
            unlabeled_iter = iter(unlabeled_loader)
            unlabeled_data = next(unlabeled_iter)

        # =============================================
        # SPOT: move U batch to current GPU
        # =============================================
        unlabeled_data = _clone_batch(
            unlabeled_data
        )

        unlabeled_data["inputs"] = (
            unlabeled_data["inputs"]
            .to(
                device=device,
                non_blocking=True,
            )
        )

        unlabeled_data["masks"] = (
            unlabeled_data["masks"]
            .to(
                device=device,
                non_blocking=True,
            )
        )

        optimizer.zero_grad()

        # ---------------------------------------------------------
        # LR logging
        # ---------------------------------------------------------
        curr_backbone_lr = None
        if hasattr(core_model, "backbone"):
            if getattr(core_model.backbone, "freeze_backbone", False) is False:
                curr_backbone_lr = scheduler.get_last_lr()[0]

        curr_det_lr = scheduler.get_last_lr()[-1]

        # =========================================================
        # 1) SUPERVISED BRANCH
        # =========================================================
        with torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        ):
            losses_sup = model(
                **labeled_data,
                return_loss=True,
            )

        # Backward immediately after this DDP forward.
        if use_amp:
            scaler.scale(losses_sup["cost"]).backward()
        else:
            losses_sup["cost"].backward()

        # =========================================================
        # 2) ONLINE PSEUDO-LABEL GENERATION
        # =========================================================
        #
        # We deliberately call the detector's forward_test directly:
        #
        #   backbone/projection/neck/head
        #       -> rpn_proposals, rpn_scores
        #
        # We STOP before normal test-time post_processing(), so proposals
        # remain in the same temporal coordinate system used by train GT.
        #
        # model.eval()

        # with torch.no_grad():
        #     with torch.cuda.amp.autocast(
        #         dtype=torch.float16,
        #         enabled=use_amp,
        #     ):
        #         raw_predictions = core_model.forward_test(
        #             inputs=unlabeled_data["inputs"],
        #             masks=unlabeled_data["masks"],
        #             metas=unlabeled_data.get("metas", None),
        #         )
        model.eval()

        with torch.no_grad():

            _ensure_backbone_preprocessor_device(
                core_model,
                unlabeled_data["inputs"],
            )

            with torch.cuda.amp.autocast(
                dtype=torch.float16,
                enabled=use_amp,
            ):
                raw_predictions = core_model.forward_test(
                    inputs=unlabeled_data["inputs"],
                    masks=unlabeled_data["masks"],
                    metas=unlabeled_data.get(
                        "metas",
                        None,
                    ),
                )

                rpn_proposals, rpn_scores = raw_predictions

                all_scores = torch.cat(
                    [scores.reshape(-1) for scores in rpn_scores],
                    dim=0,
                )

                if all_scores.numel() > 0:
                    score_max = all_scores.max().item()
                    score_mean = all_scores.mean().item()
                    score_p99 = torch.quantile(
                        all_scores.float(),
                        0.99,
                    ).item()
                    score_p999 = torch.quantile(
                        all_scores.float(),
                        0.999,
                    ).item()
                else:
                    score_max = 0.0
                    score_mean = 0.0
                    score_p99 = 0.0
                    score_p999 = 0.0

                if iter_idx == 0:
                    logger.info(
                        f"[Pseudo score stats] "
                        f"epoch={epoch} "
                        f"max={score_max:.4f} "
                        f"mean={score_mean:.6f} "
                        f"p99={score_p99:.4f} "
                        f"p999={score_p999:.4f}"
                    )


            pseudo_targets, pseudo_stats = generate_pseudo_targets(
                raw_predictions,
                pseudo_cfg,
            )
            
            # =========================================================
            # DEBUG: inspect generated pseudo annotations
            # =========================================================
            if iter_idx == 0:

                logger.info(
                    f"[Pseudo Debug] epoch={epoch} "
                    f"num_samples={len(pseudo_targets)}"
                )

                for sample_idx, target in enumerate(pseudo_targets):

                    segments = (
                        target["gt_segments"]
                        .detach()
                        .cpu()
                    )

                    labels = (
                        target["gt_labels"]
                        .detach()
                        .cpu()
                    )

                    logger.info(
                        f"[Pseudo Debug] "
                        f"sample={sample_idx} "
                        f"num_pseudo={len(labels)}"
                    )

                    for pseudo_idx in range(len(labels)):

                        start = segments[pseudo_idx, 0].item()
                        end = segments[pseudo_idx, 1].item()
                        label = labels[pseudo_idx].item()

                        logger.info(
                            f"    pseudo[{pseudo_idx}] "
                            f"segment=[{start:.2f}, {end:.2f}] "
                            f"class={label}"
                        )

        model.train()

        local_num_pseudo = int(pseudo_stats["num_pseudo"])
        mean_pseudo_score = float(pseudo_stats["mean_score"])

        pseudo_count_tracker.update(local_num_pseudo)
        if local_num_pseudo > 0:
            pseudo_score_tracker.update(mean_pseudo_score)

        # =========================================================
        # 3) BUILD PSEUDO-SUPERVISED BATCH
        # =========================================================
        pseudo_data = _attach_pseudo_targets(
            unlabeled_data,
            pseudo_targets,
            device=device,
        )

        sample_valid_mask = pseudo_data["sample_valid_mask"]
        valid_ratio = sample_valid_mask.float().mean().item()
        pseudo_valid_ratio_tracker.update(valid_ratio)

        # =========================================================
        # 4) UNSUPERVISED BRANCH
        # =========================================================
        #
        # Every rank ALWAYS executes this forward.
        #
        # update_loss_normalizer=False prevents the ActionFormer foreground
        # EMA normalizer from being updated a second time in the same
        # optimization iteration.
        #
        with torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        ):
            losses_unsup = model(
                **pseudo_data,
                return_loss=True,
                update_loss_normalizer=False,

                use_pseudo_aux=True,
                pseudo_aux_cfg=pseudo_aux_cfg,
            )

            weighted_unsup_cost = (
                float(unsup_weight)
                * losses_unsup["cost"]
            )

        if use_amp:
            scaler.scale(weighted_unsup_cost).backward()
        else:
            weighted_unsup_cost.backward()

        # =========================================================
        # 5) OPTIMIZER UPDATE
        # =========================================================
        if clip_grad_l2norm > 0.0:
            if use_amp:
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                clip_grad_l2norm,
            )

        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        scheduler.step()

        if model_ema is not None:
            model_ema.update(model)

        # =========================================================
        # LOGGING
        # =========================================================
        # Reconstruct total loss only for logging. Gradients have already
        # been accumulated through the two separate backward calls.
        total_cost_log = (
            losses_sup["cost"].detach()
            + float(unsup_weight)
            * losses_unsup["cost"].detach()
        )

        log_losses = {
            "cost": total_cost_log,
            "cost_sup": losses_sup["cost"].detach(),
            "cost_unsup": losses_unsup["cost"].detach(),
            "cost_unsup_weighted": weighted_unsup_cost.detach(),
        }

        for key, value in losses_sup.items():
            if key != "cost":
                log_losses[f"sup_{key}"] = value.detach()

        for key, value in losses_unsup.items():
            if key != "cost":
                log_losses[f"unsup_{key}"] = value.detach()

        log_losses = reduce_loss(log_losses)

        for key, value in log_losses.items():
            if key not in losses_tracker:
                losses_tracker[key] = AverageMeter()
            losses_tracker[key].update(value.item())

        # ---------------------------------------------------------
        # Print
        # ---------------------------------------------------------
        if (
            ((iter_idx != 0) and (iter_idx % logging_interval) == 0)
            or ((iter_idx + 1) == num_iters)
        ):
            block1 = (
                "[Train-SPOT]: "
                "[{:03d}][{:05d}/{:05d}]"
            ).format(
                epoch,
                iter_idx,
                num_iters - 1,
            )

            block2 = (
                "Loss={:.4f} "
                "Sup={:.4f} "
                "Unsup={:.4f} "
                "wUnsup={:.4f}"
            ).format(
                losses_tracker["cost"].avg,
                losses_tracker["cost_sup"].avg,
                losses_tracker["cost_unsup"].avg,
                losses_tracker["cost_unsup_weighted"].avg,
            )

            block3 = (
                "pseudo/batch={:.2f} "
                "valid_u={:.3f}"
            ).format(
                pseudo_count_tracker.avg,
                pseudo_valid_ratio_tracker.avg,
            )

            if pseudo_score_tracker.count > 0:
                block3 += (
                    f"  pseudo_score={pseudo_score_tracker.avg:.3f}"
                )

            block4 = f"lr_det={curr_det_lr:.1e}"

            if curr_backbone_lr is not None:
                block4 = (
                    f"lr_backbone={curr_backbone_lr:.1e}  "
                    + block4
                )

            block5 = (
                "mem={:.0f}MB"
            ).format(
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