import torch

from ..builder import DETECTORS
from .actionformer import ActionFormer

from ..semi_sup.pseudo_aux_losses import (
    compute_pseudo_aux_losses,
)


@DETECTORS.register_module()
class ActionFormerSpotAux(ActionFormer):
    """
    ActionFormer + auxiliary pseudo classification/mask consistency losses.

    Original ActionFormer is NOT modified.
    """

    def forward_train(
        self,
        inputs,
        masks,
        metas,
        gt_segments,
        gt_labels,
        use_pseudo_aux=False,
        pseudo_aux_cfg=None,
        **kwargs,
    ):
        losses = dict()

        # =============================================
        # Shared feature extraction
        # =============================================
        if self.with_backbone:
            x = self.backbone(inputs)
        else:
            x = inputs

        x, masks = self.pad_data(
            x,
            masks,
        )

        if self.with_projection:
            x, masks = self.projection(
                x,
                masks,
            )

        if self.with_neck:
            x, masks = self.neck(
                x,
                masks,
            )

        # =============================================
        # 1) Original ActionFormer loss
        # =============================================
        loc_losses = self.rpn_head.forward_train(
            x,
            masks,
            gt_segments=gt_segments,
            gt_labels=gt_labels,
            **kwargs,
        )

        losses.update(
            loc_losses
        )

        # =============================================
        # 2) Auxiliary pseudo losses
        # =============================================
        if (
            use_pseudo_aux
            and pseudo_aux_cfg is not None
        ):
            # -------------------------------------------------
            # 2-1) Differentiable raw predictions
            # -------------------------------------------------
            aux_predictions = self.rpn_head.forward_test(
                x,
                masks,
            )

            # -------------------------------------------------
            # 2-2) Build detached pseudo targets
            # -------------------------------------------------
            pseudo_targets = []

            for segs, labels in zip(
                gt_segments,
                gt_labels,
            ):
                pseudo_targets.append(
                    {
                        "gt_segments": segs.detach(),
                        "gt_labels": labels.detach(),
                    }
                )

            # -------------------------------------------------
            # 2-3) Convert predictions to FP32
            #      Gradient is preserved through .float()
            # -------------------------------------------------
            aux_proposals, aux_scores = aux_predictions

            aux_predictions_fp32 = (
                [
                    proposal.float()
                    for proposal in aux_proposals
                ],
                [
                    score.float()
                    for score in aux_scores
                ],
            )

            # -------------------------------------------------
            # 2-4) Compute auxiliary class + mask losses
            # -------------------------------------------------
            with torch.cuda.amp.autocast(
                enabled=False
            ):
                aux_losses = compute_pseudo_aux_losses(
                    aux_predictions_fp32,
                    pseudo_targets,
                    pseudo_aux_cfg,
                )

            # -------------------------------------------------
            # 2-5) Weights
            # -------------------------------------------------
            cls_weight = float(
                getattr(
                    pseudo_aux_cfg,
                    "class_weight",
                    1.0,
                )
            )

            mask_weight = float(
                getattr(
                    pseudo_aux_cfg,
                    "mask_weight",
                    1.0,
                )
            )

            # -------------------------------------------------
            # 2-6) Add to training loss dict
            # -------------------------------------------------
            losses["aux_cls_loss"] = (
                cls_weight
                * aux_losses["aux_cls_loss"]
            )

            losses["aux_mask_loss"] = (
                mask_weight
                * aux_losses["aux_mask_loss"]
            )

        losses["cost"] = sum(
            value
            for key, value in losses.items()
            if key != "cost"
        )

        return losses