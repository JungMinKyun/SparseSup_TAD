"""ActionFormer head with independent event conditioning of its two towers."""
import torch
from torch import nn
from torch.nn import functional as F
from ..builder import HEADS
from .actionformer_head import ActionFormerHead
from .event_fusion import EventFusion


@HEADS.register_module()
class ActionFormerEventHead(ActionFormerHead):
    def __init__(self, event_channels, event_target="reg", event_fusion=None, **kwargs):
        super().__init__(**kwargs)
        if event_target not in ("none", "cls", "reg", "both"):
            raise ValueError("event_target must be none, cls, reg or both")
        self.event_target = event_target
        cfg = dict(event_fusion or {})
        self.cls_event = EventFusion(event_channels, self.in_channels, **cfg) if event_target in ("cls", "both") else None
        self.reg_event = EventFusion(event_channels, self.in_channels, **cfg) if event_target in ("reg", "both") else None

    def fuse_branches(self, feat, event, event_mask, mask):
        if event is None:
            return feat, feat
        cls = self.cls_event(feat, event, event_mask, mask) if self.cls_event is not None else feat
        reg = self.reg_event(feat, event, event_mask, mask) if self.reg_event is not None else feat
        return cls, reg

    def forward_train(
        self,
        feat_list,
        mask_list,
        gt_segments,
        gt_labels,
        sample_valid_mask=None,
        update_loss_normalizer=True,
        npl_mode="labeled",
        **kwargs,
    ):

        npl_cfg = kwargs.get("npl_cfg", None)

        event, event_mask = kwargs.pop("event_features", (None, None))
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat, reg_feat = self.fuse_branches(feat, event, event_mask, mask)

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(
                self.cls_head(cls_feat)
            )

            reg_pred.append(
                F.relu(
                    self.scale[l](
                        self.reg_head(reg_feat)
                    )
                )
            )

        points = self.prior_generator(feat_list)

        # ========================================================
        # NPL pseudo / unlabeled branch
        #
        # L_u = L_cls + L_cons
        # NO pseudo regression supervision
        # ========================================================

        if npl_mode == "pseudo":
            return self.losses_npl_pseudo(
                cls_pred=cls_pred,
                reg_pred=reg_pred,
                mask_list=mask_list,
                points=points,
                gt_segments=gt_segments,
                gt_labels=gt_labels,
                npl_cfg=npl_cfg,
            )

        # ========================================================
        # Normal supervised branch
        #
        # L_s = L_cls + L_reg
        # ========================================================

        return self.losses(
            cls_pred,
            reg_pred,
            mask_list,
            points,
            gt_segments,
            gt_labels,
            sample_valid_mask=sample_valid_mask,
            update_loss_normalizer=update_loss_normalizer,
        )

    def forward_test(self, feat_list, mask_list, return_npl_raw=False, **kwargs):
        event, event_mask = kwargs.pop("event_features", (None, None))
        cls_pred = []
        reg_pred = []

        for l, (feat, mask) in enumerate(zip(feat_list, mask_list)):
            cls_feat, reg_feat = self.fuse_branches(feat, event, event_mask, mask)

            for i in range(self.num_convs):
                cls_feat, mask = self.cls_convs[i](cls_feat, mask)
                reg_feat, mask = self.reg_convs[i](reg_feat, mask)

            cls_pred.append(self.cls_head(cls_feat))
            reg_pred.append(F.relu(self.scale[l](self.reg_head(reg_feat))))

        points = self.prior_generator(feat_list)

        # get refined proposals and scores
        proposals, scores = self.get_valid_proposals_scores(points, reg_pred, cls_pred, mask_list)  # list [T,2]

        if not return_npl_raw:
            return proposals, scores

        return {"proposals": proposals,
                "scores": scores,
                "cls_pred": cls_pred,
                "reg_pred": reg_pred,
                "points": points,
                "mask_list": mask_list}
        # return proposals, scores

