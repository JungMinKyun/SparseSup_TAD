import copy
import os
import pickle
import random
import torch
import random
import pandas as pd
import numpy as np

from ..builder import PIPELINES
from torch.nn import functional as F


@PIPELINES.register_module()
class PrepareVideoInfo:
    def __init__(self, format="mp4", modality="RGB", prefix=""):
        self.format = format
        self.modality = modality
        self.prefix = prefix

    def __call__(self, results):
        results["modality"] = self.modality
        results["filename"] = os.path.join(
            results["data_path"],
            self.prefix + results["video_name"] + "." + self.format,
        )
        return results


@PIPELINES.register_module()
class LoadSnippetFrames:
    """Load the snippet frame, the output should follows the format:
    snippet_num x channel x clip_len x height x width
    """

    def __init__(
        self,
        clip_len,
        frame_interval=1,
        method="resize",
        trunc_len=None,
        trunc_thresh=None,
        crop_ratio=None,
    ):
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.method = method  # resize or padding or sliding window
        # todo: support to  change FPS
        # random_trunc settings
        self.trunc_len = trunc_len
        self.trunc_thresh = trunc_thresh
        self.crop_ratio = crop_ratio

    
    def random_trunc(
        self,
        feats,
        trunc_len,
        gt_segments,
        gt_labels,
        offset=0,
        max_num_trials=200,
        return_window=False,
    ):
        feat_len = feats.shape[0]
        num_segs = gt_segments.shape[0]

        if feat_len <= trunc_len:
            if self.crop_ratio is None:
                if return_window:
                    return feats, gt_segments, gt_labels, 0, feat_len
                return feats, gt_segments, gt_labels

            trunc_len = random.randint(
                max(round(self.crop_ratio[0] * feat_len), 1),
                min(round(self.crop_ratio[1] * feat_len), feat_len),
            )

            if feat_len == trunc_len:
                if return_window:
                    return feats, gt_segments, gt_labels, 0, feat_len
                return feats, gt_segments, gt_labels

        # Original GT-aware crop selection
        for _ in range(max_num_trials):
            st = random.randint(0, feat_len - trunc_len)
            ed = st + trunc_len

            window = np.array([st, ed], dtype=np.float32)
            window = np.repeat(window[None, :], num_segs, axis=0)

            left = np.maximum(
                window[:, 0] - offset,
                gt_segments[:, 0],
            )
            right = np.minimum(
                window[:, 1] + offset,
                gt_segments[:, 1],
            )

            inter = np.clip(right - left, a_min=0, a_max=None)
            area_segs = np.abs(gt_segments[:, 1] - gt_segments[:, 0])
            inter_ratio = inter / np.maximum(area_segs, 1e-8)

            seg_idx = inter_ratio >= self.trunc_thresh

            if seg_idx.sum().item() > 0:
                break

        feats = feats[st:ed]

        gt_segments = np.stack(
            (left[seg_idx], right[seg_idx]),
            axis=1,
        )
        gt_segments = gt_segments - st
        gt_labels = gt_labels[seg_idx]

        if return_window:
            return feats, gt_segments, gt_labels, st, ed

        return feats, gt_segments, gt_labels


    def __call__(self, results):
        assert "total_frames" in results.keys(), "should have total_frames as a key"
        total_frames = results["total_frames"]
        fps = results["avg_fps"]

        if self.method == "resize":
            assert "resize_length" in results.keys(), "should have resize_length as a key"
            snippet_num = results["resize_length"]
            snippet_stride = total_frames / snippet_num
            snippet_center = np.arange(
                snippet_stride / 2 - 0.5,
                total_frames + snippet_stride / 2 - 0.5,
                snippet_stride,
            )
            masks = torch.ones(results["resize_length"]).bool()

            # don't forget to resize the ground truth segments
            if "gt_segments" in results.keys():
                # convert gt seconds to feature grid
                results["gt_segments"] = np.clip(results["gt_segments"] / results["duration"], 0.0, 1.0)
                results["gt_segments"] *= results["resize_length"]

        elif self.method == "random_trunc":
            snippet_num = self.trunc_len
            snippet_center = np.arange(0, total_frames, results["snippet_stride"])

            # trunc the snippet_center
            snippet_center, gt_segments, gt_labels = self.random_trunc(
                snippet_center,
                trunc_len=snippet_num,
                gt_segments=results["gt_segments"],
                gt_labels=results["gt_labels"],
            )

            # update the gt_segments
            results["gt_segments"] = gt_segments
            results["gt_labels"] = gt_labels

            # pad the snippet_center
            if len(snippet_center) < snippet_num:
                valid_len = len(snippet_center)
                snippet_center = np.pad(snippet_center, (0, snippet_num - valid_len), mode="edge")
                masks = torch.cat([torch.ones(valid_len), torch.zeros(snippet_num - valid_len)]).bool()
            else:
                masks = torch.ones(snippet_num).bool()

        elif self.method == "sliding_window":
            snippet_num = results["window_size"]
            snippet_center = np.arange(0, total_frames, results["snippet_stride"])

            start_idx = min(results["feature_start_idx"], len(snippet_center))
            end_idx = min((results["feature_end_idx"] + 1), len(snippet_center))

            snippet_center = snippet_center[start_idx:end_idx]

            if len(snippet_center) < snippet_num:
                valid_len = len(snippet_center)
                snippet_center = np.pad(snippet_center, (0, snippet_num - valid_len), mode="edge")
                masks = torch.cat([torch.ones(valid_len), torch.zeros(snippet_num - valid_len)]).bool()
            else:
                masks = torch.ones(snippet_num).bool()
        elif self.method == "padding":
            raise NotImplementedError

        # extend snippet center to a clip
        clip_idxs = np.arange(-(self.clip_len // 2), self.clip_len // 2)
        frame_idxs = snippet_center[:, None] + self.frame_interval * clip_idxs[None, :]  # [snippet_num, clip_len]

        # truncate to [0, total_frames-1], and round to int
        frame_idxs = np.clip(frame_idxs, 0, total_frames - 1).round()

        assert frame_idxs.shape[0] == snippet_num, "snippet center number should be equal to snippet number"
        assert frame_idxs.shape[1] == self.clip_len, "snippet length should be equal to clip length"

        results["frame_inds"] = frame_idxs.astype(int)
        results["num_clips"] = snippet_num
        results["clip_len"] = self.clip_len
        results["masks"] = masks
        return results


@PIPELINES.register_module()
class LoadFrames:
    def __init__(
        self,
        num_clips=1,
        scale_factor=1,
        method="resize",
        trunc_len=None,
        trunc_thresh=None,
        crop_ratio=None,
    ):
        self.num_clips = num_clips
        self.scale_factor = scale_factor  # multiply by the frame number, if backbone has downsampling
        self.method = method  # resize or padding or random_trunc or sliding_window
        # random_trunc settings
        self.trunc_len = trunc_len
        self.trunc_thresh = trunc_thresh
        self.crop_ratio = crop_ratio

    
    def random_trunc(
        self,
        feats,
        trunc_len,
        gt_segments,
        gt_labels,
        offset=0,
        max_num_trials=200,
        return_window=False,
    ):
        feat_len = feats.shape[0]
        num_segs = gt_segments.shape[0]

        if feat_len <= trunc_len:
            if self.crop_ratio is None:
                if return_window:
                    return feats, gt_segments, gt_labels, 0, feat_len
                return feats, gt_segments, gt_labels

            trunc_len = random.randint(
                max(round(self.crop_ratio[0] * feat_len), 1),
                min(round(self.crop_ratio[1] * feat_len), feat_len),
            )

            if feat_len == trunc_len:
                if return_window:
                    return feats, gt_segments, gt_labels, 0, feat_len
                return feats, gt_segments, gt_labels

        # Keep original GT-aware random cropping.
        for _ in range(max_num_trials):
            st = random.randint(0, feat_len - trunc_len)
            ed = st + trunc_len

            window = np.array([st, ed], dtype=np.float32)
            window = np.repeat(window[None, :], num_segs, axis=0)

            left = np.maximum(
                window[:, 0] - offset,
                gt_segments[:, 0],
            )
            right = np.minimum(
                window[:, 1] + offset,
                gt_segments[:, 1],
            )

            inter = np.clip(right - left, a_min=0, a_max=None)
            area_segs = np.abs(
                gt_segments[:, 1] - gt_segments[:, 0]
            )
            inter_ratio = inter / np.maximum(area_segs, 1e-8)

            seg_idx = inter_ratio >= self.trunc_thresh

            if seg_idx.sum().item() > 0:
                break

        feats = feats[st:ed]

        gt_segments = np.stack(
            (left[seg_idx], right[seg_idx]),
            axis=1,
        )
        gt_segments = gt_segments - st
        gt_labels = gt_labels[seg_idx]

        if return_window:
            return feats, gt_segments, gt_labels, st, ed

        return feats, gt_segments, gt_labels


    def random_trunc_unlabeled(
        self,
        feats,
        trunc_len,
        return_window=False,
    ):
        feat_len = feats.shape[0]

        if feat_len <= trunc_len:
            if self.crop_ratio is None:
                if return_window:
                    return feats, 0, feat_len
                return feats

            trunc_len = random.randint(
                max(round(self.crop_ratio[0] * feat_len), 1),
                min(round(self.crop_ratio[1] * feat_len), feat_len),
            )

            if feat_len == trunc_len:
                if return_window:
                    return feats, 0, feat_len
                return feats

        st = random.randint(0, feat_len - trunc_len)
        ed = st + trunc_len

        feats = feats[st:ed]

        if return_window:
            return feats, st, ed

        return feats

    def __call__(self, results):
        assert "total_frames" in results.keys(), "should have total_frames as a key"
        total_frames = results["total_frames"]
        fps = results["avg_fps"]

        if self.method == "resize":
            assert "resize_length" in results.keys(), "should have resize_length as a key"
            frame_num = results["resize_length"] * self.scale_factor
            frame_stride = total_frames / frame_num
            frame_idxs = np.arange(
                frame_stride / 2 - 0.5,
                total_frames + frame_stride / 2 - 0.5,
                frame_stride,
            )
            masks = torch.ones(results["resize_length"]).bool()  # should not multiply by scale_factor

            # don't forget to resize the ground truth segments
            if "gt_segments" in results.keys():
                # convert gt seconds to feature grid
                results["gt_segments"] = np.clip(results["gt_segments"] / results["duration"], 0.0, 1.0)
                results["gt_segments"] *= results["resize_length"]

        elif self.method == "random_trunc":
            assert results["snippet_stride"] >= self.scale_factor, "snippet_stride should be larger than scale_factor"
            assert (
                results["snippet_stride"] % self.scale_factor == 0
            ), "snippet_stride should be divisible by scale_factor"

            frame_num = self.trunc_len * self.scale_factor
            frame_stride = results["snippet_stride"] // self.scale_factor
            frame_idxs = np.arange(0, total_frames, frame_stride)

            # trunc the frame_idxs
            # frame_idxs, gt_segments, gt_labels = self.random_trunc(
            #     frame_idxs,
            #     trunc_len=frame_num,
            #     gt_segments=results["gt_segments"] * self.scale_factor,  # gt segment should be mapped to frame level
            #     gt_labels=results["gt_labels"],
            # )
            # results["gt_segments"] = gt_segments / self.scale_factor  # convert back to original scale
            # results["gt_labels"] = gt_labels
            
            
            # ---------------------------------------------------------
            # Labeled / Unlabeled random truncation
            # ---------------------------------------------------------
            if (
                "gt_segments" in results
                and "gt_labels" in results
                and len(results["gt_segments"]) > 0
            ):
                # Labeled: sparse GT determines crop
                frame_idxs, gt_segments, gt_labels, st, ed = self.random_trunc(
                    frame_idxs,
                    trunc_len=frame_num,
                    gt_segments=results["gt_segments"] * self.scale_factor,
                    gt_labels=results["gt_labels"],
                    return_window=True,
                )

                results["gt_segments"] = (
                    gt_segments / self.scale_factor
                )
                results["gt_labels"] = gt_labels

            else:
                # Unlabeled: random crop without GT constraint
                frame_idxs, st, ed = self.random_trunc_unlabeled(
                    frame_idxs,
                    trunc_len=frame_num,
                    return_window=True,
                )

                results["gt_segments"] = np.zeros(
                    (0, 2), dtype=np.float32
                )
                results["gt_labels"] = np.zeros(
                    (0,), dtype=np.int32
                )


            # ---------------------------------------------------------
            # Oracle Full GT: apply the SAME crop
            # ---------------------------------------------------------
            if "oracle_gt_segments" in results:

                oracle_segments = np.asarray(
                    results["oracle_gt_segments"],
                    dtype=np.float32,
                ).reshape(-1, 2).copy()

                oracle_segments *= self.scale_factor

                # Keep every oracle action intersecting the crop
                oracle_segments[:, 0] = np.maximum(
                    oracle_segments[:, 0], st
                )
                oracle_segments[:, 1] = np.minimum(
                    oracle_segments[:, 1], ed
                )

                valid = (
                    oracle_segments[:, 1] > oracle_segments[:, 0]
                )

                oracle_segments = oracle_segments[valid]

                # Shift into crop-local feature-grid coordinates
                oracle_segments = (
                    oracle_segments - st
                ) / self.scale_factor

                results["oracle_gt_segments"] = oracle_segments.astype(
                    np.float32
                )

            # pad the frame_idxs
            if len(frame_idxs) < frame_num:
                valid_len = len(frame_idxs) // self.scale_factor
                frame_idxs = np.pad(frame_idxs, (0, frame_num - len(frame_idxs)), mode="edge")
                masks = torch.cat([torch.ones(valid_len), torch.zeros(self.trunc_len - valid_len)]).bool()
            else:
                masks = torch.ones(self.trunc_len).bool()

        elif self.method == "sliding_window":
            assert results["snippet_stride"] >= self.scale_factor, "snippet_stride should be larger than scale_factor"
            assert (
                results["snippet_stride"] % self.scale_factor == 0
            ), "snippet_stride should be divisible by scale_factor"

            window_size = results["window_size"]
            frame_num = window_size * self.scale_factor
            frame_stride = results["snippet_stride"] // self.scale_factor
            frame_idxs = np.arange(0, total_frames, frame_stride)

            start_idx = min(results["feature_start_idx"] * self.scale_factor, len(frame_idxs))
            end_idx = min((results["feature_end_idx"] + 1) * self.scale_factor, len(frame_idxs))

            frame_idxs = frame_idxs[start_idx:end_idx]

            if len(frame_idxs) < frame_num:
                valid_len = len(frame_idxs) // self.scale_factor
                frame_idxs = np.pad(frame_idxs, (0, frame_num - len(frame_idxs)), mode="edge")
                masks = torch.cat([torch.ones(valid_len), torch.zeros(window_size - valid_len)]).bool()
            else:
                masks = torch.ones(window_size).bool()

        elif self.method == "padding":
            raise NotImplementedError

        # truncate to [0, total_frames-1], and round to int
        frame_idxs = np.clip(frame_idxs, 0, total_frames - 1).round()

        assert frame_idxs.shape[0] == frame_num, "snippet center number should be equal to snippet number"

        results["frame_inds"] = frame_idxs.astype(int)
        results["num_clips"] = self.num_clips
        results["clip_len"] = frame_num // self.num_clips
        results["masks"] = masks
        return results


@PIPELINES.register_module()
class Interpolate:
    def __init__(self, keys, size=128, mode="linear"):
        self.keys = keys
        self.size = size
        self.mode = mode

    def __call__(self, results):
        for key in self.keys:
            if results[key].shape[2:] != self.size:
                results[key] = F.interpolate(
                    results[key],
                    size=self.size,
                    mode=self.mode,
                    align_corners=False,
                )
        return results
