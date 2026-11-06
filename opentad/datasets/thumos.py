import os
import time
import json

import numpy as np
from copy import deepcopy
from .base import SlidingWindowDataset, PaddingDataset, filter_same_annotation
from .builder import DATASETS


@DATASETS.register_module()
class ThumosSlidingDataset(SlidingWindowDataset):
    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            if anno["label"] == "Ambiguous":
                continue
            gt_start = int(anno["segment"][0] / video_info["duration"] * video_info["frame"])
            gt_end = int(anno["segment"][1] / video_info["duration"] * video_info["frame"])

            if (not self.filter_gt) or (gt_end - gt_start > thresh):
                gt_segment.append([gt_start, gt_end])
                gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:  # have no valid gt
            return None
        else:
            annotation = dict(
                gt_segments=np.array(gt_segment, dtype=np.float32),
                gt_labels=np.array(gt_label, dtype=np.int32),
            )
            return filter_same_annotation(annotation)

    def __getitem__(self, index):
        video_name, video_info, video_anno, window_snippet_centers = self.data_list[index]

        if video_anno != {}:
            video_anno = deepcopy(video_anno)
            video_anno["gt_segments"] = (
                video_anno["gt_segments"]
                - window_snippet_centers[0]
                - self.offset_frames
            )
            video_anno["gt_segments"] = (
                video_anno["gt_segments"] / self.snippet_stride
            )

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                window_size=self.window_size,
                feature_start_idx=int(
                    window_snippet_centers[0] / self.snippet_stride
                ),
                feature_end_idx=int(
                    window_snippet_centers[-1] / self.snippet_stride
                ),
                sample_stride=self.sample_stride,
                fps=video_info["frame"] / video_info["duration"],
                snippet_stride=self.snippet_stride,
                window_start_frame=window_snippet_centers[0],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )

        return results


@DATASETS.register_module()
class ThumosPaddingDataset(PaddingDataset):
    
    def __init__(self, *args, oracle_ann_file=None, **kwargs):
        self.oracle_ann_file = oracle_ann_file
        self.oracle_database = None

        if oracle_ann_file is not None:
            with open(oracle_ann_file, "r") as f:
                self.oracle_database = json.load(f)["database"]

        super().__init__(*args, **kwargs)
    
    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            if anno["label"] == "Ambiguous":
                continue
            gt_start = int(anno["segment"][0] / video_info["duration"] * video_info["frame"])
            gt_end = int(anno["segment"][1] / video_info["duration"] * video_info["frame"])

            if (not self.filter_gt) or (gt_end - gt_start > thresh):
                gt_segment.append([gt_start, gt_end])
                gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:  # have no valid gt
            return None
        else:
            annotation = dict(
                gt_segments=np.array(gt_segment, dtype=np.float32),
                gt_labels=np.array(gt_label, dtype=np.int32),
            )
            return filter_same_annotation(annotation)

    def get_oracle_gt(self, video_name):
        if self.oracle_database is None:
            return None

        if video_name not in self.oracle_database:
            raise KeyError(
                f"Video '{video_name}' missing from oracle annotations."
            )

        video_info = self.oracle_database[video_name]
        oracle_segments = []

        for anno in video_info["annotations"]:
            # Include all temporal regions that should not be
            # treated as confirmed background, including Ambiguous.
            start = int(
                anno["segment"][0]
                / video_info["duration"]
                * video_info["frame"]
            )
            end = int(
                anno["segment"][1]
                / video_info["duration"]
                * video_info["frame"]
            )

            if end > start:
                oracle_segments.append([start, end])

        oracle_segments = np.asarray(
            oracle_segments, dtype=np.float32
        ).reshape(-1, 2)

        return oracle_segments

    def __getitem__(self, index):
        video_name, video_info, video_anno = self.data_list[index]

        # ============================================================
        # 1. Sparse GT
        # ============================================================
        video_anno = deepcopy(video_anno)

        if "gt_segments" in video_anno:
            video_anno["gt_segments"] = (
                video_anno["gt_segments"] - self.offset_frames
            ) / self.snippet_stride

        # ============================================================
        # 2. Oracle Full GT
        # ============================================================
        if self.oracle_database is not None:
            oracle_segments = self.get_oracle_gt(video_name)

            oracle_segments = (
                oracle_segments - self.offset_frames
            ) / self.snippet_stride

            video_anno["oracle_gt_segments"] = oracle_segments

        # ============================================================
        # 3. Original Pipeline
        # ============================================================
        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                sample_stride=self.sample_stride,
                snippet_stride=self.snippet_stride,
                fps=video_info["frame"] / video_info["duration"],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )

        return results