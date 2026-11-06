import os
import time

import numpy as np
from copy import deepcopy
from .base import SlidingWindowDataset, PaddingDataset, filter_same_annotation
from .builder import DATASETS


@DATASETS.register_module()
class EpicKitchensPaddingDataset(PaddingDataset):
    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = int(anno["segment"][0] * self.fps)
            gt_end = int(anno["segment"][1] * self.fps)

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
        ##
        # print(f"[DEBUG][Padding] enter __getitem__, index={index}", flush=True)
        # t0 = time.perf_counter()
        # try:
        #     video_name, video_info, video_anno = self.data_list[index]
        # except Exception as e:
        #     print(f"[DEBUG][Padding] ERROR when reading data_list[{index}]: {e}", flush=True)
        #     raise

        # print(f"[DEBUG][Padding] got meta for index={index}, video_name={video_name}", flush=True)
        ##

        video_name, video_info, video_anno = self.data_list[index]

        if index == 0:
            print(f"[DEBUG][Padding] __getitem__ start, index={index}, video_name={video_name}", flush=True)

        if video_anno != {}:
            video_anno = deepcopy(video_anno)  # avoid modify the original dict
            video_anno["gt_segments"] = video_anno["gt_segments"] - self.offset_frames
            video_anno["gt_segments"] = video_anno["gt_segments"] / self.snippet_stride
        
        ###
        participant = video_name.split("_")[0]
        video_data_path = os.path.join(self.data_path, participant, "videos")
        ###

        ##        
        # exists = os.path.exists(video_data_path)
        # print(
        #     f"[DEBUG][Padding] data_path={video_data_path}, exists={exists}",
        #     flush=True,
        # )

        # t1 = time.perf_counter()
        # print(
        #     f"[DEBUG][Padding] before pipeline, prep_time={t1 - t0:.3f}s",
        #     flush=True,
        # )
        ##

        results = self.pipeline(
            dict(
                video_name=video_name,
                # data_path=self.data_path,
                data_path=video_data_path,
                sample_stride=self.sample_stride,
                snippet_stride=self.snippet_stride,
                fps=self.fps,
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )
        ##
        # t2 = time.perf_counter()
        # print(
        #     f"[DEBUG][Padding] after pipeline, pipeline_time={t2 - t1:.3f}s, total={t2 - t0:.3f}s",
        #     flush=True,
        # )
        ##
        return results


@DATASETS.register_module()
class EpicKitchensSlidingDataset(SlidingWindowDataset):
    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = int(anno["segment"][0] * self.fps)
            gt_end = int(anno["segment"][1] * self.fps)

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
            video_anno = deepcopy(video_anno)  # avoid modify the original dict
            video_anno["gt_segments"] = video_anno["gt_segments"] - window_snippet_centers[0] - self.offset_frames
            video_anno["gt_segments"] = video_anno["gt_segments"] / self.snippet_stride

        ###
        participant = video_name.split("_")[0]
        video_data_path = os.path.join(self.data_path, participant, "videos")
        ###

        results = self.pipeline(
            dict(
                video_name=video_name,
                # data_path=self.data_path,
                data_path=video_data_path,
                window_size=self.window_size,
                # trunc window setting
                feature_start_idx=int(window_snippet_centers[0] / self.snippet_stride),
                feature_end_idx=int(window_snippet_centers[-1] / self.snippet_stride),
                sample_stride=self.sample_stride,
                # sliding post process setting
                fps=self.fps,
                snippet_stride=self.snippet_stride,
                window_start_frame=window_snippet_centers[0],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                # training setting
                **video_anno,
            )
        )
        return results
