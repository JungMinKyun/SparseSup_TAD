import os
import traceback

import numpy as np
from copy import deepcopy
from .base import ResizeDataset, PaddingDataset, SlidingWindowDataset, filter_same_annotation
from .builder import DATASETS


@DATASETS.register_module()
class AnetResizeDataset(ResizeDataset):
    def get_gt(self, video_info, thresh=0.01):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = float(anno["segment"][0])
            gt_end = float(anno["segment"][1])
            gt_scale = (gt_end - gt_start) / float(video_info["duration"])

            if (not self.filter_gt) or (gt_scale > thresh):
                gt_segment.append([gt_start, gt_end])
                if self.class_agnostic:
                    gt_label.append(0)
                else:
                    gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:  # have no valid gt
            return None
        else:
            annotation = dict(
                gt_segments=np.array(gt_segment, dtype=np.float32),
                gt_labels=np.array(gt_label, dtype=np.int32),
            )
            return filter_same_annotation(annotation)

    # def __getitem__(self, index):
    #     video_name, video_info, video_anno = self.data_list[index]

    #     if video_anno != {}:
    #         video_anno = deepcopy(video_anno)  # avoid modify the original dict

    #     results = self.pipeline(
    #         dict(
    #             video_name=video_name,
    #             data_path=self.data_path,
    #             resize_length=self.resize_length,
    #             sample_stride=self.sample_stride,
    #             # resize post process setting
    #             fps=-1,
    #             duration=float(video_info["duration"]),
    #             **video_anno,
    #         )
    #     )
    #     return results
    def __getitem__(self, index):
        """
        Debug-friendly __getitem__:
        - If decode/pipeline fails, print video_name (and likely file path),
          then skip to another sample so the job keeps running and you can
          collect all broken videos.
        """
        max_skip_trials = 50  # 너무 작으면 연달아 깨진 샘플에서 바로 죽을 수 있음
        start_index = index

        for trial in range(max_skip_trials):
            video_name, video_info, video_anno = self.data_list[index]

            if video_anno != {}:
                video_anno = deepcopy(video_anno)

            try:
                results = self.pipeline(
                    dict(
                        video_name=video_name,
                        data_path=self.data_path,
                        resize_length=self.resize_length,
                        sample_stride=self.sample_stride,
                        fps=-1,
                        duration=float(video_info["duration"]),
                        **video_anno,
                    )
                )
                return results

            except Exception as e:
                # 가능한 파일 경로 후보(정확한 naming 규칙은 프로젝트에 따라 다를 수 있어서 후보로만 출력)
                mp4_guess_1 = os.path.join(self.data_path, f"{video_name}.mp4")
                mp4_guess_2 = os.path.join(self.data_path, f"{video_name}.MP4")

                # base class에서 self.logger는 logger.info 또는 print로 설정됨
                log = getattr(self, "logger", print)

                log(
                    "[DATA ERROR] pipeline failed -> skipping this sample\n"
                    f"  subset={getattr(self, 'subset_name', 'unknown')}\n"
                    f"  index={index} (start_index={start_index}, trial={trial+1}/{max_skip_trials})\n"
                    f"  video_name={video_name}\n"
                    f"  data_path={self.data_path}\n"
                    f"  file_guess_1={mp4_guess_1}\n"
                    f"  file_guess_2={mp4_guess_2}\n"
                    f"  exception={repr(e)}\n"
                    f"  traceback(last)=\n{traceback.format_exc(limit=2)}"
                )

                # 다음 샘플로 넘어가서 계속 진행
                index = (index + 1) % len(self.data_list)

        # 여기까지 왔다는 건 연속으로 너무 많이 실패했다는 의미
        raise RuntimeError(
            f"Too many broken samples in a row (max_skip_trials={max_skip_trials}). "
            f"Start index was {start_index}. Please check your dataset/block_list."
        )


@DATASETS.register_module()
class AnetPaddingDataset(PaddingDataset):
    def get_gt(self, video_info, thresh=0.0):
        # if fps is not set, use the original fps
        fps = self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"])

        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = float(anno["segment"][0] * fps)
            gt_end = float(anno["segment"][1] * fps)

            valid_gt = (
                (gt_end - gt_start > thresh)  # duration > thresh (eg. 0.0)
                and (gt_end - self.offset_frames > 0)  # end > 0
                and (gt_start - self.offset_frames <= float(video_info["duration"]) * fps)  # start < video_length
            )
            if (not self.filter_gt) or valid_gt:
                gt_segment.append([gt_start, gt_end])
                if self.class_agnostic:
                    gt_label.append(0)
                else:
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
        video_name, video_info, video_anno = self.data_list[index]

        if video_anno != {}:
            video_anno = deepcopy(video_anno)  # avoid modify the original dict
            video_anno["gt_segments"] = video_anno["gt_segments"] - self.offset_frames
            video_anno["gt_segments"] = video_anno["gt_segments"] / self.snippet_stride

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                sample_stride=self.sample_stride,
                snippet_stride=self.snippet_stride,
                # if fps is not set, use the original fps
                fps=self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"]),
                duration=float(video_info["duration"]),
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )
        return results


@DATASETS.register_module()
class AnetSlidingDataset(SlidingWindowDataset):
    def get_gt(self, video_info, thresh=0.0):
        # if fps is not set, use the original fps
        fps = self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"])

        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = float(anno["segment"][0] * fps)
            gt_end = float(anno["segment"][1] * fps)

            valid_gt = (
                (gt_end - gt_start > thresh)  # duration > thresh (eg. 0.0)
                and (gt_end - self.offset_frames > 0)  # end > 0
                and (gt_start - self.offset_frames <= float(video_info["duration"]) * fps)  # start < video_length
            )
            if (not self.filter_gt) or valid_gt:
                gt_segment.append([gt_start, gt_end])
                if self.class_agnostic:
                    gt_label.append(0)
                else:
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

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                window_size=self.window_size,
                # trunc window setting
                feature_start_idx=int(window_snippet_centers[0] / self.snippet_stride),
                feature_end_idx=int(window_snippet_centers[-1] / self.snippet_stride),
                sample_stride=self.sample_stride,
                # sliding post process setting
                fps=self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"]),
                snippet_stride=self.snippet_stride,
                window_start_frame=window_snippet_centers[0],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                # training setting
                **video_anno,
            )
        )
        return results
