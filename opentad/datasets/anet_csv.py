import os
import time
import csv
import ast
import numpy as np
from copy import deepcopy

from .base import ResizeDataset, PaddingDataset, SlidingWindowDataset, filter_same_annotation
from .builder import DATASETS


def _to_bool(v):
    return str(v).strip().lower() in ["true", "1", "yes"]


def load_activitynet_from_csv(csv_path, subset=None):
    """Build (video_name, video_info, video_anno) list from CSV."""
    data_list = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            # subset filter (training / validation / testing)
            if subset is not None and row.get("subset", "") != subset:
                continue

            is_exists = _to_bool(row.get("is_exists", "True"))
            is_annos = _to_bool(row.get("is_annos", "True"))
            is_blocked = _to_bool(row.get("is_blocked", "False"))

            # keep only valid rows
            if not (is_exists and is_annos and not is_blocked):
                continue

            video_id = row["video_id"]
            duration = float(row["duration"])
            resolution = row.get("resolution", "")
            subset_name = row.get("subset", "")

            # annotations column: string -> list[dict]
            # e.g. "[{'segment': [0.01, 123.4], 'label': 'Fun sliding down'}]"
            raw_annos = row.get("annotations", "[]")
            if raw_annos == "" or raw_annos == "[]":
                annotations = []
            else:
                parsed = ast.literal_eval(raw_annos)
                annotations = []
                for a in parsed:
                    annotations.append(
                        {
                            "segment": a["segment"],
                            "label": a["label"],
                        }
                    )

            video_info = {
                "duration": duration,
                "subset": subset_name,
                "resolution": resolution,
                "annotations": annotations,
            }

            # optional: if CSV has num_frames column
            if "num_frames" in row and row["num_frames"] not in ["", None]:
                video_info["frame"] = float(row["num_frames"])

            video_anno = {}
            data_list.append((video_id, video_info, video_anno))

    return data_list


@DATASETS.register_module()
class AnetResizeDataset(ResizeDataset):
    def get_dataset(self):
        raw_list = load_activitynet_from_csv(
            csv_path=self.ann_file,
            subset=None,           
        )

        if self.block_list is not None:
            if isinstance(self.block_list, list):
                blocked_videos = self.block_list
            else:
                with open(self.block_list, "r") as f:
                    blocked_videos = [line.rstrip("\n") for line in f]
        else:
            blocked_videos = []

        self.data_list = []
        for video_name, video_info, _ in raw_list:
            if (video_name in blocked_videos) or (video_info["subset"] not in self.subset_name):
                continue

            if self.test_mode:
                video_anno = {}
            else:
                video_anno = self.get_gt(video_info)
                if video_anno is None:
                    continue

            self.data_list.append([video_name, video_info, video_anno])

        assert len(self.data_list) > 0, f"No data found in {self.subset_name} subset."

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

        if len(gt_segment) == 0:
            return None
        else:
            annotation = dict(
                gt_segments=np.array(gt_segment, dtype=np.float32),
                gt_labels=np.array(gt_label, dtype=np.int32),
            )
            return filter_same_annotation(annotation)

    def __getitem__(self, index):
        # #
        # print(f"[DEBUG][Padding] enter __getitem__, index={index}", flush=True)
        # t0 = time.perf_counter()
        # try:
        #     video_name, video_info, video_anno = self.data_list[index]
        # except Exception as e:
        #     print(f"[DEBUG][Padding] ERROR when reading data_list[{index}]: {e}", flush=True)
        #     raise

        # print(f"[DEBUG][Padding] got meta for index={index}, video_name={video_name}", flush=True)
        # #

        video_name, video_info, video_anno = self.data_list[index]

        if video_anno != {}:
            video_anno = deepcopy(video_anno)

        # #        
        # exists = os.path.exists(self.data_path)
        # print(
        #     f"[DEBUG][Padding] data_path={self.data_path}, exists={exists}",
        #     flush=True,
        # )

        # t1 = time.perf_counter()
        # print(
        #     f"[DEBUG][Padding] before pipeline, prep_time={t1 - t0:.3f}s",
        #     flush=True,
        # )
        # #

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
        # #
        # t2 = time.perf_counter()
        # print(
        #     f"[DEBUG][Padding] after pipeline, pipeline_time={t2 - t1:.3f}s, total={t2 - t0:.3f}s",
        #     flush=True,
        # )
        # #

        return results


@DATASETS.register_module()
class AnetPaddingDataset(PaddingDataset):
    def get_dataset(self):
        raw_list = load_activitynet_from_csv(
            csv_path=self.ann_file,
            subset=None,
        )

        if self.block_list is not None:
            if isinstance(self.block_list, list):
                blocked_videos = self.block_list
            else:
                with open(self.block_list, "r") as f:
                    blocked_videos = [line.rstrip("\n") for line in f]
        else:
            blocked_videos = []

        self.data_list = []
        for video_name, video_info, _ in raw_list:
            if (video_name in blocked_videos) or (video_info["subset"] not in self.subset_name):
                continue

            if self.test_mode:
                video_anno = {}
            else:
                video_anno = self.get_gt(video_info)
                if video_anno is None:
                    continue

            self.data_list.append([video_name, video_info, video_anno])

        assert len(self.data_list) > 0, f"No data found in {self.subset_name} subset."

    def get_gt(self, video_info, thresh=0.0):
        # if fps is not set, use original fps
        fps = self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"])

        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = float(anno["segment"][0] * fps)
            gt_end = float(anno["segment"][1] * fps)

            valid_gt = (
                (gt_end - gt_start > thresh)
                and (gt_end - self.offset_frames > 0)
                and (gt_start - self.offset_frames <= float(video_info["duration"]) * fps)
            )
            if (not self.filter_gt) or valid_gt:
                gt_segment.append([gt_start, gt_end])
                if self.class_agnostic:
                    gt_label.append(0)
                else:
                    gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:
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
            video_anno = deepcopy(video_anno)
            video_anno["gt_segments"] = video_anno["gt_segments"] - self.offset_frames
            video_anno["gt_segments"] = video_anno["gt_segments"] / self.snippet_stride

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                sample_stride=self.sample_stride,
                snippet_stride=self.snippet_stride,
                fps=self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"]),
                duration=float(video_info["duration"]),
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )
        return results


@DATASETS.register_module()
class AnetSlidingDataset(SlidingWindowDataset):

    def get_dataset(self):
        raw_list = load_activitynet_from_csv(
            csv_path=self.ann_file,
            subset=None,
        )

        if self.block_list is not None:
            if isinstance(self.block_list, list):
                blocked_videos = self.block_list
            else:
                with open(self.block_list, "r") as f:
                    blocked_videos = [line.rstrip("\n") for line in f]
        else:
            blocked_videos = []

        self.video_list = []
        self.data_list = []

        for video_name, video_info, _ in raw_list:
            if (video_name in blocked_videos) or (video_info["subset"] not in self.subset_name):
                continue

            if self.test_mode:
                video_anno = {}
            else:
                video_anno = self.get_gt(video_info)
                if video_anno is None:
                    continue

            self.video_list.append([video_name, video_info, video_anno])

        assert len(self.data_list) > 0, f"No data found in {self.subset_name} subset."

    def get_gt(self, video_info, thresh=0.0):
        fps = self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"])

        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            gt_start = float(anno["segment"][0] * fps)
            gt_end = float(anno["segment"][1] * fps)

            valid_gt = (
                (gt_end - gt_start > thresh)
                and (gt_end - self.offset_frames > 0)
                and (gt_start - self.offset_frames <= float(video_info["duration"]) * fps)
            )
            if (not self.filter_gt) or valid_gt:
                gt_segment.append([gt_start, gt_end])
                if self.class_agnostic:
                    gt_label.append(0)
                else:
                    gt_label.append(self.class_map.index(anno["label"]))

        if len(gt_segment) == 0:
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
            video_anno["gt_segments"] = video_anno["gt_segments"] - window_snippet_centers[0] - self.offset_frames
            video_anno["gt_segments"] = video_anno["gt_segments"] / self.snippet_stride

        results = self.pipeline(
            dict(
                video_name=video_name,
                data_path=self.data_path,
                window_size=self.window_size,
                feature_start_idx=int(window_snippet_centers[0] / self.snippet_stride),
                feature_end_idx=int(window_snippet_centers[-1] / self.snippet_stride),
                sample_stride=self.sample_stride,
                fps=self.fps if self.fps > 0 else float(video_info["frame"]) / float(video_info["duration"]),
                snippet_stride=self.snippet_stride,
                window_start_frame=window_snippet_centers[0],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
                **video_anno,
            )
        )
        return results
