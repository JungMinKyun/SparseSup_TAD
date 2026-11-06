import os
import csv
import time
import ast
import numpy as np
from copy import deepcopy

from .base import SlidingWindowDataset, PaddingDataset, filter_same_annotation
from .builder import DATASETS


def _to_bool(v):
    return str(v).strip().lower() in ["true", "1", "yes"]


def load_thumos_from_csv(csv_path, subset_name=None, block_list=None):
    """Load THUMOS meta info from CSV (filtered by subset and flags)."""
    videos = {}

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if subset_name is not None and row.get("subset", "") != subset_name:
                continue

            # optional block_list (video ids to skip)
            vid = row["video_id"]
            if block_list is not None and vid in block_list:
                continue

            is_exists = _to_bool(row.get("is_exists", "True"))
            is_annos = _to_bool(row.get("is_annos", "True"))
            # is_blocked may not exist in THUMOS CSV, default False
            is_blocked = _to_bool(row.get("is_blocked", "False"))

            # keep only valid videos
            if not (is_exists and is_annos and not is_blocked):
                continue

            duration = float(row["duration"])
            frame = int(row["frame"])

            raw_annos = row.get("annotations", "[]")
            if raw_annos and raw_annos != "[]":
                parsed = ast.literal_eval(raw_annos)
                annotations = [
                    {"segment": a["segment"], "label": a["label"]}
                    for a in parsed
                ]
            else:
                annotations = []

            videos[vid] = dict(
                duration=duration,
                frame=frame,
                subset=row.get("subset", ""),
                annotations=annotations,
            )

    return videos


@DATASETS.register_module()
class ThumosPaddingDataset(PaddingDataset):
    def __init__(self,
                 ann_file,
                 subset_name,
                 block_list,
                 class_map,
                 data_path,
                 pipeline,
                 **kwargs):
        # pass real ann_file to parent; parent will call our get_dataset()
        super().__init__(
            ann_file=ann_file,
            subset_name=subset_name,
            block_list=block_list,
            class_map=class_map,
            data_path=data_path,
            pipeline=pipeline,
            **kwargs,
        )

    def get_dataset(self):
        """Build self.data_list from CSV."""
        videos = load_thumos_from_csv(
            self.ann_file,
            subset_name=self.subset_name,
            block_list=self.block_list,
        )

        self.data_list = []
        for vid, info in videos.items():
            video_anno = self.get_gt(info)
            if video_anno is None:
                video_anno = {}
            self.data_list.append((vid, info, video_anno))

    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            if anno["label"] == "Ambiguous":
                continue
            gt_start = int(
                anno["segment"][0]
                / video_info["duration"]
                * video_info["frame"]
            )
            gt_end = int(
                anno["segment"][1]
                / video_info["duration"]
                * video_info["frame"]
            )

            if (not self.filter_gt) or (gt_end - gt_start > thresh):
                gt_segment.append([gt_start, gt_end])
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
            video_anno["gt_segments"] = (
                video_anno["gt_segments"] - self.offset_frames
            )
            video_anno["gt_segments"] = (
                video_anno["gt_segments"] / self.snippet_stride
            )
        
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
                sample_stride=self.sample_stride,
                snippet_stride=self.snippet_stride,
                fps=video_info["frame"] / video_info["duration"],
                duration=video_info["duration"],
                offset_frames=self.offset_frames,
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
class ThumosSlidingDataset(SlidingWindowDataset):
    def __init__(self,
                 ann_file,
                 subset_name,
                 block_list,
                 class_map,
                 data_path,
                 pipeline,
                 **kwargs):
        # parent will call our get_dataset()
        super().__init__(
            ann_file=ann_file,
            subset_name=subset_name,
            block_list=block_list,
            class_map=class_map,
            data_path=data_path,
            pipeline=pipeline,
            **kwargs,
        )

    def get_dataset(self):
        """Build self.data_list with sliding windows from CSV."""
        videos = load_thumos_from_csv(
            self.ann_file,
            subset_name=self.subset_name,
            block_list=self.block_list,
        )

        # per-video gt in frame indices
        video_annos = {}
        for vid, info in videos.items():
            gt = self.get_gt(info)
            if gt is None:
                video_annos[vid] = {}
            else:
                video_annos[vid] = gt

        self.data_list = []
        for vid, info in videos.items():
            num_frames = int(info["frame"])
            window_size = self.window_size
            overlap = getattr(self, "window_overlap_ratio", 0.0)
            snippet_stride = getattr(self, "snippet_stride", 1)

            step = int(window_size * (1.0 - overlap))
            if step <= 0:
                step = window_size

            if num_frames <= window_size:
                starts = [0]
            else:
                starts = list(range(0, num_frames - window_size + 1, step))
                last_start = num_frames - window_size
                if starts[-1] != last_start:
                    starts.append(last_start)

            for s in starts:
                centers = np.arange(
                    s,
                    min(s + window_size, num_frames),
                    snippet_stride,
                    dtype=np.int32,
                )
                self.data_list.append(
                    (vid, info, video_annos[vid], centers)
                )

    def get_gt(self, video_info, thresh=0.0):
        gt_segment = []
        gt_label = []
        for anno in video_info["annotations"]:
            if anno["label"] == "Ambiguous":
                continue
            gt_start = int(
                anno["segment"][0]
                / video_info["duration"]
                * video_info["frame"]
            )
            gt_end = int(
                anno["segment"][1]
                / video_info["duration"]
                * video_info["frame"]
            )

            if (not self.filter_gt) or (gt_end - gt_start > thresh):
                gt_segment.append([gt_start, gt_end])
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
        (
            video_name,
            video_info,
            video_anno,
            window_snippet_centers,
        ) = self.data_list[index]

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
