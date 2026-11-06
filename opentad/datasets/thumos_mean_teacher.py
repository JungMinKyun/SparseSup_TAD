"""Opt-in THUMOS dataset and crop transform preserving pseudo provenance."""
import numpy as np

from .builder import DATASETS, PIPELINES
from .thumos import ThumosPaddingDataset
from .transforms.end_to_end import LoadFrames
from tools.mean_teacher_core import crop_annotation_metadata


@DATASETS.register_module()
class ThumosMeanTeacherDataset(ThumosPaddingDataset):
    def __init__(self, *args, **kwargs):
        if kwargs.get('oracle_ann_file'):
            raise ValueError('Mean Teacher training must not read oracle annotations')
        super().__init__(*args, **kwargs)

    def get_gt(self, video_info, thresh=0.):
        rows, seen = [], set()
        # Real annotations win over pseudo duplicates after integer frame conversion.
        for annotation in sorted(video_info['annotations'], key=lambda a: a['mt_source'] == 'pseudo'):
            if annotation['label'] == 'Ambiguous':
                continue
            source = annotation['mt_source']
            if source not in ('gt', 'pseudo'):
                raise ValueError(f'Unknown annotation provenance: {source}')
            segment = [int(t / video_info['duration'] * video_info['frame'])
                       for t in annotation['segment']]
            label = self.class_map.index(annotation['label'])
            key = (*segment, label)
            if key in seen or (self.filter_gt and segment[1] - segment[0] <= thresh):
                continue
            seen.add(key)
            rows.append((segment, label, source == 'pseudo'))
        if not rows:
            return None
        return dict(gt_segments=np.asarray([r[0] for r in rows], np.float32),
                    gt_labels=np.asarray([r[1] for r in rows], np.int64),
                    gt_is_pseudo=np.asarray([r[2] for r in rows], bool))


@PIPELINES.register_module()
class LoadMeanTeacherFrames(LoadFrames):
    def __call__(self, results):
        if self.method != 'random_trunc':
            raise ValueError('LoadMeanTeacherFrames requires random_trunc')
        original = results['gt_segments'].copy()
        sources = results['gt_is_pseudo'].copy()
        self._mt_window = None
        results = super().__call__(results)
        if self._mt_window is None:
            raise RuntimeError('Missing crop window for annotation provenance')
        start, end = self._mt_window
        sources, truncated, observed = crop_annotation_metadata(
            original, sources, start, end, self.scale_factor, self.trunc_thresh)
        if len(sources) != len(results['gt_segments']):
            raise RuntimeError('Annotation provenance lost alignment during crop')
        results.update(gt_is_pseudo=sources, gt_truncated=truncated,
                       mt_observed_segments=observed.astype(np.float32))
        return results

    def random_trunc(self, *args, **kwargs):
        output = super().random_trunc(*args, **kwargs)
        self._mt_window = output[-2:]
        return output
