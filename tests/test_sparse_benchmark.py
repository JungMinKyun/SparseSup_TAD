"""CPU integration checks; run with the opentad environment, no video/GPU needed."""
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from mmengine.config import ConfigDict, Config
from opentad.models import build_detector
from opentad.models.semi_sup.sparse_benchmark_ops import (
    linpro, gaussian_fusion, ricker_fusion, density_filter, filter_observed,
    delta_loss, pool_intervals, contrastive_generator_loss,
)
from opentad.models.semi_sup.sparse_benchmark_model import SparseBenchmarkModel

spec = importlib.util.spec_from_file_location('benchmark_runner', Path(__file__).resolve().parents[1]/'tools/sparse_benchmark.py')
runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
torch.set_num_threads(1)


def detector_config(method):
    cfg = ConfigDict(type='ActionFormerAPL' if method == 'apl' else 'ActionFormer',
        projection=dict(type='Conv1DTransformerProj', in_channels=8, out_channels=16,
            arch=(1, 1, 2), conv_cfg=dict(kernel_size=3, proj_pdrop=0.), norm_cfg=dict(type='LN'),
            attn_cfg=dict(n_head=2, n_mha_win_size=1), path_pdrop=0., max_seq_len=32),
        neck=dict(type='FPNIdentity', in_channels=16, out_channels=16, num_levels=3),
        rpn_head=dict(type='ActionFormerAPLHead' if method == 'apl' else 'ActionFormerHead',
            num_classes=1, in_channels=16, feat_channels=16, num_convs=1,
            prior_generator=dict(type='PointGenerator', strides=[1, 2, 4],
                regression_range=[(0, 4), (4, 8), (8, 100)]),
            loss=dict(cls_loss=dict(type='FocalLoss'), reg_loss=dict(type='DIOULoss'))))
    return cfg


def detector(method): return build_detector(detector_config(method))


class Operators(unittest.TestCase):
    def test_linpro_exact_constraint_and_equivalence(self):
        target, residual = linpro([dict(segment=[2., 6.], label=0, score=.8)], 8, 1)
        self.assertLess(max(residual.values()), 1e-6)
        np.testing.assert_allclose(target[2:6, 0], .2, atol=1e-6)
        self.assertAlmostEqual(float(target.sum()), .8, places=6)

    def test_linpro_infeasible_does_not_fabricate_target(self):
        with self.assertRaises(RuntimeError):
            linpro([dict(segment=[2., 6.], label=0, score=.8),
                    dict(segment=[2., 6.], label=0, score=.4)], 8, 1)

    def test_signed_delta_reverses_gradient(self):
        for change, expected in [(1., -1), (-1., 1)]:
            logits = torch.zeros(1, 2, requires_grad=True)
            loss = delta_loss(logits, torch.tensor([[change]]), torch.zeros(1, 1)); loss.backward()
            self.assertEqual(int(torch.sign(logits.grad[0, 0])), expected)

    def test_fusion_and_density(self):
        p = [dict(segment=[2., 10.], label=0, score=.8), dict(segment=[3., 11.], label=0, score=.6)]
        self.assertEqual(len(gaussian_fusion(p)), 1)
        self.assertEqual(len(ricker_fusion(p, 16)), 1)
        # A low-confidence neighbor must still support a high-confidence proposal.
        self.assertEqual(len(density_filter([p[0], dict(p[1], score=.01)], .5, .5)), 1)
        self.assertEqual(filter_observed(p, [dict(segment=[2., 11.])]), [])

    def test_identical_icd_reference_and_query_pool(self):
        f = torch.randn(8, 32); intervals = torch.tensor([[2.3, 10.2]])
        torch.testing.assert_close(pool_intervals(f, intervals), pool_intervals(f, intervals.clone()))

    def test_cross_video_loss_depends_on_other_video(self):
        torch.manual_seed(4)
        x = torch.randn(2, 8, 32, requires_grad=True)
        scores = torch.rand(2, 32, 3)
        ann = [[dict(label=0)], [dict(label=0)]]
        loss = contrastive_generator_loss(x, scores, ann); loss.backward()
        self.assertGreater(float(x.grad[1].abs().sum()), 0.)
        unpaired = contrastive_generator_loss(x.detach(), scores, [[dict(label=0)], [dict(label=1)]])
        self.assertNotAlmostEqual(float(loss), float(unpaired))


class ModelIntegration(unittest.TestCase):
    def test_cache_extraction_identity_and_provenance(self):
        class CachedBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.backbone = torch.nn.Conv1d(3, 8, 1)
        class VideoDataset:
            def __init__(self, cfg): self.data_list = [[cfg.subset_name, {}, {}]]
            def __len__(self): return 1
            def __getitem__(self, i):
                return dict(inputs=torch.ones(3, 32), masks=torch.ones(32, dtype=torch.bool),
                            metas=dict(video_name=self.data_list[i][0]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); model = CachedBackbone()
            checkpoint = root/'stage1.pth'; torch.save(dict(state_dict=model.state_dict()), checkpoint)
            sparse = root/'sparse.json'; sparse.write_text('{}')
            cfg = ConfigDict(model=dict(backbone=dict(custom=dict(freeze_backbone=True, norm_eval=True, pretrain=None))),
                             dataset=dict(test=dict(pipeline=[], resize_length=32)))
            args = SimpleNamespace(stage1_checkpoint=str(checkpoint), sparse_ann=str(sparse),
                                   cache_dir=str(root/'cache'), stage='cache')
            database = {v:dict(duration=32.) for v in ('training', 'validation')}
            with patch.object(runner, 'build_detector', lambda _: CachedBackbone()), patch.object(runner, 'build_dataset', VideoDataset):
                manifest = runner.cache_features(cfg, args, database, 0, 1, torch.device('cpu'))
            self.assertEqual(manifest['videos'], ['training','validation'])
            cached = torch.load(runner.feature_path(args.cache_dir, 'training'), weights_only=False)
            torch.testing.assert_close(cached['features'], model.backbone(torch.ones(1,3,32))[0])
            # Completed cache reuses exactly; changed sparse inputs cannot reuse it.
            runner.cache_features(cfg, args, database, 0, 1, torch.device('cpu'))
            sparse.write_text('{"changed":true}')
            with self.assertRaises(ValueError): runner.cache_features(cfg, args, database, 0, 1, torch.device('cpu'))

    def test_command_entrypoint_all_five_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cache = root/'cache'; (cache/'features').mkdir(parents=True)
            database = {}
            for i in range(6):
                vid = f'v{i}'
                database[vid] = dict(subset='training' if i < 4 else 'validation', duration=32.,
                    annotations=[dict(segment=[3., 11.], label='A' if i % 2 == 0 else 'B')])
                torch.save(dict(video_name=vid, features=torch.randn(8, 32), masks=torch.ones(32, dtype=torch.bool)), runner.feature_path(cache, vid))
            sparse = root/'sparse.json'; sparse.write_text(json.dumps(dict(database=database)))
            checkpoint = root/'epoch_9.pth'; torch.save(dict(state_dict=detector('npl').state_dict()), checkpoint)
            cls = root/'classifier.json'; cls.write_text(json.dumps(dict(results={'v4':[.9,.1], 'v5':[.1,.9]}, **{'class':['A','B']})))
            model_cfg = detector_config('npl'); model_cfg.backbone = dict(custom=dict(freeze_backbone=True, norm_eval=True, pretrain=None))
            cfg = Config(dict(model=model_cfg, dataset=dict(train=dict(ann_file=str(sparse)), test=dict(pipeline=[])),
                post_processing=dict(external_cls=dict(type='CUHKANETClassifier', path=str(cls), topk=2),
                    nms=dict(use_soft_nms=True, sigma=.7, max_seg_num=100, min_score=.001, multiclass=False, voting_thresh=.9)),
                evaluation=dict(type='mAP', ground_truth_filename=str(sparse), subset='validation', tiou_thresholds=[.5], thread=1)))
            config = root/'source.py'; cfg.dump(str(config))
            signature = dict(checkpoint_sha256=runner.file_hash(checkpoint), sparse_sha256=runner.file_hash(sparse),
                             pipeline=[], backbone=model_cfg.backbone.to_dict())
            runner.write_json(cache/'manifest.json', dict(signature=signature, videos=list(database), length=32))
            settings = Config.fromfile(str(Path(__file__).resolve().parents[1]/'configs/sparse_benchmark/anet.py'))
            settings.update(dict(generator_epochs=1, apl_calibration_epochs=1, icd_steps=2, joint_epochs=2,
                batch_per_gpu=2, aux_batch_per_gpu=2, refine_warmup=1, max_candidates=20, max_pseudo=10,
                pre_score=0., confidence=0., apl_tau_neg=0., apl_tau_icd=0., apl_promote_icd=0., thresholds=[.05]))
            settings_path = root/'settings.py'; settings.dump(str(settings_path))
            for method in ('npl', 'apl', 'pseudoformer', 'fustal', 'gaufuse'):
                argv = ['sparse_benchmark.py', '--method', method, '--stage', 'all', '--device', 'cpu',
                    '--stage1-config', str(config), '--stage1-checkpoint', str(checkpoint), '--sparse-ann', str(sparse),
                    '--cache-dir', str(cache), '--work-dir', str(root/method), '--settings', str(settings_path)]
                with self.subTest(method=method), patch.object(sys, 'argv', argv): runner.main()
                self.assertTrue((root/method/'metrics.json').exists())
                self.assertTrue((root/method/'last.pth').exists())

    def test_all_method_losses_have_gradients(self):
        for method in ['npl', 'apl', 'pseudoformer', 'fustal', 'gaufuse']:
            with self.subTest(method=method):
                torch.manual_seed(1)
                model = SparseBenchmarkModel(detector(method), method, 8, 2).train()
                x = torch.randn(2, 8, 32); masks = torch.ones(2, 32, dtype=torch.bool)
                ann = [[dict(segment=[3., 11.], label=0)], [dict(segment=[4., 12.], label=0)]]
                seg, lab = runner.targets(ann, torch.device('cpu'))
                if method != 'npl':
                    aux = model(x, masks, seg, lab, branch='calibrate', semantic_annotations=ann)
                    sum(aux.values()).backward()
                    param = model.detector.rpn_head.alqa_quality.tiou.weight if method == 'apl' else model.generator.classifier.weight
                    self.assertGreater(float(param.grad.abs().sum()), 0.)
                model.zero_grad(set_to_none=True)
                snippet = torch.zeros(2, 32, 3); snippet[:, 3:11, 0] = .95; snippet[:, 20:, 2] = .95
                losses = model(x, masks, seg, lab, branch='pseudo', pseudo_only=seg,
                    observed=[torch.empty(0, 2), torch.empty(0, 2)], snippet_targets=snippet,
                    semantic_annotations=ann, linpro_current=torch.ones(2, 32, 2)*.1,
                    linpro_previous=torch.zeros(2, 32, 2))
                loss = sum(losses.values()); self.assertTrue(torch.isfinite(loss)); loss.backward()
                self.assertGreater(float(model.detector.rpn_head.cls_head.weight.grad.abs().sum()), 0.)
                if method == 'pseudoformer':
                    self.assertGreater(float(model.snippet_head.weight.grad.abs().sum()), 0.)
                if method == 'gaufuse':
                    self.assertGreater(float(model.generator.classifier.weight.grad.abs().sum()), 0.)

    def test_cache_generate_joint_renew_checkpoint(self):
        # Actual OpenTAD forward/backward, disk dataset and versioned targets.
        for method in ['npl', 'apl', 'pseudoformer', 'fustal', 'gaufuse']:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(2)
                root = Path(tmp); (root/'features').mkdir()
                database = {}
                for i in range(4):
                    vid = f'v{i}'
                    database[vid] = dict(subset='training', duration=32., annotations=[dict(segment=[3., 11.], label='A' if i < 2 else 'B')])
                    torch.save(dict(video_name=vid, features=torch.randn(8, 32), masks=torch.ones(32, dtype=torch.bool)), runner.feature_path(root, vid))
                sparse = root/'sparse.json'; sparse.write_text(json.dumps(dict(database=database)))
                args = SimpleNamespace(method=method, cache_dir=str(root), work_dir=str(root), sparse_ann=str(sparse),
                                       seed=1, resume=False, checkpoint=None)
                settings = Config.fromfile(str(Path(__file__).resolve().parents[1]/'configs/sparse_benchmark/anet.py'))
                settings.update(dict(length=32, generator_epochs=1, apl_calibration_epochs=1, icd_steps=2,
                    joint_epochs=2, batch_per_gpu=2, aux_batch_per_gpu=2, refine_warmup=1,
                    max_candidates=20, max_pseudo=10, pre_score=0., confidence=0., apl_tau_neg=0.,
                    apl_tau_icd=0., apl_promote_icd=0., thresholds=[.05], log_interval=100))
                model = SparseBenchmarkModel(detector(method), method, 8, 2)
                data = runner.Features(root, database, database)
                runner.auxiliary_training(model, data, database, ['A', 'B'], settings, 0, 1, torch.device('cpu'), 1)
                reference = runner.fit_icd(model, data, database, ['A', 'B'], settings, torch.device('cpu')) if method == 'apl' else None
                pseudo = runner.generate(model, data, database, ['A', 'B'], settings, torch.device('cpu'), reference)
                runner.save_pseudo(root, pseudo, database, ['A', 'B'], 32, args, 'initial')
                runner.joint_training(model, data, database, ['A', 'B'], settings, args, 0, 1,
                                      torch.device('cpu'), pseudo, reference)
                checkpoint = torch.load(root/'last.pth', weights_only=False)
                self.assertEqual(checkpoint['epoch'], 1)
                self.assertEqual(checkpoint['method'], method)
                if method in ('pseudoformer', 'fustal', 'gaufuse'):
                    self.assertTrue((root/'pseudo_epoch_1.pth').exists())
                # Resume the saved optimizer and active pseudo version.
                args.resume = True; args.checkpoint = str(root/'last.pth'); settings.joint_epochs = 3
                runner.joint_training(model, data, database, ['A', 'B'], settings, args, 0, 1,
                                      torch.device('cpu'), pseudo, reference)
                self.assertEqual(torch.load(root/'last.pth', weights_only=False)['epoch'], 2)

    def test_validation_classifier_and_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'features').mkdir(); database = {}
            for i in range(2):
                vid = f'val{i}'; database[vid] = dict(subset='validation', duration=32., annotations=[dict(segment=[3., 11.], label='A' if i == 0 else 'B')])
                torch.save(dict(video_name=vid, features=torch.randn(8, 32), masks=torch.ones(32, dtype=torch.bool)), runner.feature_path(root, vid))
            gt = root/'gt.json'; gt.write_text(json.dumps(dict(database=database)))
            classifier = root/'cls.json'; classifier.write_text(json.dumps(dict(results={'val0':[.9, .1], 'val1':[.1, .9]}, **{'class':['A','B']})))
            cfg = ConfigDict(post_processing=dict(external_cls=dict(type='CUHKANETClassifier', path=str(classifier), topk=2),
                        nms=dict(use_soft_nms=True, sigma=.7, max_seg_num=100, min_score=.001, multiclass=False, voting_thresh=.9)),
                        evaluation=dict(type='mAP', ground_truth_filename=str(gt), subset='validation', tiou_thresholds=[.5], thread=1))
            settings = ConfigDict(max_candidates=100, pre_score=0.)
            model = SparseBenchmarkModel(detector('npl'), 'npl', 8, 2)
            runner.evaluate(model, SimpleNamespace(cache_dir=str(root), work_dir=str(root), sparse_ann=str(gt)), cfg,
                            dict(videos=list(database)), database, ['A','B'], settings, torch.device('cpu'))
            self.assertTrue((root/'metrics.json').is_file())
            self.assertEqual(set(json.loads((root/'result_detection.json').read_text())['results']), set(database))


if __name__ == '__main__': unittest.main()
