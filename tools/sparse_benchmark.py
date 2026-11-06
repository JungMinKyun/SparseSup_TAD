#!/usr/bin/env python3
"""ActivityNet sparse adaptations: cache -> generate -> joint -> evaluate.

Use scripts/baseline_anno_fold/anet/slurms/README.md and DEPLOYMENT.md for setup.
No full training GT is read; only the supplied sparse JSON authorizes supervision.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from mmengine.config import Config
from opentad.models import build_detector
from opentad.datasets import build_dataset
from opentad.models.semi_sup.sparse_benchmark_model import SparseBenchmarkModel
from opentad.models.semi_sup.sparse_benchmark_ops import (
    pool_intervals, filter_observed, multithreshold, ricker_fusion, gaussian_fusion,
    linpro, density_filter, soft_nms,
)
from opentad.models.dense_heads.apl_modules import adaptive_positive_threshold
from opentad.utils.npl import compute_npl_ranking_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['npl', 'apl', 'pseudoformer', 'fustal', 'gaufuse'], required=True)
    p.add_argument('--stage', choices=['cache', 'generate', 'joint', 'evaluate', 'all'], default='all')
    p.add_argument('--stage1-config', required=True)
    p.add_argument('--stage1-checkpoint', required=True)
    p.add_argument('--sparse-ann', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--settings', default='configs/sparse_benchmark/anet.py')
    p.add_argument('--data-path', help='Override video root on the destination server')
    p.add_argument('--block-list', help='Override missing video list on the destination server')
    p.add_argument('--external-classifier', help='Validation-only classifier override')
    p.add_argument('--checkpoint', help='Joint checkpoint to evaluate or resume')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()


def feature_path(cache, video):
    return Path(cache)/'features'/(hashlib.sha256(video.encode()).hexdigest()+'.pth')


def distributed(args):
    world = int(os.environ.get('WORLD_SIZE', 1)); rank = int(os.environ.get('RANK', 0))
    local = int(os.environ.get('LOCAL_RANK', 0))
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu for small checks')
        torch.cuda.set_device(local); device = torch.device('cuda', local)
    else: device = torch.device(args.device)
    if world > 1: dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo')
    return rank, world, device


def barrier():
    if dist.is_initialized(): dist.barrier()


class Features(Dataset):
    def __init__(self, cache, videos, database):
        self.cache, self.videos, self.database = cache, list(videos), database

    def __len__(self): return len(self.videos)

    def __getitem__(self, i):
        vid = self.videos[i]
        item = torch.load(feature_path(self.cache, vid), map_location='cpu', weights_only=False)
        if item['video_name'] != vid: raise ValueError('Cache identity mismatch')
        return vid, item['features'].float(), item['masks'].bool()


def collate(batch):
    return [b[0] for b in batch], torch.stack([b[1] for b in batch]), torch.stack([b[2] for b in batch])


def loader(dataset, batch_size, rank, world, seed, shuffle=True):
    if not len(dataset): raise ValueError('Empty sparse/pseudo dataset')
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=shuffle, seed=seed) if world > 1 else None
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                      shuffle=shuffle and sampler is None, collate_fn=collate, num_workers=0), sampler


class SemanticPairBatches:
    """Every FuSTAL calibration batch contains two same-class observed videos."""
    def __init__(self, data, classes, length, batch_size, rank, world, seed):
        if batch_size < 2: raise ValueError('FuSTAL contrastive calibration needs batch size >=2 per GPU')
        self.size, self.rank, self.world, self.seed, self.epoch = batch_size, rank, world, seed, 0
        self.count = max(1, math.ceil(len(data)/(batch_size*world)))
        groups = {}
        for i, vid in enumerate(data.videos):
            for label in {a['label'] for a in annotations(data.database, [vid], classes, length)[0]}:
                groups.setdefault(label, []).append(i)
        self.groups = [v for v in groups.values() if len(v) >= 2]; self.total = len(data)
        if not self.groups: raise ValueError('FuSTAL requires at least two sparse videos sharing an observed semantic class')

    def __len__(self): return self.count
    def set_epoch(self, epoch): self.epoch = epoch
    def __iter__(self):
        rng = random.Random(self.seed+self.epoch*100003+self.rank)
        for _ in range(self.count):
            batch = rng.sample(rng.choice(self.groups), 2)
            remaining = [i for i in range(self.total) if i not in batch]
            needed = self.size-2
            if len(remaining) >= needed: batch.extend(rng.sample(remaining, needed))
            else: batch.extend(rng.randrange(self.total) for _ in range(needed))
            yield batch


def annotations(database, videos, classes, length):
    index = {name:i for i,name in enumerate(classes)}
    out = []
    for vid in videos:
        info = database[vid]; duration = float(info['duration'])
        out.append([dict(segment=[float(a['segment'][0])*length/duration,
                                  float(a['segment'][1])*length/duration], label=index[a['label']])
                    for a in info.get('annotations', []) if a['label'] != 'Ambiguous'
                    and (float(a['segment'][1])-float(a['segment'][0]))/duration > .01])
    return out


def targets(anns, device):
    return ([torch.tensor([a['segment'] for a in v], device=device, dtype=torch.float32).reshape(-1, 2) for v in anns],
            [torch.zeros(len(v), device=device, dtype=torch.long) for v in anns])


def stage1_state(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict_ema', checkpoint.get('state_dict'))
    if state is None: raise ValueError('Stage1 checkpoint needs state_dict or state_dict_ema')
    return {k.removeprefix('module.'):v for k,v in state.items()}


def build_model(cfg, args, classes, device):
    model_cfg = copy.deepcopy(cfg.model); model_cfg.pop('backbone', None)
    if model_cfg.rpn_head.num_classes != 1:
        raise ValueError('This ActivityNet adaptation preserves the common one-channel detector')
    if args.method == 'apl':
        model_cfg.type = 'ActionFormerAPL'; model_cfg.rpn_head.type = 'ActionFormerAPLHead'
        # Eq. 3-5 replace classification; no extra one-hot cls objective.
        model_cfg.rpn_head.alqa_aux_cls_weight = 0.
    else:
        model_cfg.type = 'ActionFormer'; model_cfg.rpn_head.type = 'ActionFormerHead'
    detector = build_detector(model_cfg)
    state = {k:v for k,v in stage1_state(args.stage1_checkpoint).items() if not k.startswith('backbone.')}
    incompatible = detector.load_state_dict(state, strict=False)
    allowed = 'rpn_head.alqa_quality.'
    if incompatible.unexpected_keys or any(not k.startswith(allowed) for k in incompatible.missing_keys):
        raise RuntimeError(f'Stage1 architecture mismatch: {incompatible}')
    model = SparseBenchmarkModel(detector, args.method, model_cfg.projection.in_channels, len(classes))
    return model.to(device)


def cache_features(cfg, args, database, rank, world, device):
    if not cfg.model.backbone.custom.freeze_backbone or not cfg.model.backbone.custom.norm_eval:
        raise ValueError('Feature caching requires a frozen, eval-normalized backbone')
    signature = dict(checkpoint_sha256=file_hash(args.stage1_checkpoint),
                     sparse_sha256=file_hash(args.sparse_ann),
                     pipeline=cfg.dataset.test.pipeline, backbone=cfg.model.backbone.to_dict())
    # Paths can move, but cache reuse must never silently change preprocessing.
    signature['backbone']['custom']['pretrain'] = None
    manifest_path = Path(args.cache_dir)/'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['signature'] != json.loads(json.dumps(signature)):
            raise ValueError('Cache provenance differs; select another cache-dir')
        for vid in manifest['videos']:
            if not feature_path(args.cache_dir, vid).is_file(): raise FileNotFoundError(vid)
        return manifest
    if args.stage != 'cache' and args.stage != 'all':
        raise FileNotFoundError('Run --stage cache first')
    Path(args.cache_dir, 'features').mkdir(parents=True, exist_ok=True)
    model_cfg = copy.deepcopy(cfg.model); model_cfg.backbone.custom.pretrain = None
    model = build_detector(model_cfg).to(device)
    model.load_state_dict(stage1_state(args.stage1_checkpoint), strict=True); model.eval()
    videos = []
    for subset in ('training', 'validation'):
        ds_cfg = copy.deepcopy(cfg.dataset.test)
        ds_cfg.ann_file = args.sparse_ann; ds_cfg.subset_name = subset
        ds_cfg.test_mode = True; ds_cfg.filter_gt = False
        dataset = build_dataset(ds_cfg)
        videos.extend(row[0] for row in dataset.data_list)
        for i in range(rank, len(dataset), world):
            vid = dataset.data_list[i][0]; out = feature_path(args.cache_dir, vid)
            # Interrupted caches lack a committed manifest: recompute all shards.
            item = dataset[i]
            meta = item['metas']
            if isinstance(meta, list): meta = meta[0]
            if meta['video_name'] != vid:
                raise RuntimeError(f'Decoder skipped {vid}; refusing a mislabeled feature cache')
            inputs = item['inputs'].unsqueeze(0).to(device)
            masks = item['masks'].bool()
            with torch.no_grad(): features = model.backbone(inputs)[0].float().cpu()
            if features.ndim != 2 or features.shape[-1] != len(masks):
                raise ValueError(f'{vid}: feature/mask length differs: {features.shape}, {masks.shape}')
            payload = dict(video_name=vid, features=features, masks=masks.cpu(),
                           duration=float(database[vid]['duration']), metas=meta)
            tmp = out.with_suffix(f'.rank{rank}.tmp'); torch.save(payload, tmp); tmp.replace(out)
            print(f'[cache rank={rank}] {subset} {i+1}/{len(dataset)} {vid}', flush=True)
    barrier()
    manifest = dict(signature=signature, videos=videos, length=int(features.shape[-1]) if 'features' in locals()
                    else int(cfg.dataset.test.resize_length))
    if rank == 0:
        for vid in videos:
            if not feature_path(args.cache_dir, vid).is_file(): raise FileNotFoundError(vid)
        write_json(manifest_path, manifest)
    barrier(); del model
    return json.loads(manifest_path.read_text())


def auxiliary_training(model, data, database, classes, settings, rank, world, device, seed):
    method = model.method
    if method == 'npl': return
    epochs = settings.apl_calibration_epochs if method == 'apl' else settings.generator_epochs
    # Keep the common detector fixed for weak-generator calibration.
    original_flags = {name:p.requires_grad for name,p in model.named_parameters()}
    if method == 'apl':
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('detector.rpn_head.alqa_quality.'))
    params = (p for p in model.parameters() if p.requires_grad) if method == 'apl' else model.generator.parameters()
    opt = torch.optim.AdamW(params, lr=settings.aux_lr, weight_decay=.0001)
    wrapped = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None,
                  find_unused_parameters=True) if world > 1 else model
    # Auxiliary generator forwards must enter DDP as well (see aux branch).
    if method == 'fustal':
        sampler = SemanticPairBatches(data, classes, settings.length, settings.aux_batch_per_gpu, rank, world, seed)
        batches = DataLoader(data, batch_sampler=sampler, collate_fn=collate, num_workers=0)
    else:
        batches, sampler = loader(data, settings.aux_batch_per_gpu, rank, world, seed)
    for epoch in range(epochs):
        if sampler: sampler.set_epoch(epoch)
        model.train()
        if method == 'apl': model.detector.eval()  # fixed common detector; calibrate new quality layers only
        for vids, x, masks in batches:
            x, masks = x.to(device), masks.to(device)
            ann = annotations(database, vids, classes, x.shape[-1]); seg, lab = targets(ann, device)
            opt.zero_grad(set_to_none=True)
            losses = wrapped(x, masks, seg, lab, branch='calibrate', semantic_annotations=ann)
            loss = sum(losses.values())
            if not torch.isfinite(loss): raise FloatingPointError('Auxiliary loss is nonfinite')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        if rank == 0: print(f'[{method} auxiliary] epoch={epoch+1}/{epochs} loss={float(loss):.6f}', flush=True)
    del wrapped
    for name, parameter in model.named_parameters(): parameter.requires_grad_(original_flags[name])


@torch.no_grad()
def fit_icd(model, data, database, classes, settings, device):
    model.eval(); refs, labels = [], []
    for vid, x, masks in data:
        ann = annotations(database, [vid], classes, x.shape[-1])[0]
        features, _, _ = model.encode(x[None].to(device), masks[None].to(device))
        seg = torch.tensor([a['segment'] for a in ann], device=device).reshape(-1, 2)
        refs.append(pool_intervals(features[0][0], seg).cpu())
        labels.extend(a['label'] for a in ann)
    reference = torch.cat(refs).to(device); lab = torch.tensor(labels, device=device)
    if len(lab.unique()) < 2 or max(int((lab == c).sum()) for c in lab.unique()) < 2:
        raise ValueError('ICD requires semantic same-class and different-class pairs')
    # Fixed sparse-only reference budget per class keeps ActivityNet inference
    # tractable. Same/different pairs are sampled without an O(N^2) matrix.
    from opentad.models.semi_sup.sparse_benchmark_ops import sampled_icd_loss
    with torch.enable_grad():
        optimizer = torch.optim.AdamW(model.icd.parameters(), lr=settings.aux_lr)
        for _ in range(settings.icd_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = sampled_icd_loss(model.icd, reference, lab, max_pairs=2048)
            loss.backward(); optimizer.step()
    selected = []
    for c in lab.unique():
        group = torch.where(lab == c)[0]
        selected.append(group[torch.randperm(len(group), device=lab.device)[:settings.icd_references_per_class]])
    selected = torch.cat(selected)
    return dict(features=reference[selected].cpu(), labels=lab[selected].cpu())


@torch.no_grad()
def detector_proposals(model, x, masks, settings, method=None):
    method = method or model.method
    raw, features, mask_list, _ = model.predictions(x, masks)
    if model.method == 'apl':
        scores = raw['cls_probs'][0]*(raw['tiou_probs'][0]-raw['tnd_probs'][0]).clamp_min(1e-6)[:, None]
    elif method == 'npl':
        _, _, rank = compute_npl_ranking_score(raw['reg_pred'], raw['cls_pred'], raw['points'], mask_list)
        scores = rank[0]
    else: scores = raw['scores'][0]
    proposals = raw['proposals'][0].clamp(0, x.shape[-1])
    confidence = scores[:, 0]
    order = confidence.argsort(descending=True)[:settings.max_candidates]
    out = [dict(segment=proposals[i].tolist(), label=0, score=float(confidence[i]), semantic=False)
           for i in order if confidence[i] > settings.pre_score and proposals[i, 1] > proposals[i, 0]]
    return out, features[0][0]


@torch.no_grad()
def generate(model, data, database, classes, settings, device, reference=None,
             previous=None, refinement=False):
    model.eval(); output = {}; method = model.method
    for vid, feature, masks in data:
        x = feature[None].to(device); masks = masks[None].to(device); length = x.shape[-1]
        observed = annotations(database, [vid], classes, length)[0]
        if method in ('pseudoformer', 'gaufuse', 'fustal'):
            _, logits, suppressed = model.generator(x)
            scores = suppressed[0, :, :-1].cpu().numpy()
            snippet = suppressed[0].cpu() if method == 'pseudoformer' else torch.empty(0)
        else:
            snippet = torch.empty(0)
        diagnostics = {}
        if method in ('pseudoformer', 'gaufuse', 'fustal') and not (method == 'fustal' and refinement):
            candidates = multithreshold(scores, settings.thresholds, limit=settings.max_candidates)
            if method == 'pseudoformer': candidates = ricker_fusion(soft_nms(candidates, limit=settings.max_candidates), length)
            elif method == 'gaufuse': candidates = gaussian_fusion(candidates)
            else: candidates = soft_nms(density_filter(candidates, settings.confidence, settings.density))
        else:
            candidates, pooled_features = detector_proposals(model, x, masks, settings)
            if method == 'npl': candidates = soft_nms(candidates, limit=settings.npl_n_pos)
            elif method == 'fustal': candidates = soft_nms(candidates, threshold=settings.confidence)
            elif method == 'apl':
                candidates = soft_nms(candidates, threshold=settings.apl_tau_neg, limit=settings.max_candidates)
                threshold = adaptive_positive_threshold(torch.tensor([p['score'] for p in candidates]), settings.apl_tau_neg)
                ref, labels = reference['features'].to(device), reference['labels'].to(device)
                segments = torch.tensor([p['segment'] for p in candidates], device=device).reshape(-1, 2)
                queries = pool_intervals(pooled_features, segments)
                accepted = []
                similarities = []
                for chunk in queries.split(16):
                    left = chunk[:, None, :].expand(-1, len(ref), -1).reshape(-1, ref.shape[-1])
                    right = ref[None].expand(len(chunk), -1, -1).reshape(-1, ref.shape[-1])
                    pair = torch.cat([model.icd(a, b) for a,b in zip(left.split(4096), right.split(4096))]).reshape(len(chunk), len(ref))
                    total = pair.new_zeros((len(chunk), len(classes)))
                    total.scatter_add_(1, labels[None].expand(len(chunk), -1), pair)
                    count = torch.bincount(labels, minlength=len(classes)).clamp_min(1)
                    similarities.extend(total/count)
                for p, sim in zip(candidates, similarities):
                    # Common actionness detector has no semantic category output.
                    # Infer category solely from observed-GT reference similarity.
                    label = int(sim.argmax())
                    cutoff = settings.apl_tau_icd if p['score'] >= threshold else settings.apl_promote_icd
                    if float(sim[label]) >= cutoff:
                        accepted.append(dict(p, label=label, icd=float(sim[label]), semantic=True))
                candidates = accepted
        if method == 'pseudoformer' and refinement:
            predicted, _ = detector_proposals(model, x, masks, settings, method='detector')
            # Preserve original weak proposals; assign actionness predictions via
            # weak semantic snippet priors rather than hidden video labels.
            for p in predicted:
                s, e = p['segment']; start = max(0, min(length-1, int(s))); end = max(start+1, min(length, math.ceil(e)))
                p['label'] = int(np.argmax(scores[start:end].mean(0)))
                p['semantic'] = True
            candidates = ricker_fusion(previous[vid]['initial']+predicted, length)
            snippet = previous[vid]['snippet']
        current = old = None
        if method == 'gaufuse':
            current, residual = linpro(candidates, length, len(classes))
            current = torch.from_numpy(current)
            old = previous[vid]['linpro_current'] if previous else torch.zeros_like(current)
            diagnostics['linpro_residual'] = residual
        selected = filter_observed(candidates, observed, settings.gt_tiou, settings.gt_ioa)
        selected = sorted(selected, key=lambda p:p['score'], reverse=True)[:settings.max_pseudo]
        output[vid] = dict(pseudo=selected, snippet=snippet,
                           initial=previous[vid]['initial'] if previous and method == 'pseudoformer' else candidates,
                           linpro_current=current, linpro_previous=old, diagnostics=diagnostics)
    return output


def distributed_generate(model, data, database, classes, settings, args, rank, world,
                         device, reference, version, previous=None, refinement=False):
    shard_data = Features(data.cache, data.videos[rank::world], database)
    shard = generate(model, shard_data, database, classes, settings, device,
                     reference, previous, refinement)
    folder = Path(args.work_dir)/'generation_shards'; folder.mkdir(exist_ok=True)
    torch.save(shard, folder/f'{version}_rank{rank}.pth')
    barrier()
    if rank == 0:
        result = {}
        for r in range(world):
            result.update(torch.load(folder/f'{version}_rank{r}.pth', map_location='cpu', weights_only=False))
        if set(result) != set(data.videos): raise RuntimeError('Distributed generation lost video identities')
        save_pseudo(args.work_dir, result, database, classes, settings.length, args, version)
        torch.save(result, Path(args.work_dir)/'active_pseudo.pth')
    barrier()
    return torch.load(Path(args.work_dir)/'active_pseudo.pth', map_location='cpu', weights_only=False)


def save_pseudo(path, pseudo, database, classes, length, args, version):
    torch.save(pseudo, Path(path)/f'pseudo_{version}.pth')
    result = {}
    for vid, entry in pseudo.items():
        scale = float(database[vid]['duration'])/length
        result[vid] = dict(annotations=[dict(segment=[s*scale for s in p['segment']],
                                label=classes[p['label']] if p.get('semantic', True) else '__action__',
                                confidence=p['score']) for p in entry['pseudo']])
    write_json(Path(path)/f'pseudo_{version}.json', dict(database=result))
    write_json(Path(path)/f'manifest_{version}.json', dict(method=args.method, version=version,
               sparse_sha256=file_hash(args.sparse_ann), videos=len(pseudo),
               pseudo_count=sum(len(v['pseudo']) for v in pseudo.values()),
               coordinates='seconds in JSON; feature steps in PTH',
               provenance='Sparse GT only; absent video classes unknown'))


def joint_training(model, data, database, classes, settings, args, rank, world, device, pseudo, reference):
    observed_ids = [v for v in data.videos if annotations(database, [v], classes, settings.length)[0]]
    gt_data = Features(args.cache_dir, observed_ids, database)
    gt_loader, gt_sampler = loader(gt_data, settings.batch_per_gpu, rank, world, args.seed)
    wrapped = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None,
                  find_unused_parameters=True) if world > 1 else model
    # All methods use the same explicit fresh-optimizer Stage3 protocol.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=settings.joint_lr, weight_decay=settings.weight_decay)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    start = 0
    if args.resume:
        if not args.checkpoint: raise ValueError('--resume needs --checkpoint')
        state = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if state['method'] != args.method or state['sparse_sha256'] != file_hash(args.sparse_ann):
            raise ValueError('Resume method/sparse split mismatch')
        if state.get('cache_signature') != settings.get('cache_signature'):
            raise ValueError('Resume feature-cache provenance mismatch')
        model.load_state_dict(state['model']); ema.load_state_dict(state['ema'])
        optimizer.load_state_dict(state['optimizer']); pseudo = state['pseudo']; start = state['epoch']+1
        random.setstate(state['rng_python']); np.random.set_state(state['rng_numpy']); torch.set_rng_state(state['rng_torch'].cpu())
    for epoch in range(start, settings.joint_epochs):
        if gt_sampler: gt_sampler.set_epoch(epoch)
        eligible = [v for v in data.videos if pseudo[v]['pseudo'] or annotations(database, [v], classes, settings.length)[0]]
        pseudo_data = Features(args.cache_dir, eligible, database)
        pseudo_loader, pseudo_sampler = loader(pseudo_data, settings.batch_per_gpu, rank, world, args.seed)
        if pseudo_sampler: pseudo_sampler.set_epoch(epoch)
        it_gt = iter(gt_loader); it_pseudo = iter(pseudo_loader)
        model.train()
        for step in range(max(len(gt_loader), len(pseudo_loader))):
            optimizer.zero_grad(set_to_none=True); metrics = {}
            for branch, batches, iterator in [('gt', gt_loader, it_gt), ('pseudo', pseudo_loader, it_pseudo)]:
                try: vids, x, masks = next(iterator)
                except StopIteration:
                    iterator = iter(batches); vids, x, masks = next(iterator)
                if branch == 'gt': it_gt = iterator
                else: it_pseudo = iterator
                x, masks = x.to(device), masks.to(device)
                observed = annotations(database, vids, classes, x.shape[-1])
                anns = observed if branch == 'gt' else [obs+pseudo[v]['pseudo'] for v, obs in zip(vids, observed)]
                seg, lab = targets(anns, device)
                kwargs = {}
                if branch == 'pseudo':
                    kwargs = dict(pseudo_only=[torch.tensor([p['segment'] for p in pseudo[v]['pseudo']], device=device).reshape(-1, 2) for v in vids],
                        observed=[torch.tensor([p['segment'] for p in obs], device=device).reshape(-1, 2) for obs in observed],
                        snippet_targets=torch.stack([pseudo[v]['snippet'] for v in vids]).to(device),
                        semantic_annotations=observed, mask_alpha=settings.mask_alpha*max(0., 1-max(0, epoch-settings.refine_warmup)/max(1, settings.joint_epochs-settings.refine_warmup-1)))
                    if args.method == 'gaufuse':
                        kwargs.update(linpro_current=torch.stack([pseudo[v]['linpro_current'] for v in vids]).to(device),
                                      linpro_previous=torch.stack([pseudo[v]['linpro_previous'] for v in vids]).to(device))
                losses = wrapped(x, masks, seg, lab, branch=branch, **kwargs)
                cost = sum(losses.values())*(settings.pseudo_weight if branch == 'pseudo' else 1.)
                if not torch.isfinite(cost): raise FloatingPointError(f'{branch}: {losses}')
                cost.backward()
                metrics.update({branch+'/'+k:float(v.detach()) for k,v in losses.items()})
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip_grad); optimizer.step()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), model.parameters()): target.lerp_(source, 1-settings.ema_decay)
                for target, source in zip(ema.buffers(), model.buffers()): target.copy_(source)
            if rank == 0 and (step % settings.log_interval == 0):
                print(json.dumps(dict(epoch=epoch+1, step=step, **metrics)), flush=True)
        renewal = args.method == 'gaufuse' or (args.method in ('pseudoformer', 'fustal') and
                    epoch+1 >= settings.refine_warmup and (epoch+1-settings.refine_warmup) % settings.renew_every == 0)
        if renewal and epoch+1 < settings.joint_epochs:
            pseudo = distributed_generate(ema, data, database, classes, settings, args, rank, world,
                    device, reference, f'epoch_{epoch+1}', previous=pseudo, refinement=True)
        if rank == 0:
            state = dict(model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                         epoch=epoch, method=args.method, pseudo=pseudo, reference=reference,
                         sparse_sha256=file_hash(args.sparse_ann), classes=classes,
                         cache_signature=settings.get('cache_signature'), world_size=world,
                         rng_python=random.getstate(), rng_numpy=np.random.get_state(), rng_torch=torch.get_rng_state())
            torch.save(state, Path(args.work_dir)/'last.pth')
        barrier()
    return ema


@torch.no_grad()
def evaluate(model, args, cfg, cache, database, classes, settings, device):
    from opentad.models.utils.post_processing import build_classifier, batched_nms
    from opentad.evaluations import build_evaluator
    model.eval(); output = {}
    classifier = build_classifier(cfg.post_processing.external_cls)
    videos = [v for v in cache['videos'] if database[v]['subset'] == 'validation']
    for vid, x, masks in Features(args.cache_dir, videos, database):
        proposals, _ = detector_proposals(model, x[None].to(device), masks[None].to(device), settings, method='detector')
        seg = torch.tensor([p['segment'] for p in proposals], dtype=torch.float32).reshape(-1, 2)
        scores = torch.tensor([p['score'] for p in proposals])
        if len(seg):
            seg, scores, _ = batched_nms(seg, scores, torch.zeros(len(seg)), **cfg.post_processing.nms)
        seg *= float(database[vid]['duration'])/x.shape[-1]
        if len(seg):
            seg, labels, scores = classifier(vid, seg, scores)
            output[vid] = [dict(segment=s.tolist(), label=label, score=float(score)) for s,label,score in zip(seg,labels,scores)]
        else: output[vid] = []
    result = dict(version='VERSION 1.3', results=output, external_data={})
    write_json(Path(args.work_dir)/'result_detection.json', result)
    evaluation = copy.deepcopy(cfg.evaluation); evaluation.prediction_filename = result
    # Generated sparse JSON preserves complete validation GT. Avoid loading an
    # obsolete source-server full-training annotation path even for evaluation.
    evaluation.ground_truth_filename = args.sparse_ann
    evaluator = build_evaluator(evaluation)
    if evaluation.get('thread', 16) == 1 and not evaluation.get('top_k'):
        # Same existing AP computation, without multiprocessing manager sockets.
        evaluator.mAP_result_dict = {}
        evaluator.wrapper_compute_average_precision(list(evaluator.activity_index.values()))
        evaluator.ap = np.stack([evaluator.mAP_result_dict[c] for c in evaluator.activity_index.values()], axis=1)
        evaluator.mAPs = evaluator.ap.mean(1); evaluator.average_mAP = evaluator.mAPs.mean()
        metrics = dict(average_mAP=evaluator.average_mAP,
                       **{f'mAP@{t}':m for t,m in zip(evaluator.tiou_thresholds, evaluator.mAPs)})
    else: metrics = evaluator.evaluate()
    evaluator.logging()
    write_json(Path(args.work_dir)/'metrics.json', {k:float(v) for k,v in metrics.items()})


def main():
    args = parse_args(); cfg = Config.fromfile(args.stage1_config); settings = Config.fromfile(args.settings)
    for key in ('generator_epochs', 'apl_calibration_epochs', 'icd_steps', 'icd_references_per_class',
                'joint_epochs', 'batch_per_gpu', 'aux_batch_per_gpu', 'renew_every',
                'max_candidates', 'max_pseudo', 'npl_n_pos', 'log_interval'):
        if settings[key] < 1: raise ValueError(f'{key} must be positive')
    if settings.refine_warmup < 0 or settings.mask_alpha < 0 or not 0 <= settings.ema_decay < 1:
        raise ValueError('Invalid warmup/mask/EMA settings')
    if args.data_path:
        for split in ('train', 'val', 'test'): cfg.dataset[split].data_path = args.data_path
    if args.block_list:
        for split in ('train', 'val', 'test'): cfg.dataset[split].block_list = args.block_list
    if args.external_classifier: cfg.post_processing.external_cls.path = args.external_classifier
    source = json.loads(Path(args.sparse_ann).read_text()); database = source['database']
    if Path(cfg.dataset.train.ann_file).name != Path(args.sparse_ann).name:
        raise ValueError('Use the recorded Stage1 resolved_config.py for this exact sparse split')
    if not cfg.model.backbone.custom.freeze_backbone or not cfg.model.backbone.custom.norm_eval:
        raise ValueError('This shared-feature benchmark requires the frozen Stage1 backbone')
    classes = sorted({a['label'] for info in database.values() if info['subset'] == 'training'
                      for a in info.get('annotations', []) if a['label'] != 'Ambiguous'})
    if not classes: raise ValueError('No observed semantic training classes')
    if args.dry_run:
        print(json.dumps(dict(method=args.method, stage=args.stage, semantic_classes=len(classes),
                              settings=settings.to_dict(), work_dir=args.work_dir,
                              stage1_checkpoint=args.stage1_checkpoint, sparse_ann=args.sparse_ann), indent=2)); return
    rank, world, device = distributed(args)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    if rank == 0:
        cfg.dump(str(Path(args.work_dir)/'source_config.py'))
        write_json(Path(args.work_dir)/'run_inputs.json', dict(**vars(args), resolved_settings=settings.to_dict()))
    cache = cache_features(cfg, args, database, rank, world, device); settings.length = cache['length']
    settings.cache_signature = cache['signature']
    if args.stage == 'cache':
        if dist.is_initialized(): dist.destroy_process_group()
        return
    model = build_model(cfg, args, classes, device)
    training = [v for v in cache['videos'] if database[v]['subset'] == 'training']
    data = Features(args.cache_dir, training, database)
    aux_file = Path(args.work_dir)/'stage2_model.pth'; pseudo_file = Path(args.work_dir)/'pseudo_initial.pth'
    reference = None
    if args.stage in ('generate', 'all'):
        if aux_file.exists() or pseudo_file.exists(): raise FileExistsError('Use a new work-dir; Stage2 artifacts already exist')
        labeled = [v for v in training if annotations(database, [v], classes, settings.length)[0]]
        auxiliary_training(model, Features(args.cache_dir, labeled, database), database, classes, settings, rank, world, device, args.seed)
        barrier()
        if rank == 0:
            if args.method == 'apl': reference = fit_icd(model, Features(args.cache_dir, labeled, database), database, classes, settings, device)
            torch.save(dict(model=model.state_dict(), reference=reference, method=args.method,
                            sparse_sha256=file_hash(args.sparse_ann)), aux_file)
        barrier()
    state = torch.load(aux_file, map_location=device, weights_only=False)
    if state['method'] != args.method or state['sparse_sha256'] != file_hash(args.sparse_ann):
        raise ValueError('Stage2 method/sparse split mismatch')
    model.load_state_dict(state['model']); reference = state['reference']
    if args.stage in ('generate', 'all'):
        distributed_generate(model, data, database, classes, settings, args, rank, world,
                             device, reference, 'initial')
    pseudo = torch.load(pseudo_file, map_location='cpu', weights_only=False)
    if args.stage in ('joint', 'all'):
        if (Path(args.work_dir)/'last.pth').exists() and not args.resume: raise FileExistsError('Use --resume or a new work-dir')
        model = joint_training(model, data, database, classes, settings, args, rank, world, device, pseudo, reference)
    if args.stage == 'evaluate':
        state = torch.load(args.checkpoint or Path(args.work_dir)/'last.pth', map_location=device, weights_only=False)
        model.load_state_dict(state['ema'])
    if rank == 0 and args.stage in ('evaluate', 'all'):
        evaluate(model, args, cfg, cache, database, classes, settings, device)
    barrier()
    if dist.is_initialized(): dist.destroy_process_group()


if __name__ == '__main__': main()
