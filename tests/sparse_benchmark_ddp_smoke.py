"""Run with torchrun --standalone --nproc_per_node=2 ... --folder /tmp/unique."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from mmengine.config import Config
from test_sparse_benchmark import detector, runner, SparseBenchmarkModel


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--folder', required=True); args = parser.parse_args()
    rank, world, device = runner.distributed(SimpleNamespace(device='cpu'))
    root = Path(args.folder); root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    for method in ('npl', 'apl', 'pseudoformer', 'fustal', 'gaufuse'):
        work = root/method
        if rank == 0: work.mkdir(); (work/'features').mkdir()
        runner.barrier(); torch.manual_seed(7)
        database = {}
        for i in range(4):
            vid = f'v{i}'
            database[vid] = dict(subset='training', duration=32., annotations=[dict(segment=[3., 11.], label='A' if i < 2 else 'B')])
            if rank == 0:
                torch.save(dict(video_name=vid, features=torch.randn(8, 32), masks=torch.ones(32, dtype=torch.bool)), runner.feature_path(work, vid))
        if rank == 0: (work/'sparse.json').write_text(json.dumps(dict(database=database)))
        runner.barrier(); torch.manual_seed(7)
        settings = Config.fromfile(str(Path(__file__).resolve().parents[1]/'configs/sparse_benchmark/anet.py'))
        settings.update(dict(length=32, generator_epochs=1, apl_calibration_epochs=1, icd_steps=2,
            joint_epochs=2, batch_per_gpu=2, aux_batch_per_gpu=2, refine_warmup=1,
            max_candidates=20, max_pseudo=10, pre_score=0., confidence=0., apl_tau_neg=0.,
            apl_tau_icd=0., apl_promote_icd=0., thresholds=[.05], log_interval=100))
        opts = SimpleNamespace(method=method, cache_dir=str(work), work_dir=str(work), sparse_ann=str(work/'sparse.json'),
                               seed=7, resume=False, checkpoint=None)
        model = SparseBenchmarkModel(detector(method), method, 8, 2)
        data = runner.Features(work, database, database)
        runner.auxiliary_training(model, data, database, ['A', 'B'], settings, rank, world, device, 7)
        reference = None
        if method == 'apl':
            if rank == 0:
                reference = runner.fit_icd(model, data, database, ['A', 'B'], settings, device)
                torch.save(dict(model=model.state_dict(), reference=reference), work/'aux.pth')
            runner.barrier()
            state = torch.load(work/'aux.pth', weights_only=False)
            model.load_state_dict(state['model']); reference = state['reference']
        pseudo = runner.distributed_generate(model, data, database, ['A', 'B'], settings, opts,
                    rank, world, device, reference, 'initial')
        runner.joint_training(model, data, database, ['A', 'B'], settings, opts,
                             rank, world, device, pseudo, reference)
        checksum = torch.stack([p.detach().sum() for p in model.parameters()]).sum()
        gathered = [torch.zeros_like(checksum) for _ in range(world)]
        dist.all_gather(gathered, checksum)
        for value in gathered: torch.testing.assert_close(value, gathered[0])
        if rank == 0: print(f'DDP PASS {method}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': main()
