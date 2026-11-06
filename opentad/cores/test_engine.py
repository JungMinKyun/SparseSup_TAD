import os
import copy
import json
import tqdm
import torch
import torch.distributed as dist

from opentad.utils import create_folder
from opentad.models.utils.post_processing import build_classifier, batched_nms
from opentad.evaluations import build_evaluator
from opentad.datasets.base import SlidingWindowDataset

def _move_to_device(data, device):
    if torch.is_tensor(data):
        return data.to(
            device,
            non_blocking=True,
        )

    if isinstance(data, dict):
        return {
            key: _move_to_device(value, device)
            for key, value in data.items()
        }

    if isinstance(data, list):
        return [
            _move_to_device(value, device)
            for value in data
        ]

    if isinstance(data, tuple):
        return tuple(
            _move_to_device(value, device)
            for value in data
        )

    return data

def eval_one_epoch(
    test_loader,
    model,
    cfg,
    logger,
    rank,
    model_ema=None,
    use_amp=False,
    world_size=0,
    not_eval=False,
):
    """Inference and Evaluation the model"""

    # load the ema dict for evaluation
    if model_ema != None:
        current_dict = copy.deepcopy(model.state_dict())
        model.load_state_dict(model_ema.module.state_dict())

    cfg.inference["folder"] = os.path.join(cfg.work_dir, "outputs")
    if cfg.inference.save_raw_prediction:
        create_folder(cfg.inference["folder"])

    # external classifier
    if "external_cls" in cfg.post_processing:
        if cfg.post_processing.external_cls != None:
            external_cls = build_classifier(cfg.post_processing.external_cls)
    else:
        external_cls = test_loader.dataset.class_map

    # whether the testing dataset is sliding window
    cfg.post_processing.sliding_window = isinstance(test_loader.dataset, SlidingWindowDataset)

    # model forward
    model.eval()

    model_device = next(model.parameters()).device

    result_dict = {}

    for data_dict in tqdm.tqdm(
        test_loader,
        disable=(rank != 0),
    ):

        # Move evaluation batch to the same device as model
        data_dict = _move_to_device(
            data_dict,
            model_device,
        )

        with torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        ):
            with torch.no_grad():
                results = model(
                    **data_dict,
                    return_loss=False,
                    infer_cfg=cfg.inference,
                    post_cfg=cfg.post_processing,
                    ext_cls=external_cls,
                )

        # update the result dict
        for k, v in results.items():
            if k in result_dict.keys():
                result_dict[k].extend(v)
            else:
                result_dict[k] = v

    result_dict = gather_ddp_results(world_size, result_dict, cfg.post_processing)

    # load back the normal model dict
    if model_ema != None:
        model.load_state_dict(current_dict)

    if rank == 0:
        result_eval = dict(results=result_dict)
        if cfg.post_processing.save_dict:
            result_path = os.path.join(cfg.work_dir, "result_detection.json")
            with open(result_path, "w") as out:
                json.dump(result_eval, out)

        if not not_eval:
            # build evaluator
            evaluator = build_evaluator(dict(prediction_filename=result_eval, **cfg.evaluation))
            # evaluate and output
            logger.info("Evaluation starts...")
            metrics_dict = evaluator.evaluate()
            evaluator.logging(logger)


# def gather_ddp_results(world_size, result_dict, post_cfg):
#     gather_dict_list = [None for _ in range(world_size)]
#     dist.all_gather_object(gather_dict_list, result_dict)
#     result_dict = {}
#     for i in range(world_size):  # update the result dict
#         for k, v in gather_dict_list[i].items():
#             if k in result_dict.keys():
#                 result_dict[k].extend(v)
#             else:
#                 result_dict[k] = v

#     # do nms for sliding window, if needed
#     if post_cfg.sliding_window == True and post_cfg.nms is not None:
#         # assert sliding_window=True
#         tmp_result_dict = {}
#         for k, v in result_dict.items():
#             segments = torch.Tensor([data["segment"] for data in v])
#             scores = torch.Tensor([data["score"] for data in v])
#             labels = []
#             class_idx = []
#             for data in v:
#                 if data["label"] not in class_idx:
#                     class_idx.append(data["label"])
#                 labels.append(class_idx.index(data["label"]))
#             labels = torch.Tensor(labels)

#             segments, scores, labels = batched_nms(segments, scores, labels, **post_cfg.nms)

#             results_per_video = []
#             for segment, label, score in zip(segments, labels, scores):
#                 # convert to python scalars
#                 results_per_video.append(
#                     dict(
#                         segment=[round(seg.item(), 2) for seg in segment],
#                         label=class_idx[int(label.item())],
#                         score=round(score.item(), 4),
#                     )
#                 )
#             tmp_result_dict[k] = results_per_video
#         result_dict = tmp_result_dict
#     return result_dict

def gather_ddp_results(world_size, result_dict, post_cfg):

    # ============================================================
    # Gather results only when DDP is actually initialized
    # ============================================================

    if (
        world_size > 1
        and dist.is_available()
        and dist.is_initialized()
    ):
        gather_dict_list = [
            None for _ in range(world_size)
        ]

        dist.all_gather_object(
            gather_dict_list,
            result_dict,
        )

        gathered_result_dict = {}

        for i in range(world_size):
            for k, v in gather_dict_list[i].items():

                if k in gathered_result_dict:
                    gathered_result_dict[k].extend(v)

                else:
                    gathered_result_dict[k] = v

        result_dict = gathered_result_dict

    # ============================================================
    # Single GPU:
    # result_dict is already complete, so no gathering is needed.
    # ============================================================

    # do nms for sliding window, if needed
    if (
        post_cfg.sliding_window is True
        and post_cfg.nms is not None
    ):
        tmp_result_dict = {}

        for k, v in result_dict.items():

            segments = torch.Tensor(
                [data["segment"] for data in v]
            )

            scores = torch.Tensor(
                [data["score"] for data in v]
            )

            labels = []
            class_idx = []

            for data in v:
                if data["label"] not in class_idx:
                    class_idx.append(
                        data["label"]
                    )

                labels.append(
                    class_idx.index(
                        data["label"]
                    )
                )

            labels = torch.Tensor(labels)

            segments, scores, labels = batched_nms(
                segments,
                scores,
                labels,
                **post_cfg.nms,
            )

            results_per_video = []

            for segment, label, score in zip(
                segments,
                labels,
                scores,
            ):
                results_per_video.append(
                    dict(
                        segment=[
                            round(seg.item(), 2)
                            for seg in segment
                        ],
                        label=class_idx[
                            int(label.item())
                        ],
                        score=round(
                            score.item(),
                            4,
                        ),
                    )
                )

            tmp_result_dict[k] = (
                results_per_video
            )

        result_dict = tmp_result_dict

    return result_dict