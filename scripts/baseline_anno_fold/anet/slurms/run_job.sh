#!/usr/bin/env bash
# Shared IDRIS batch/worker entrypoint. Submit one of the 30 .slurm files.
set -euo pipefail
PROJECT_DIR=${OPENTAD_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$PROJECT_DIR"
PROJECT_DIR=$PWD
HELPER="$PROJECT_DIR/scripts/baseline_anno_fold/anet/slurms/run_job.sh"
PYTHON=${PYTHON:-python}
METHOD=${METHOD:?method is set by the .slurm file}
TAG=${TAG:?sparse setting is set by the .slurm file}
SEED=${SEED:-42}
STAGE1_CHECKPOINT=${STAGE1_CHECKPOINT:?Stage1 detector checkpoint required}
STAGE1_CONFIG=${STAGE1_CONFIG:?recorded Stage1 config required}
SETTINGS=${BENCHMARK_SETTINGS:-$PROJECT_DIR/configs/sparse_benchmark/anet_idris_4gpu.py}
SPARSE_ANN="$PROJECT_DIR/src/data/annotations/activitynet-1.3/annotations/activity_net.v1-3.min_${TAG}.json"
DATA_PATH=${DATA_PATH:-$PROJECT_DIR/src/datasets/ActivityNet/200}
BLOCK_LIST=${BLOCK_LIST:-$PROJECT_DIR/src/data/annotations/activitynet-1.3/raw_data/Anet_videos_15fps_short256/missing_files.txt}
EXTERNAL_CLASSIFIER=${EXTERNAL_CLASSIFIER:-$PROJECT_DIR/src/data/annotations/activitynet-1.3/classifiers/cuhk_val_simp_7.json}
RUN_ID=${RUN_ID:-${SLURM_JOB_ID:-dry_run}}
WORK_DIR=${WORK_DIR:-$PROJECT_DIR/exp/anet/sparse_benchmark/idris/$METHOD/${TAG}_seed${SEED}/$RUN_ID}
CACHE_DIR=${CACHE_DIR:-$PROJECT_DIR/exp/anet/sparse_benchmark/idris/cache/${TAG}_seed${SEED}}
export PROJECT_DIR METHOD TAG SEED STAGE1_CHECKPOINT STAGE1_CONFIG SETTINGS SPARSE_ANN
export DATA_PATH BLOCK_LIST EXTERNAL_CLASSIFIER RUN_ID WORK_DIR CACHE_DIR PYTHON
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1

command_for_stage() {
    COMMAND=("$PYTHON" -u "$PROJECT_DIR/tools/sparse_benchmark.py"
        --method "$METHOD" --stage "$1"
        --stage1-config "$STAGE1_CONFIG" --stage1-checkpoint "$STAGE1_CHECKPOINT"
        --sparse-ann "$SPARSE_ANN" --cache-dir "$CACHE_DIR" --work-dir "$WORK_DIR"
        --settings "$SETTINGS" --seed "$SEED" --data-path "$DATA_PATH"
        --block-list "$BLOCK_LIST" --external-classifier "$EXTERNAL_CLASSIFIER")
}

if [[ ${1:-} == --worker ]]; then
    stage=${2:?worker stage required}
    # srun starts four Python processes directly; do not nest torchrun inside it.
    export RANK=${SLURM_PROCID:?missing Slurm task rank}
    export WORLD_SIZE=${SLURM_NTASKS:?missing Slurm task count}
    export LOCAL_RANK=${SLURM_LOCALID:?missing Slurm local rank}
    # A site may expose just the task's own GPU through CUDA_VISIBLE_DEVICES.
    # It is then logical device 0, even when SLURM_LOCALID is 1, 2 or 3.
    if [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]; then
        export LOCAL_RANK=0
    fi
    command_for_stage "$stage"
    printf '[%s rank=%s local=%s] ' "$stage" "$RANK" "$LOCAL_RANK"
    printf '%q ' "${COMMAND[@]}"; printf '\n'
    exec "${COMMAND[@]}"
fi

case ${1:-} in ''|--dry-run) ;; *) echo 'Only --dry-run or --worker STAGE is supported' >&2; exit 2;; esac
[[ -f $PROJECT_DIR/tools/sparse_benchmark.py ]] || { echo 'Submit from the OpenTAD_Anet root or set OPENTAD_ROOT' >&2; exit 2; }
[[ ${SLURM_NTASKS:-4} == 4 && ${SLURM_JOB_NUM_NODES:-1} == 1 ]] || { echo 'Expected one node and four Slurm tasks' >&2; exit 2; }
for required in "$STAGE1_CHECKPOINT" "$STAGE1_CONFIG" "$SPARSE_ANN" "$SETTINGS" "$BLOCK_LIST" "$EXTERNAL_CLASSIFIER"; do
    [[ -f $required ]] || { printf 'Missing input: %s\n' "$required" >&2; exit 2; }
done
[[ -d $DATA_PATH ]] || { printf 'Missing video directory: %s\n' "$DATA_PATH" >&2; exit 2; }
"$PYTHON" - "$SETTINGS" "$STAGE1_CONFIG" "$SPARSE_ANN" <<'PY'
import sys
from pathlib import Path
from mmengine.config import Config
settings, source = (Config.fromfile(p) for p in sys.argv[1:3])
assert settings.joint_epochs == 5, 'IDRIS jobs require exactly five Stage3 epochs'
assert settings.batch_per_gpu == settings.aux_batch_per_gpu == 8, 'Four ranks must retain global batch 32'
assert Path(source.dataset.train.ann_file).name == Path(sys.argv[3]).name, 'Stage1 config/sparse split mismatch'
assert source.model.backbone.custom.freeze_backbone and source.model.backbone.custom.norm_eval
assert source.model.projection.in_channels == 1024 and source.model.rpn_head.num_classes == 1
PY
printf 'Method: %s\nSetting: %s\nStage1 checkpoint: %s\nStage1 config: %s\nWork: %s\nCache: %s\n' \
    "$METHOD" "$TAG" "$STAGE1_CHECKPOINT" "$STAGE1_CONFIG" "$WORK_DIR" "$CACHE_DIR"
if [[ ${1:-} == --dry-run ]]; then
    for stage in cache generate joint evaluate; do
        command_for_stage "$stage"
        printf '%s (srun x4): ' "$stage"; printf '%q ' "${COMMAND[@]}"; printf '\n'
    done
    exit 0
fi
export MASTER_ADDR=${MASTER_ADDR:-$(hostname)}
export MASTER_PORT=${MASTER_PORT:-$((12000+RANDOM%20000))}
mkdir -p "$WORK_DIR" "$(dirname "$CACHE_DIR")"
[[ ! -e $WORK_DIR/stage2_model.pth && ! -e $WORK_DIR/last.pth ]] || {
    echo 'Existing experiment artifacts; use a new RUN_ID/WORK_DIR to preserve the previous run' >&2; exit 2;
}
run_stage() {
    printf '\n========== %s START %s ==========\n' "$1" "$(date -Is)"
    srun --kill-on-bad-exit=1 --gpu-bind=none bash "$HELPER" --worker "$1"
    printf '========== %s OK %s ==========\n' "$1" "$(date -Is)"
}
# Jobs from different methods can share a cache, but extraction must be serialized.
# Acquire the lock once in the batch shell, before starting the four workers.
exec {CACHE_LOCK_FD}>"${CACHE_DIR}.lock"
printf 'Waiting for shared feature-cache lock: %s.lock\n' "$CACHE_DIR"
flock "$CACHE_LOCK_FD"
run_stage cache
flock -u "$CACHE_LOCK_FD"
exec {CACHE_LOCK_FD}>&-
run_stage generate
run_stage joint
run_stage evaluate
