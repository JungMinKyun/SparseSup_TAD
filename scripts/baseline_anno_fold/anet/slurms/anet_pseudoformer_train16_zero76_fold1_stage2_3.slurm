#!/bin/bash

#SBATCH --job-name="anet_pseudoformer_train16_zero76_fold1"
#SBATCH -A vfj@h100
#SBATCH -C h100
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu_h100-t3

#SBATCH --time=20:00:00
#SBATCH --output=./NP_JZ_logs/anet/JZ_OUTPUT_OT_anet_pseudoformer_train16_zero76_fold1_s2s3_%j.out
#SBATCH --error=./NP_JZ_logs/anet/JZ_ERROR_OT_anet_pseudoformer_train16_zero76_fold1_s2s3_%j.out

# IDRIS environment preserved from refer_for_slurm/opentad_vmae_l_frozen_init0.slurm.
# Local path/command check: bash THIS_FILE --dry-run (with an activated environment).
set -eo pipefail
if [[ ${1:-} != --dry-run ]]; then
    module purge
    module load arch/h100
    module load cuda/12.1.0
    module load cudnn/9.2.0.82-cuda
    module load gcc/11.3.1
    module load miniforge/24.9.0
    conda activate opentad
fi

export MASTER_PORT=${MASTER_PORT:-$((12000 + RANDOM % 20000))}
export OMP_NUM_THREADS=1
set -x

export METHOD="pseudoformer"
export TAG="train16_zero76_fold1"
export SEED=42
export OPENTAD_ROOT=${OPENTAD_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
# Preserve the original Stage1 directory layout when transferring the checkpoints.
STAGE1_ROOT=${STAGE1_ROOT:-$OPENTAD_ROOT/exp/anet/adatad/gt_only}
export STAGE1_CHECKPOINT=${STAGE1_CHECKPOINT:-$STAGE1_ROOT/gt_only_frozen_train16_zero76_fold1_seed42/20261105_012530_3278950/gpu8_id0/checkpoint/epoch_9.pth}
export STAGE1_CONFIG=${STAGE1_CONFIG:-$OPENTAD_ROOT/scripts/baseline_anno_fold/anet/slurms/stage1_configs/train16_zero76_fold1.py}
export BENCHMARK_SETTINGS=${BENCHMARK_SETTINGS:-$OPENTAD_ROOT/configs/sparse_benchmark/anet_idris_4gpu.py}

bash "$OPENTAD_ROOT/scripts/baseline_anno_fold/anet/slurms/run_job.sh" "$@"
