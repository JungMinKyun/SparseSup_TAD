# IDRIS: ActivityNet sparse Stage2 + Stage3 (30 Slurm jobs)

총 30개 `.slurm`: NPL / APL / PseudoFormer / FuSTAL / GauFuse × 아래 6개 설정.
모두 fold1, seed42이며 기존 GT-only Stage1의 **epoch_9.pth (완료 epoch 10)**를
로드한다. Stage1 학습은 실행하지 않는다.

| label ratio | zero-video ratio | setting |
| --- | --- | --- |
| 8 | 88 | train8_zero88_fold1 |
| 8 | 92 | train8_zero92_fold1 |
| 16 | 76 | train16_zero76_fold1 |
| 16 | 84 | train16_zero84_fold1 |
| 32 | 52 | train32_zero52_fold1 |
| 32 | 68 | train32_zero68_fold1 |

## IDRIS 설정

참고 `refer_for_slurm/opentad_vmae_l_frozen_init0.slurm`의 설정을 유지했다.

- account `vfj@h100`, constraint `h100`, QoS `qos_gpu_h100-t3`
- GPU 4개, node 1개, node당 task 4개, task당 CPU 24개, `nomultithread`
- time **20:00:00**
- `module purge`, `arch/h100`, `cuda/12.1.0`, `cudnn/9.2.0.82-cuda`,
  `gcc/11.3.1`, `miniforge/24.9.0`, `conda activate opentad`
- `OMP_NUM_THREADS=1`, MASTER_PORT 설정, `set -x`
- stdout/stderr는 기존 `./NP_JZ_logs/anet/` 아래에 method/setting/job ID별 저장

참고의 VideoMAE-L/S config는 현재 repo의 해당 config와 동일하다. 각 설정의
실제 Stage1 resolved config를 `stage1_configs/`에 그대로 복사해 모델·전처리
구조를 보존했다. `configs/sparse_benchmark/anet_idris_4gpu.py`는 Stage3를
**5 epoch**, GPU당 branch batch 8로 지정한다. 따라서 4 GPU에서 global batch는
**branch당 32**이며, 이전 8 GPU × batch 4 설정과 같다.

## 서버로 옮길 입력과 기본 경로

프로젝트 root를 `OpenTAD_Anet/`으로 두고 다음 구조를 유지한다.

```text
OpenTAD_Anet/
  src/datasets/ActivityNet/200/                         # ActivityNet videos
  src/data/annotations/activitynet-1.3/                # annotation / classifier / block list
  exp/anet/adatad/gt_only/                             # 아래 6개 Stage1 run 디렉터리
  scripts/baseline_anno_fold/anet/slurms/
```

기본 Stage1 root는 `${OPENTAD_ROOT}/exp/anet/adatad/gt_only`이다.
다음 각 run 디렉터리의 `gpu8_id0/checkpoint/epoch_9.pth`를 배치한다.
`gpu8_id0`는 **기존 checkpoint의 저장 폴더명**이고, 새 작업은 4 GPU로 실행된다.

| setting | Stage1 root 아래 run 디렉터리 |
| --- | --- |
| train8_zero88_fold1 | `gt_only_frozen_train8_zero88_fold1_seed42/20261104_222530_3486477` |
| train8_zero92_fold1 | `gt_only_frozen_train8_zero92_fold1_seed42/20261105_000438_1481175` |
| train16_zero76_fold1 | `gt_only_frozen_train16_zero76_fold1_seed42/20261105_012530_3278950` |
| train16_zero84_fold1 | `gt_only_frozen_train16_zero84_fold1_seed42/20261105_035812_2649091` |
| train32_zero52_fold1 | `gt_only_frozen_train32_zero52_fold1_seed42/20261105_060021_1204364` |
| train32_zero68_fold1 | `gt_only_frozen_train32_zero68_fold1_seed42/20261105_102203_3392928` |

각 파일에 해당 경로가 지정되어 있고, 전체 매핑은 `stage1_mapping.json`에도 있다.
Checkpoint는 로컬 repo의 `exp/anet/adatad/gt_only/` 아래 기본 경로에 별도로
보관하며 Git에서는 제외한다. 서버에는 이 여섯 checkpoint를 별도로 전송해야
한다. 경로·크기·SHA256은 `stage1_checkpoint_checksums.json`에 기록한다. 참고 Slurm의
`pretrained/after_convert/checkpoint_ours_pretrained_0_adatad.pth`는 backbone
사전학습 파일이므로 Stage1 detector checkpoint 대신 사용하지 않는다.

영상·checkpoint 경로가 다른 경우 환경변수로 서버 경로를 지정할 수 있다.

```bash
export STAGE1_ROOT=/server/path/to/gt_only
export DATA_PATH=/server/path/to/ActivityNet/200
# 필요할 때만:
# export OPENTAD_ROOT=/server/path/to/OpenTAD_Anet
# export BLOCK_LIST=/server/path/to/missing_files.txt
# export EXTERNAL_CLASSIFIER=/server/path/to/cuhk_val_simp_7.json
```

한 작업에 대해서는 `STAGE1_CHECKPOINT`와 `STAGE1_CONFIG`도 직접 지정 가능하다.
여러 setting을 제출할 때 단일 checkpoint override가 남지 않도록 한다.
기본 경로에는 로컬 `/home/mingyun_jeong_cpu/...` 절대 경로를 사용하지 않는다.

## 실행

**Repo root에서 제출한다.** Slurm output directory는 batch script가 실행되기
전에 존재해야 하므로 서버에서도 먼저 생성한다.

```bash
cd /server/path/to/OpenTAD_Anet
mkdir -p NP_JZ_logs/anet

sbatch scripts/baseline_anno_fold/anet/slurms/anet_npl_train8_zero88_fold1_stage2_3.slurm
sbatch scripts/baseline_anno_fold/anet/slurms/anet_apl_train8_zero88_fold1_stage2_3.slurm
sbatch scripts/baseline_anno_fold/anet/slurms/anet_pseudoformer_train8_zero88_fold1_stage2_3.slurm
sbatch scripts/baseline_anno_fold/anet/slurms/anet_fustal_train8_zero88_fold1_stage2_3.slurm
sbatch scripts/baseline_anno_fold/anet/slurms/anet_gaufuse_train8_zero88_fold1_stage2_3.slurm
```

전체 30개를 제출하려면:

```bash
for job in scripts/baseline_anno_fold/anet/slurms/*.slurm; do
    sbatch "$job"
done
```

각 작업은 공통 `run_job.sh`를 통해 다음 단계를 순서대로 실행하며 실패 시 중단한다.

1. `cache`: 기존 Stage1의 frozen VideoMAE feature 추출 또는 완성된 cache 검증
2. `generate`: 해당 방법의 auxiliary calibration 및 Stage2 pseudo 생성
3. `joint`: Sparse GT + pseudo로 Stage3 **5 epoch**
4. `evaluate`: EMA detector의 ActivityNet validation 평가

각 단계는 `srun`으로 **네 Python worker를 직접** 실행한다. `SLURM_PROCID`,
`SLURM_LOCALID`, `SLURM_NTASKS`를 runner의 `RANK`, `LOCAL_RANK`, `WORLD_SIZE`로
전달한다. `srun` 안에서 다시 4-process torchrun을 실행하지 않는다.

동일 setting의 method들은 feature cache를 공유한다. 최초 추출을 `flock`으로
직렬화해 동시 cache 쓰기를 방지하고, 추출 후 Stage2/3은 method별로 실행한다.
`flock`은 shared cache가 있는 파일시스템에서 job 간 잠금을 지원해야 한다.
Cache 잠금을 기다리는 시간도 Slurm의 20시간에 포함된다.

기본 출력:

```text
exp/anet/sparse_benchmark/idris/<method>/<setting>_seed42/<SLURM_JOB_ID>/
exp/anet/sparse_benchmark/idris/cache/<setting>_seed42/
NP_JZ_logs/anet/JZ_OUTPUT_OT_anet_<method>_<setting>_s2s3_<jobid>.out
NP_JZ_logs/anet/JZ_ERROR_OT_anet_<method>_<setting>_s2s3_<jobid>.out
```

`WORK_DIR`, `CACHE_DIR`, `RUN_ID`도 환경변수로 변경할 수 있다. 기존 Stage2/3
artifact가 있는 work directory에는 덮어쓰지 않는다. Stage3는 신규 benchmark의
공통 fresh-AdamW 프로토콜이며 기존 legacy NPL의 optimizer continuation과 다르다.

## 제출 전 경로 검사

OpenTAD Conda 환경이 활성화된 상태에서 아래 명령을 실행한다. 입력 파일,
Stage1 config와 sparse split, 4-GPU batch 설정 및 5-epoch 설정을 확인하고
명령만 출력한다. module 로딩·srun·학습·출력 디렉터리 생성은 하지 않는다.

```bash
bash scripts/baseline_anno_fold/anet/slurms/anet_apl_train8_zero88_fold1_stage2_3.slurm --dry-run
```

Slurm 파일 생성·로컬 검증까지만 수행했다. IDRIS에 job을 제출하지 않았으며,
실제 CUDA/Slurm 실행과 20시간 내 완료 여부는 서버에서 확인해야 한다.
