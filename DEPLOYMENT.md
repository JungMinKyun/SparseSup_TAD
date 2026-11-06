# Git upload scope: IDRIS ActivityNet sparse benchmarks

이 checkout은 **30개 IDRIS Slurm의 Stage2/3 실행**에 필요한 파일만 Git에 포함하도록
`.gitignore`를 allowlist 방식으로 설정했다. 제외 파일도 로컬에는 그대로 남는다.
새 폴더/실험을 추가할 때는 필요한 경로를 `.gitignore`에서 명시적으로 허용한다.

## Git에 포함하는 파일

- `scripts/baseline_anno_fold/anet/slurms/`: 30 Slurm, 공통 helper,
  여섯 Stage1 resolved config, checkpoint mapping, 실행 안내
- `tools/sparse_benchmark.py`, `configs/sparse_benchmark/anet*.py`
- `opentad/`: 모델·dataset registry의 import 의존성을 보존하는 framework 소스,
  native extension의 Python/C++/CUDA/build 설정 소스
- ActivityNet sparse annotation 6개, category map, blocked-video JSON,
  missing-video 목록, validation CUHK classifier
- benchmark 테스트 2개, requirements, 설치 안내, 검증 기록, license
- Slurm log directory의 `.gitkeep`

여섯 annotation과 CUHK classifier는 필수 입력이므로 포함한다. annotation은
파일당 약 5–6 MiB, classifier는 약 23 MiB다. Checkpoint·영상과 달리 이번
실행용 Git payload에 포함하는 metadata다.

OpenTAD는 `opentad.models` 등의 package 초기화 시 여러 모델을 일괄 import한다.
ActivityNet/ActionFormer 파일만 남기고 나머지 framework Python 파일을 제외하면
import가 깨질 수 있으므로 소스 트리를 유지했다. 기존의 다른 dataset/실험
config와 launcher는 Git에서 제외했다.

## Git에서 제외하는 파일

- `pretrained/`, `exp/`, `exps/`, checkpoint 및 feature cache
- 영상, `src/datasets` symlink, 다른 dataset의 annotation
- 전체 training GT JSON, 이번 6개 설정 이외의 annotation
- `NJZ_logs/`, `server_logs/`, 기타 로그와 분석 결과, 대용량 reports
- notebook, plot, legacy 실험 및 reference Slurm/config
- 기존 GT-only 학습용/THUMOS/기타 launcher와 training tool
- `.so`, object 파일, extension build directory, Python cache

추적 중이던 제외 대상은 `git rm --cached`로 **index에서만** 제거했다.
파일을 디스크에서 삭제하거나 Git 이력을 재작성하지 않았다. 따라서 이미 원격
이력에 들어간 파일이 있다면 과거 commit에는 남는다.

## 서버에서 별도로 준비

1. Git checkout 후 OpenTAD Conda 환경을 준비한다.
2. 영상 데이터와 6개 Stage1 detector checkpoint를 별도 전송한다.
3. `src/datasets` symlink는 업로드하지 않으므로 `DATA_PATH`에 서버 영상 경로를 지정한다.
4. `.so`도 업로드하지 않는다. 기존 환경에서 아래 import가 안 되면 서버의
   PyTorch/CUDA 환경에 맞게 native extension을 설치한다.

```bash
python -c 'import nms_1d_cpu, Align1D, boundary_max_pooling_cuda'

# 필요한 경우, repo root에서 해당 환경의 CUDA toolkit/compiler로 빌드:
python -m pip install --no-build-isolation ./opentad/models/utils/post_processing/nms
python -m pip install --no-build-isolation ./opentad/models/roi_heads/roi_extractors/align1d
python -m pip install --no-build-isolation ./opentad/models/roi_heads/roi_extractors/boundary_pooling
```

기존 IDRIS `opentad` 환경에서 이 extension들이 이미 설치되어 있으면 재설치할
필요가 없다. 빌드 산출물은 계속 Git에서 제외된다.

```bash
export DATA_PATH=/server/path/to/ActivityNet/200
export STAGE1_ROOT=/server/path/to/gt_only
mkdir -p NP_JZ_logs/anet
bash scripts/baseline_anno_fold/anet/slurms/anet_apl_train8_zero88_fold1_stage2_3.slurm --dry-run
sbatch scripts/baseline_anno_fold/anet/slurms/anet_apl_train8_zero88_fold1_stage2_3.slurm
```

Checkpoint 디렉터리 구조·Slurm 실행 방법은
[Slurm README](scripts/baseline_anno_fold/anet/slurms/README.md)를 참고한다.

## Commit 전 확인

현재 원격 `origin`은 upstream `sming256/OpenTAD`를 가리킨다. 본인의 GitHub에
빈 `OpenTAD_Anet` 저장소를 만든 뒤 원격을 분리한다. 아래 `YOUR_ID`는 본인
계정으로 바꾼다. 원격 저장소는 README 등 초기 파일 없이 생성한다.

```bash
git remote rename origin upstream
git remote add origin https://github.com/YOUR_ID/OpenTAD_Anet.git
git add -A
git diff --cached --stat
git commit -m "Prepare ActivityNet sparse benchmarks for IDRIS"
git push -u origin main
```

본인 원격을 이미 설정한 뒤에는 `remote rename/add`를 반복하지 않는다.

```bash
git status --short
git add -A
git diff --cached --stat
```

이 정리 작업에서는 commit/push를 하지 않았다. 현재 staged deletion은 파일
삭제가 아니라 불필요한 기존 파일을 새 Git snapshot에서 제외하는 변경이다.

## 별도 보관한 Stage1 checkpoint

여섯 Stage1 detector checkpoint는 repo의 `exp/anet/adatad/gt_only/` 아래에
Slurm이 기대하는 원래 run 디렉터리 구조로 보관한다. Git에서는 제외되며,
서버에는 이 디렉터리를 별도로 전송해야 한다. 각 파일은 약 2.56 GB이고
전체는 약 15.37 GB이다. SHA256과 경로는
`scripts/baseline_anno_fold/anet/slurms/stage1_checkpoint_checksums.json`에 기록한다.
Git 업로드와 checkpoint 전송은 별도 작업이다.
