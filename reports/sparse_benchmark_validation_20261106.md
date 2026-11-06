# ActivityNet sparse benchmark: implementation and validation

새 경로: `tools/sparse_benchmark.py`,
`opentad/models/semi_sup/sparse_benchmark_ops.py`,
`opentad/models/semi_sup/sparse_benchmark_model.py`,
`configs/sparse_benchmark/anet.py`,
`scripts/baseline_anno_fold/anet/sparse_benchmark/`.

기존 GT-only/NPL/THUMOS 코드와 실험 결과는 수정하지 않았다. 이전 검토에서
지적한 legacy PseudoFormer full-mode 오류를 그 경로에서 수정한 것이 아니라,
검증한 별도 benchmark 경로로 대체한 것이다. 새 실험에는 새 launcher를 사용한다.

## 반영한 구성

- NPL: 공통 feature/cache·Stage1 입력 검증·공동학습 경로에 기존 ranking과
  consistency를 통합. 단일 actionness 채널의 top-15 동작은 명시적으로 유지.
- APL: 공통 Stage1 weight를 유지한 ALQA calibration, semantic reference ICD,
  동일 구간 pooling의 reference/query, 동적 선별 및 GT+pseudo ALQA 학습.
  Calibration 동안 기존 detector weight는 고정하고 신규 quality head만 학습.
- PseudoFormer: sparse weak generator, RickerFusion, pre-pyramid snippet head,
  pseudo-only/scale-aware uncertainty mask, IoU-weighted focal/IoU regression,
  EMA proposal과 원본 weak proposal을 결합하는 epoch-wise refinement.
- FuSTAL: 같은 클래스의 서로 다른 영상이 반드시 포함되는 calibration batch,
  easy/hard in/cross-video contrastive loss, 전체 proposal pool의 summed-IoU
  support filtering, joint detector MIL/cls/reg, EMA label renewal.
- GauFuse: Gaussian weighted fusion, equality-constrained nonnegative L1 LP와
  equivalence averaging, signed Delta target loss, generator 업데이트 및 다음
  epoch detector supervision으로 전달되는 proposal renewal.

## 수행한 검증

사용 환경: `.conda_storage/envs/opentad`의 PyTorch 2.1.1+cu118,
SciPy 1.15.3, MMEngine 0.10.7. CUDA 장치는 현재 실행 환경에서 노출되지 않음.

- `python tests/test_sparse_benchmark.py`: 실제 OpenTAD 모델을 사용하는
  CPU 검증 **11개 통과**. LP 제약/비가용 해, signed Delta gradient 방향, cross-video loss,
  다섯 방법의 loss/backprop, calibration, pseudo 생성·version renewal,
  GT 보존 filtering, optimizer/EMA/active-pseudo 재개, CUHK classifier 및
  mAP evaluator, command entrypoint 경로를 검증한다.
  Cache adapter의 feature 일치 및 provenance 변경 시 재사용 거부도 검증했다.
- 각 방법의 실제 command entrypoint를 synthetic cached features로
  `--stage all --device cpu` 실행하여 Stage2→Stage3→validation artifact 생성 확인.
- 실제 train8/zero88 Stage1 `epoch_9.pth`와 기록된 config에서 다섯 방법의
  detector state load 검사 통과. 실제 크기 `[1,1024,192]` synthetic features로
  각 pseudo branch의 forward/backward 및 finite loss 확인.
- 여섯 실제 Stage1 checkpoint/config 쌍을 사용해 다섯 방법 × 여섯 설정,
  총 30개 launcher 명령의 `--dry-run` 통과. Shell 문법 검사 통과.

## 아직 검증하지 않은 것

- 실제 영상 decoding부터 frozen VideoMAE feature extraction까지의 CUDA 실행.
- CUDA 학습/전체 ActivityNet 실험/성능 수치.
- 다중 GPU 실행. 2-process torchrun smoke test를 시도했지만 현재 sandbox의
  `Operation not permitted` 소켓 제한으로 rendezvous 단계에서 시작하지 못함.
  서버에서 `tests/sparse_benchmark_ddp_smoke.py`를 실행해야 한다.
- 원 논문의 published score 재현이나 수치적으로 동일한 전체 알고리즘이라는 주장.

## 실험 해석

새 경로는 공통 frozen feature 위에서 named method의 핵심 pseudo 기법을
실제로 적용하는 **sparse adaptation**이다. Stage3는 모든 방법에 fresh AdamW,
고정 LR, 동일한 epoch/branch batch 규칙을 적용한다. 기존 NPL의 restored
optimizer 스케줄과 다르므로 두 버전의 결과를 같은 프로토콜로 섞지 않는다.
방법별 auxiliary calibration 비용과 ACP 제외, class-agnostic ICD adaptation,
epoch-wise refinement 등은 README에 명시했다. Synthetic smoke test의 mAP는
정확도 검증 자료가 아니며 실제 데이터 성능을 의미하지 않는다.

재현 명령, Stage1 manifest 예시, 서버 경로 override와 adaptation 상세는
`scripts/baseline_anno_fold/anet/sparse_benchmark/README.md`에 기록했다.
