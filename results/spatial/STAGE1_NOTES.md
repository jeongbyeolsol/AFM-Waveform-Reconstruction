# Spatial Stage 1 — Naive Spatial Reconstruction 구현 노트

- 작성: 2026-12-18. 기준 지시서: `instruction.md` (Spatial Stage 1, Research Log 09 대상; 기준 commit `216e19e`).
- 코드 기준: HEAD `216e19e` + 미커밋 신규 파일. launcher가 suite마다 `source_snapshot.tar.gz`와 source hash를 기록한다.
- **실행 상태: 테스트, smoke, pilot, NHF 준비·분석, 학습·추론을 하나도 실행하지 않았다** (지시서 §0). 정적 검사만 했다: `python -m py_compile`, `bash -n`, 미정의 이름·import 대상의 AST 대조. 이 문서에는 실행 결과 수치가 없다. 아래의 parameter 수와 width는 closed form으로 계산한 값이며, 테스트(`test_param_counts_and_capacity_matching`)가 실제 모델과 대조할 예정이다.
- 실제 통과 여부는 사용자 run의 `checks.json`과 launcher log에 기록된다. Research Log 09는 사용자가 작성한다.

## 1. 범위

구현한 것:
- max-stride 공통 center 선택 (Stage 0 manifest 재사용 시도 → 실패하면 block-stratified seeded 선택)
- stride 1/4/16 및 random context
- Stage 1 train-only 정규화와 공유 학습 계획
- 11개 arm 학습과 milestone 평가 (train 진단 + val)
- LIN/PCHIP baseline, primary table, paired spatial-block bootstrap
- runtime 기록, 그림 01–08, `summary.md`, `checks.json`
- arm 단위 resume과 smoke gate 검증

구현하지 않은 것 (지시서 범위 밖):
- 복소수/위상 인코딩, similarity/attention, RAW/RES/POD/P-RES/LOO-RES 가중
- SPD, progressive reverse, OOF 후처리, learnable sampling, multi-scale
- F/B joint 입력, topography 입력, 새 NHF 파일, test 평가

## 2. 파일 (모두 신규; 기존 파일 수정 없음)

| 파일 | 내용 |
|---|---|
| `src/spatial/stage1_data.py` | `OFFSETS8`, `stride_blocks`, `select_common_centers` (재사용·층화 선택·QC), `random_contexts`, `selection_checks`, `distance_report`, `footprint_report`, manifest 입출력, `gather_split`, `sparse_context`, `union_index` |
| `src/spatial/stage1_model.py` | `SpatialP` (기존 `InterpolationResidualMLP`를 감싸 입력 projection만 확장), closed-form parameter 수, `match_width`, `reference_init`, `build_arm_model`, `weight_stats` |
| `src/spatial/stage1_train.py` | `make_plan` (공유 계획), `ArmInputs`, `train_arm`, `evaluate` (V 단위 hard DC), `sparse_only_check`, `timed_inference` |
| `src/spatial/stage1.py` | arm 해석 (`resolve_arms`), 사전 지정 비교쌍 (`comparisons`), `paired_rows`, `primary_table` |
| `src/spatial/plots_stage1.py` | 그림 01–08 |
| `experiments/spatial_stage1.py` | CLI: stage `prepare → train → report`, `--arms`, `--resume`, `--verify-gate` |
| `configs/spatial_stage1.yaml` | 전체 설정 (`modes.smoke` 포함) |
| `scripts/run_spatial_stage1.sh` | launcher |
| `tests/test_spatial_stage1.py` | 신규 테스트 24개 (§8 항목 1–7) |

재사용한 기존 API는 수정 없이 호출만 한다:
- `stage05.load_contract` (Stage 0 계약 검증)
- `data.BlockReader` (train/val만 허용, test 블록은 `TestReadError`), `eligible_center_mask`, `patch_blocks`, `assign_random_controls`, `read_xy_nm`
- `p_residual.p_forward`
- `probes.center_metrics`, `interp_linear_sparse`, `interp_pchip_sparse`
- `residual_similarity.block_bootstrap_rmse`
- progressive의 `build_model`, `AffineNorm`, `budget_code`, `get_objective`, `seed_everything`, utils

## 3. 데이터 설계

- **Center pool**
  - `eligible_center_mask(labels, R = max stride = 16)`: 33×33 window 전체가 grid 안에 있고 label이 하나여야 한다.
  - 모든 arm이 같은 center를 쓴다.
  - 각 stride의 이웃은 q_i = p + s·offset_i이고, `OFFSETS8`은 row-major 순서 (−1,−1), (−1,0), (−1,1), (0,−1), (0,1), (1,−1), (1,0), (1,1)이다.
  - wrap, clip, pad, 대체를 하지 않는다. grid 밖이면 예외를 낸다.
- **선택**
  - Stage 0 manifest는 세 조건이 모두 맞을 때만 그대로 재사용한다: 모든 center가 R=16에서 eligible, QC 통과, 수가 target과 동일.
  - Stage 0 center는 radius 2로 선택됐으므로, 실제 데이터에서는 새 선택이 될 가능성이 높다. 이 경우 `summary.md`에 "Stage 0/0.5 수치와 직접 비교 불가"라고 기록된다.
  - 새 선택: split block별 pool 크기에 비례해 largest-remainder로 quota를 나눈다 (tie는 낮은 id). block 안에서는 seed 42 permutation 순서로 QC(center + 24개 stride 이웃, F와 B 모두)를 통과한 후보를 채택한다.
  - target(1024/256)에 못 미치면 prepare가 **exit 3**으로 멈춘다. `eligibility_summary.json`에 pool, block별 quota, shortfall, 선택지가 남는다. 조건을 자동으로 완화하지 않는다.
- **Random context**
  - `assign_random_controls`를 재사용한다: seed 4201, 8 slot, 같은 split, 서로 다름, Chebyshev ≥ 32, 모든 segment에서 유효.
  - `min_chebyshev > max stride` 조건 때문에 center나 stride 이웃과 겹칠 수 없다. 부족하면 exit 3이고 완화하지 않는다.
- **F/B**: XY 목록은 하나이고, F 행 다음에 B 행이 오는 segment-major 순서다. context는 같은 segment의 값을 쓴다.
- **저장 범위 U**
  - context 값은 U = Ω(최대 학습 K)에서만 저장한다 (real 306, synthetic 128).
  - 평가 K ≤ 128의 mask는 모두 U의 부분집합이다 (nested 검증).
  - 미관측 sample 값은 구조적으로 입력 배열에 들어갈 수 없다.
- **정규화**: Stage 1 공통 center의 train 파형(F+B)만으로 scalar mean/std를 계산하고 모든 arm과 위치에 적용한다. Stage 0/0.5 정규화는 재사용하지 않는다.
- **QC와 test 보호**: BlockReader는 train/val label만 허용한다. `no_test_waveform_read`는 거부된 요청이 0건이고 캐시된 블록이 모두 train/val인지로 판정한다.
- **추가 산출물**: `context_manifest.csv.gz`에는 grid 좌표·offset·Chebyshev 거리·격자 Euclid 거리와 segment별 실제 q XY 및 center→q 거리(nm)가 들어간다. `geometry.json`에는 kind별 거리 분포가 들어간다.

## 4. 모델 (식)

정규화 단위 x̃ = (x − μ)/σ, mask m ∈ {0,1}^N, z = where(m, x̃, 0)이다.

- **SP-B0 (center-only P)**
  - p = LIN(z, m)
  - h = W_in [z, m, p] + b (3N 입력)
  - x̂ = p + Out(blocks(h, emb(c(K))))
  - 기존 P와 동일하다. `context="none"`이면 `base(...)`를 그대로 호출한다.
- **Context arm**
  - h = W_in [z, m, p] + b + W_ctx · C
  - C_i = where(m, ctx_i, 0)는 이웃 i의 sparse 관측이다. 집계 전후로 `torch.where`를 적용하고 곱셈은 쓰지 않는다. 미관측 위치의 NaN도 0이 된다.
  - UNIFORM: C = Σ_i (1/8) C_i (N차원, 학습 파라미터 없음)
  - WMEAN: C = Σ_i softmax(α)_i C_i, α ∈ R^8은 0으로 초기화
  - CONCAT: C = [C_1, …, C_8] (8N차원, slot 순서는 `OFFSETS8`)
  - 입력 차원: mean 계열 4N, concat 11N
- **초기화**
  - 같은 hidden을 쓰는 arm은 `reference_init`(seed 42 + `build_model`) 상태를 base에 복사한다.
  - W_ctx = 0, α = 0이다. 따라서 초기 출력은 SP-B0와 같다. zero-init head 때문에 초기 출력은 LIN과도 같다.
  - local concat과 random concat의 초기 state hash가 같다 (`concat_init_equal_local_random`).
- **α gradient의 성질**: α는 세 번째 update부터 움직인다 (2026-12-18 정정: 처음에는 "두 번째"로 잘못 적었다).
  - update 1: 출력 head가 0으로 초기화돼 있어 trunk와 W_ctx로 gradient가 가지 않는다.
  - update 2: W_ctx가 backward 시점에 아직 0이므로 ∂L/∂α = 0이다.
  - `test_wmean_logits_update_after_steps_uniform_fixed`가 이를 정확히 검증하고, history의 `alpha_grad_*` 열에도 기록된다.
  - run 검사 `wmean_logits_updated`는 update가 3회 이상일 때만 판정한다.
  - update가 3회 미만이면 (smoke: epoch당 1 update × 2 epoch) 판정 불가(None)로 두고, 대신 'α gradient와 logit이 정확히 0'인지 검증한다. 결과는 `wmean_logits_note`에 기록한다.
- **Hard DC**: 평가 시 V 단위로 x̂[Ω_K] = X[Ω_K]를 정확히 복사한다. 추론은 direct 방식이며 1 NFE이다.

### Arm과 parameter 수 (N = 612, hidden 128, depth 3, cond_dim 32, n_freq 6; closed form)

P(h) = 6h² + 2562h + 2116 (N = 612)이고, P(128) = 428,356이다.

| arm | context | stride | hidden | 입력 차원 | params |
|---|---|---|---|---|---|
| SP-B0 | none | – | 128 | 3N | 428,356 |
| SP-UNIFORM-S1 | uniform | 1 | 128 | 4N | 506,692 |
| SP-WMEAN-S1/S4/S16 | wmean | 1/4/16 | 128 | 4N | 506,700 |
| SP-CONCAT-S1/S4/S16 | concat | 1/4/16 | 128 | 11N | 1,055,044 |
| SP-RAND-CONCAT | concat | random | 128 | 11N | 1,055,044 |
| SP-CAP-MEAN | none | – | 147 (예상) | 3N | 508,384 (WMEAN 대비 +0.33%) |
| SP-CAP-CONCAT | none | – | 257 (예상) | 3N | 1,056,844 (CONCAT 대비 +0.17%) |

- CAP width는 `match_width`가 정한다. 탐색 범위는 hidden ∈ [128, 4096]이고, |count − target|을 최소화하며 tie는 작은 width를 택한다. 학습이나 val은 보지 않는다.
- 허용오차 ±2%를 벗어나면 prepare가 실패한다 (`capacity.allow_out_of_tolerance: false`).
- 위 147/257은 손으로 계산한 기대값이다. 실제 값은 `models/capacity_matching.csv`에 기록된다.

## 5. 학습·평가 설정 (`configs/spatial_stage1.yaml`)

- **기본 설정**
  - seed 42 (모델 초기화), plan_seed 42
  - 100 epoch, milestone 25/50/100, primary epoch 100 고정 (best checkpoint로 바꾸지 않음)
  - 학습 K: [306, 153, 128, 77, 64, 39, 32, 16]
  - batch 64, AdamW lr 1e-3, wd 0, clip 1.0, `full_mse`, teacher-forced
- **공유 계획 (`make_plan`)**
  - 전용 CPU `torch.Generator(plan_seed)`를 `train_model`과 같은 순서로 소비한다: epoch마다 `randperm`, batch마다 행별 `randint(len(budgets))`. 마지막 partial batch는 버린다.
  - epoch별 sha256은 `train_model`의 `batch_order_sha256`과 같다.
  - 모든 arm이 같은 plan을 소비하며, `consumed_plan_sha256`와 update 수로 검증한다.
  - pilot: 2048행 / 64 → epoch당 32 update, arm당 3,200 update.
- **평가**
  - K 16/32/64/128의 mask가 Stage 0 mask와 같아야 한다.
  - primary = val pooled missing RMSE의 K16/K32 평균(V; 표에서는 mV).
  - train 지표는 진단용으로 milestone에서만 계산한다. per-epoch val logging은 선택에 쓰지 않는다. test는 쓰지 않는다.
- **Bootstrap**: 64×64 grid block 단위로 XY group(F+B 합)을 재표집한다. seed 42, pilot 2000회, smoke 200회.
- **Runtime**: K=16 val 전체에 대해 warm-up 1 batch 후 1회 측정한다. host↔device 복사를 포함한다. 학습 시간과 peak GPU/RSS를 함께 기록한다.
- **smoke** (`modes.smoke`): train 48 / val 24 XY, 2 epoch, milestone [1, 2], primary 2, bootstrap 200, 전체 11 arm.
  - 96행 / 64이므로 epoch당 1 update이고 32행은 버려진다. 파이프라인 검증용일 뿐 연구 결과가 아니다.
  - smoke는 자체 center 선택과 정규화를 쓴다.

## 6. 사용자 판단이 필요한 사항

1. **Loss를 hard DC 전에 계산할지 후에 계산할지.**
   - 지시서 §5는 "full_mse (hard DC 이후 normalized waveform)"라고 적었다.
   - 기존 `train_model`은 DC 없이 raw 출력에 MSE를 계산한다.
   - 기본값은 기존 의미와 SP-B0 회귀 동일성을 유지하는 `train.loss_after_dc: false`다.
   - `true`로 바꾸면 where(m, x̃, x̂)에 MSE를 계산하며, 이는 관측 위치의 gradient를 0으로 만드는 것과 같다. 이 경우 SP-B0는 기존 P와 더 이상 같지 않으며, 해당 회귀 테스트는 `false` 기준이다.
   - pilot 전에 결정이 필요하다.
2. **Stage 0 center와의 비교 가능성.** 재사용 조건이 실패하면 새 center set이 되어 Stage 0/0.5 RMSE와 직접 비교할 수 없다. prepare 결과(`eligibility_summary.json`의 `selection.method`, `comparability`)를 보고 판단한다.
3. **R=16 공통 pool의 크기.**
   - 1024/256을 채우지 못하면 prepare가 멈춘다.
   - 선택지는 새 run에서 target을 낮추거나 max stride를 줄이는 것이다. 어느 쪽이든 사용자가 결정한다.
   - `--pilot --stage prepare`로 먼저 확인하기를 권장한다.

## 7. 가정과 한계

- **비교 해석의 한계**
  - CONCAT과 WMEAN은 같은 hidden에서도 parameter 수가 다르다. widened P는 구조가 다른 대조군이다. "정보 보존" 효과를 분리할 수 없다.
  - local과 random context는 거리, 배치, 상관이 함께 다르다.
  - stride 16은 dilated 3×3 context이며, 지도 전체를 보는 global context가 아니다.
  - 학습된 방향 가중치는 물성이 아니다.
- **실험 조건**
  - 단일 파일, 단일 seed, 파일 내부 spatial split이다 (held-out 파일 아님).
  - full-rate reference에는 측정 noise가 포함된다.
  - 1% 상대 이득은 탐색적 참고치이며 유의성 판정이 아니다.
- **관측량 가정** (`observed_footprint.json`)
  - 독립 center 측정이라면 center와 8 이웃으로 segment당 9K 관측이 필요하다.
  - 지도 전체를 같은 K로 이미 관측한 경우에는 기존 관측을 재사용하는 것이다.
  - 실측 속도 향상을 주장하지 않는다.
- **산출물 관리**
  - 기존 run은 덮어쓰지 않는다 (`run_dir.mkdir(exist_ok=False)`).
  - 미완 arm 디렉터리는 `.incomplete_<ts>`로 이름을 바꿔 보존한 뒤 새로 학습한다. checkpoint 중간에서 이어 학습하지 않는다.
  - resume은 config·code·mode·데이터 digest·plan hash가 모두 같을 때만 허용한다 (불일치 시 exit 4).
  - 새 arm을 학습하면 이전 report를 stale로 표시한다.

## 8. 실행 명령 (사용자가 직접 실행)

```bash
conda activate microscopy; mkdir -p logs/spatial; set -o pipefail
# 1) 테스트 + real-NHF smoke (전체 11 arm, 2 epoch)
bash scripts/run_spatial_stage1.sh --smoke 2>&1 | tee logs/spatial/stage1_smoke_$(date -u +%Y%m%dT%H%M%SZ).log
# 2) (권장) pilot 데이터 준비만: eligibility / shortfall / capacity 확인
bash scripts/run_spatial_stage1.sh --pilot --stage prepare 2>&1 | tee logs/spatial/stage1_prepare_$(date -u +%Y%m%dT%H%M%SZ).log
# 3a) 준비된 run 이어서 (smoke gate는 새로 실행하거나 --gate로 이전 smoke 지정)
bash scripts/run_spatial_stage1.sh --pilot --resume results/spatial/stage1/<prepare_run_id> \
     --gate results/spatial/stage1/<smoke_run_id> 2>&1 | tee logs/spatial/stage1_pilot_$(date -u +%Y%m%dT%H%M%SZ).log
# 3b) 또는 한 번에: 테스트 -> smoke gate -> pilot 전체
bash scripts/run_spatial_stage1.sh --pilot 2>&1 | tee logs/spatial/stage1_pilot_$(date -u +%Y%m%dT%H%M%SZ).log
# 중단 후 재개 (완료 arm은 건너뜀), 일부 arm만
bash scripts/run_spatial_stage1.sh --pilot --resume results/spatial/stage1/<run_id> --gate results/spatial/stage1/<smoke_run_id>
bash scripts/run_spatial_stage1.sh --pilot --resume results/spatial/stage1/<run_id> --stage train --arms SP-B0,SP-WMEAN-S1 --gate <smoke_dir>
# 테스트만
conda run -n microscopy python tests/test_spatial_stage1.py
```

- `--gate`는 이전 smoke run을 같은 code hash와 같은 base config로 `--verify-gate` 검증한다. 조건은 status complete이고 `all_invariants_pass`가 true인 것이다.
- launcher의 preflight 테스트: `test_spatial_stage1`, `stage05`, `stage0`, progressive 5개 suite.
- exit code:

| code | 의미 |
|---|---|
| 0 | 완료, 또는 요청한 partial |
| 1 | invariant 실패 또는 arm 실패 |
| 2 | 설정 오류 (arm·stride 불일치, 알 수 없는 `--arms`); run 디렉터리를 만들지 않음 |
| 3 | prepare blocker |
| 4 | resume 거부 또는 gate 무효 |

## 9. 성공·실패 판단

- **성공**: `checks.json`의 `all_invariants_pass=true`이고 `status=complete`이며 launcher가 exit 0으로 끝난다.
  - 포함 항목: 11 arm × milestone 완료, 같은 plan·update, 같은 초기화, context 열 0 초기화, parameter 수 일치, 가중치 유효, WMEAN logit 갱신, sparse-only (NaN 포함 섭동), hard DC 정확, 지표 유한, split·context 분리, random control, train-only 정규화, test 미판독, 필수 산출물 존재.
- **실패**: `failed` 목록, `failed_arms`, 각 arm의 `run_state.json` 사유, launcher log를 확인한다.
  - prepare blocker는 `data/eligibility_summary.json`의 `blocker` 필드를 본다.
- **결과 해석**: `eval/primary_ranking.csv`, `eval/paired_summary.csv` (사전 지정 질문별 Δ, 95% CI), `figures/`, `summary.md`. 가설의 결론은 자동으로 확정하지 않는다.

## 10. 수정 이력

### 2026-12-18 — 사용자 smoke 실행 후 (`tests/test_spatial_stage1.py` 17/22 통과, 5개 실패)

원인 (모두 코드·테스트 결함이며 데이터 문제가 아니다):
1. synthetic CLI 테스트가 stride를 `[1,2,3]`으로 바꾸면서 arm 목록은 config 기본값(S4/S16)을 그대로 넘겼다. 그 결과 prepare 끝의 `validate_arms`에서 `ValueError`가 났다.
2. 나머지 4개는 연쇄 실패였다. 실패한 e2e setup을 다른 테스트가 같은 run id로 다시 만들려다 `FileExistsError`가 났다.

조치:
- **테스트**
  - `_test_arms`가 같은 11-arm 설계의 stride를 바꾼다 (4→2, 16→3; id는 `-S2`/`-S3`). `--set arms=<JSON>`으로 넘긴다.
  - Stage 0 재사용 테스트(stride `[1,2]`)에서는 S16 계열을 뺀다.
  - `_e2e`는 한 번만 만들고, 실패하면 원인을 다시 보고한다.
  - 신규 테스트: `test_test_arms_mapping`, `test_cli_config_error_creates_no_run`.
- **CLI**
  - arm·stride·`--arms` 검증을 run 디렉터리 생성 **전**으로 옮겼다. 설정 오류면 exit 2이고 디렉터리를 만들지 않는다.
- **정적 검토 중 발견한 결함 (실행 전)**
  - `same_hidden_init_equal`이 항상 False가 되는 hash key 불일치: 참조 hash에도 `base.` 접두사를 붙였다.
  - 학습곡선 그림이 id에서 stride를 S1/S4/S16으로만 인식하던 것을 일반 정규식으로 바꿨다.
- **검증 상태**
  - 사용자 run에서 prepare는 synthetic에서 center 선택·random context·manifest·배열·정규화·plan까지 실행됐다.
  - train·report 경로는 이번 수정 뒤 사용자 재실행으로 처음 확인된다. 수정 후 테스트는 실행하지 않았다.

### 2026-12-18 — 두 번째 smoke (suite `20261217T165529Z_stage1_smoke_173965`)

- 테스트는 모두 통과했다: stage1 24/24, stage05 16/16, stage0 9/9, progressive 20/17/12/17/9.
- real-NHF smoke는 prepare·train·report를 끝까지 마쳤지만 `wmean_logits_updated=False` 하나로 `status=failed`가 됐다.
- **원인**: smoke는 96행 / batch 64로 epoch당 1 update, 총 2 update이다. 초기화 구조상 α는 update 3부터 움직이므로 logit 0은 예상된 결과다. 기록된 α gradient도 정확히 0이었다.
- **조치**: 검사를 update 수에 맞게 바꿨다. 3회 미만이면 판정 불가로 두고 이론값(정확히 0)을 검증한다. pilot(3,200 update)과 synthetic 테스트(6 update)에는 엄격한 검사가 그대로 적용된다.
- `ctx_proj_zero` 계산 시 나던 `requires_grad` 경고도 `.detach()`로 제거했다.
