# Spatial Stage 0.5 — Predicted Interpolation Residual Similarity 구현 노트

- 작성: 2026-12-18. 기준 지시서: `instruction.md` (Spatial Stage 0.5, Research Log 08 대상; 기준 commit `1852a43`).
- 코드 기준: HEAD `1852a43` + 미커밋 신규 파일 (dirty). launcher가 run마다 `source_snapshot.tar.gz`와 source hash를 기록한다.
- 이 문서의 수치는 **smoke 결과**(train 48 / val 24 XY group, 2 epoch)와 synthetic 테스트 결과다. 연구 결과로 쓰지 않는다. **Pilot은 실행하지 않았다.**
- Research Log 08은 사용자가 작성한다. 이 문서와 run의 `summary.md`는 그 초안 재료다.

## 1. 범위

구현한 것:
1. Stage 0 데이터 계약 검증과 재사용
2. point-wise P 재학습 (full train, 고정 milestone 25/50/100)
3. 2-fold spatial-block OOF cross-fitting
4. P 예측 cache
5. residual descriptor: P-RES, LOO-RES, 진단용 ORACLE-E
6. 유사도 일치 분석: correlation, saturation, neighbour ranking, local-vs-random AUC, residual quality, milestone
7. Probe A / Probe B ridge probe
8. paired spatial-block bootstrap
9. 그림 01–08, `summary.md`, `checks.json`

미구현 (지시서 범위 밖): SCSE 신경망, phase rotation, learnable sampling, global context, progressive reverse, SPD, 다중 파일, test 읽기·평가, pilot 실행, Research Log 08 작성.

## 2. 파일 (모두 신규; 기존 파일 수정 없음)

| 파일 | 내용 |
|---|---|
| `src/spatial/residual_similarity.py` | `loo_residual`, `oracle_interp_residual`, `missing_index`, `corr_stats`, `auc_local_vs_random`, `neighbor_ranking` (tie 규칙), `block_bootstrap_rmse`, `block_bootstrap_pearson_diff` |
| `src/spatial/p_residual.py` | `train_p` (progressive `train_model` 재사용), `load_p`, `PPredictor` (sparse-only 추론, V 단위 hard DC), `assign_folds`, `fold_training_centers`, `min_chebyshev`, `PredictionCache`, `weights_sha256` |
| `src/spatial/stage05.py` | `load_contract` (Stage 0 계약 검증), `build_kctx`, `operational_chunk` / `oracle_chunk`, `weight_context`, `probe_arms`, `arm_features` / `fit_arm` / `arm_predict`, `require_oof`, `comparisons`, `paired_rows`, `primary_ranking` |
| `src/spatial/plots_stage05.py` | 그림 01–08 |
| `experiments/spatial_stage05.py` | CLI: stage `prepare → fit-p → oof → analyze`, resume, `--no-oracle`, `--compare-runs` |
| `configs/spatial_stage05.yaml` | 전체 설정 (`modes.smoke` 포함) |
| `scripts/run_spatial_stage05.sh` | launcher (`--smoke` / `--pilot`, `--stage`, `--resume`) |
| `tests/test_spatial_stage05.py` | 신규 테스트 16개 (§7 항목 1–10) |
| `results/spatial/STAGE05_NOTES.md` | 이 문서 |

수정하지 않은 것: `src/progressive/`, `src/spatial/` 기존 모듈 (`data`, `sparse`, `similarity`, `probes`, `stage0`, `analysis`, `plots`, `synthetic`), Stage 0 CLI·config·launcher·tests·results, progressive 전체, `AGENTS.md`, `PROJECT*.md`, `instruction.md`.

## 3. 실제 사용 설정 (`configs/spatial_stage05.yaml`)

- **Stage 0 run**: `results/spatial/stage0/20261217T141549Z_stage0_pilot_126264` (commit 7c392e7).
  - 이 run의 label map, centers, contexts, masks, normalization, POD basis를 그대로 쓴다. split을 재생성하지 않는다.
  - label map은 **검증 목적**으로만 재계산한다.
- **P model**: 참조 P run (`results/progressive/20261217T133830Z_airp_sweep_e100_110862_eval_e100_P`)의 effective config와 동일하다.
  - interpolation_residual / linear / xmp / zero_init, legacy encoding
  - hidden 128, depth 3, log_budget, cond_dim 32, n_freq 6, dropout 0
- **P forward**: nested_uniform + endpoints, explicit budgets [612, 306, 153, 128, 77, 64, 39, 32, 16].
  - 학습 K는 N을 제외한 8개다.
  - K = 16/32/64/128 mask가 Stage 0 mask와 같은지 prepare 단계에서 검사한다 (`masks.csv: matches_p_forward`).
- **P train**: full_mse, teacher_forced, 100 epoch, batch 64, lr 1e-3, wd 0, clip 1, seed 42, CPU thread 1, deterministic, device auto.
  - milestone는 [25, 50, 100]이고 primary는 epoch 100으로 고정한다.
  - `train_model`이 쓰는 `best.pt`는 사용하지 않는다.
- **OOF**: 2 fold, fold seed 42, buffer 2 (Chebyshev, grid cell), model seed = P seed (fresh init).
- **Similarity**: norm threshold 1e-12, saturation 0.99 / 0.999, analysis radius [1, 2] (R2는 진단), oracle-flat range 0.05.
- **Probe**: λ 0.01, β 4, scale floor 1e-8, probe radius [1].
  - descriptor는 Probe A/B 모두 RAW, RES, POD8, PRES, LOORES다.
  - β sweep은 끔 (`[]`).
  - bootstrap: seed 42, 2000 draws, 64×64 block.
- **smoke mode**: subset train 48 / val 24 (seed 42, Stage 0 pilot manifest의 부분집합), 2 epoch, milestone [1, 2], primary 2, bootstrap 200 draws.

## 4. 수식 ↔ 코드 대응

- **기호**: Ω_K = 공통 관측 index (오름차순, endpoints 포함), J_K = 여집합, Y_p = X_p[Ω_K].
  - full → sparse는 `SparseView.observe` 한 곳에서만 일어난다.
  - P_p = Interp_lin(Y_p)는 기존 `interp_linear_sparse`이고, 끝점 밖 외삽은 없다.
- **P 추론** (`PPredictor.predict`):
  - 입력: z = (Y − μ_P)/σ_P (Ω에만, 나머지 0), mask m, c = budget_code(K).
  - 출력 r(정규화 단위) → Xhat^P = μ_P + σ_P·r (V).
  - **V 단위 hard DC**: Xhat^P[Ω] = Y (bit-exact).
  - ehat = Xhat^P − P이며 ehat[Ω] = 0 (정확히).
  - μ_P, σ_P는 각 모델 자신의 train-only 정규화다: full P는 train center 전체, fold model은 자기 학습 center.
  - progressive validation loop는 DC를 정규화 공간에서 하지만, Stage 0.5 분석은 V 공간에서 DC한다.
- **P-RES**: cos(ehat_p[J], ehat_q[J]).
- **ORACLE-E** (진단 전용): e = X − P, cos(e_p[J], e_q[J]). P-RES와 같은 J를 쓴다 (`pres_oracle_same_J`).
- **LOO-RES**: `loo[j] = Y[j] − ((i[j+1]−i[j])·Y[j−1] + (i[j]−i[j−1])·Y[j+1]) / (i[j+1]−i[j−1])`, j = 1..K−2.
  - endpoints는 제외하고, 실제 비균일 index 간격을 쓴다.
  - K < 3이면 `DescriptorUnavailable`.
  - 관측점에서 정의되므로 ORACLE-E와는 표본별이 아니라 쌍 유사도 scalar로만 비교한다.
- **RAW / RES / POD8**: Stage 0 구현과 artifact를 그대로 쓴다 (`SparseRefFit`, Stage 0 POD basis의 `PODSparse` d=8).
- **Weight**: w = softmax(β·s) over valid pairs. invalid는 0이고, 전부 invalid면 uniform (fallback 기록).
  - MEAN은 R1 8 이웃 uniform이다.
  - random context는 같은 center의 matched random slot과 그 similarity를 쓴다.
- **Probe A**: F = [z_p, Σ w z_q], target (X − P)[J]/σ, x̂ = DC(P + σ·Ridge(F)).
- **Probe B**:
  - F_center = [z_p, ehat_p[J]/σ]
  - F_context = [Σ w z_q, Σ w ehat_q[J]/σ]
  - target (X − Xhat^P)[J]/σ
  - x̂ = DC(Xhat^P + σ·Ridge([F_center, F_context]))
  - μ, σ는 Stage 0 공통 정규화 (train center)다.
  - feature 차원: center = N, context arm = 2N, CENTER_DUP = 2N (차원 대조군이며 독립 정보는 아님).
- **Train / val 출처**:
  - train feature: OOF ehat. 각 위치는 자기 block을 제외한 fold model로 예측한다.
  - val feature: full P (primary epoch).
  - Probe B와 P-RES arm은 `train_source != "oof"`이면 fit을 거부한다 (`require_oof`).
- **Metrics**:
  - primary = val pooled missing RMSE를 K=16, 32에서 평균한 값.
  - pooled RMSE = sqrt(Σ 오차² / Σ 미관측 entry). mean-wave RMSE는 별도 열이다.
  - paired 비교의 RMSE 차이 CI는 spatial-block percentile bootstrap이다 (XY group F+B를 64×64 block 단위로 resample, `block_bootstrap_rmse`).
  - K별 행에는 기존 mean squared-error 차이 bootstrap도 함께 기록한다.
- **Neighbour ranking**:
  - Spearman은 average rank를 쓴다.
  - top-k는 값 내림차순이고, 동점은 낮은 slot이 먼저다 (row-major offset 순서).
  - 8개 이웃 쌍이 모두 valid인 center만 집계한다.
  - oracle-flat center (ORACLE-E cosine 범위 < 0.05)는 따로 집계한다.

## 5. OOF 설계

- **fold 할당**: Stage 0 split block (pilot 64×64) 중 train label이 있는 block에 fold id를 준다.
  - seeded permutation 후 greedy로 train center 수를 균형 맞춘다.
  - position의 fold = 그 block의 fold이므로, 같은 XY의 F/B는 자동으로 같은 fold다.
- **fold model M_f의 학습 center**: 다른 fold의 train center 중 fold f cell에서 Chebyshev > buffer(2)인 것.
  - buffer 때문에 제외된 수는 `data/fold_summary.json`과 `analysis/oof_membership.csv`에 기록한다.
- **학습 조건**: fresh init (같은 seed), 자체 train-only normalization, 같은 epoch/milestone, early stopping·선택 없음.
  - logging curve는 fold f의 train center로 계산하지만 선택에는 쓰지 않는다.
- **커버리지**: 모든 train center와 그 context 위치(R2 patch 24개 + random 24개)를 해당 block을 제외한 모델로 예측한다.
  - 커버리지가 완전하지 않으면 `oof_coverage_complete = false` → 실패.
- **Cache provenance** (`runs/.../cache/<tag>/<seg>_K<k>.json`): position hash, K, mask hash, checkpoint hash(들), fold-of-row hash, normalization hash, epoch, device.
  - provenance가 완전히 같을 때만 재사용한다.
- **pair 비율**: same-fold / mixed-fold 쌍 비율과 그 유사도 일치는 `similarity_summary.csv`의 `subset = fold_pair=same|mixed` 행에 있다.
- **완료 판정**: `--stage fit-p`만 끝난 run은 `run_summary.status = partial`이고 `checks.json`을 만들지 않는다.
  - analyze는 fit-p와 oof가 모두 완료되어야 실행된다 (아니면 exit 1).

## 6. 지시서 대비 차이 · 가정 (사용자 판단 필요 항목 포함)

1. **Fold model seed**: full P와 같은 seed 42를 쓴다 (fresh init). 다른 seed를 원하면 `oof.model_seed`를 정수로 바꾼다.
2. **Smoke subset의 정규화 / POD**:
   - smoke는 Stage 0 pilot의 정규화와 POD artifact를 그대로 쓴다. 이 artifact는 pilot manifest train 전체에서 계산된 train-only 값이다.
   - subset만으로 다시 계산한 값과 같다는 검사는 smoke에서 N/A다.
   - Stage 0 재현 검사 (LIN/PCHIP/CENTER/… vs Stage 0 metrics, 상대 오차 1e-9)는 full manifest에서만 hard check다.
3. **POD8 in Probe B**: 선택 항목이지만 기본으로 포함했다. 끄려면 `probe.descs_b`에서 제거한다.
4. **R2 probe arm**: 기본은 끔 (`probe.radii: [1]`). R2는 유사도 통계 (`analysis_radii`)에만 포함된다.
5. **β sweep**: 기본은 끔. 켜면 diagnostic_only로 표시되고 ranking에서 제외된다.
6. **Cache 형식**: ehat[J]를 float32 `.npy`로 저장하고 memmap으로 읽는다. 분석 계산은 float64다.
   - cache와 live 추론의 차이는 `p_cache_live_max_abs_diff_V`로 기록한다 (synthetic 3.7e-9 V, float32 반올림 수준).
7. **Checkpoint hash**: checkpoint 파일에는 run metadata(run_id 등)가 들어 있어서 run마다 파일 sha가 다르다.
   - 재현성 비교에는 가중치 텐서만의 `weights_sha256`을 쓰고, `--compare-runs`는 정확히 `sha256`이라는 이름의 key를 비교에서 제외한다.
8. **`paired_summary.csv`**: `diagnostic_only` 열을 추가했다 (ORACLE arm 포함 행 = True). summary.md의 주요 비교 표에서는 제외한다.
9. **추가 산출물**:
   - `analysis/oof_membership.csv`, `analysis/similarity_paired.csv`, `analysis/stage0_reproduction.csv`
   - `p_train/{full,fold0,fold1}_{history.csv,summary.json}`, `p_train/milestone_metrics.csv`, `p_train/oof_summary.json`
   - `data/*`, `run_state.json`, `run.log`, `launcher/<suite_id>/`
10. **Probe B의 과적합 위험**: feature 차원이 N(=612) 또는 2N이다.
    - pilot train은 2048 waveform이라 괜찮지만, smoke(96 waveform)와 synthetic(32 waveform)에서는 크게 과적합되어 val RMSE가 P_DIRECT보다 훨씬 나쁘게 나온다.
    - 이는 구현 오류가 아니다. 테스트에서 정확한 선형 target이 복원되는 것을 확인했다.
    - smoke 수치는 해석하지 않는다.
11. **Fold model의 학습 양**: fold model은 full P보다 학습 center 수가 적고 (약 절반 − buffer), optimizer update 수도 적다.
    - 따라서 train OOF ehat과 val full-P ehat의 분포가 다를 수 있다. Probe B train/val 차이를 해석할 때 고려해야 한다.

## 7. 검증

SMOKE_PLACEHOLDER

## 8. Pilot 실행 (사용자)

```bash
cd <REPO>
conda activate microscopy            # launcher는 내부에서 conda run -n microscopy 사용
mkdir -p logs/spatial
# 한 번에 (preflight tests → smoke gate → pilot 전체)
bash scripts/run_spatial_stage05.sh --pilot 2>&1 | tee logs/spatial/stage05_pilot_$(date -u +%Y%m%dT%H%M%SZ).log
# 또는 단계별
bash scripts/run_spatial_stage05.sh --pilot --stage fit-p 2>&1 | tee logs/spatial/stage05_fitp.log
bash scripts/run_spatial_stage05.sh --pilot --stage oof --resume results/spatial/stage05/<run_id> --skip-tests 2>&1 | tee logs/spatial/stage05_oof.log
bash scripts/run_spatial_stage05.sh --pilot --stage analyze --resume results/spatial/stage05/<run_id> --skip-tests 2>&1 | tee logs/spatial/stage05_analyze.log
```

- `<run_id>`는 `--stage fit-p` 실행이 끝날 때 출력되는 run 경로다 (`results/spatial/stage05/<suite_id>`).
- resume은 config, code hash, mode, Stage 0 계약 digest 중 하나라도 다르면 거부된다 (exit 4). 코드를 수정했다면 새 run을 시작해야 한다.
- 결과: `results/spatial/stage05/<run_id>/` (summary.md, checks.json, figures/, analysis/, probes/).
- 대용량: `runs/spatial/stage05/<run_id>/` (checkpoint, cache; gitignored), launcher 기록은 `runs/spatial/suites/<suite_id>/`.

COST_PLACEHOLDER
