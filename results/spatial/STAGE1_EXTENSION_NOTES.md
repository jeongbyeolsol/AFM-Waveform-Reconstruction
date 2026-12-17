# Spatial Stage 1 Epoch Extension (Research Log 09-1) — 구현 노트

- 기준(parent): commit `5799be4a4fef35b9cc9643c771ce26274263fac0`, run `results/spatial/stage1/20261217T171345Z_stage1_pilot_185526`
- 지시서: `instruction.md` (Spatial Stage 1 Epoch Extension). 이 노트는 구현·검증 기록이며 연구 결과가 아니다.
- **300-epoch pilot은 실행하지 않았다** (사용자 실행 항목). 아래 수치는 모두 synthetic test 또는 real-NHF smoke(파이프라인 검증용) 결과다.

## 1. 범위

- SP-B0, SP-CONCAT-S1/S4/S16 네 arm을 parent와 같은 seed·초기화·plan으로 **epoch 1부터 300까지 새로 학습**한다. warm start, optimizer reset, LR scheduler는 없다.
- Weighted mean / uniform / random concat / capacity-matched P는 재학습하지 않는다. 이들의 100-epoch 결과는 역사적 참고일 뿐이며, 300 epoch에서 이 대조군에 대한 우위는 검증하지 않는다.
- 새 공간 결합 방식, loss 변경, SPD, progressive reverse, test 평가는 추가하지 않았다.

## 2. 파일 (모두 신규; 기존 Stage 0/0.5/1 파일은 수정하지 않음)

| 파일 | 역할 |
|---|---|
| `src/spatial/stage1_ext.py` | full checkpoint(저장/로드/identity 검사), `train_arm_resumable`, `truncated_plan`, curve summary, metric 비교 |
| `src/spatial/plots_stage1_ext.py` | figure 01–05 |
| `configs/spatial_stage1_extension.yaml` | 고정 설정(= parent), milestone, 비교 쌍, smoke subset |
| `experiments/spatial_stage1_extension.py` | prepare / train / report, `--verify-gate`, `--compare-runs` |
| `scripts/run_spatial_stage1_extension.sh` | launcher (`--smoke`, `--pilot [--gate]`, `--pilot --resume`) |
| `tests/test_spatial_stage1_extension.py` | synthetic 단위·CLI 테스트 (built-in runner) |

Stage 1 CLI(`experiments/spatial_stage1.py`)의 `Prepared`, `baseline_eval`, `forward_cfg`, `training_budgets`, `device_of`, `resolve_config`를 `importlib`로 불러와 **재사용**한다. 복사본이 아니므로 data digest 정의와 평가 정의가 parent와 같다.

## 3. 학습 루프와 checkpoint

### `train_arm_resumable` (= Stage 1 `train_arm`과 같은 연산 순서)

각 epoch e, 각 batch (rows, j)에 대해 다음을 수행한다.

```
m_t = mask(K_j), x_t = m_t ⊙ x0,  ctx = sparse_context(ctx_rows, U, m_t)
pred = model(x_t, m_t, code(K_j), ctx)
L = full_mse(pred, x0)                  (loss_after_dc = false)
AdamW(lr 1e-3, wd 0) step after clip_grad_norm(1.0)
```

- 그다음 `val_logging`(K별 direct+DC missing RMSE, 정규화 단위)을 기록한다.
- Stage 1 `train_arm` 대비 변경점은 셋이다.
  - 매 epoch 끝에 full checkpoint를 저장한다.
  - resume 경로가 있다.
  - α gradient 기록이 없다. concat/B0에는 α가 없고, 이 기록은 계산에 영향을 주지 않는다.
- Synthetic test로 확인한 사실: 중단 없이 학습하면 Stage 1 `train_arm`과 weights, loss, val logging, batch hash가 **bitwise 동일**하다(CPU, B0·concat).

### Full checkpoint (`stage1_ext_full_checkpoint_v1`)

| key | 내용 |
|---|---|
| `model_state`, `optimizer_state` | AdamW `step` / `exp_avg` / `exp_avg_sq` 및 param_groups |
| `epoch`, `updates`, `plan_cursor` | 완료 epoch, global update 수, `next_epoch = epoch + 1`, plan digest |
| `identity` | arm, run_id, config sha, data digest, plan sha, init sha. 하나라도 다르면 `ResumeRefused` |
| `consumed_epoch_sha256` | 소비한 epoch별 batch/K hash. resume 시 현재 plan의 prefix와 대조 |
| `rng` | torch CPU / CUDA / numpy / python 상태. checkpoint는 CPU로 load(RNG는 CPU ByteTensor) |
| `history`, `checkpoints`, `train_seconds` | 누적 기록 |

- 저장 위치는 `runs/spatial/stage1_extension/<run_id>/arms/<arm>/checkpoints/`이다(`runs/`는 `.gitignore`에 포함).
  - `last.pt`: 매 epoch 갱신, atomic write(tmp → `os.replace`).
  - `epoch_EEE.pt`: milestone마다 저장. concat checkpoint 하나가 약 12.7 MB다.
- Resume는 `last.pt`의 epoch 경계에서 이어간다.
  - checkpoint만 저장되고 milestone 평가가 끝나지 않은 경우, 해당 milestone checkpoint로 평가를 다시 실행한다.
  - `metrics_eEEE.csv`는 마지막에 쓰이므로 완료 표지로 쓴다.
- Run 단위 resume는 config sha, code sha, mode 중 하나라도 다르면 거부한다(exit 4).
- 재현성 한계: 같은 장비·같은 PyTorch에서는 synthetic(CPU)과 real smoke(ROCm GPU) 모두 resume 결과가 bitwise 동일했다. 다른 장비, CPU↔GPU, PyTorch/ROCm 버전이 다르면 bitwise 재현이 보장되지 않는다.

## 4. 데이터 계약과 100-epoch prefix (prepare 단계)

**Hard check (하나라도 실패하면 blocker, exit 3; 학습 없음)**

| check | 정의 |
|---|---|
| `parent_contract_ok` | parent가 참조한 Stage 0 contract 검증(`load_contract`) |
| `parent_data_sha_expected` | `P1.Prepared`가 manifest/배열/union index/정규화로부터 다시 계산한 data digest가 parent 기록 및 `ff42778b…`와 같음 |
| `parent_complete` | parent status = complete |
| `config_matches_parent` | 고정 키(seed, model, forward, plan_seed, batch, lr, wd, clip, loss, loss_after_dc, include_full_budget, max_batches, deterministic, cpu_threads, eval budgets/primary, bootstrap seed/block)가 parent resolved config와 같음 |
| `arm_strides_in_parent` | stride 1/4/16이 parent에서 준비된 stride임 |
| `normalization_recomputed_equal` | parent train 배열에서 다시 fit한 mean/std가 parent 값과 같음 |
| `plan_prefix_digest_ok` | 300-epoch `make_plan`(같은 generator, 100에서 재seed하지 않음)의 1–100 epoch digest가 parent plan 및 `6f9b0375…`와 같음 |
| `plan_prefix_history_ok` | parent의 **모든 arm history**(11 arm × 100 epoch)의 `batch_order_sha256`가 새 plan의 epoch hash와 같음 |
| `init_matches_parent` | 4개 arm의 초기 state hash가 parent `models/arms/<arm>.json`의 `init_sha256`와 같음 |
| `no_test_waveform_read` | 재구축 시 reader가 train/val block만 읽음(test 요청은 `TestReadError`) |
| `run_plan_prefix_ok` (pilot) | 실제로 학습에 쓰는 plan의 prefix digest가 parent plan과 같음 |
| `prefix_probe_plan_match` (smoke) | 아래 probe의 batch hash가 parent와 같음 |

**배열 출처와 subset**

- 배열은 parent raw cache(`runs/spatial/stage1/<parent>/data/{train,val}.npz`)를 **읽기 전용**으로 사용한다.
- cache가 없거나 `parent.force_rebuild: true`이면 parent manifest의 정확한 위치·순서로 `runs/spatial/stage1_extension/<run>/parent_rebuild/`에 다시 만들고, digest를 재검증한다.
- Smoke는 parent train/val XY group 중 seeded subset(64/32 group, F+B 함께)을 사용한다. 정규화·mask·context 정의는 parent와 같다.
  - smoke subset의 통계는 pilot data contract가 **아니다**. subset digest는 별도로 기록한다(`data/smoke_subset.json`, `parent_contract.json.used`).
- Smoke 전용 저비용 prefix probe: 전체 parent data와 전체 plan으로 4개 arm을 epoch 1만 학습한다. batch hash, train loss, val logging이 parent history와 `repr` 단위로 같은지 비교한다.

**Pilot 수치 재현 (informational, `checks.json.reproduction`)**

- milestone 25/50/100에서 weights sha와 parent milestone checkpoint를 비교한다. 다르면 max |Δw|를 계산한다.
- 같은 milestone에서 metrics의 최대 상대차를 계산하고 tolerance `metric_rel_tol = 1e-6`과 비교한다.
- 결과는 `eval/prefix_reproduction.csv`, `summary.md`, `checks.json.reproduction`에 숨김없이 기록한다.
- plan/data/config/init은 hard check지만, 수치 차이(비결정론 가능성)는 `all_invariants_pass`에 넣지 않고 보고만 한다.
- LIN/PCHIP baseline이 parent와 같은지는 hard check(`baselines_match_parent`)다.

## 5. 평가·보고 (report 단계)

- Milestone마다 다음을 수행한다.
  - train/val metrics(Stage 1 `evaluate`와 같은 정의: missing/full RMSE, MAE, per-wave, F/B stratum, exact hard DC, finite)를 계산한다.
  - val per-wave squared error를 raw에 저장한다.
  - primary epoch에서 sparse-only perturbation check와 추론 시간을 측정한다.
- `eval/` 산출물:
  - `milestone_ranking.csv`: milestone별 primary(= K16, K32 pooled missing RMSE의 산술평균) 및 K별 값. LIN/PCHIP 포함.
  - `paired_summary.csv`: 6개 쌍 × milestone × (primary, K별). Δ RMSE, 상대 개선율, 64×64 spatial-block bootstrap 95% CI(2000 draws, seed 42), 개선 XY 비율.
  - `arm_progress.csv`: milestone별 val/train primary, val−train gap, 직전 milestone 대비 변화. epoch 100→200→300 변화가 여기에 있다.
  - `curve_summary.csv`: 마지막 10/25 epoch의 logging curve 평균, 표준편차, 최소/최대, 변화, 최소제곱 기울기, 창 내 최저 epoch. 기술 통계만이며 수렴을 판정하지 않는다.
  - `runtime.csv`: params, updates, 학습 시간, epoch당 시간, 추론 처리량, peak GPU/RSS 메모리, 장비명, parent와 같은 장비인지 여부.
- Figure:
  - `01_learning_curves`: train loss와 val logging(log y), milestone 세로선.
  - `02_milestone_primary_rmse`: milestone별 primary와 LIN/PCHIP 수평선.
  - `03_rmse_by_K`: epoch 100과 300.
  - `04_paired_differences`: 왼쪽은 B0 기준 쌍, 오른쪽은 concat 간 쌍. y축은 독립이다.
  - `05_train_val_gap`
- 모든 figure에 mode/run tag가 붙는다. smoke figure에는 "SMOKE: not a research result"가 표시된다.
- Validation block은 10개뿐이고 단일 seed다. CI는 탐색적이며 seed 변동을 나타내지 않는다(summary에 명시).

## 6. 실행 명령

```bash
# 테스트 + real-NHF smoke (A: 3 epoch 연속, B: epoch 2에서 중단 후 resume, A와 B 비교)
bash scripts/run_spatial_stage1_extension.sh --smoke

# Pilot (사용자 실행): 테스트 -> gate 검증 -> 새 300-epoch pilot
conda activate microscopy
mkdir -p logs/spatial
set -o pipefail
bash scripts/run_spatial_stage1_extension.sh --pilot \
  --gate results/spatial/stage1_extension/<smoke_run_id> \
  2>&1 | tee logs/spatial/stage1_extension_pilot_$(date -u +%Y%m%dT%H%M%SZ).log

# 중단된 pilot 재개 (각 arm의 last.pt부터; config/code/mode가 다르면 거부)
bash scripts/run_spatial_stage1_extension.sh --pilot --resume results/spatial/stage1_extension/<pilot_run_id> \
  --gate results/spatial/stage1_extension/<smoke_run_id>
```

- Gate 조건: mode=smoke, status=complete, `all_invariants_pass=true`, code sha와 base config sha가 현재와 같음.
- 코드나 config가 바뀌면 smoke를 다시 실행해야 한다.
- Launcher 성공 조건: exit 0이면서 `checks.json`에 `all_invariants_pass=true`와 `status=complete`가 모두 있어야 한다.
- Runner exit code: 0 complete(또는 요청에 따른 partial), 1 invariant/arm 실패, 2 config 오류(run을 만들지 않음), 3 prepare blocker, 4 resume 거부 / gate 무효 / run 불일치.

## 7. 검증 기록

최종 launcher smoke: suite `runs/spatial/suites/20261217T181347Z_stage1ext_smoke_204058`, exit 0.

**테스트 (모두 통과)**

| suite | 결과 |
|---|---|
| `test_spatial_stage1_extension` | 16/16 |
| `test_spatial_stage1` | 24/24 |
| `test_spatial_stage05` | 16/16 |
| `test_spatial_stage0` | 9/9 |
| `test_progressive` | 20/20 |
| `test_progressive_v02` | 17/17 |
| `test_progressive_v03` | 12/12 |
| `test_progressive_v04` | 17/17 |
| `test_progressive_v041` | 9/9 |

- Extension 테스트는 합성 Stage 0 run 위에 합성 Stage 1 parent(4 arm, stride 1/2/3, 2 epoch)를 만들고 pilot 경로를 4 epoch로 실행한다(CPU).
- 이 테스트가 확인하는 것:
  - epoch 1–2의 weights, metrics, history가 parent와 bitwise 같다. 25/50/100 비교 코드 경로를 이것으로 검증한다.
  - LIN/PCHIP가 parent와 같다.
  - 중단(epoch 2) → arm별 재중단(epoch 3) → 재개한 run이 연속 run과 같다(`--compare-runs`).
  - config 변경 시 resume을 거부하고, 고정 키·digest·seed가 다르면 blocker를 낸다.
  - config 오류 시 run을 만들지 않는다.
  - `force_rebuild` 재구축 digest가 일치하고, test block 읽기를 거부한다.
  - gate 판정이 맞다.

**Real-NHF smoke**

| run | 구성 | 결과 |
|---|---|---|
| A `results/spatial/stage1_extension/20261217T181347Z_stage1ext_smoke_204058` (gate) | subset 64/32 XY, 3 epoch, 6 updates/arm, cuda (AMD 780M) | status complete, `all_invariants_pass=true`, 모든 hard check true |
| B `…_smoke_204058_resume` | SP-B0을 epoch 2에서 중단한 뒤 resume | complete, invariants pass |
| A vs B (`--compare-runs`) | 4 arm의 milestone weights, AdamW hash, history, metrics | `identical=true` |

- parent data digest `ff42778b…`와 100-epoch prefix `6f9b0375c2fd…`가 일치했다. parent 11 arm × 100 epoch의 batch hash도 모두 일치했고, init hash도 4 arm 모두 같았다.
- 전체 데이터 epoch-1 probe: 4 arm 모두 batch hash, train loss, val logging이 parent와 exact로 같았다(GPU, 같은 장비).
- Smoke 성능 수치는 해석하지 않는다.

**미실행**

- 300-epoch pilot(사용자 실행).
- 실제 데이터에서 milestone 25/50/100 parent 재현 비교: pilot에서만 계산되며, 결과는 `eval/prefix_reproduction.csv`에 기록된다.

## 8. 수정 이력

- 2026-12-18 (구현 중 검증)
  - `load_checkpoint`를 `map_location="cpu"`로 바꿨다. GPU로 load하면 CPU RNG ByteTensor가 GPU로 옮겨져 `set_rng_state`가 실패한다.
  - `parent.expected.*` 처리: YAML이 `"000…"`를 정수 0으로 읽으면, 기존 `or` fallback이 parent 값으로 **조용히 대체**했다(test `test_cli_blocker_on_wrong_expected_digest`에서 발견). 이제 `None`일 때만 parent 기록을 사용하고, 그 외 값은 문자열로 비교한다.
  - figure 04: dodge가 milestone 간격과 무관하게 1.5 epoch로 고정되어 짧은 smoke에서 음수 epoch로 밀렸다. 이제 최소 milestone 간격의 8%를 쓰고, B0 기준 쌍과 concat 간 쌍을 별도 패널로 그린다. figure 02/05의 x tick은 milestone으로 지정했다.
  - Launcher(smoke 이후): 같은 run dir가 RUN_DIRS에 중복 등록되던 문제를 고쳤다(출력만 영향). Runner의 `code_sha256`에는 launcher가 포함되지 않으므로 gate는 유효하다(`--verify-gate` 재확인: valid). 단, suite의 source snapshot에는 수정 전 launcher가 기록되어 있다.
