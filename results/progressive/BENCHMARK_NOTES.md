# Progressive track v0.1 → v0.2 — Cold/Dirac-inspired AFM 파형 복원 벤치마크 노트

> v0.2(2026-12-16) 변경 사항, 검증, smoke 결과는 §11에 있다. §1–§10은 v0.1 기록이며, v0.2에서 바뀐 부분에는 **[v0.2]** 표시를 붙였다. v0.3은 §12, v0.4 SPD는 §13, v0.4.1 SPD 확장 학습·진폭 통제 실험은 §14에 있다.

- 작성: 2026-12-16 · track `progressive` · 코드 `src/progressive/` (v0.1.0)
- 진입점 `experiments/01_progressive_benchmark.py` · 설정 `configs/progressive.yaml` · 테스트 `tests/test_progressive.py`
- 이 문서는 구현과 논문의 대응 관계, 설계 가정, 실행 방법, 미완료 항목을 기록한다. 연구 목적은 `PROJECT.md`, 작업 범위는 `instructions.md`를 따른다(두 문서는 공개 저장소에 포함되지 않음).

## 1. 벤치마크 문헌 확인 결과 (§1.1)

두 공식 저장소 모두 **license가 없다**(GitHub API `license: null`, `LICENSE` 404; 2026-12-16 확인). 따라서 코드는 한 줄도 복사하지 않았고, 아래 식은 논문 본문에서 확인한 범위만 참고했다. 공개 본문 수식이 이미지라 수식 *내용*을 직접 확인하지 못한 항목은 "미확인"으로 표시한다.

### 1.1 Shen et al., Sci. Rep. 14, 21877 (2024) — K-space Cold Diffusion

| 항목 | 논문에서 확인한 내용 | 본 구현(AFM)의 대응 / 변경 |
|---|---|---|
| 관측 모델 | Eq. 6 MR acquisition(Fourier + noise), Eq. 7 binary mask(Hadamard) undersampling | k-space 대신 **파형 sample-index 영역**에서 실제 측정점을 고른다. Fourier 계수는 선택하지 않는다. |
| 열화 | Eq. 8: t에 따라 바뀌는 mask. t=0은 full sampling, 마지막 단계는 최종 mask의 zero-filled 상태. 본문 표현은 "without noise" | `D_t(x0) = m_t ⊙ x0`, noise 없음(`noise_std≠0`이면 `NotImplementedError`). |
| mask schedule | 샘플링 비율이 t에 대해 선형. 최종 mask의 여집합에서 t/T 비율만큼 random subset 선택. T=125/250/1000 비교(Table 3). **nesting 여부는 미확인** | explicit budget list(기본) 또는 exponential/linear. 공유 priority 순열의 prefix를 쓰므로 **모든 K에서 nesting이 보장**된다. |
| 학습 | Eq. 3 L1 loss, x0 예측. k-space 형태는 Eq. 9 | 기본 MSE(`full_mse`). L1은 미구현. |
| 샘플링 | Eq. 5 = Cold Diffusion improved sampling. 본문에 측정값 재삽입(DC) 언급 없음. single sampling 사용 | `cold`: nested binary mask에서 Eq. 5 형태를 그대로 쓰고 **hard DC를 추가**(본 연구의 변경). |
| 모델 | 2D U-Net(4 levels, 64 ch) | 작은 residual MLP(1D, 길이 N). |
| 생략 | 2D/complex k-space, U-Net, ACS center line, 다중 샘플 평균, MRI 성능 수치 비교 | — |

### 1.2 Fabian, Tinaz, Soltanolkotabi, ICML 2024 (PMLR 235) — DiracDiffusion

| 항목 | 논문에서 확인한 내용 | 본 구현(AFM)의 대응 / 변경 |
|---|---|---|
| 열화 계열 | Def. 3.1 severity, Def. 3.2 `A(0,x)=x`이고 t에 대해 단조 증가, Def. 3.3 SDP `y_t = A_t x0 + z_t`, `z_t~N(0,σ_t²I)` | `A_t = m_t ⊙ ·`(binary point removal), `σ_t = 0`인 **특수한 경우만** 다룬다. |
| 학습 | Eq. 7 Φ_θ parameterization, Eq. 8 denoising loss, **Eq. 10 IR loss** `E[w_t‖A_τ Φ_θ(y_t,t) − A_τ x0‖²]`, `τ = max(t−Δt, 0)` | `incremental`: `‖m_s ⊙ (x̂−x0)‖²/K(s)`. s는 schedule의 바로 다음 덜 열화된 상태(Δt = 1 step), weight는 `1/K(s)`. |
| 역과정 | Eq. 4 reverse SDE 이산화(IR + denoising + noise term), Eq. 5/9 incremental reconstruction, Algorithm 1 | σ=0이고 score/noise term이 없으면 IR update `y_t − A_tΦ + A_sΦ`는 `cold`와 같은 식이 된다. score 모델은 없다. |
| 보장 | Def. 3.5 consistency, Thm. 3.6(정확한 score/IR 등 이상적 조건에서 data consistency 보장) | 보장을 재현했다고 주장하지 **않는다**. 실제 관측 보존은 매 단계 hard DC(`where(m_obs, y_obs, ·)`)로 강제한다. |
| 실험 | Gaussian blur, **non-binary**(smooth Gaussian) inpainting mask, NCSN++ | binary mask만 다룬다. |
| 생략 | score/SDE, noise schedule, early stopping(Sec. 3.7), perception metric, guidance(App. B) | 각 단계 trajectory는 저장할 수 있다(early stopping 분석의 기반). |

### 1.3 본 구현의 역과정과 Cold Diffusion 알고리즘의 관계

- `cold`: Bansal et al. Cold Diffusion의 improved sampling(Algorithm 2) 형태 `z_s = z_t − D_t(x̂) + D_s(x̂)`. nested binary mask에서는 `where(m_s & ~m_t, x̂, z_t)`와 정확히 같다(테스트에서 수치 확인). 부동소수 상쇄를 피하려고 where 형태로 구현했고, 앞 단계에서 생성한 값은 고정된다.
- `refresh`: Cold Diffusion의 naive sampling(Algorithm 1) `z_s = D_s(x̂)`에 원 관측 hard DC를 더한 형태이며, PROJECT.md의 제안 변형이다. 생성값은 매 단계 다시 추정된다.
- Bansal et al.의 알고리즘 번호는 이번 세션에서 원문을 다시 열람해 확인하지 않았다(기존 지식 기반).

## 2. Forward 정의 (가장 중요한 부분)

표기: `N` = 파일에서 검사한 파형 길이(대표 파일 612), `K` = 실제 측정점 수, `t=0`은 full rate(K=N), `t=T`는 K_min. t는 열화 단계이며 AFM 측정 시간이 아니다.

```
D_t(x0) = m_t ⊙ x0,   m_t ∈ {0,1}^N,   ‖m_t‖₀ = K(t)        (zero-fill은 placeholder; mask를 항상 함께 전달)
```

- **Schedule**: explicit budget list가 기본이다(`[612,306,153,128,77,64,39,32,16]`). 중복은 제거해 기록하고 T와 `t/T`를 다시 정의한다. max≠N, min≠K_min, 내림차순 위반이면 조용히 고치지 않고 `ValueError`를 낸다. exponential/linear는 끝점을 정확히 맞춘다.
- **Pattern**
  - `nested_uniform`: 끝점 {0, N−1}에서 시작해, 가장 긴 열린 구간 (a,b)의 `floor((a+b)/2)`를 차례로 추가한다. 동률이면 **왼쪽 끝 a가 작은 구간을 먼저** 고른다. 순서 앞부분은 `[0, 611, 305, 458, …]`이다. 모든 K가 같은 순열의 prefix이므로 nesting이 보장된다.
  - `nested_random`: seed를 고정한 순열(끝점 우선). nested다.
  - `independent_uniform`: K마다 따로 `round_half_up(linspace(0,N−1,K))`. 각 K에서는 균일하지만 **nested가 아니므로** progressive 역과정은 이를 거부한다(direct 비교 전용).
- **균일성과 nesting의 trade-off(실측, N=612)**: `nested_uniform`의 간격 min/max는 K=16에서 38/76, K=17에서 38/39, K=32에서 19/38, K=33에서 19/20, K=64에서 9/19, K=65에서 9/10, K=128에서 4/9, K=129에서 4/5이다. 2^j+1 꼴이 아닌 K에는 2배 간격이 남는다. `independent_uniform`의 간격은 K=16에서 40/41로 거의 균일하다.
- **Conditioning** `c(K) = log(N/K)/log(N/K_min)`(기본). `linear_budget`과 `none`(ablation)도 지원한다. schedule에 없는 K(held-out)는 c를 보간한 값이 된다.
- **검증**(매 run마다 `forward/forward.json`에 기록): K=1..N 전체에서 exact K와 binary 여부, nested pattern의 nesting, K≥2에서 끝점 포함, `m_0 = 1`.

## 3. Reverse 정의

`y_obs = m_obs ⊙ x0`(최초 실제 관측), `z`는 현재 상태, `m_t`는 현재 활성 mask이다. `s<t`는 덜 열화된 상태이며 skip을 허용한다.

| 방법 | 식 | NFE |
|---|---|---|
| Direct | `x = where(m_obs, y_obs, R(y_obs, m_obs, c(K_obs)))` | 1 (K=N이면 0, identity) |
| Cold | `x̂=R(z,m_t,c(K_t)); z ← where(m_s & ~m_t, x̂, z); z ← where(m_obs, y_obs, z)` | 경로의 전이 수 |
| Refresh | `x̂=R(z,m_t,c(K_t)); z ← where(m_s, x̂, 0); z ← where(m_obs, y_obs, z)` | 경로의 전이 수 |

- 경로: `[K_obs] + (schedule 중 K_obs보다 큰 budget)`이며 오름차순이고 마지막은 N이다. `reverse_steps=n`이면 전체 경로에서 `round_half_up(linspace)` 위치를 고른다. 실현할 수 없는 NFE(예: K=128에서 4)는 **건너뛰고 기록**하며, 경로가 같은 설정(K=96의 4와 all)은 한 번만 평가한다.
- 검증(`reverse.validate_path`): 시작 mask가 `m_obs`와 정확히 같은지, 마지막 mask가 all ones인지, 각 단계의 popcount가 K와 같은지, `m_obs ⊆ m_s`인지, cold라면 `m_t ⊆ m_s`인지 확인한다. 위반하면 `ValueError`.
- 생성값은 실제 측정으로 취급하지 않는다(`m_obs`는 갱신하지 않음). 최종 결과는 V 단위로 한 번 더 hard DC를 적용하므로 관측점 오차는 정확히 0이다.
- 학습 손실(`objectives.py`)과 추론 알고리즘(`reverse.py`)은 분리되어 있다. 모델 대신 `predict(z, m, k)` callable을 받으므로 oracle 테스트와 다른 모델로 교체가 가능하다.

## 4. 모델·학습

- `ResidualMLP`: 입력 `[x_t ⊙ m_t, m_t]`(2N) → hidden → residual block × depth(LayerNorm, GELU, budget embedding을 더함) → N. 출력은 normalized 단위의 full-rate x̂0이다. 기본값은 hidden 128, depth 3(350,020 parameters). 모델 registry는 `MODELS`.
- 학습(teacher forcing): sample마다 학습 budget 집합(기본: schedule에서 K=N 제외)에서 균일하게 K를 뽑는다. checkpoint는 **validation만** 보고 고른다(direct+DC의 미관측 RMSE를 budget별로 평균). `eval.heldout_budgets=[24,48,96]`은 schedule에 없으므로 학습에 쓰이지 않는다. 결과 CSV의 `heldout` 열로 구분한다.
- 정규화: **train split만으로** 계산한 전역 scalar affine `(x−μ)/σ`(`data/normalization.json`). 평가할 때는 V로 역변환한다.
- **[v0.2]** 선택 옵션 두 가지를 추가했다(기본값은 v0.1과 같은 동작): `train.state_mode: rollout`(rollout-aware 학습), `model.name: interpolation_residual`(보간 + residual). 자세한 내용은 §11.2.

## 5. 데이터·split (실제 확인한 사실)

- 7개 NHF 모두 `group_0000/subgroup_000{0,1}/dataset_0018`(scan_forward/backward)이고, int16 `[−32767, 32767]` → `[−5, 5]` V, 512×512 위치, N=612, chunk (612,), Free Wave 612다.
- 파일마다 다른 값: deflection sensitivity 124.15–136.33 nm/V, spring constant 0.2858–0.3399 N/m. **scan pitch도 다르다**: 대표 파일과 `106.0deg_2026-02-22`은 0.0391 µm, `106.0deg_2026-02-23_12-57-24`와 `95.41deg_2026-02-23_11-41-17`은 0.0098 µm.
- F/B 동일 index의 scalar XY 거리(p99, pitch 단위): 대표 파일 0.86, `106.0deg_02-22` 0.73, 위 0.0098 µm 파일 두 개 0.073. 사용할 때마다 `fb_offset_check`로 검사하며, `max_fb_offset_pitch=2.0`을 넘으면 F/B를 짝짓지 않고 실패한다.
- `spatial_block`: 64×64 block을 seed로 섞어 train/val/test에 0.7/0.15/0.15로 배정하고, 다른 split과 Chebyshev 거리 2 이내인 위치는 buffer로 제외한다. F/B는 같은 position group이므로 항상 같은 split에 들어간다(매 run 검사). split은 값을 읽기 전에 정하고 `data/split_manifest.csv`에 저장한다.
- `file`: 파일 단위 holdout. 07–09 로그는 대표 파일만 분석했으므로 나머지 6개 파일은 이 저장소 기준으로 미탐색 파일이다.
- 범위 밖이거나 nonfinite인 raw sample이 있으면 position 전체(F와 B 모두)를 제외하고 개수를 기록한다(`out_of_range: error`면 실패). 대표 파일 smoke subset에서는 0건이었다(읽은 subset만 검사한 결과).

## 6. 평가 규칙

- **[v0.2]** 평가 subset은 위치 group(같은 파일·같은 storage block의 F와 B) 단위로, `eval.subset_seed`로 비복원 추출한다(§11.1). v0.1의 `test_idx[:cap]` 규칙은 저장 순서에 따라 F/B가 불균형(smoke에서 F76/B52)했으므로 **v0.1과 v0.2의 smoke 수치는 서로 비교할 수 없다**.
- 모든 방법은 동일한 test waveform, 동일한 mask, V 단위로 평가한다. 보간 방법은 관측 구간 안에서만 보간하고 바깥은 가장 가까운 관측값을 유지한다(nested 패턴은 끝점을 포함하므로 해당 없음). K<2이면 실패시킨다.
- 지표: RMSE/MAE(전체, 미관측; K=N이면 미관측 지표는 NA), 관측점 최대 절대오차, mean voltage 오차, peak-to-peak 오차, NFE, 경로, wall time(CPU, `torch_cpu_threads`를 기록).
- 특징 지표: 07의 reference fit(core 40..571, non-circular integer shift ≤40, a≥0)을 batch로 재구현했다(`features.py`). 07 원본 `ReferenceFit.fit`과 shift는 정확히, a/b/RMSE는 1e-9 수준으로 일치함을 테스트에서 확인했다. full-rate x0와 복원 파형 각각에 fit해서 Δshift, Δa, Δb(nm), Δfit RMSE, shift group 일치율(≤4/5–7/≥8; 물질 라벨이 아닌 proxy)을 계산한다. 평가 전용이며 모델 입력이 아니다.
- Exposure 진단(`eval/exposure_diagnostic.csv`): 각 역과정 단계에서 "합성 상태 입력"과 "정답 열화 상태 입력(teacher forcing)"의 예측 오차를 `~m_t` 위치에서 비교한다. x0를 사용하는 **분석 전용** 지표다.
- 평가 범위 라벨: spatial_block + 대표 파일이면 **exploratory/in-file**(`run_summary.json`의 `evaluation_scope`).

## 7. 실행 명령 (저장소 루트에서, conda env `microscopy`)

**[v0.2]** 모든 명령은 `conda run -n microscopy python ...`(또는 `conda activate microscopy` 후 `python ...`)로 실행해야 한다. env를 활성화하지 않고 env의 python을 직접 부르면 `HSA_OVERRIDE_GFX_VERSION`이 설정되지 않아 GPU kernel이 실패하고 CPU로 fallback한다(§10 정정 참고). v0.2 정식 명령은 §11.5에 있다.

```bash
python tests/test_progressive.py                                   # 불변조건 테스트 (pytest 없이 실행 가능)
python tests/test_progressive_v02.py                               # [v0.2] 회귀 테스트
python experiments/01_progressive_benchmark.py --synthetic         # synthetic smoke (파이프라인 검증 전용)
python experiments/01_progressive_benchmark.py                     # 실제 NHF smoke (train.smoke: true 기본값)

# 정식 실험(설정 확인 후): 8192 waveform 상한, 5 epoch, 대표 파일 spatial-block split
python experiments/01_progressive_benchmark.py --no-smoke
# 같은 checkpoint로 재평가 (split hash, 정규화, priority가 다르면 거부)
python experiments/01_progressive_benchmark.py --no-smoke --checkpoint results/progressive/<run_id>/checkpoints/best.pt

# ablation 예시 (각각 새 run_id로 저장)
python experiments/01_progressive_benchmark.py --no-smoke --set train.loss=incremental --set run.tag=inc
python experiments/01_progressive_benchmark.py --no-smoke --set train.loss=missing_mse --set run.tag=miss
python experiments/01_progressive_benchmark.py --no-smoke --set model.cond=none --set run.tag=nocond
python experiments/01_progressive_benchmark.py --no-smoke --set forward.pattern=nested_random --set run.tag=nrand
python experiments/01_progressive_benchmark.py --no-smoke --set 'forward.budgets=[612,307,129,65,33,17]' \
    --set forward.k_min=17 --set 'eval.budgets=[17,33,65,129]' --set 'eval.heldout_budgets=[24,48,96]' --set run.tag=pow2p1
# 파일 단위 holdout 예시 (어떤 파일을 test로 둘지는 사용자 결정 사항)
python experiments/01_progressive_benchmark.py --no-smoke --set data.split.mode=file --set run.tag=filesplit \
    --set 'data.split.files={train: [fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf, fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-22_12-31-40.nhf, fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_09-00-56.nhf, fast_WNMA_self_adjust_air_PS-LDPE_95.41176470588235deg_2026-02-22_17-05-32.nhf, fast_WNMA_self_adjust_air_PS-LDPE_96.47058823529412deg_2026-02-22_22-28-13.nhf], val: [fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_12-57-24.nhf], test: [fast_WNMA_self_adjust_air_PS-LDPE_95.41176470588235deg_2026-02-23_11-41-17.nhf]}'
```

Override 우선순위는 config < `smoke:` block(smoke일 때) < `--set` < `--smoke/--no-smoke/--synthetic`이다. 실제로 적용된 값은 `resolved_config.yaml`에 저장된다.

## 8. Run 출력 구조 (`results/progressive/<run_id>/`, 덮어쓰기 금지)

`resolved_config.yaml`, `provenance.json`(commit, dirty 파일, 라이브러리 버전, device, seed), `run.log`, `run_summary.json`, `data/`(data_report.json: 검사 결과·F/B·drop·split count, split_manifest.csv, normalization.json, representative_waveform.png), `forward/`(forward.json, masks_*.npz, mask_indices_*.csv, schedule/mask/nesting/pattern/degraded 그림), `checkpoints/{best,last}.pt`(**[v0.2]** `meta` 포함), `effective_model_config.yaml`(**[v0.2]** checkpoint 기준의 실제 model/cond/forward/train 설정과 eval reverse budget), `data/subsets/{test_eval,validation,diagnostic}.csv`와 `data/subsets.json`(**[v0.2]**), `train_history.json`, `training_curve.png`, `eval/`(summary.csv, summary.json: 건너뛴 설정 포함, per_waveform_metrics.csv, exposure_diagnostic.csv, rmse_vs_K_*, nfe_vs_error_*, overlay_*).

## 9. 수행한 검증 (2026-12-16)

- `tests/test_progressive.py` **20/20 통과**(synthetic 입력만 사용). 대상: schedule, mask(exact K·binary·nesting·끝점·identity), independent mask가 nested가 아님, degrade와 missing/zero 구분, oracle 정확 복원(direct/cold/refresh × NFE 2/4/all), 무작위 adversary 하에서 매 단계 관측값 정확 복사, cold 고정과 refresh 갱신, cold와 literal 식의 동치, 비정상 경로 거부, full-rate identity, objective(K=N 안전), 모델의 mask 구분, synthetic NHF calibration(±32767→±5 V, −32768 sentinel 거부와 position drop), F/B offset 거부, split 무결성과 buffer, train-only 정규화, 보간과 지표, 07 reference fit 일치, 작은 train/eval smoke.
- Smoke run(2 epoch × 15 batch, test 128 waveform = v0.1 규칙 `test_idx[:128]`, F76/B52; **[v0.2 정정]** 아래 run은 `~/miniconda3/envs/microscopy/bin/python`을 env 활성화 없이 실행해서 CPU 1 thread로 학습했다. `204030_envcheck`만 `conda run`이라 GPU(cuda=ROCm)로 학습했다):
  - `20261216-192015_smoke_synthetic`: synthetic 파이프라인.
  - `20261216-192026_smoke_nhf`: 대표 파일, split train/val/test = 716/152/152 waveform(358/76/76 position), split hash `14606c4fc91d`.
  - `20261216-191932_smoke_nhf`: file-split 경로 검증(3개 파일).
  - `20261216-192051_smoke_reeval_nhf`: checkpoint 재평가. 원 run과 80개 summary 행이 모두 동일.
  - `20261216-192415_smoke_nhf`: 최종 코드 상태의 real smoke(그림 layout 수정 반영).
  - `20261216-204030_envcheck_nhf`: `conda run -n microscopy`로 저장소 밖(`/tmp`)에서 실행한 환경 확인 smoke.
  - 재현성: 같은 seed로 다시 실행하면 loss, val, split hash가 동일했다(`191804`↔`192026` real; synthetic `191453`(16 thread)↔`192015`(1 thread)도 동일).
  - 수정 전 기록(보존): `191453_smoke_synthetic`과 `191804_smoke_nhf`(`full_path` flag, 그림 수정, exposure 위치 수정 전), `191425_smoke_synthetic`(synthetic block 설정 오류로 중단, 이후 수정), `192102_smoke_reject_nhf`(split이 다른 checkpoint를 의도적으로 거부한 테스트, 평가 전 중단).
- **Smoke 수치는 성능 결론이 아니다**: 30 optimizer step만 학습한 MLP는 모든 K에서 보간보다 크게 나빴다(대표 파일 K=16 미관측 RMSE: linear 0.045 V, pchip 0.043 V, direct 0.207 V). 정식 run 전에는 어떤 비교 결론도 내리지 않는다.

## 10. 가정·한계·미완료

- 환경 **[v0.2 정정]**: 아래 문장의 "GPU 사용 불가"는 잘못된 결론이었다. env를 활성화하지 않고 실행해서 `HSA_OVERRIDE_GFX_VERSION=11.0.3`(conda env 변수)이 빠졌던 것이 원인이다. `conda run -n microscopy`로 실행하면 Radeon 780M에서 학습이 정상 동작한다(§11.3). 원래 기록: AMD Radeon 780M(ROCm torch 2.14)은 test kernel에서 `hipErrorInvalidKernelFile`가 나서 **CPU로 fallback**했다. 이 빌드는 CPU 16 thread가 1 thread보다 약 80배 느려서(train step 425 ms vs 5.3 ms) `train.cpu_threads: 1`을 기본값으로 했다. pytest가 설치되어 있지 않아 내장 runner로 테스트했다(의존성은 추가하지 않음).
- 정식 5 epoch run은 **실행하지 않았다**(사용자 확인 후 실행). smoke 시간으로 미루어 수 분 이내로 예상하지만 측정한 값은 아니다. 정식 run의 per-waveform CSV는 약 10만 행이 될 수 있다.
- 미구현: L1 loss, noisy 관측 모델과 soft DC, 생성 상태로 학습하는 방식(exposure-bias 완화; **[v0.2]** `state_mode: rollout`으로 추가), 1D CNN/U-Net, learnable mask, 물리 feature loss.
- spatial_block을 여러 파일에 적용하면 같은 label map을 공유한다. 파일 간 물리적 영역이 겹치는지는 확인하지 않았다(같은 PS-LDPE 시료일 가능성이 있음).
- fast block과 scalar position의 대응, row-major `(ny,nx)` 해석은 step 08의 구조 가정을 따른다. 샘플링 주파수, force 변환, 물성은 다루지 않는다.
- cold/refresh는 학습한 pattern에서만 평가한다. 다른 pattern에서 direct를 평가하면 `mask_pattern_differs_from_training=True`로 표시한다.
- 시간 측정: 모델 추론은 torch CPU 1 thread, 보간은 NumPy/SciPy(BLAS thread는 별도). 장비 간 비교용 수치가 아니다.

## 11. v0.2 변경 사항 (2026-12-16, instruction.md v0.2)

코드가 완성되었다는 것과 연구 가설이 검증되었다는 것은 다른 문제다. 아래 smoke는 파이프라인이 동작하는지만 확인한다. 성능 결론은 내리지 않는다.

### 11.1 P0-1 평가 subset 편향 수정 (`data.select_group_subset`, `data.load_subset_manifest`)

- 단위: 위치 group = `(file, storage block)`, 각 group은 `data.segments`의 모든 segment(F, B)를 포함해야 한다. segment가 빠진 group은 제외하고 개수를 기록한다.
- 규칙: `n_groups = floor(cap / n_segments)`. 나머지는 버리고 `rounded_down`으로 기록한다. cap < n_segments이면 실패하고, cap이 `null`이면 전체를 쓴다. cap이 가용 group보다 크면 가용 group 전체를 쓴다. group은 `(file, block)` 기준으로 정렬한 뒤 `default_rng(subset_seed).choice(replace=False)`로 뽑는다. 따라서 결과는 후보 집합, cap, seed로만 정해지고 저장 순서와는 무관하다. segment가 하나인 경우도 지원한다.
- 적용 대상: test 평가(`eval.max_test_waveforms`, `eval.subset_seed`, 선택적으로 `eval.subset_manifest`에 이전 run의 `data/subsets/test_eval.csv`를 지정), validation(`train.val_max_waveforms`, `train.subset_seed`; 이제 `train_model` 내부가 아니라 호출하는 쪽에서 subset을 만든다), exposure 진단(평가 subset에 속한 group 중에서 `eval.diagnostic_max_waveforms`).
- 저장: `data/subsets/*.csv`(index, split, file, segment, block, row, col)와 `data/subsets.json`(seed, requested cap, rounded_down, 실제 group/waveform 수, segment별·파일별 count, 가용/제외 group 수, hash). subset hash(`file|segment|block` 행의 sha256)는 split hash와 별개다.
- 실제 NHF smoke(cap=128): **64 위치 = F64/B64**(완료 조건 충족). test subset hash `5092f69c4a48`가 A/I/R/P에서 동일했다.

### 11.2 P0-2 checkpoint 호환성 (`checkpoint.py`)

- **v0.1 버그**: checkpoint를 불러올 때 `make_predict_fn(model, n, fwd.schedule.k_min, ...)`가 **현재 config의 K_min**으로 c(K)를 계산했다. 또 priority order만 비교했기 때문에, `forward.budgets`와 `k_min`만 바꾸면(nested_uniform order는 budget과 무관함) c(K)가 조용히 바뀐 상태로 평가될 수 있었다. v0.2는 c(K)를 항상 checkpoint의 `meta.cond`(N, 학습 K_min, mode)로 계산한다.
- `meta`(`progressive-ckpt-v2`)에 기록하는 항목: model(resolved cfg, input_spec, parameter 수), cond(mode, 정의식, 버전, N, K_min), forward(pattern, endpoint, priority seed·order, 학습 schedule, mask 규칙), train(budgets, loss, state_mode, rollout 설정), norm, split hash, data provenance(파일, segment, count, validation subset hash), seed, code(commit, dirty).
- `check_compat`은 불일치를 **모두 모아서** 설명과 함께 거부한다. 검사 항목: N, split hash, 정규화, resolved model cfg, pattern·endpoint·order, 학습 schedule, K_min, cond mode, 그리고 평가에 쓰는 모든 K에 대해 checkpoint 규칙의 mask와 현재 mask가 같은지, c(K)가 같은지.
- 평가 전용으로 바꿀 수 있는 것: `eval.budgets`, `eval.heldout_budgets`, `eval.reverse_steps`, 그리고 새로 추가한 `eval.reverse_budgets`(학습 schedule과 별개인 역과정 경로. K_min과 c(K)는 다시 계산하지 않는다). 다른 모델의 sub-mapping(예: mlp를 평가할 때 `model.interpolation_residual`)도 무시한다.
- v0.1 checkpoint는 명시적인 migration(`migrate_v01`)으로 불러온다. K_min은 v0.1 schedule의 마지막 budget이고, mlp만 허용한다. 필드가 빠져 있으면 재학습을 안내하며 거부한다.
- Validation: 미관측 sample이 없는 budget(K=N)은 건너뛰고(`val_budgets_skipped_full_rate`) 남은 budget이 없으면 실패한다. 선택 기준은 모든 학습 방식에서 같은 `direct_missing_rmse (normalized, hard DC)`다.
- 실제 NHF 검증: A checkpoint 재평가 시 summary 80행이 모두 동일(시간 열 제외). K_min을 16에서 24로 바꾸면 schedule, K_min, K별 c(K) 차이를 나열하며 거부했다. model.name을 바꾸면 거부했다. `eval.reverse_budgets`를 바꾸면 허용되며 baseline과 direct 48행은 동일하고 cold/refresh 경로만 달라졌다. v0.1 checkpoint(`204030_envcheck`)를 migration해서 재평가했을 때, 겹치는 waveform의 모델 지표는 v0.1 결과와 **bit 단위로 동일**했다(linear baseline MAE 7행은 BLAS batch 구성 차이로 마지막 자리만 다름).

### 11.3 P0-3 환경 정정

- ROCm build의 PyTorch는 AMD GPU를 `cuda` device API(HIP)로 노출한다. `device=cuda`는 Radeon 780M을 뜻한다(`torch.version.hip=7.16.26385`, `torch.version.cuda=None`).
- conda env `microscopy`를 활성화하면 `HSA_OVERRIDE_GFX_VERSION=11.0.3`이 설정되고, 이때 test kernel과 학습이 정상 동작한다. 이 변수가 없으면 `hipErrorInvalidKernelFile`가 나고, `auto`는 CPU로 fallback하면서 이유를 기록한다(직접 확인함).
- 학습 device(`train.device`, run_summary의 `train_device`)와 평가 device(`eval.device`, 기본 cpu, `eval_device`)를 따로 기록한다. 같은 seed에서 CPU 학습과 GPU 학습은 loss가 약 1e-8 상대오차로 일치했지만 bit 단위로 같지는 않다(장비가 다르면 재현성이 정확하지 않다).
- `provenance.json`에 추가한 항목: 실행 파일, env 변수(CONDA_DEFAULT_ENV, CONDA_PREFIX, HSA_OVERRIDE_GFX_VERSION, OMP/OPENBLAS/MKL threads), threadpoolctl로 확인한 thread pool(이 환경에서는 OpenMP 1, OpenBLAS 16 thread × 2개 라이브러리), torch intra/interop threads. `run_summary.json`에는 `rerun_command`를 적는다(commit SHA와 dirty 여부는 provenance에 있다. dirty run은 정확히 재현하려면 해당 변경을 commit한 뒤 다시 실행해야 한다).
- 시간 측정 범위(`summary.json`의 `timing_note`): 열화, 모델 호출(평가 device), 역정규화, 최종 DC를 포함하고, 지표·feature fit·그림은 제외한다. 보간은 NumPy/SciPy CPU로 계산한다.

### 11.4 P1 실험 옵션 (기본값은 꺼짐)

**Rollout-aware training** (`train.state_mode: rollout`; `rollout_prob 0.25`, `rollout_steps 1`, `rollout_warmup_epochs 1`, `rollout_weight 1.0`, `rollout_method refresh|cold`)

```
warm-up 이후, 각 row를 확률 p로 선택. 선택된 row의 K_obs(teacher-forced와 같은 K):
  path = [K_obs, K_1..K_L]  (학습 schedule에서 K_obs보다 큰 다음 budget, K_L < N, L = min(rollout_steps, 가용))
  z_L  = partial_reverse(model, y_obs = D_{K_obs}(x0), path, method)  # no_grad, 추론과 같은 cold/refresh 규칙 + hard DC
  loss = loss_TF + w · objective(model(z_L, m_L, c(K_L)), x0, m_obs, m_next(K_L))
```

- z_L은 y_obs와 모델 예측만 포함한다(x0를 미관측 위치에 복사하지 않음. 테스트로 확인). 직전 예측은 detach(no_grad)한다. teacher-forced 손실은 항상 유지한다. `missing_mse`일 때 rollout 항의 "미관측"은 m_obs 기준이다(생성 위치의 오류도 학습 신호에 포함). K_obs = 306처럼 N 아래에 중간 budget이 없는 row는 건너뛰고 개수를 기록한다.
- `state_mode: teacher_forced`이면 난수를 추가로 소비하지 않는다. HEAD(v0.1) 코드와 비교해서 loss, val, 최종 weight가 **bit 단위로 동일**함을 확인했다(full_mse, incremental).
- 비용 기록(`train.cost`): grad forward 호출 수·row 수, no_grad rollout 호출 수·row 수, 선택된 row 수, 건너뛴 row 수, optimizer update 수, `train_seconds`.
- 미구현(선택 확장): m_obs와 m_s를 별도 채널로 받는 모델.

**Interpolation-guided residual** (`model.name: interpolation_residual`, `model.interpolation_residual: {interpolation: linear|pchip, input_mode: xmp|mp, zero_init: true}`)

```
p     = Interp(z_t, m_t)          # 활성 mask 기준 보간 (direct에서는 m_t = m_obs)
r     = R_theta([z_t·m_t, m_t, p] (xmp) 또는 [m_t, p] (mp), c(K))
x_hat = DC(p + r)
```

- 출력층을 0으로 초기화하므로 학습 전 모델은 보간 baseline과 같다(linear/pchip, direct/cold/refresh에서 정확한 DC까지 테스트). torch linear 보간은 `evaluation.interp_linear`와 1e-12 이내로 일치한다. pchip은 SciPy(CPU)로 계산하며 학습과 추론에서 같은 보간을 쓴다.
- Progressive 역과정에서는 **활성 상태 보간**(이미 생성한 값도 보간의 knot로 사용)이다. 원 관측만으로 보간하는 방식(m_obs를 추가 입력으로 받아야 함)은 구현하지 않았다.
- Parameter 수: 428,356(xmp, hidden 128, depth 3). mlp는 350,020이다. rollout과는 결합하지 않았다(설정상 가능하지만 검증하지 않음).

### 11.5 실행 명령 (v0.2)

```bash
conda run -n microscopy python tests/test_progressive.py        # 20 (v0.1 불변조건)
conda run -n microscopy python tests/test_progressive_v02.py    # 17 (v0.2 회귀)
conda run -n microscopy python experiments/01_progressive_benchmark.py --synthetic
conda run -n microscopy python experiments/01_progressive_benchmark.py                 # real smoke (A)

# pilot 실험 매트릭스 (8192 waveform, 5 epoch, 같은 seed, 같은 eval subset seed; 자동 실행하지 않음)
P="conda run -n microscopy python experiments/01_progressive_benchmark.py --no-smoke"
$P --set run.tag=pilot_A                                               # B(linear/pchip)는 모든 run에 포함
$P --set run.tag=pilot_I --set train.loss=incremental
$P --set run.tag=pilot_R --set train.state_mode=rollout
$P --set run.tag=pilot_P --set model.name=interpolation_residual
# checkpoint 재평가 / 평가 전용 경로
$P --set run.tag=pilot_A_reeval --checkpoint results/progressive/<pilot_A run>/checkpoints/best.pt
$P --set run.tag=pilot_A_revpath --checkpoint results/progressive/<pilot_A run>/checkpoints/best.pt \
   --set 'eval.reverse_budgets=[612,459,306,230,153,128,100,77,64,48,39,32,24,16]'
```

진행 표시(tqdm, stderr): 데이터 읽기, epoch·batch, 평가, exposure·trajectory 진단에 표시한다. `run.progress: auto|log|true|false`로 조절하며, 계산 결과에는 영향이 없다(synthetic smoke에서, 그리고 v0.3 실제 NHF smoke에서도 summary 94/94행과 loss가 동일함을 확인).
- `log` 모드는 `\r` 없이 bar당 최대 `progress_interval`초마다 한 줄과 마지막 줄만 출력한다. 같은 count가 연속되면 한 번만 출력하고, `set_postfix`로 인한 강제 갱신도 같은 간격으로 제한한다.
- 이전 suite 로그(`true` 모드를 tee로 저장)에는 bar 갱신이 반복해서 쌓였다(wrapper pilot 로그 684 KB). `log` 모드로 바꾼 뒤 U-F 학습 로그는 17 KB이고 CR과 bar 조각이 0개다.
- 안전장치로 `experiments/strip_tqdm_log.sh`가 저장 로그에서 `\r` bar 조각을 제거한다(기존 로그는 `bash experiments/strip_tqdm_log.sh < raw.log > clean.log`로 정리할 수 있다).

### 11.6 v0.2 smoke 결과 (실제 NHF, 대표 파일, exploratory/in-file)

설정: smoke block(data 1024, 2 epoch × 15 batch = **optimizer update 22회**, val 152 waveform = 76 위치, test 128 = F64/B64, 진단 32). 학습은 GPU(ROCm), 평가는 CPU, seed 42, split hash `14606c4fc91d`. run은 `20261216-211335_v02smoke_A_nhf`, `211359_..._I`, `211414_..._R`, `211434_..._P`.

미관측 RMSE [V], nested_uniform, cold/refresh는 전체 경로(*는 held-out K):

| 방법 | K=16 | K=32 | K=64 | K=128 | K=24* | K=48* | K=96* |
|---|---:|---:|---:|---:|---:|---:|---:|
| linear | 0.0464 | 0.0274 | 0.0091 | 0.0029 | 0.0369 | 0.0155 | 0.0054 |
| pchip | 0.0451 | 0.0288 | 0.0063 | 0.0021 | 0.0367 | 0.0136 | 0.0034 |
| A direct | 0.2027 | 0.2002 | 0.1987 | 0.1997 | 0.2015 | 0.1992 | 0.1999 |
| A cold (all) | 0.2079 | 0.2079 | 0.2071 | 0.2064 | 0.2074 | 0.2078 | 0.2052 |
| A refresh (all) | 0.2131 | 0.2131 | 0.2109 | 0.2084 | 0.2134 | 0.2129 | 0.2082 |
| I direct | 0.5761 | 0.5374 | 0.4780 | 0.4057 | 0.5462 | 0.5092 | 0.4258 |
| I cold (all) | 0.1995 | 0.2000 | 0.2011 | 0.2016 | 0.1993 | 0.2011 | 0.2013 |
| I refresh (all) | 0.2133 | 0.2118 | 0.2110 | 0.2073 | 0.2111 | 0.2123 | 0.2097 |
| R direct | 0.1903 | 0.1866 | 0.1840 | 0.1829 | 0.1875 | 0.1852 | 0.1848 |
| R cold (all) | 0.1881 | 0.1877 | 0.1873 | 0.1875 | 0.1874 | 0.1878 | 0.1863 |
| R refresh (all) | 0.1901 | 0.1902 | 0.1884 | 0.1875 | 0.1899 | 0.1902 | 0.1869 |
| P direct | 0.0460 | 0.0286 | 0.0123 | 0.0088 | 0.0369 | 0.0172 | 0.0100 |
| P cold (all) | 0.0490 | 0.0328 | 0.0181 | 0.0141 | 0.0408 | 0.0224 | 0.0156 |
| P refresh (all) | 0.0640 | 0.0475 | 0.0293 | 0.0198 | 0.0558 | 0.0342 | 0.0242 |

해석(smoke이므로 결론이 아님):
- A/I/R(MLP)은 22 update만으로는 모든 K에서 보간보다 4–100배 나쁘다. MLP 계열 간 차이(R direct가 A보다 약 0.01 V 낮음)는 rollout 항이 추가 gradient forward 11회를 더한 영향일 수 있으므로, 같은 update 수로 rollout의 효과를 분리했다고 볼 수 없다.
- I direct가 나쁜 것은 incremental loss가 다음 단계 mask 위치만 학습하는 설계와 일치한다. 이 설계에서 의미 있는 비교는 progressive 경로다.
- P는 0 초기화 덕분에 출발점이 보간과 같다. 22 update 뒤 K=16에서는 linear와 비슷하지만(0.0460 vs 0.0464), K가 커질수록 linear보다 나빠진다(K=128: 0.0088 vs 0.0029). 학습 초기에 residual이 큰 K에서 baseline을 훼손한 것으로 보이며, pilot에서 확인해야 한다. P의 progressive(cold/refresh)는 direct보다 나빴다.
- R의 cost: grad forward 33회(TF 22 + rollout 11), no_grad rollout 71회(161 row), 선택 182 row 중 21 row는 중간 budget이 없어 건너뜀. 학습 시간은 2.06 s(A는 1.17 s).
- 기타 run: `211515_v02reeval_A`(재평가 동일), `211550_v02evalonly_A`(평가 전용 경로), `211622_v02migrate_v01`(v0.1 checkpoint migration), `211701_v02smoke_A_cpu`(CPU 학습), 거부 테스트 `v02reject_kmin`과 `v02reject_model`(평가 전에 중단, 오류는 콘솔에만 출력), synthetic `210911_v02check`/`210937_v02reeval`.

### 11.7 v0.2 미완료·가정

- Pilot(8192/5 epoch) A/I/R/P는 실행하지 않았다(§11.5 명령). update 수와 grad forward 수가 방법마다 다르므로, 비교할 때 비용 열(`train.cost`)을 함께 보고해야 한다.
- m_obs/m_s 2채널 모델, 원 관측 기반 보간(progressive residual), rollout + residual 결합은 구현하거나 검증하지 않았다.
- 호환성 검사로 거부된 run도 run 디렉터리(설정·provenance)는 남는다. 오류 메시지는 run.log가 아니라 콘솔(stderr)에 출력된다.
- `eval.reverse_budgets`가 학습하지 않은 K(예: 100, 230, 459)를 경유하면, 모델은 학습 범위 [K_min, N) 안의 처음 보는 c(K)에서 예측한다. budget 일반화 실험으로 해석해야 한다.
- 유지된 가정: F/B 대응(storage index), 대표 파일 in-file 평가, GPU 결정론은 같은 장비 안에서만 확인했다.

## 12. v0.3 — 실제 역복원 trajectory의 중간 상태 감독 (2026-12-16, instruction.md v0.3)

기존 기능은 개편하지 않고 선택 옵션(`train.state_mode: unrolled`)으로만 추가했다. 기본값(teacher_forced)과 rollout, incremental, P 모델은 HEAD(v0.2) 코드와 loss, val, 최종 weight가 **bit 단위로 동일**하다(tiny synthetic 학습 4종으로 비교).

### 12.1 구현한 수식

```
z_0 = y = m_obs·x,  path K_0=K_obs < K_1 < ... < K_L = N,  m_j = m(K_j)
p_j     = R_θ(z_j, m_j, c(K_j))                       # 미관측 정답은 입력하지 않음
refresh : z_{j+1} = DC_obs(m_{j+1}·p_j)              # reverse.reverse_step (추론과 공용)
cold    : z_{j+1} = DC_obs(z_j + (m_{j+1} − m_j)·p_j)
DC_obs(v) = where(m_obs, y, v)                       # 원래 관측만 고정
a_j = m_j & ~m_obs,  e_j = Σ a_j (z_j − x)² / Σ a_j   # 행별 평균, 분모 0이면 그 행 제외; e_L = 원 미관측 MSE
U-F : loss = L_TF(raw 예측, full_mse) + λ·e_L
U-M : loss = L_TF + λ·[0.5·e_L + 0.5·mean(e_1..e_{L−1})]       (L = 1이면 e_L)
D-M : U-M과 같은 loss, 단계 사이 입력만 detach (각 단계 local gradient)
```

- 학습 trajectory는 `reverse.unroll_reverse`로 만든다. clone/detach/no_grad 없이 `reverse_step`을 쓰며, 이 함수는 추론의 `cold`/`refresh`와 같다(no_grad에서 bit 단위로 일치함을 테스트로 확인). 기존 진단용 `return_trajectory` API는 그대로다.
- 경로 규칙(`unroll.unroll_path`): 학습 budget(< N, `exclude_budgets`는 시작점과 경유점 모두에서 제외) 중 가장 가까운 것부터 쓴다. `nfe=2` → `[K_obs, 다음으로 큰 학습 K, N]`이고, 중간 단계가 없으면(K_obs=306) 그 행을 건너뛰고 `unroll_rows_skipped_no_path`에 기록한다. held-out K는 학습·validation에 들어가지 않는다.
- **주의**: 기존 평가의 `reverse_steps=2` 경로는 schedule을 균등 간격으로 고른다(K=16 → [16, 77, 612]). 학습 규칙(K=16 → [16, 32, 612])과 다르다. 그래서 `eval.nearest_path_nfe: [2]`로 학습 규칙 경로를 `near2`라는 이름으로 따로 평가한다. 2-step 결과는 전체 경로 학습 결과가 아니다.
- 공정성 장치: (1) unrolled 행 선택은 별도 generator(seed + 7919)를 쓴다. 그래서 P0와 U-*는 모든 epoch에서 batch 순서와 K 추첨이 같다(`batch_order_sha256`로 확인). (2) 같은 seed·config로 초기 weight가 같다(`init_param_sha256`). (3) U-F/U-M/D-M은 선택 행, 경로, 호출 수, optimizer update 수가 같다(요약 `checks.json`).
- Cold는 이전 생성값을 다음 상태로 넘기므로, 초기 오차가 여러 e_j에 반복 반영될 수 있다(보정하지 않음). 첫 비교는 refresh로만 했다.
- pchip은 SciPy로 계산해 미분할 수 없으므로 unrolled 학습에서는 거부한다.

### 12.2 평가·선택·기록

- `train.extra_val_criteria: [refresh2]`: epoch마다 validation 2-NFE refresh(학습 경로 규칙)의 missing RMSE를 계산하고, 최적 epoch를 `checkpoints/best_refresh2.pt`(`selection_criterion` 포함)로 저장한다. 기존 `best.pt`(direct 기준)는 그대로 유지한다. 두 기준 모두 validation만 쓴다.
- `eval.trajectory_metrics: true`: 각 K_obs × 경로(2/4/all/near2) × refresh/cold × step에 대해, 원래 미관측이면서 현재 활성인 위치(a_j)의 파형별 RMSE/MAE 평균과 표준편차, 분모, 파형 수, DC 최대오차를 계산한다(`eval/trajectory_metrics.csv`, x0를 쓰는 평가 전용 지표). 기존 exposure diagnostic(현재 비활성 위치)과는 별개다.
- 비용: `cost.unroll_{rows_selected, rows_skipped_no_path, trajectories, step_calls, step_rows}`, `grad_forward_calls/rows`(TF와 unroll 합계), `optimizer_updates`, `train_seconds`, epoch별 `train_seconds_excl_val`, `peak_memory_bytes`(ROCm `max_memory_allocated`).
- 로그는 epoch마다 `tf_loss`, `traj_loss`, `traj_final_e_L`, `traj_mid_mean_e`를 구분해 남긴다.
- Suite: `experiments/run_progressive_multistep.sh [--smoke] [--model P|A] [--nfe 2|4|all] [P0 U-F U-M D-M]`.
  - 회귀 테스트 3종 → arm별 학습(best.pt 평가) → best_refresh2.pt 재평가 → 요약 순서로 실행한다.
  - 기록은 `runs/progressive_multistep/<suite>/`에 남긴다: config snapshot, 소스 tar snapshot, 내용 hash, 정확한 명령, stage별 log, 요약.
  - source guard는 tracked와 untracked 소스 파일 **내용**을 hash하므로, 새로 만든 untracked 파일의 변경도 감지한다.

## 13. v0.4 — Sign-separated Progressive Degradation (SPD) 입력 표현 (2026-12-17, instruction.md v0.4)

기존 코드는 개편하지 않고 선택 옵션 `model.input_encoding`으로만 추가했다(기본값 `legacy`). 샘플링 위치, mask, budget, target, loss, 보간 baseline, hard DC, 평가 지표는 바꾸지 않았다. 새 sampling 최적화와 multi-step loss는 결합하지 않았다(SPD + rollout/unrolled는 오류로 거부).
기반 commit: `8022615` (instruction 검토 commit `80226155…`와 같음). 구현 시점 작업 트리는 이 commit + 미commit 변경(아래 파일)이다.

### 13.1 정의 (코드: `src/progressive/spd.py`, `model.InterpolationResidualMLP`)

```
v = μ + σ·z                          z: 정규화 canonical 상태(zero-fill), μ, σ: train 전용 AffineNorm (V)
u(v) = (v − v_min)/(v_max − v_min) + δ = (v + 5)/10 + 1e-4      선언된 calibration 범위 ±5 V, 역변환 v = 10(u − δ) − 5
t(K) = log(N/K)/log(N/K_min)         기존 log_budget 부호 c(K)와 같은 값 (N=612, K_min=16; t(N)=0, t(K_min)=1)
q = where(m, u(v), fill)             잔차망의 첫 번째 입력 channel. m을 곱하지 않는다
p = Interp(z, m)                     실제(활성) 값만 knot으로 사용. fill·ε는 보간에 들어가지 않는다
x̂ = p + R_θ([q, m, p], c(K))        출력·target·loss 단위는 P0와 같은 정규화 단위
```

| ID | `input_encoding` | 활성 위치 | 결측 fill | schedule g(t) |
|---|---|---|---|---|
| P0 | `mode=legacy` | z (기존 `z·m`) | 0 | — |
| S0 | `mode=positive_zero` | u(v) | 0 | — |
| S1 | `mode=negative_constant, schedule=fixed` | u(v) | −t | t |
| S2 | `mode=negative_noise, schedule=fixed` | u(v) | −t·ε | t |
| S3 | `mode=negative_noise, schedule=learned_power` | u(v) | −t^α·ε | t^α, α = 0.25 + 3.75·sigmoid(ρ), ρ_init = logit(0.75/3.75) → α=1 |

- ε = max(|N(0,1)|/√(2/π), 1e-6), float32, 파형·sample index마다 독립. E[ε] ≈ 1이므로 S1과 S2의 평균 fill 크기가 같다. 측정값에는 잡음을 더하지 않는다.
- t>0이면 모든 결측 q < 0, 모든 실제 관측 q ≥ δ > 0 → 실제 입력에서 `m == (q > 0)`. K=N이면 fill이 쓰이지 않는다.
- learned g는 `where(t==0, 0, exp(α·log(clamp_min(t, 1e-12))))`로 계산한다. g(0)=0, g(1)=1이 정확하고 gradient는 끝점에서도 유한하다. ρ는 일반 parameter로 같은 AdamW group(lr 1e-3, weight decay 0)에 들어가고, 전체 parameter와 함께 gradient clipping된다. ρ에 별도 lr이나 warm-up은 없다.
- 출력층 0 초기화 때문에 첫 batch의 ρ gradient는 0이다(의도된 동작). 첫 update 뒤에는 0이 아니다(테스트로 확인). 인위적으로 α를 움직이지 않았다.
- 실제 관측값이 선언 범위를 벗어나면 clip하지 않고 `ValueError`다. float32 반올림 허용치는 u 단위 1e-5(= 1e-4 V)다. 실제 NHF는 calibration 범위 밖 위치를 `drop_position`으로 이미 제외한다.
- 범위 검증(`spd.check_bounds`): NHF는 파일·segment마다 calibration unit이 `volt (V)`이고 [−5, 5]와 같은지, 데이터가 범위 안인지 확인한다. synthetic은 선언 범위(파이프라인 검증 전용)를 쓴다.

### 13.2 잡음 재현성

| 용도 | 생성 | seed |
|---|---|---|
| 학습 | `torch.Generator(cpu)` 순차 생성, batch마다 [B, N] 1회. batch 순서·K 추첨 generator와 분리 | seed + 104729 |
| validation | keyed bank, draw 0, 모든 epoch 동일 | base = seed + 155921 (instruction에 값이 없어 새로 정함) |
| 평가 | keyed bank, draw 0/1/2 (`eval.spd_noise_draws`) | base = seed + 130363 |

- keyed bank의 행 seed는 `sha256("spd-eps-v1|base|draw|file|segment|block")`의 앞 8 byte다(Python hash 미사용). batch 분할·순서·subset에 무관하고 F/B는 서로 다른 ε를 받는다.
- 같은 파형은 S2/S3, 모든 K, direct/cold/refresh, 모든 reverse 단계에서 같은 ε를 쓴다. 상수 arm(S0, S1)은 난수를 뽑지 않는다. 데이터 RNG 소비는 모든 arm에서 같다.
- 기록: train_history `spd.train_noise_sha256_by_epoch`, `spd.val_eps_sha256`, eval `summary.json.spd.eval_bank_sha256`(draw별), RNG 알고리즘(`torch.Generator(cpu)` mt19937 + `torch.randn` float32), seed.
- draw별 결과는 따로 보고하고 평균·표준편차를 낸다. 이 분산은 **평가 잡음 draw의 분산**이지 학습 seed 분산이 아니다.

### 13.3 역과정·평가

- Direct가 주 평가다. 입력에는 실제 관측만 들어간다.
- Progressive(cold/refresh, NFE 2/4/all, near2)도 SPD에서 동작한다: 단계 j는 t(K_j)와 **첫 단계와 같은 ε**를 쓰고, canonical 상태와 `reverse_step` 규칙은 바꾸지 않는다. 원래 관측 여부는 부호가 아니라 불변 `m_obs`로 판단한다.
- 생성값(`m_j & ~m_obs`)이 u ≤ 0으로 사상되면 **q channel에서만** `max(u, δ)`로 floor한다. canonical 상태, 보간, target, 예측은 건드리지 않는다. 모든 SPD arm에 같은 규칙을 쓴다. 평가 행에 `pseudo_generated`, `pseudo_floored`, `pseudo_above_range`(u > 1+δ, clip 안 함), 단계별 `pseudo_by_step`(`K{k}:floored/generated`)을 기록한다.
- exposure / trajectory 진단은 첫 draw만 쓴다. 생성 상태 입력과 teacher-forced 입력은 같은 ε를 쓴다. run 디렉터리의 그림도 첫 draw만 그린다(CSV에는 모든 draw가 있음).
- Checkpoint: `meta.encoding`(표현 버전, 경계, δ, mode, mask channel, ε 법칙, seed 정책, schedule 종류·경계·α_init·ρ_init). 각 checkpoint에는 그 epoch의 `spd_schedule`(α, ρ)을 저장한다. 로드 시 weight에서 계산한 α와 비교하고(`check_spd_schedule`), 인코더의 μ, σ 버퍼와 현재 train 통계도 비교한다. encoding이 다르면 거부한다. v0.1–v0.3 checkpoint(meta에 encoding 없음)는 legacy로 로드된다.

### 13.4 실행 명령

```bash
python tests/test_progressive_v04.py                         # v0.4 테스트 17개
bash scripts/run_progressive_spd.sh --smoke                  # 실제 NHF smoke, 5 arm
bash scripts/run_progressive_spd.sh                          # pilot(기본): 테스트 4종 → preflight smoke → pilot → 요약
bash scripts/run_progressive_spd.sh --direct-only P0 S2 S3   # arm 선택, direct 평가만
# 단일 arm (예: S3)
python experiments/01_progressive_benchmark.py --no-smoke --set model.name=interpolation_residual \
    --set model.input_encoding.mode=negative_noise --set model.input_encoding.schedule=learned_power
# 요약만 다시
python experiments/summarize_progressive_spd.py --out <dir> --mode pilot --run P0=results/progressive/<id> ...
```

- Suite 기록: `runs/progressive_spd/<suite_id>/`(config·소스 snapshot, tracked+untracked 소스 내용 hash, 정확한 명령, stage별 log, 완료 stage, exit status, git 상태). 요약·provenance 사본은 `results/progressive_spd/<suite_id>/`, arm별 run은 `results/progressive/<suite_id>_<stage>_<arm>/`(`*.pt`, `*.log`은 git 제외)에 저장한다.
- 요약 `checks.json`은 split/subset hash, decoder 초기 hash, batch·K 순서, update 수, S2/S3 학습·validation·평가 잡음 일치, 결정적 arm의 무난수, hard DC, checkpoint α 일치, parameter 수, (pilot) 기대 count·hash·정규화·445 update를 검사한다. 하나라도 틀리면 summary가 exit 1로 실패한다. 성능 향상이 없어서 실패하지는 않는다.

### 13.5 수행한 검증 (2026-12-17, conda env `microscopy`, ROCm GPU 학습 / CPU 평가)

- 테스트: `test_progressive.py` 20/20, `_v02.py` 17/17, `_v03.py` 12/12, `_v04.py` 17/17 통과(직접 실행 1회, smoke suite 안에서 1회). v0.4 테스트는 §8의 1–8을 synthetic 입력으로 확인한다: 끝점 부호화(±5 V, 0 V)와 범위 밖 실제값 거부, 미관측 정답 변경 불변, 정확한 K, S0 fill = 0, S1–S3 fill < 0, `(q>0) == m`, t 끝점·단조성, α=1에서 fixed/learned 동치(fp32 오차 ≤ 2e-6), α 범위, 끝점 gradient 유한, 출력층이 0이 아닐 때 ρ gradient ≠ 0이고 optimizer가 ρ를 갱신, ε가 신경망 입력·예측을 바꾸지만 보간 p는 불변, 0 초기화 = 선형 보간, decoder 초기 hash·parameter 수(S3 = P0 + 1), 학습 잡음 generator 독립, S2/S3 잡음 일치, keyed bank의 순서·subset 불변, validation 결정성, batch 분할 불변(≤ 1e-6), 정확한 DC, 모든 reverse 단계의 같은 ε와 단계별 g(t(K_j)), pseudo-value floor와 count(원 관측 불변, 부호로 관측 여부를 추론하지 않음), checkpoint 왕복(ρ/α, encoding, 불일치 거부, best.pt α = 해당 epoch α ≠ last α 구분), legacy checkpoint, P0 bit 단위 회귀, 5 arm tiny 학습.
- **P0 회귀(실제 NHF smoke)**: HEAD `8022615` export(`git archive`, /tmp)와 현재 코드로 같은 P0 smoke를 실행했다. best.pt weight, epoch별 loss, batch 순서 hash, 초기 weight hash, `summary.csv` 94행, `per_waveform_metrics.csv` 12,032행, exposure 46행, split·subset manifest가 **모두 동일**했다. 차이는 checkpoint meta에 `encoding` key가 추가된 것뿐이다. suite 안의 P0 smoke도 HEAD 결과와 94/94행 같았다.
- **synthetic end-to-end**(S1, S3): 학습 → 평가(draw 3개, cold/refresh/near2, trajectory 지표) → `--checkpoint` 재평가에서 226/226행의 missing RMSE 차이가 0이었다. encoding이 다른 config(S3 checkpoint를 fixed schedule로 평가)는 `CheckpointIncompatible`로 거부됐다.
- **실제 NHF smoke suite**: `bash scripts/run_progressive_spd.sh --smoke` → suite `20261217T080404Z_spd_smoke_8551`(기록 `runs/progressive_spd/…`, 사본 `results/progressive_spd/…`, run `results/progressive/20261217T080404Z_spd_smoke_8551_smoke_{P0,S0,S1,S2,S3}`). git commit 8022615 + 미commit v0.4 변경(dirty), source hash `3f4b3042…`. 전체 3분(테스트 4종 포함).
  - 데이터: smoke 설정이다(1024 파형 상한 → train/val/test 716/152/152, test 평가 subset F64/B64 = 128, hash `5092f69c…`). pilot hash와는 비교 대상이 아니다. 2 epoch × 11 batch = 22 update, GPU 학습은 arm당 1.6–2.0 s.
  - `checks.json`의 모든 불변조건 통과(`all_invariants_pass: true`): split·subset·정규화·budget 동일, decoder 초기 hash 동일, epoch별 batch/K 순서 동일, update 수 동일, S2/S3 학습·validation·평가 잡음 hash 동일, S0/S1 무난수, hard DC 오차 0, 모든 지표 유한, parameter 수 428,356(P0–S2), 428,357(S3), best.pt α = 평가에 로드된 α.
  - S3 α: 1.000000 → 1.001563 (epoch 1) → 1.002312 (epoch 2, 선택). ρ gradient(clip 전)는 epoch 1에 11 batch 중 10개가 0이 아니었고(첫 batch는 0 초기화 출력층 때문에 0), 크기는 |g| ≤ 2.4e-5다. Adam의 정규화 때문에 ρ는 작은 gradient에도 step마다 ~lr만큼 움직인다. 이 이동이 학습 신호인지 잡음인지는 smoke로 판단할 수 없다.
  - pseudo-value floor: smoke의 모든 progressive 경로에서 floor 0회, 범위 초과 0회였다.
  - smoke 수치(nested direct missing RMSE, mV, K=16/32/64/128; 22 update 학습이라 **성능 결론 아님**): P0 45.95/28.56/12.28/8.77, S0 45.71/28.26/11.61/7.93, S1 46.23/28.36/12.43/9.47, S2 45.89/28.84/12.90/10.26, S3 45.89/28.83/12.90/10.26, linear 46.37/27.44/9.14/2.88, pchip 45.11/28.80/6.34/2.09. 짧은 학습에서는 모든 모델이 K ≥ 64에서 보간보다 나쁘다. α가 거의 1이라 S2와 S3는 거의 같다.
- 요약 그림의 schedule 축 눈금(정수 epoch)과 fixed 곡선 표시 순서만 smoke 이후에 고쳤다(표 값은 동일). 따라서 smoke suite 기록의 source hash는 현재 summarizer와 다르다.

### 13.6 지시서와 다르게 정했거나 추가로 정한 것

1. validation 잡음 seed offset(155921): instruction은 "별도 seed"라고만 했다.
2. t(K)는 모델의 c(K)를 그대로 쓴다. 그래서 SPD는 `model.cond=log_budget`과 `input_mode=xmp`를 요구하고, 아니면 거부한다. K < K_min(t > 1)도 거부한다.
3. `positive_zero`는 `schedule: fixed`를 무시하고 `none`으로 기록한다(`learned_power`는 거부). config 기본값 `schedule: fixed`를 S0에서도 그대로 쓸 수 있게 하려는 것이다.
4. `mask_channel: zero_placeholder`(선택 S5–S7)는 구현하지 않고 거부한다. S4(`negative_constant` + `learned_power`)는 코드상 허용되지만 launcher arm에 넣지 않았고, NHF에서 실행하지 않았다.
5. 평가 잡음 bank의 base seed는 **현재 run의 seed**(+130363)다. checkpoint의 학습 seed가 아니다. 모든 arm이 seed 42라 pilot에서는 같다.
6. exposure / trajectory 진단과 run 디렉터리 그림은 첫 draw만 쓴다. 표(CSV/JSON)에는 모든 draw가 있다.
7. 실제 관측값 범위 검사(GPU sync 1회/호출)는 학습 hot path에도 켜져 있다. 비용은 smoke에서 무시할 수준이었다.
8. pseudo-value 개수는 평가(`m_obs`를 넘기는 호출)에서만 센다. 학습은 teacher forcing이라 생성값이 없다.
9. ρ gradient 통계는 clip 전 값이다. ρ는 다른 parameter와 함께 clip되고 같은 weight decay를 받는다(pilot wd = 0).
10. 결측값 truth가 섞일 수 있는 경로가 없음을 보장하기 위해, 인코더는 항상 canonical zero-fill 상태와 mask에서 q를 다시 만든다(instruction §2의 "re-encode at each model call" 방식).

### 13.7 미검증·한계·미실행

- **pilot(5 epoch, 전체 test 1228)은 실행하지 않았다**(사용자가 검토 후 직접 실행). pilot 기대값(5734/1228/1228, 정규화, split·test hash, 445 update)은 summarizer의 `--mode pilot` 검사로만 구현했고, 실제 pilot 데이터에서 확인하지 않았다.
- pseudo-value floor는 synthetic 테스트로만 동작을 확인했다(smoke에서는 0회 발생).
- pilot의 평가 시간: S2/S3는 draw 3개라 model 평가가 3배다(feature fit 포함). `--direct-only`로 줄일 수 있다.
- 단일 학습 seed, 5 epoch, 탐색했던 파일 내부 평가(exploratory / in-file)다. 통계적 유의성이나 파일 간 일반화는 주장할 수 없다. paired bootstrap은 F/B 위치 group 단위이며 noise draw는 파형별로 평균한다.
- 잡음 ε는 결측값에 대한 정보를 더하지 않는다. 개선이 나오더라도 표현·정규화·최적화 효과이지 측정 정보 증가가 아니다. Gaussian DDPM이나 물리 잡음 모델이 아니다.
- 기존 v0.3 launcher 문제(이번 변경 범위 밖이라 수정하지 않음): `scripts/run_progressive_multistep.sh`와 `scripts/run_progressive_multistep_pilot.sh`는 HEAD에서 삭제된 `experiments/strip_tqdm_log.sh`를 필수 파일로 검사해 시작 즉시 실패한다. `run_progressive_multistep_pilot.sh`는 `experiments/run_progressive_multistep.sh` 경로도 참조한다. 두 script의 usage 주석도 `experiments/` 경로를 가리킨다.

## 14. v0.4.1 — SPD 학습량·최적화 통제 실험 (2026-12-17, instruction.md v0.4.1)

목적: v0.4 pilot(5 epoch)에서 SPD arm이 P0보다 나빴던 것이 짧은 학습과 최적화 설정 때문인지 확인한다. 새 방법론은 추가하지 않는다. 바꾼 것은 (A) 학습 epoch 상한과 milestone checkpoint, (B) 음수 fill 진폭 λ, 선택 실험 (C) 고정 power α와 (D) ρ 전용 LR이다. 모두 기본값에서 꺼져 있다. 기본 config와 기존 launcher(`run_progressive_spd.sh`, 5 epoch, 445 update 검사)는 그대로 동작한다.
기반: HEAD `5f8effb`(v0.4 소스 = `63b032b`) + 미commit 변경(아래 파일).

### 14.1 변경 파일

| 파일 | 변경 |
|---|---|
| `src/progressive/spd.py` | `amplitude`(λ), `schedule: fixed_power` + `alpha_fixed`, `SPDEncoder.effective_amplitude`, `g_table(..., effective=)`, 설정 검증 |
| `src/progressive/train.py` | `build_optimizer`(`train.schedule_lr`), `resolve_save_epochs`, milestone checkpoint(`epoch_EEE.pt`, `best_through_EEE.pt`, `milestones.{json,csv}`), `train_progress.json`, epoch별 `lr_by_group`·`effective_amplitude_by_K` 기록 |
| `src/progressive/checkpoint.py` | meta.train에 `schedule_lr`·`save_epochs`(provenance), `canonical_model_cfg`, `check_compat`이 checkpoint 쪽 model cfg를 정규화 후 비교 |
| `experiments/01_progressive_benchmark.py` | `--train-only`(`--checkpoint`와 함께 쓰면 오류), `loaded_checkpoint_sha256`, run_summary `evaluation_performed`·`metric_scope` |
| `configs/progressive.yaml` | `model.input_encoding.amplitude: 1.0`, `alpha_fixed: 1.0`, `train.save_epochs: []`, `train.schedule_lr: null` (기본 동작 불변) |
| `experiments/summarize_progressive_spd_extended.py` (신규) | `train` / `lock` / `evaluate` 하위 명령. v0.4 summarizer의 bootstrap·지표 함수를 import해 재사용 |
| `scripts/run_progressive_spd_extended.sh` (신규) | `--smoke`, `--stage core|fixed-alpha|schedule-lr|evaluate` |
| `tests/test_progressive_v041.py` (신규) | 9개 테스트(§14.5) |

v0.4 파일(`summarize_progressive_spd.py`, `run_progressive_spd.sh`, `test_progressive_v04.py`)과 다른 track scaffold, `datasets/scripts`는 수정하지 않았다.

### 14.2 수식과 옵션

```
fill(t) = −λ·g(t)            (negative_constant)
fill(t) = −λ·g(t)·ε          (negative_noise; ε는 v0.4와 같은 정의·seed·bank)
g(t) = t                     (fixed)
g(t) = t^α_fixed             (fixed_power; 학습 parameter 없음, v0.4 endpoint-safe 식 사용)
g(t) = t^α, α = 0.25 + 3.75·sigmoid(ρ)   (learned_power, v0.4와 동일)
```

- λ(`amplitude`)는 양의 유한 실수이며 기본값은 1이다. 0, 음수, NaN, inf, 문자열은 `ValueError`다. λ=0은 의미상 `positive_zero`와 같으므로 거부한다. `legacy`/`positive_zero`에서 λ ≠ 1이면 오류다(조용히 무시하지 않는다). λ=1이면 `effective_amplitude`가 g를 그대로 반환하므로 v0.4와 bit 단위로 같다(곱셈 없음). 실제 관측 위치의 q는 λ와 무관하다.
- 기록: `g_by_K`는 g(t)이고, `effective_amplitude_by_K`는 λ·g(t)다. validation bank fill 통계(`fill_abs_val_bank_by_K`)는 λ를 포함한 실제 fill 크기다.
- `alpha_fixed`는 `fixed_power`에서만 허용하고 양의 유한 실수여야 한다. 다른 schedule에서 1이 아니면 오류다. α_fixed=1은 fixed와 fp32 오차(≤ 2e-6) 안에서 같다.
- `train.schedule_lr`: `null`(기본)이면 v0.4의 단일 AdamW group이다. 값을 주면 학습 ρ가 정확히 1개일 때만 `[decoder, schedule_rho]` 두 group으로 나눈다. parameter identity로 중복·누락이 없음을 assert한다. 두 group의 weight decay는 같고, decoder lr과 grad clip(전체 parameter 공동), step 수는 바뀌지 않는다. fixed/fixed_power/legacy에 지정하면 오류다. group별 lr/wd/parameter 수는 `train_history.json`의 `optimizer_param_groups`와 epoch별 `lr_by_group`에 기록한다.
- `train.save_epochs`: 양의 정수이고 중복이 없어야 한다(bool, 실수, 0은 오류). epoch 상한을 넘는 값은 제외하고 `save_epochs_excluded`에 기록한다. 해당 epoch이 끝나면 `epoch_EEE.pt`(그 epoch의 정확한 weight)와 `best_through_EEE.pt`(그 시점 `best.pt`의 byte 복사, sha256 검사)를 저장한다. 최종 평가는 `best.pt`만 쓴다. milestone checkpoint로 test 평가를 반복하지 않는다.
- epoch에 의존하는 LR, scheduler, seed는 없다. 따라서 50 epoch run의 처음 5 epoch은 5 epoch run과 같은 seed stream, batch 순서, K 추첨, ε, LR을 쓴다(§14.5 테스트 4).
- `best.pt` 선택 기준(코드 확인, 변경 없음): epoch마다 `validate()`가 학습 budget(K < N; pilot은 16, 32, 39, 64, 77, 128, 153, 306)별로 validation 전체 파형의 결측 위치 오차를 pooled해 RMSE = sqrt(Σ(x̂−x0)²/결측 수)를 정규화 단위로 계산한다. 그 K별 값의 산술평균이 score이고, 이전 best보다 **엄격히 작을 때만** 갱신한다(동률이면 앞 epoch). direct + hard DC이며, SPD는 validation ε bank(draw 0)를 쓴다. held-out K(24/48/96)와 independent pattern은 선택에 쓰지 않는다.
- checkpoint 호환: v0.4 meta에는 `amplitude`가 없다. `check_compat`는 checkpoint의 model cfg를 `resolve_model_cfg`로 다시 정규화한다(사본에서만, 원본 meta는 수정하지 않음). 그래서 없는 λ는 1.0이 되고 현재 config와 같은 표현으로 비교된다. λ, schedule, α_fixed가 다르면 `CheckpointIncompatible`이다. `schedule_lr`은 학습 provenance일 뿐이라 평가 호환성 비교에 넣지 않는다.
- `--train-only`: 학습, checkpoint, 정규화, split·subset manifest(test manifest 포함, 분할 일치 검사용), provenance, `run_summary.json`(`evaluation_performed: false`, `n_summary_rows: 0`, `metric_scope`)을 남긴다. test 지표, overlay, exposure, trajectory는 실행하지 않는다. 예외: 기존 forward 진단 그림 `forward/degraded_example.png`는 test split 첫 파형에 mask만 적용해 보여 준다(모델 출력·지표 없음). 기존 동작을 바꾸지 않으려고 그대로 두었다.
- `train_progress.json`: epoch마다 갱신한다(`status: running`, 마지막 epoch 후 `complete`). summarizer는 `complete`가 아닌 run을 실패로 처리하고 manifest에 잠그지 않는다.

### 14.3 실행기와 집계기

Arm 정의(모두 같은 seed 42, decoder 초기값, 데이터, batch·K 순서, ε; S2와 A01/A025/F05/F2/L10의 학습·validation·평가 ε hash가 같다):

| Arm | input_encoding / train | Stage |
|---|---|---|
| P0 | `mode=legacy` | A |
| S0 | `positive_zero` | A |
| S1 | `negative_constant, fixed, λ=1` | A |
| S2 | `negative_noise, fixed, λ=1` | A (B의 대조군) |
| S3 | `negative_noise, learned_power, λ=1, α∈[0.25,4], α_init=1` | A |
| A01 / A025 | `negative_noise, fixed, λ=0.1 / 0.25` | B |
| F05 / F2 | `negative_noise, fixed_power, α_fixed=0.5 / 2, λ=1` | C (선택) |
| L10 | S3 + `train.schedule_lr=0.01` | D (선택) |

- `--stage core [--epochs E]`(기본 50): 테스트 5종(하나라도 실패하면 즉시 중단) → 7 arm train-only → `train_summary/`. 기대 update 수는 `epochs × min(n_train // batch, max_batches)`로 계산한다(pilot 89 × E, 50 epoch이면 4450/run, 7 run에 31,150). 실제 epoch별 batch 수와 비교한다. v0.4 pilot run(`SPD_V04_REFERENCE_SUITE`, 기본 `20261217T081304Z_spd_pilot_11568`)이 있으면 arm별 처음 min(5, E) epoch을 비교하는 `prefix_check.json`을 만든다. decoder 초기 hash, epoch별 batch·K 순서 hash, 학습 ε hash가 같아야 하고, validation score와 α의 절대 차이가 1e-6 이하여야 한다(bit 단위 일치 여부도 `val_bitwise_equal`로 따로 기록). 하나라도 어긋나면 checks 실패(exit 1)로 처리한다. 원인을 확인하기 전에는 이후 비교를 진행하지 않는다. 기준 run이 없으면 이 검사는 `null`(미수행)이다.
- `--stage fixed-alpha|schedule-lr --base-suite <core>`: base suite와 source 내용 hash, config hash, epoch 상한이 같고 base가 exit 0으로 끝났을 때만 실행한다. 새 run ID로 F05·F2 또는 L10만 학습하고, base suite의 run을 참조해 validation summary를 다시 만든다.
- `--stage evaluate --base-suite <core> [--include <optional suite> ...] [--progressive]`: ① `selection_manifest.json`을 먼저 잠근다. 내용은 arm별 best.pt 경로, sha256, epoch, validation score, 실제 설정, α, validation 순위이며, 이미 있으면 덮어쓰지 않는다. ② 그 다음 test를 평가한다: manifest의 모든 arm best.pt, direct + linear/pchip, K 16/32/64/128 + held-out 24/48/96, nested + independent, ε draw 0/1/2, 결정적 arm은 1회. 로드한 checkpoint의 sha가 manifest와 다르면 실패한다. `--progressive`는 P0와 validation이 가장 좋은 비-P0 arm 1개에 대해서만 cold/refresh(2/4/all), near2, exposure를 평가한다.
- `--smoke`: 작은 실제 NHF(1024 cap, 2 epoch × 11 batch, milestone 1·2)로 위 과정 전체(10 arm 학습 → train summary → `--progressive` lock → direct 10 arm + progressive 2 arm → eval summary)를 한 suite에서 실행한다. pilot 결과와 섞이지 않는다.
- 산출물: 원본 기록은 `runs/progressive_spd_extended/<suite>/`(config, source snapshot, source/config hash, 명령, stage log, completed, exit code, git 상태)에, 추적용 사본(summary, manifest, provenance)은 `results/progressive_spd_extended/<suite>/`에, arm별 run은 `results/progressive/<suite>_{train,eval,prog}_<arm>/`에 둔다. 실행 중 HEAD나 source hash가 바뀌면 중단한다.
- `train_summary/`: `arms.csv`, `milestones.csv`, `training_history.csv`, `amplitude_schedule.csv`, `validation_ranking.csv`(P0 및 계획된 비교군 대비 상대 개선, 1% 탐색 휴리스틱 표시; 통계 유의성 아님), `prefix_check.json`, `checks.json`, 그림 3개(`validation_curves.png`, `amplitude_by_K.png`, `alpha_and_schedule.png`). 마지막 epoch이 best이면 `not_converged_flag`에 표시한다(실패 조건 아님). validation-only summary에서 test 검사는 N/A로 표시하고 통과로 쓰지 않는다.
- `eval_summary/`: `test_summary.csv`, `draw_summary.csv`, `primary_endpoint.csv`(파형별 missing RMSE 평균, V; 확률적 arm은 파형마다 draw 평균), `paired_differences.csv`, `paired_not_performed.csv`(계획 비교 중 수행하지 못한 것과 이유), `arms.csv`, `checks.json`, 그림. 계획 비교: P0 vs S0–S3, S2 vs A01/A025, S2 vs F05/F2, S3 vs L10. CI는 고정된 모델에 대한 F/B 위치 group bootstrap이며 다중 비교·공간 상관·단일 seed는 보정하지 않는다.
- `checks.json` 항목: split·val·test subset hash, count, 정규화, 학습 budget, decoder 초기 hash, epoch별 batch·K hash, update 수, arm 설정과 spec 일치, 잡음 arm의 학습·validation(·평가) ε hash, 결정적 arm 무난수, milestone(정확 epoch val = history, best-through = 그 시점까지의 argmin, 파일 sha), best epoch = argmin, learned α checkpoint 일치, 유한성, parameter 수, (평가) hard DC, manifest checkpoint sha, source provenance. pilot mode에서는 instruction §5의 고정값(5734/1228/1228, split·val·test subset hash, 정규화 mean/std/n_values, 89 update/epoch, decoder 초기 hash, 학습 잡음 seed 104771)을 확인한다. v0.4 epoch 5 validation 값(P0 0.015154038399530502, S3 0.016200524997949654)은 상수로 넣지 않았고, 위 prefix 검사에서 v0.4 run의 history와 직접 비교한다. 하나라도 틀리면 exit 1이다.

### 14.4 실행 명령 (사용자가 직접 실행)

```bash
# 필수 core (Stage A + B, 7 run, train-only; 테스트 5종 포함)
bash scripts/run_progressive_spd_extended.sh --stage core --epochs 50
#   시간이 부족하면 별도 새 suite로 모든 arm 공통 상한: --epochs 20 또는 30
# 선택 (core suite 완료 후, 사용자가 명시적으로 실행할 때만)
bash scripts/run_progressive_spd_extended.sh --stage fixed-alpha --base-suite <core_suite_id>   # F05, F2
bash scripts/run_progressive_spd_extended.sh --stage schedule-lr --base-suite <core_suite_id>   # L10
# 선택 잠금 → test 평가 (선택 suite를 포함하려면 --include, reverse 평가는 --progressive)
bash scripts/run_progressive_spd_extended.sh --stage evaluate --base-suite <core_suite_id> \
    [--include <fixed_alpha_suite_id>] [--include <schedule_lr_suite_id>] [--progressive]
# smoke / 테스트
bash scripts/run_progressive_spd_extended.sh --smoke
python tests/test_progressive_v041.py
```

예상 비용(v0.4 pilot의 epoch 시간에서 추정; 측정값 아님): P0 약 1.4 s/epoch, SPD 잡음 arm 약 4.5 s/epoch(validation 포함). 50 epoch core 7 run은 학습만 약 15–25분이고, 여기에 데이터 로드와 테스트 시간이 더해진다. milestone checkpoint는 run당 10개 × 1.7 MB이다(git 제외).

### 14.5 수행한 검증 (2026-12-17, conda env `microscopy`, ROCm GPU 학습 / CPU 평가)

- 회귀 테스트: `test_progressive.py` 20/20, `_v02.py` 17/17, `_v03.py` 12/12, `_v04.py` 17/17. v0.4 테스트는 수정하지 않았다.
- 신규 `test_progressive_v041.py` 9/9(synthetic 입력, 실제 NHF 아님):
  1. λ=1이 v0.4 설정(키 없음)과 q·ρ gradient·2 epoch 학습 history·α·weight hash 모두 bit 단위로 같다. λ=0.1/0.25에서 결측 fill만 λ배가 되고(상대 오차 ≤ 1e-6) 실제 값은 같다. 부호 분리가 유지되고 constant와 noise의 평균 fill이 같다. 잘못된 λ는 거부되고, legacy/positive_zero에서 λ≠1이면 거부된다. 0 초기화 = 선형 보간, 정확한 DC. λ=0.25 학습은 S2와 decoder 초기 hash, batch 순서, 학습·validation ε hash가 같고, `effective_amplitude_by_K = λ·g`, fill 통계 = λ × S2.
  2. amplitude 키를 지운 v0.4 형식 meta는 λ 생략·λ=1 config 모두와 호환된다(원본 meta는 불변). λ=0.25, fixed schedule, fixed_power는 `input encoding` 불일치로 거부되고, strict 로드와 α 일치도 확인한다. fixed_power: α=1 ≈ t(≤ 2e-6), 0.5/2에서 끝점 0/1, 단조, t^α와 일치, parameter 0개(parameter 수 = S2), 잘못된 α_fixed와 다른 schedule에서 쓰면 거부된다.
  3. `schedule_lr`: null이면 group 1개(ρ 포함). 0.01이면 decoder/ρ group으로 나뉘고 중복·누락이 없다. Adam 첫 step에서 ρ는 약 0.01, decoder weight는 ≤ 1e-3만큼 움직인다. fixed/fixed_power/legacy에 지정하거나 lr=0이면 오류다. 2 epoch 학습에서 `lr_by_group`, meta, checkpoint 왕복 α가 일치하고, 같은 조건의 단일 group보다 α가 더 많이 움직인다.
  4. 2 epoch run과 4 epoch run의 처음 2 epoch에서 train loss, validation(평균·K별), batch 순서 hash, LR, 학습 ε hash, α/ρ가 같다. 4 epoch run의 `epoch_002.pt` weight도 2 epoch run의 `last.pt`와 같다. milestone [1,2,9]에서 9는 제외된다. exact val = history, best-through epoch/score = 그 시점 argmin, 파일 sha 일치, best.pt = 전체 argmin, `train_progress` = complete. 기본값(save_epochs 없음)이면 `best.pt`, `last.pt`만 만든다(v0.4와 같다). 잘못된 save_epochs는 거부된다.
  5–6. subprocess 통합 검사(synthetic): `--train-only --checkpoint`는 오류, train-only run은 `eval/` 없이 `evaluation_performed=false`. summarizer `train`은 정상 run에서 통과하고, epoch 상한 불일치, arm 라벨과 설정 불일치(A01 라벨에 S2 run), 미완료 run에서는 exit 1이다. `lock`은 미완료 run을 거부하고 기존 manifest를 덮어쓰지 않는다. `--progressive` lock은 P0 + 최고 비-P0 arm을 고른다. `evaluate`는 정상이면 통과하고, manifest sha가 다르거나 계획된 progressive 평가가 빠지면 exit 1이다. 계획 비교 중 수행 못 한 것(A01−S2)은 이유와 함께 기록되고, baseline은 한 번만 집계된다.
  7. 두 launcher `bash -n`, 기존 summarizer의 445 update 기대값과 기존 launcher의 `epochs=5` 유지, `--stage evaluate`는 base suite 없이 거부.
- launcher 인자 검사(수동): `--stage evaluate`(base 없음), `--smoke --epochs 3`, `--stage core --base-suite x`, 잘못된 stage, `--epochs 0`, `--stage core --progressive`는 모두 exit 2, 없는 base suite는 exit 1이다. 실패 시 suite 디렉터리를 만들지 않는다.
- **v0.4 checkpoint 호환·기본 동작 회귀(실제 NHF, pilot 데이터)**: 사용자의 v0.4 pilot `…_pilot_P0`, `…_pilot_S3` best.pt를 현재 코드와 v0.4 pilot 명령 그대로(amplitude 키 없이) `--checkpoint` direct 평가했다 → run `results/progressive/20261217T092822Z_v041_compat_v04pilot_{P0,S3}`. `eval/summary.csv`의 direct·linear·pchip 행(P0 42행, S3 70행, draw 3개)에서 **모든 지표·feature 열이 v0.4 pilot 결과와 문자열 단위로 같다**(다른 열은 시간 측정 2개뿐). split `90886218…`, test subset `d504757b…`, validation subset `758894ed…`. nested 7-K 평균 direct missing RMSE는 P0 0.0201442181 V, S3 0.0209795903 V로 instruction의 v0.4 값과 같다. S3 α = 1.0038090944(checkpoint와 일치). S1–S3 checkpoint는 strict 로드에 성공했다(λ는 1.0으로 정규화).
- **실제 NHF smoke**: `bash scripts/run_progressive_spd_extended.sh --smoke` → suite **`20261217T093021Z_spdx_smoke_e2_37289`**(최종 코드, source 내용 hash `392306ea…`, HEAD `5f8effb` + 미commit 변경). 기록은 `runs/progressive_spd_extended/…`, 사본은 `results/progressive_spd_extended/…`, run은 `results/progressive/20261217T093021Z_spdx_smoke_e2_37289_{train,eval,prog}_<arm>`에 있다. 전체 6분이었다(테스트 5종 20/17/12/17/9 통과 포함).
  - smoke 데이터(1024 상한, train/val/test 716/152/152, test 평가 128 파형)이고 2 epoch × 11 batch = 22 update/arm, GPU 학습은 arm당 1.4–2.4 s였다. pilot hash와 비교하는 대상이 아니다.
  - `train_summary/checks.json` `all_invariants_pass: true`: 10 arm 모두 complete이고 test 평가는 없다. split·val·test manifest·정규화·budget·decoder 초기 hash·epoch별 batch/K 순서가 같다. update 22/22, 10 arm 설정이 spec과 일치한다. 잡음 arm 7개(S2 S3 A01 A025 F05 F2 L10)의 학습·validation ε hash가 같고 S0/S1/P0는 난수를 뽑지 않았다. milestone 1·2(정확 epoch·best-through·sha)와 best = argmin이 맞다. α checkpoint 일치(S3 1.0023121, L10 1.0232964; 10배 ρ lr로 α가 더 움직임), 유한성, parameter 수 428,356(S3·L10 428,357)도 확인했다. `prefix_vs_v04`는 smoke라 미수행(null). 2 epoch이라 10 arm 모두 `not_converged_flag`다.
  - `selection_manifest.json`은 test 평가 전에 잠겼다. `--progressive` 대상은 P0와 S0(smoke validation 최저 비-P0 arm)였다.
  - `eval_summary/checks.json` `all_invariants_pass: true`: manifest checkpoint sha 12/12(direct 10 + progressive 2) 일치, 모든 arm 평가 완료, split·test subset 일치, 평가 ε bank 일치, draw 0/1/2, 결정적 arm 1회, hard DC 오차 0, 지표 유한. 계획 비교 9개(P0 vs S0–S3, S2 vs A01·A025·F05·F2, S3 vs L10)와 v0.4의 인접 비교 3개(S1−S0, S2−S1, S3−S2)를 모두 수행했다(`paired_not_performed.csv` 비어 있음).
  - 재현성: 수정 전 코드(그림 marker와 suite_info 표기만 다름)로 먼저 실행한 smoke suite `20261217T092141Z_spdx_smoke_e2_32020`(같은 방식으로 보존)와 `validation_ranking.csv`, `primary_endpoint.csv`, `paired_differences.csv`가 byte 단위로 같다. 그 suite의 `suite_info.txt`는 `progressive=0`으로 잘못 표기됐다(실제로는 `--progressive`로 잠금; 이후 수정).
  - v0.4 smoke와의 일치: P0 nested direct missing RMSE 45.95/28.56/12.28/8.77 mV, S3 45.89/28.83/12.90/10.26 mV(K=16/32/64/128)로 v0.4 smoke suite `20261217T080404Z_spd_smoke_8551`(§13.5)의 값과 같다.
  - smoke 수치(22 update라 **성능 결론 아님**): validation 순위 S0 < A025 < A01 < P0 < S1 < F2 < F05 < L10 ≈ S3 ≈ S2. nested direct 7-K 평균 missing RMSE(mV)는 P0 22.81, S0 22.31, S2 23.45, A025 22.54, A01 22.69, linear 20.51, pchip 19.44이다. 모든 모델이 아직 K ≥ 64에서 보간보다 나쁘다.

### 14.6 지시서와 다르게 정했거나 추가로 정한 것

1. `--eval-split validation`(선택 항목)은 구현하지 않았다. 선택 기준은 학습 중 epoch별 validation 기록과 그 값으로 저장된 `best.pt`/milestone이며, 별도 validation 재평가 runner는 필요하지 않았다.
2. λ ≠ 1 또는 α_fixed ≠ 1을 legacy/positive_zero에 지정하면 무시하지 않고 오류로 처리한다.
3. `schedule_lr`의 lr은 양수여야 한다(0은 오류). decoder group과 ρ group은 같은 `train.weight_decay`를 쓴다(pilot 0). 별도 ρ weight decay 옵션은 없다.
4. `best_through_EEE.pt`는 그 시점 `best.pt`의 byte 복사본이다(meta·epoch·α 포함). 따라서 `best_through_EEE.pt`의 `epoch` 값은 best epoch이고 EEE가 아니다.
5. `--progressive`의 SPD arm은 "P0를 제외하고 validation best score가 가장 낮은 arm"이다. S0와 선택 arm도 후보에 포함된다. 지시서의 "validation 최고 SPD 1개"를 이렇게 해석했다. smoke에서는 S0가 선택됐다.
6. 평가 stage는 각 arm의 학습 설정을 다시 지정해 `--checkpoint`로 평가하고(`check_compat`가 설정 불일치를 거부), L10의 `schedule_lr`은 평가 명령에 넣지 않는다(호환성 비교 대상이 아니다).
7. smoke는 core와 선택 arm 10개를 모두 학습하고 `--progressive`로 잠근다. 별도 `--stage` 없이 한 suite에서 끝나며 `suite_info.txt`의 `stage=smoke`다.
8. v0.4 기준 suite 경로는 환경변수 `SPD_V04_REFERENCE_SUITE`로 바꿀 수 있다(기본 `20261217T081304Z_spd_pilot_11568`).
9. train-only run에도 기존 forward 진단 그림(`forward/degraded_example.png`)이 남는다(§14.2).
10. 평가 결과의 `paired_not_performed.csv`는 계획 비교가 모두 수행되면 빈 파일이다(header 없음).
11. `.gitignore`가 run의 `checkpoints/` 디렉터리 전체를 제외하므로 `checkpoints/milestones.{json,csv}`도 로컬에만 남는다. 추적용 사본은 suite의 `train_summary/milestones.csv`(경로·sha256 포함)이다.

### 14.7 미검증·한계·미실행

- **50 epoch core, 선택 stage C/D, pilot 규모 test 평가는 실행하지 않았다**(사용자가 검토 후 직접 실행). 실제 pilot에서 4450 update, 5 epoch prefix 재현, milestone 크기·시간은 아직 확인하지 않았다. prefix 동일성은 synthetic 테스트(2 vs 4 epoch)와 v0.4 checkpoint 재평가로만 간접 확인했다. 실제 GPU(ROCm) 학습의 bit 재현성은 v0.4에서 같은 환경 P0 재실행으로 확인한 범위까지만 보장된다.
- Stage C/D는 코드, 테스트, launcher stage, smoke(2 epoch)까지 확인했다. 실행 여부는 사용자가 정한다.
- 50 epoch도 수렴을 보장하지 않는다. best epoch이 마지막 epoch이면 `not_converged_flag`로 보고한다. 단일 training seed, 이미 탐색한 파일 안의 test(exploratory / in-file)이다. 1% 기준은 사전에 정한 탐색 휴리스틱이고 유의성 검정이 아니다. λ를 바꾸면 fill의 평균과 분산이 함께 변하므로 A01/A025의 향상만으로 무작위성의 이점을 주장할 수 없다. 잡음은 측정 정보를 더하지 않는다.
- 기존 v0.3 launcher 문제(§13.7)는 범위 밖이라 그대로 두었다.
