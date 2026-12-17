# Spatial / SCSE v0.1 — Stage 0 구현 노트

- 작성: 2026-12-17 (UTC 13:2x). 기준 지시서: `instruction.md` (Spatial/SCSE v0.1 Stage 0). 연구 기준 문서: `PROJECT_SPATIAL.md` (수정하지 않음).
- 코드 기준: HEAD `a14b29e` + 미커밋 신규 파일 (dirty). launcher가 `source_snapshot.tar.gz`와 source hash를 run별로 기록한다.
- 이 문서의 수치는 **smoke (train 32 / val 16 XY group) 결과**이며 pilot 결론이 아니다. Pilot은 실행하지 않았다.

## 1. 범위

구현: geometry 검증 → spatial block split / radius-2 patch / random control → shared nested mask → sparse descriptor (RAW, RES, POD3/8/16) + oracle 진단 → train-fit / validation ridge probe → paired 비교 + spatial block bootstrap → shortlist (자동 모델 결정 없음).

미구현 (지시서 범위 밖): 신경망 학습, test 평가, pilot 실행, λ/β sweep, LATENT descriptor, Stage 1/2/3.

## 2. 파일

| 파일 | 내용 |
|---|---|
| `src/spatial/__init__.py` | 패키지, `__version__ = "0.1.0"` |
| `src/spatial/data.py` | `patch_offsets`, `patch_blocks`, `eligible_center_mask` (radius-2 erosion), `read_xy_nm`, `geometry_report`, `BlockReader` (읽기 전용 h5py, dedup + 정렬 slab read, test/buffer 요청 거부), `select_centers`, `assign_random_controls`, `build_selection`, `split_context_checks` |
| `src/spatial/sparse.py` | `shared_mask` (기존 `progressive.forward` 규칙 재사용), `SparseView` (full→sparse 유일 경로 `observe`), `require_sparse` |
| `src/spatial/similarity.py` | `cosine` (invalid reason 코드), `SparseRefFit` (RES), `full_reference_fit` (oracle), `PODBasis`, `PODSparse`, `phase` / `unit_phasor` |
| `src/spatial/probes.py` | `interp_linear_sparse`, `interp_pchip_sparse`, `hard_dc`, `context_weights`, `weighted_context`, `RidgeProbe`, `center_metrics`, `block_bootstrap` |
| `src/spatial/stage0.py` | train-only 전처리, K별 context, sparse feature / oracle 계산 (chunk), probe arm 31개, paired summary |
| `src/spatial/analysis.py` | distance / similarity / phase / fit stability / POD condition / residual context 요약, primary ranking, shortlist |
| `src/spatial/plots.py` | 그림 01–08 |
| `src/spatial/synthetic.py` | 테스트용 NHF 형식 fixture (부드러운 a/τ/b/c field, XY 채널, free wave, sentinel) |
| `experiments/spatial_stage0.py` | CLI (`--mode smoke|pilot` 필수, `--source nhf|synthetic`, `--run-id`, `--set`, `--compare-runs A B`) |
| `configs/spatial.yaml` | 전체 설정 (§3) |
| `scripts/run_spatial_stage0.sh` | launcher (`--smoke` 또는 `--pilot` 필수) |
| `tests/test_spatial_stage0.py` | 신규 테스트 9개 (§8 항목 1–9) |
| `AGENTS.md` | §11 최소 변경 (문서 참조 규칙 1줄 수정, 누수 규칙 2줄 추가) |
| `results/spatial/STAGE0_NOTES.md` | 이 문서 |

수정하지 않은 것: `PROJECT.md`, `PROJECT_SPATIAL.md`, `instruction.md`, `src/progressive/`, progressive configs/scripts/tests/results, Learnable Sampling scaffold, `datasets/scripts`, Research Log 07.

지시서 대비 차이:
- CLI 이름: `experiments/02_fixed_sampling.py`가 이미 있으므로 `experiments/02_spatial_stage0.py` 대신 `experiments/spatial_stage0.py`를 사용했다.
- 그림 `08_examples.png`를 추가했다 (§6의 대표 예시 3–5개; smoke에서는 4개).
- `context_manifest`는 크기 때문에 `context_manifest.csv.gz`로 저장한다.
- `SparseView`는 K = N을 허용한다. sparse fit과 full-rate `ReferenceFitBatch`의 동치 테스트(§8.6)에만 쓰고, 실험 budget은 16/32/64/128이다.
- Independent mask 진단은 구현하지 않았다 (`masks.independent_diagnostic: false`). nested만 사용하며 independent라고 주장하지 않는다.
- Synthetic fixture는 split block size 16 (64×64 등 작은 grid용)을 쓴다. 실제 NHF는 64.
- 추가 산출물: `strata_counts.csv`, `context_weights.csv`, `label_map.npz`, `train_artifacts.npz`, `run_summary.json`, `provenance.json`, `run.log`, `runs.tsv`.

## 3. 실제 사용 설정 (`configs/spatial.yaml`)

- Data: `datasets/Polzmer_WMNMA/fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf`, signal `fast_in_deflection_16bit`, segments scan_forward / scan_backward, 단위 V. 범위 밖 샘플은 clip하지 않고 XY group (F+B)을 drop (`drop_position`). Slab read 4096 blocks.
- Geometry gate: F/B p99 ≤ 2 pitch, axis cross ratio ≤ 0.1, spread ratio (p99/median) ≤ 1.5, row-wrap 거리 ≥ 10 pitch, outlier (|step/median − 1| > 0.25) 비율 ≤ 1%.
- Split: `spatial_block_labels(512, 512, 64, [.7,.15,.15], buffer=2, seed=42)` (기존 함수 재사용). Eligible = radius-2 patch 25위치 label이 모두 같고 ≥ 0. R1/R2/CENTER 모두 같은 center.
- Sampling: center seed 42, random seed 4201. Pilot train 1024 / val 256 XY group, smoke 32 / 16. Random control은 같은 split, Chebyshev ≥ 16, center당 후보 256개.
- Masks: nested_uniform + endpoints, K = 16/32/64/128, primary K = 16, 32. Ω_K는 모든 위치에 동일하고 `configs/progressive.yaml`의 forward 규칙과 일치한다 (`masks.csv: matches_progressive_forward=True`).
- Similarity: norm threshold 1e-12. RES: C = [40, N−40), τ ∈ [−40, 40], min |J| = 6, tie rtol = atol = 1e-12. POD: d = 3/8/16, ridge λ = 1e-4·σ_max², unreliable if rank < d, d > K, cond > 1e8. Phase maps: angular, linear, power0.5, power2. Saturation thresholds 0.99 / 0.999.
- Probe: ridge λ = 1e-2, softmax β = 4, scale floor 1e-8. Bootstrap: seed 42, 2000 draws, 64×64 block. Heuristic 1%, valid-pair gate 0.95.

## 4. 수식 ↔ 코드 대응

- **Geometry** (`geometry_report`): col +1 step과 row +1 step의 (dx, dy)를 segment별로 집계한다 (median, p95, p99). 물리 축 = 큰 성분, cross ratio = |작은 성분| / |큰 성분|. row 끝 → 다음 row 시작 거리로 wrap 인접성을 확인한다. F/B는 기존 `fb_offset_check` (동일 index XY 거리 / pitch_min)를 쓴다.
- **Patch**: storage grid (row, col) 기준 Chebyshev radius. 24 offsets는 row-major이고 R1의 8개는 그 순서 그대로의 부분집합이다. Wrap·padding·flip은 하지 않으며, grid 밖은 예외를 낸다.
- **Sparse 관측**: `SparseView.observe(X, m)`이 `Y = X[..., Ω_K]`를 만든다. 공통 1-D bool mask만 허용한다 (row별 mask는 예외). 모든 sparse 경로(descriptor, interpolation, POD, probe feature)는 `require_sparse`로 SparseView만 받는다.
- **정규화**: `z = (y − μ)/σ`. μ, σ는 scalar이고 train center full-rate waveform (F+B)에서만 계산한다 (`AffineNorm`).
- **RAW**: `s_pq = ⟨Y_p, Y_q⟩ / (‖Y_p‖‖Y_q‖)`. Norm ≤ 1e-12이면 invalid (reason 2).
- **RES** (`SparseRefFit`): J = Ω_K ∩ C. τ마다 템플릿 `f_τ[j] = f(j − τ)`를 쓴다 (f = free wave nm / sensitivity → V; J ⊂ C이므로 wrap 없음). `a_τ = max(0, cov(y_J, f_τ)/var(f_τ))`, `SSE_τ = Σ(y_c)² − a_τ²‖f_τ,c‖²`. τ* = argmin SSE이며, tie(isclose)이면 |τ|가 최소인 것, 그다음 오름차순 첫 번째를 고른다. `b = ȳ − a·f̄_τ*`, residual `r = y_J − a f_τ*,J − b`. RES similarity = cos(r_p, r_q). K = N에서 기존 `ReferenceFitBatch`와 shift가 정확히 같고 a, b는 atol 1e-10으로 일치한다 (테스트 6).
- **POD** (`PODBasis` / `PODSparse`): train center waveform에서 μ와 `X − μ = U Σ Vᵀ` (economy SVD)를 구한다. 부호 규약은 각 basis 열의 |최대| 성분이 양수가 되도록 한다. Sparse 계수 `â = argmin ‖A â − (y − μ_Ω)‖² + λ‖â‖²`, `A = U[Ω, :d]`, λ = 1e-4·σ_max(A)², SVD filter `s/(s²+λ)`로 푼다. POD_d similarity = cos(â_p, â_q). POD_RECON_d = μ + U_d â (+ hard DC). Sparse basis가 0이면 계수 0, rank 0으로 표시된다.
- **Phase**: angular θ = arccos(s); linear θ = π(1−s)/2; powerγ θ = π((1−s)/2)^γ. 모두 θ(1) = 0, θ(−1) = π, 단조이다. `unit_phasor` = e^{iθ}. Complex 곱과 실수 2채널 (cos θ·h, sin θ·h)의 동등성을 atol 1e-12로 테스트했다. Stage 0의 phase는 분석(분포·resultant)에만 쓰고 probe 입력에는 넣지 않는다.
- **Context weighting**: valid pair에 대해 `w_pq = softmax_q(β s_pq)`, invalid는 0이다. 모두 invalid면 uniform (fallback flag). MEAN arm은 uniform이다.
- **Ridge probe**: feature F = [z_p (K), Σ_q w_pq z_q (K)] (CENTER = z_p, CENTER_DUP = [z_p, z_p]). Target E = (X_p − LIN(Y_p))[miss] / σ. Train-only 표준화 (std < 1e-8 → scale 1), intercept는 centering으로 처리한다. Objective는 `(1/n)‖Fs W − Ec‖² + λ‖W‖²`, 즉 `(FsᵀFs + nλI) W = FsᵀEc`이다 (gradient = 0 테스트). 예측은 `X̂ = LIN + σ Ê` (miss 위치) 후 hard DC: 관측 위치에 Y를 그대로 복사 (bit-exact 검사).
- **Metric**: pooled missing RMSE (V) = sqrt(Σ_waves Σ_{t∉Ω} (x̂−x)² / (n_waves·(N−K))). F+B 모든 center waveform을 합한다. Primary = K=16과 K=32 missing RMSE의 산술평균.
- **Paired / bootstrap**: val XY group별 (F+B 합) squared-error 차이. 64×64 storage block 단위 resampling, 2000 draws, seed 42, 95% percentile CI (V²). Block 수가 20 미만이면 "descriptive only"로 표시한다.
- **Shortlist**: 후보 = gate 통과 LOCAL_{desc}_R1 (val local_r1 valid fraction ≥ 0.95 at K=16,32; POD는 unreliable 아님; invariants pass). 1순위 = primary 최소, 2순위 = 다른 descriptor family의 최소. R2 arm은 참고용이다. 1% heuristic은 유의성 검정이 아니며 `automatic_model_selection=false`.

## 5. 누수 방지 / 불변조건 구현

- `BlockReader`는 label ∉ {train, val}인 block 요청을 I/O 전에 `TestReadError`로 거부하고 `refused_requests`를 센다. Test center는 geometry로만 예약 (개수 + sha256)하고 test 값은 읽지 않는다.
- 전처리 (norm, POD, residual mean)는 train center만 사용하며 hash를 기록한다. 테스트 5에서 val/test 원시값을 바꾼 fixture로 다음을 확인했다:
  - 전처리 hash, selection, probe coefficient가 동일하다.
  - val metric만 바뀐다.
- Sparse 입력 전용:
  - 테스트 5에서 center/local/random의 미관측 sample을 바꿔도 모든 sparse feature·similarity·POD recon이 동일했다 (oracle은 달라짐).
  - CLI도 실행마다 val 8 center × K × segment에 대해 같은 perturbation 검사를 수행한다 (`checks.json: sparse_input_only`).
- `checks.json`의 필수 boolean은 모두 구현했다. 추가 항목: `masks_match_progressive_rule`, `counts_meet_targets`, `required_outputs_present`. Epoch 관련 필드는 없다 (신경망 없음).
- Invalid sample QC는 XY group 단위 (F+B 동시)로 처리하며 reconstruction error로 필터링하지 않는다. Shortfall은 기록만 하고 기준을 완화하지 않는다.

## 6. 테스트 (실제 실행, `microscopy` env)

`tests/test_spatial_stage0.py` — **9/9 passed**. Synthetic fixture와 임의 배열만 사용하며 실제 NHF 수치가 아니다.

1. grid indexing / offsets / no wrap / erosion / geometry fail-fast: 축 혼동, noise, row wrap, F/B > 2 pitch에서 각각 실패해야 함.
2. split·context disjoint, label purity, canonical sort, seed 재현성, random seed 변경 시 random만 변경, corner case.
3. reader:
   - 직접 calibrated read와 bit-exact 일치;
   - sentinel → NaN (clip 없음), `oor_policy=error` 예외;
   - cache 재사용, unsorted / duplicated 요청;
   - test·buffer 요청 거부, QC drop.
4. shared mask: 정확한 K, endpoints, nested, progressive `build_forward`와 일치, row별 mask 거부, `require_sparse`.
5. 누수: val/test 값 변경 fixture, 미관측 sample perturbation.
6. RES fit:
   - 알려진 shift/scale/offset 복원, a ≥ 0, tie → τ = 0;
   - 상수 입력에서 R² N/A, min points, 상수 template;
   - K = N에서 `ReferenceFitBatch`와 동치.
7. POD: exact rank-3 복원, 직교·부호 규약, d > K / rank 부족 → unreliable, hash 재현.
8. cosine / phase 항등식, complex 곱 vs 실수 2채널 (atol 1e-12).
9. weights / ridge:
   - softmax, fallback, 동일 feature 폭;
   - 선형 복원, λ 규약 gradient = 0, intercept, 상수 열;
   - no spurious context gain (< 1%), hard DC, metric 분모.
10. CLI synthetic end-to-end 2회:
    - `--compare-runs` identical, 변경 감지 (exit 1);
    - 필수 checks/스키마 확인, test metric 없음, `--mode` 없이 실행 거부.

기존 회귀 테스트 (launcher preflight로 실행): `test_progressive.py` 20/20, `_v02` 17/17, `_v03` 12/12, `_v04` 17/17, `_v041` 9/9 → **75/75 passed**. 합계 84/84.

이번 작업 중 테스트로 발견해 고친 것:
- `SparseRefFit`: 상수 입력의 R²가 round-off로 유한하게 나오던 문제. 이제 total ≤ thr이면 N/A.
- `PODSparse`: sparse basis가 0일 때 0/0이 나던 문제. 이제 계수 0, rank 0, unreliable로 처리한다.

## 7. 실제 NHF smoke (launcher)

명령:
```bash
bash scripts/run_spatial_stage0.sh --smoke
```

- Suite `20261217T131622Z_stage0_smoke_104828`. Run `..._a`, `..._b`.
- source_content_sha256 `882a279c…`, exit 0, `all_invariants_pass=true` (a, b 모두).
- `rerun_compare.json: identical=true` (시간·RSS·경로 등 volatile 필드 제외 전 산출물 비교).
- 산출물: `results/spatial/stage0/<run>/`, raw: `runs/spatial/<run>/` (per_pair.npz, probe_coefficients.npz, test_geometry_eligible.npz), suite 기록: `runs/spatial/suites/<suite>/`.

검증된 데이터 사실 (대표 파일):
- N = 612, 512×512, int16, ±32767 → ±5 V.
- Col +1 = +x (median 42.67 nm), row +1 = +y (median 39.14 nm). Pitch가 **비등방**이다.
- Row wrap 인접성 없음 (≈ 21.8 µm). F/B 동일 index 거리 median 1.97 nm, p99 0.856 pitch.
- `geometry_ok`, `fb_pairing_ok` = true.
- Eligible pool: train 168,940 / val 32,596 / test 29,584 (geometry only). Smoke 선택 32/16, QC 거부 0, shortfall 0.

Smoke 결과 (val 16 XY group = 32 waveforms. **탐색적이며 결론 아님**):

| arm | primary missing RMSE (mV) |
|---|---|
| LOCAL_POD3_R1 | 21.11 |
| LOCAL_MEAN_R1 | 21.20 |
| CENTER | 22.26 |
| RAND_MEAN_R1 | 23.32 |
| LIN | 39.85 |
| PCHIP | 40.67 |
| POD_RECON_3 / 8 / 16 | 49.9 / 69.7 / 49.8 |

- K별 LOCAL_MEAN_R1 vs CENTER 상대 이득: K16 +2.7%, K32 +8.2%, **K64 −4.6%, K128 −7.1%**. Context 이득이 budget에 따라 부호가 바뀐다.
- Shortlist (자동 결정 아님):
  - 1순위 LOCAL_POD3_R1, 2순위 LOCAL_RAW_R1, top-2 within 1% = true.
  - LOCAL_POD3_R1 vs LOCAL_MEAN_R1 +0.41% → uniform weighting과 분리되지 않는다 (< 1%).
- Bootstrap block 수 7 → "descriptive only". K16 LOCAL_MEAN_R1 vs CENTER의 CI는 0을 포함한다.
- Similarity (val, K=16):
  - RAW local_r1 median 0.99994, ≥ 0.99 비율 100% (포화). RAW weighting은 사실상 uniform이다.
  - RES local valid 100%, oracle Pearson 0.93.
  - POD8 local oracle Pearson 0.36 (K=16), 0.71 (K=32).
- RES shift exact rate (sparse vs full fit): K16 0.44, K32 0.38, K64 0.91, K128 0.94. |Δτ| median 1 (K ≤ 32). Full fit R² median 0.992.
- POD condition: K=16, d = 3/8/16 → 2.8 / 20.1 / 663, 모두 rank full, unreliable 없음.
- Ω_16 = {0, 38, 76, …, 458, 534, 572, 611}. 기존 nested_uniform 규칙상 458→534 간격(76)이 다른 간격(≈38)의 두 배다. 기존 규칙을 그대로 사용했다.

## 8. 시간 / 메모리

측정 (smoke, run a):
- 총 19.5 s: inspect 2.1, split/select/read 0.3, masks/전처리 0.1, chunks 0.6, analysis 1.3, probes 10.6, figures 4.5.
- Peak RSS 977 MB (import 직후 기준선 ≈ 790 MB).
- Reader: 2,332 blocks / 2,744 h5 reads, cache 20 MB, refused 0.
- Launcher 전체 (테스트 84개 + smoke 2회 + 비교) ≈ 2분 50초.
- 산출물: results run당 3.0 MB, runs run당 49 MB (대부분 probe_coefficients.npz).

추정 (pilot, 측정 아님):
- 1280 group × 25 위치 × 2 segment ≈ 64k local waveform (지시서 상한 이내). Random 포함 cache ≈ 0.3–0.6 GB.
- Probe 시간은 arm × K별 d×d 분해 (d ≤ 256)가 지배하며 n에 거의 무관하다.
- Pilot run 수 분, peak RSS 2 GB 이하 예상. Launcher 전체 (preflight 테스트 + smoke gate 포함) 약 5–10분 예상.
- results 수십 MB 이하, runs ≈ 100 MB 예상.

## 9. Pilot 실행 (사용자가 직접)

```bash
cd ~/project/microscopy
mkdir -p logs
set -o pipefail
bash scripts/run_spatial_stage0.sh --pilot 2>&1 | tee "logs/spatial_stage0_$(date +%Y%m%d_%H%M%S).log"
```

`--pilot` 정책:
- spatial + progressive 회귀 테스트 → real-NHF smoke gate 1회 (`<suite>_smokegate`, all_invariants_pass 필수) → pilot (`<suite>`).
- 실행 중 source/HEAD가 바뀌면 중단한다. 모든 run이 all_invariants_pass=true일 때만 exit 0.
- Run id는 UTC 시각 + PID로 유일하며 기존 run을 덮어쓰지 않는다 (CLI도 `exist_ok=False`).
- `--skip-tests`로 preflight를 생략할 수 있다 (suite_info에 기록됨; 권장하지 않음).

## 10. 한계 / 미결정 사항

- `--pilot` 분기는 `bash -n`과 인자 검사만 확인했다. 같은 `stage0` 함수와 CLI 경로는 smoke로 실행했지만, pilot 규모 실행은 하지 않았다.
- Smoke는 val 16 group, bootstrap block 7개라 순위·이득은 통계적 근거가 아니다. 1% heuristic도 유의성 검정이 아니다.
- 단일 대표 파일, in-file spatial split이다 (미탐색 파일 holdout 아님). 이 파일은 이전 연구에서 탐색한 파일이므로 exploratory/in-file 평가이다.
- Patch는 storage grid 기준이고 x/y pitch가 다르다 (42.7 / 39.1 nm). 물리 거리는 `distance_summary.csv`에 실측 XY로 따로 기록했다.
- RAW cosine은 local에서 포화되어 weighting 정보가 거의 없다. Descriptor 선택은 사용자 판단 사항이다.
- Independent mask 진단, LATENT descriptor, phase를 probe 입력으로 쓰는 arm은 구현하지 않았다 (Stage 2 계약).
- `PROJECT_SPATIAL.md` §3의 "명목 pitch 약 39.14 nm"는 y 방향 값이다. x는 42.67 nm로 측정되었다. 문서는 수정하지 않았다 (사용자 판단).
- `PROJECT_SPATIAL.md` 상태 줄("Stage 0 구현 및 검증 예정")도 수정하지 않았다.
- AGENTS.md의 기존 구조 예시와 §7 문구에는 `instructions.md`가 남아 있다 (지시서 §11은 시작 규칙만 수정하도록 함).
