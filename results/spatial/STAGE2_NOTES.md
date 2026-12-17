# Spatial Stage 2 — Multi-Scale Concatenation (Research Log 10): implementation notes

- Instruction: `instruction.md` (Spatial Stage 2). This note records the implementation and verification. It contains no research results.
- **Claude did not run the 300-epoch pilot**; the user runs it. The numbers below come from synthetic tests or from the real-NHF smoke / prepare runs.

## 1. Files (all new; no existing file modified)

| File | Role |
|---|---|
| `src/spatial/stage2.py` | EXT16 offsets, geometry / input-position / QC checks, new-context gather, 16-slot model builder (`build_ms_model`), measured distances, footprint |
| `src/spatial/plots_stage2.py` | Figures 01–06 |
| `configs/spatial_stage2.yaml` | Parent / extension references, geometry, arms, fixed settings (= extension), comparisons |
| `experiments/spatial_stage2.py` | prepare / train / report, `--verify-gate`, `--compare-runs` |
| `scripts/run_spatial_stage2.sh` | `--smoke`, `--pilot --stage prepare`, `--pilot --resume … --gate …`, `--skip-tests` |
| `tests/test_spatial_stage2.py` | Synthetic unit and CLI tests (synthetic Stage 0 → Stage 1 parent → extension → Stage 2) |

Reused without copying:
- From Stage 1 / extension:
  - `SpatialP(n_slots=16)`
  - `train_arm_resumable` (full checkpoint / resume)
  - `make_plan`, `evaluate`, `sparse_only_check`, `timed_inference`, `paired_rows`, `curve_summary`
  - the extension CLI's `Parent` / `ExtData` / `smoke_groups` / `run_plan`
  - the Stage 1 CLI's `baseline_eval` / `resolve_config`
- The Stage 1 `build_arm_model` keeps its 8-slot default. The 16 slots use a separate builder, `build_ms_model`, which runs the same closed-form parameter check.

## 2. Arms, geometry, model

Offsets are storage-grid `(dy, dx)`, not physical XY.

| Arm | slots 0–7 | slots 8–15 |
|---|---|---|
| MS-CONCAT-S4-S16 | `stride_offsets(16)` (original order) | `stride_offsets(4)` (original order) |
| MS-CONCAT-S16-EXT | `stride_offsets(16)` | `(-16,-8), (-16,8), (-8,-16), (-8,16), (8,-16), (8,16), (16,-8), (16,8)` |

**Geometry**
- EXT: all 8 points lie on the Chebyshev-16 perimeter. They do not overlap the S16 ring and are in lexicographic order.
- EXT samples the same outer square more densely. It is not a larger stride and not a constant Euclidean-distance ring.
- The angular sampling, distance distribution and redundancy differ from S4-S16, so EXT is not a pure distance intervention.
- Median measured distance (from the real prepare `geometry.json`): S16 ≈ 808 nm, EXT ≈ 734 nm, S4 ≈ 203 nm.

**Model**

```
a_p = [z_p * m, m, p_lin]                 3N = 1836
C_p = [z_q0; ...; z_q15], z_q = where(m, z_q, 0)   16N = 9792   (shared center mask m)
h0  = base.inp(a_p) + W_C C_p             W_C: [128, 9792], bias-free, zero init (1,253,376)
x_hat = p_lin + base.out(base.out_norm(Blocks(h0, Emb(c(K)))))
```

- Base P is the seed-42 **initial** state (`reference_init`, = the SP-B0 initial state). Checked: `base_init_sha256` = the extension's and the parent's SP-B0 `init_sha256`.
- Both arms have **1,681,732** parameters (428,356 + 1,253,376) and the same initial hash.
- Before training, the output is bitwise identical to P (checked in prepare on real val rows at K=16 and K=128).

## 3. Data contract (prepare; any failure = blocker, exit 3, no training)

- **Parent Stage 1:**
  - data digest `ff42778b…` (re-derived by `P1.Prepared`)
  - status complete; Stage 0 contract OK
  - normalization recomputed from train and equal
  - masks equal (forward of this config vs parent)
  - S4/S16 rings equal to the centers' exact offsets
  - two segments (F/B)
- **Extension:**
  - status complete and `all_invariants_pass`
  - its parent run is this parent run
  - full-data digest equal
- **Fixed settings:** equal to the extension's resolved config (FIXED_KEYS; in pilot also epochs / milestones / primary / draws).
- **Plan:**
  - the full-data 300-epoch `make_plan` equals the extension plan digest and all 300 per-epoch hashes
  - its 100-epoch prefix equals the parent plan (`6f9b0375…`)
  - every arm × epoch batch hash in the extension histories matches
  - pilot: the run plan equals the extension plan
- **New EXT positions:**
  - geometry checks pass
  - every input position of all 1280 centers (center + S4 + S16 + EXT; smoke checks all of them too) carries the center's split label (no test / buffer)
  - train/val input sets are disjoint
  - positions are distinct within each center
  - same-split overlap is counted and allowed
- **New EXT values:**
  - read with the calibrated `BlockReader` (train/val labels only; a test request raises `TestReadError`), at the union index set U
  - QC (range / finite, every segment). On failure, the run is blocked and the centers / slots / blocks are reported; no centers are dropped, imputed or replaced.
- **Digests:** the parent hashes and the new-context digests are recorded separately. Combined digest = parent data + used subset + EXT arrays + offsets.
- **Manifests:** `offsets.csv`, `context_manifest.csv.gz` (absolute positions for every center × arm × slot), `geometry.json` (checks, measured distances), `footprint.json`, `qc.json`.

## 4. Training

- Same settings and the same 300-epoch plan as the extension.
- Uses `train_arm_resumable`: `last.pt` every epoch, `epoch_EEE.pt` at milestones, AdamW / RNG / history / identity.
- Resume continues from `last.pt`. Any milestone whose evaluation did not finish is re-evaluated from its checkpoint.
- Resume is refused if config / code / mode / parent identity differ.

## 5. Evaluation and references

**New arms, at every milestone**
- train/val metrics (all / segment strata, V, hard DC, finite) and val per-wave squared missing error (raw)
- at the primary epoch:
  - sparse-only perturbation for all four K
  - timed inference (same protocol as the parent)
  - OOD ablation: zero slot groups 0–7 / 8–15 of MS-CONCAT-S4-S16; no training, not causal importance

**References** (SP-B0, SP-CONCAT-S4, SP-CONCAT-S16; not retrained)
- Paired comparisons use the stored per-wave errors from the extension raw run.
- Ordering check: compared with a re-inference of the same rows from the extension checkpoint.
- Pilot only: an aggregate check (pooled RMSE from per-wave errors vs the extension `metrics.csv`) and import of the authoritative metrics.
- If an artifact is missing or a check fails, the comparison is listed in `paired_unavailable.csv` and no CI is produced.
- SP-CONCAT-S1 appears in the aggregate table only (historical).
- In smoke, references are re-evaluated on the same subset at the extension's primary epoch (300). Smoke scores are not compared with full-data parent numbers.

**Paired comparisons**
- 7 pairs × every milestone × (primary, K16/32/64/128).
- Each row reports Δ, relative gain `(ref − arm)/ref`, the fraction of improved XY groups, and a 64×64 spatial-block bootstrap with 2000 draws, seed 42.
- There are only 10 validation blocks, so the CIs are exploratory.

**Curves and figures**
- Curves: windows of the last 10/25/50 epochs (251–300) of the logging curve. The mV values (normalized × σ) are an approximation and do not replace the milestone metric.
- Figures: 01 geometry (true relative scale), 02 milestone primary, 03 primary ranking, 04 per-K, 05 paired CI, 06 last-50-epoch logging.

## 6. Commands

```bash
conda activate microscopy
mkdir -p logs/spatial
set -o pipefail
bash scripts/run_spatial_stage2.sh --smoke 2>&1 | tee logs/spatial/stage2_smoke_$(date -u +%Y%m%dT%H%M%SZ).log
bash scripts/run_spatial_stage2.sh --pilot --stage prepare --skip-tests 2>&1 | tee logs/spatial/stage2_prepare_$(date -u +%Y%m%dT%H%M%SZ).log
bash scripts/run_spatial_stage2.sh --pilot --resume results/spatial/stage2/<prepared_run_id> \
  --gate results/spatial/stage2/<smoke_run_id> --skip-tests 2>&1 | tee logs/spatial/stage2_pilot_$(date -u +%Y%m%dT%H%M%SZ).log
```

- `--skip-tests` is allowed only if an earlier Stage 2 suite with an identical source/config hash passed all tests (recorded in `runs/spatial/suites/*_stage2_*/tests_passed.txt`). It does not skip the gate or the runtime invariants.
- Gate validity uses the code sha, the base config sha and the parent identity, not git HEAD. Committing or pushing results does not invalidate it; changing code or config does.
- The suite's source check compares content hashes only.

## 7. Verification record

**Smoke suite** `runs/spatial/suites/20261217T194126Z_stage2_smoke_239377` (exit 0)

| Test suite | Result |
|---|---|
| `test_spatial_stage2` | 15/15 |
| `test_spatial_stage1_extension` | 16/16 |
| `test_spatial_stage1` | 24/24 |
| `test_spatial_stage05` | 16/16 |
| `test_spatial_stage0` | 9/9 |
| `test_progressive` | 20/20 |
| `test_progressive_v02` | 17/17 |
| `test_progressive_v03` | 12/12 |
| `test_progressive_v04` | 17/17 |
| `test_progressive_v041` | 9/9 |

| Run | Result |
|---|---|
| Smoke A (gate) `results/spatial/stage2/20261217T194126Z_stage2_smoke_239377` | 64/32 XY, 3 epochs, cuda; status complete, `all_invariants_pass=true`; references re-inferred vs stored per-wave: exact |
| Smoke B `…_resume` | stopped after epoch 2, resumed; `--compare-runs` A B: `identical=true` |
| `--verify-gate` A | `valid=true` (code, base config, parent identity all match) |

**Full-size prepare** `results/spatial/stage2/20261217T195350Z_stage2_pilot_250636` (suite `…195350Z_stage2_pilot_250636`, `--skip-tests` accepted via the smoke suite's test record)
- status `prepared`, exit 0; all 23 prepare checks true.
- New EXT positions: train 8192 and val 2048, 0 QC failures. No test reads (`refused_requests` 0, only train/val read).
- Both arms: 1,681,732 parameters, W_C 1,253,376, identical init equal to the SP-B0 initial state, initial output equals P.
- Verified afterwards with the current code: the gate is valid, and the prepared run's code / config / identity equal the current values, so `--resume` will be accepted.

**Not run**
- The 300-epoch pilot (user-run).
- Pilot-only code paths on real data: the aggregate reference check against the extension `metrics.csv`, and the import of authoritative metrics. These are verified only by the synthetic test `test_cli_pilot_prepare_resume_references_and_outputs`.

**Notes**
- A 16-slot checkpoint with AdamW is about 20 MB. Expect roughly 2 arms × (7 milestones + `last`) ≈ 0.3 GB under `runs/`.
- `src/spatial/stage2.py` and `plots_stage2.py` were added to `src/spatial`. Stage 1 and the extension hash all of `src/spatial/*.py`, so the old Stage 1 / extension smoke gates and unfinished resumes are no longer valid. Their completed runs are unaffected.

## 8. Fix history (during implementation)

- Ext loader: when `extension.run_dir` pointed at a non-extension run, a KeyError ended the run with exit 1 instead of a blocker. `Ext` now rejects such runs with a `ValueError` → blocker exit 3 (found by `test_cli_blockers`).
- Mask check: changed to compare the forward of this config (not the parent's own forward) against the parent masks.
- `--verify-gate` accepts `--set`, so the parent identity is compared under the same overrides.
