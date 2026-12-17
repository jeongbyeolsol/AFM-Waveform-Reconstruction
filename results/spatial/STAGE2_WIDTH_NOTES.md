# Spatial Stage 2 — Hidden Dimension Extension (Research Log 10-1): implementation notes

- Instruction: Research Log 10-1 (hidden 128 → 256 only). This note records the implementation and verification. It contains no research results.
- **Claude did not run the 300-epoch pilot**; the user runs it. Numbers below come from synthetic tests or from the real-NHF smoke / prepare runs.

## 1. Files (all new; no existing file modified, nothing added to `src/`)

| File | Role |
|---|---|
| `configs/spatial_stage2_width.yaml` | width 256, parent / extension / Stage 2 references, arms (+ expected parameter counts), comparisons |
| `experiments/spatial_stage2_width.py` | prepare / train / report, `--verify-gate`, `--compare-runs` (reuses the Stage 2 / extension / Stage 1 CLIs) |
| `scripts/run_spatial_stage2_width.sh` | copy of the Stage 2 launcher (`--smoke`, `--pilot --stage prepare`, `--pilot --resume … --gate …`, `--skip-tests`) |
| `tests/test_spatial_stage2_width.py` | synthetic tests; reuses the synthetic Stage 0 → Stage 1 → extension → Stage 2 chain of `tests/test_spatial_stage2.py` |

- New code is kept out of `src/spatial/` so that the code hashes of Stage 1 / the extension / Stage 2 (and their gates and resumes) stay valid.
- Reused unchanged:
  - `build_arm_model("none")` (center-only) and `build_ms_model(n_slots=8|16)`; `reference_init`
  - `train_arm_resumable` (full checkpoint incl. AdamW state; resume)
  - the extension CLI's `Parent` / `ExtData` / `smoke_groups` / `run_plan`
  - the Stage 2 CLI's `rank_table` / `logging_curves` / `pooled_from_sq` / `val_rows` / `compare_runs`
  - `plots_stage2` figures 02–06 (figure 01 geometry and the ablation are not produced)

## 2. Arms

| Arm | hidden | context (slot order) | parameters (N = 612) |
|---|---:|---|---:|
| P-W256 | 256 | none | 1,051,204 |
| S16-W256 | 256 | S16 | 2,304,580 |
| MS-W256 | 256 | S16 (slots 0–7) + S4 (slots 8–15), same order as MS-CONCAT-S4-S16 | 3,557,956 |

- Every arm starts from the same seed-42 width-256 **initial** base (`reference_init` with hidden 256). P-W256's `init_sha256` equals the `base_init_sha256` of the other two.
- The context projection is bias-free and zero-initialized, so the initial output equals P bitwise (checked in prepare on real val rows at K = 16 and K = 128).
- Initial hashes are compared within the width only. Width-128 vs width-256 states have different shapes.
- Parameter counts are checked three ways (closed form, counted, config literal).

## 3. Contract (prepare; any failure = blocker, exit 3, no training)

- **Parent / data:** the same Stage 1 parent, data digest, normalization, masks, center rings and input positions as Stage 2. No NHF waveform is read (the arrays come from the parent; no new context kinds).
- **Configuration:** all fixed keys equal the extension and Stage 2 resolved configs, except `model.hidden` (`model_differs_only_in_hidden`). In pilot mode the epochs, milestones, primary epoch and bootstrap draws must also be equal.
- **Plan:** the 300-epoch plan equals the extension and Stage 2 plans per epoch, and every reference history matches it. The 100-epoch prefix equals the parent plan.
- **References:** the extension and Stage 2 runs are complete, `all_invariants_pass`, and use the same parent. The reference arms have width ≠ 256.

## 4. Reused width-128 references and comparisons

| Reference | Source run |
|---|---|
| SP-B0, SP-CONCAT-S16 | epoch extension `20261217T183735Z_stage1ext_pilot_213852` |
| MS-CONCAT-S4-S16 | Stage 2 `20261217T195350Z_stage2_pilot_250636` |

- How references are reused:
  - Paired via the stored per-wave val errors at the same milestone.
  - Verified by re-inference from the reference checkpoint (relative tolerance 1e-6).
  - Pooled RMSE checked against the reference `metrics.csv` (1e-9).
  - The aggregate metrics are imported, not recomputed.
- Comparisons (every milestone, primary and per K; 95 % spatial-block bootstrap):
  - width effect: P-W256 vs SP-B0, S16-W256 vs SP-CONCAT-S16, MS-W256 vs MS-CONCAT-S4-S16
  - context effect at width 256: S16-W256 vs P-W256, MS-W256 vs P-W256, MS-W256 vs S16-W256
- No test data is read or evaluated.

## 5. Commands

```bash
bash scripts/run_spatial_stage2_width.sh --smoke                       # tests + smoke gate + resume check
bash scripts/run_spatial_stage2_width.sh --pilot --stage prepare --skip-tests
bash scripts/run_spatial_stage2_width.sh --pilot --resume results/spatial/stage2_width/<prepared> \
     --gate results/spatial/stage2_width/<smoke> --skip-tests          # user-run 300-epoch pilot
```

## 6. Verification record

- Tests (built-in runners, `microscopy` env):
  - stage2_width 7/7
  - stage2 15/15, extension 16/16, stage1 24/24, stage05 16/16, stage0 9/9
  - progressive 20/17/12/17/9
  - all pass
- Smoke suite `runs/spatial/suites/20261217T202329Z_stage2w_smoke_261974` (exit 0):
  - A `…_stage2w_smoke_261974`: complete, all_invariants_pass
  - B (stopped after epoch 2, resumed): complete; compare with A identical
  - gate valid
  - reference re-inference per-wave rel. diff 0.0 (SP-B0, SP-CONCAT-S16, MS-CONCAT-S4-S16)
  - Smoke numbers (subset, 3 epochs) are not results.
- Full-size prepare `results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272`:
  - status prepared, 22/22 checks True, config differences none
  - plan `5fc81af0cd1f…` (= extension = Stage 2), 9,600 updates
  - actual parameters 1,051,204 / 2,304,580 / 3,557,956
  - one base init hash `6fc11d1c…` for all three arms
- Pilot (user-run, not executed by Claude):
  `bash scripts/run_spatial_stage2_width.sh --pilot --resume results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272 --gate results/spatial/stage2_width/20261217T202329Z_stage2w_smoke_261974 --skip-tests`
