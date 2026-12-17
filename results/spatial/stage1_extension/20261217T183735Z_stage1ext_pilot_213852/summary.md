# Spatial Stage 1 epoch extension — run `20261217T183735Z_stage1ext_pilot_213852` (pilot)

Automatically generated factual tables (draft material for Research Log 09-1). No hypothesis is decided automatically; convergence is not assumed.

## Data / parent

- Parent run `20261217T171345Z_stage1_pilot_185526` (data `ff42778b5fb4d3a6…`, 100-epoch plan `6f9b0375c2fd9530…`); arrays: parent_raw_cache (read-only)
- Used: train 1024 / val 256 XY groups (F + B)
- Arms ['SP-B0', 'SP-CONCAT-S1', 'SP-CONCAT-S4', 'SP-CONCAT-S16']; milestones [25, 50, 100, 150, 200, 250, 300]; primary epoch 300 (fixed), K [16, 32]
- Validation spatial blocks for the bootstrap: 10 (single seed; exploratory CIs)

## Primary metric per milestone (val pooled missing RMSE, mean of K16/K32, mV)

| arm | e25 | e50 | e100 | e150 | e200 | e250 | e300 |
|---|---|---|---|---|---|---|---|
| SP-B0 | 35.449 | 30.534 | 26.081 | 24.461 | 26.059 | 22.971 | 22.905 |
| SP-CONCAT-S1 | 35.886 | 30.388 | 26.803 | 24.339 | 25.623 | 23.673 | 24.844 |
| SP-CONCAT-S4 | 35.963 | 30.683 | 25.731 | 25.201 | 25.216 | 23.158 | 25.612 |
| SP-CONCAT-S16 | 35.386 | 30.458 | 26.036 | 24.753 | 26.012 | 23.519 | 21.381 |
| LIN | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 |
| PCHIP | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 |

## Paired comparisons at the primary epoch 300 (arm − reference; 95% spatial-block bootstrap)

| arm | reference | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |
|---|---|---|---|---|---|
| SP-CONCAT-S1 | SP-B0 | 1.939 | -8.46% | [0.853, 2.997] | 39.5% |
| SP-CONCAT-S4 | SP-B0 | 2.707 | -11.82% | [1.112, 4.913] | 24.6% |
| SP-CONCAT-S16 | SP-B0 | -1.524 | +6.65% | [-3.117, -0.194] | 64.8% |
| SP-CONCAT-S4 | SP-CONCAT-S1 | 0.768 | -3.09% | [-0.811, 2.551] | 28.1% |
| SP-CONCAT-S16 | SP-CONCAT-S1 | -3.463 | +13.94% | [-5.101, -2.142] | 69.9% |
| SP-CONCAT-S16 | SP-CONCAT-S4 | -4.231 | +16.52% | [-6.334, -2.577] | 87.1% |

## Train / validation (primary, mV) and change between milestones

| arm | epoch | val | train | val − train | Δ val vs previous milestone |
|---|---|---|---|---|---|
| SP-B0 | 25 | 35.449 | 33.170 | 2.280 | NA |
| SP-B0 | 50 | 30.534 | 28.555 | 1.978 | -4.916 |
| SP-B0 | 100 | 26.081 | 22.848 | 3.233 | -4.453 |
| SP-B0 | 150 | 24.461 | 21.392 | 3.069 | -1.620 |
| SP-B0 | 200 | 26.059 | 22.886 | 3.173 | 1.597 |
| SP-B0 | 250 | 22.971 | 19.507 | 3.464 | -3.088 |
| SP-B0 | 300 | 22.905 | 20.821 | 2.084 | -0.066 |
| SP-CONCAT-S1 | 25 | 35.886 | 33.355 | 2.531 | NA |
| SP-CONCAT-S1 | 50 | 30.388 | 27.443 | 2.945 | -5.498 |
| SP-CONCAT-S1 | 100 | 26.803 | 23.004 | 3.799 | -3.585 |
| SP-CONCAT-S1 | 150 | 24.339 | 21.492 | 2.846 | -2.464 |
| SP-CONCAT-S1 | 200 | 25.623 | 22.244 | 3.379 | 1.284 |
| SP-CONCAT-S1 | 250 | 23.673 | 19.451 | 4.222 | -1.949 |
| SP-CONCAT-S1 | 300 | 24.844 | 22.331 | 2.513 | 1.171 |
| SP-CONCAT-S4 | 25 | 35.963 | 33.401 | 2.562 | NA |
| SP-CONCAT-S4 | 50 | 30.683 | 27.969 | 2.714 | -5.280 |
| SP-CONCAT-S4 | 100 | 25.731 | 22.367 | 3.363 | -4.952 |
| SP-CONCAT-S4 | 150 | 25.201 | 22.524 | 2.677 | -0.529 |
| SP-CONCAT-S4 | 200 | 25.216 | 22.478 | 2.738 | 0.015 |
| SP-CONCAT-S4 | 250 | 23.158 | 19.331 | 3.826 | -2.058 |
| SP-CONCAT-S4 | 300 | 25.612 | 22.733 | 2.879 | 2.455 |
| SP-CONCAT-S16 | 25 | 35.386 | 33.147 | 2.239 | NA |
| SP-CONCAT-S16 | 50 | 30.458 | 27.610 | 2.848 | -4.928 |
| SP-CONCAT-S16 | 100 | 26.036 | 22.165 | 3.871 | -4.422 |
| SP-CONCAT-S16 | 150 | 24.753 | 21.535 | 3.218 | -1.283 |
| SP-CONCAT-S16 | 200 | 26.012 | 23.313 | 2.699 | 1.259 |
| SP-CONCAT-S16 | 250 | 23.519 | 20.685 | 2.834 | -2.494 |
| SP-CONCAT-S16 | 300 | 21.381 | 18.649 | 2.732 | -2.137 |

## Reproduction of the parent run at common milestones (same plan / init / data)

| arm | epoch | weights exact | max |Δw| | metrics max rel. diff | within tol. |
|---|---|---|---|---|---|
| SP-B0 | 25 | True | 0 | 0 | True |
| SP-B0 | 50 | True | 0 | 0 | True |
| SP-B0 | 100 | True | 0 | 0 | True |
| SP-CONCAT-S1 | 25 | True | 0 | 0 | True |
| SP-CONCAT-S1 | 50 | True | 0 | 0 | True |
| SP-CONCAT-S1 | 100 | True | 0 | 0 | True |
| SP-CONCAT-S4 | 25 | True | 0 | 0 | True |
| SP-CONCAT-S4 | 50 | True | 0 | 0 | True |
| SP-CONCAT-S4 | 100 | True | 0 | 0 | True |
| SP-CONCAT-S16 | 25 | True | 0 | 0 | True |
| SP-CONCAT-S16 | 50 | True | 0 | 0 | True |
| SP-CONCAT-S16 | 100 | True | 0 | 0 | True |

## Checks

- parent_contract_ok: True
- parent_data_sha_expected: True
- parent_complete: True
- config_matches_parent: True
- arm_strides_in_parent: True
- normalization_recomputed_equal: True
- plan_prefix_digest_ok: True
- plan_prefix_history_ok: True
- init_matches_parent: True
- no_test_waveform_read: True
- run_plan_prefix_ok: True
- all_arms_complete: True
- all_milestones_complete: True
- same_plan_all_arms: True
- init_matches_parent_trained: True
- same_hidden_init_equal: True
- context_columns_zero_init: True
- param_counts_match: True
- checkpoints_complete: True
- sparse_only: True
- hard_dc_exact: True
- metrics_finite: True
- no_test_evaluation: True
- baselines_match_parent: True

## Reading guide / limits

- Weighted mean / uniform / random concat / capacity-matched P were NOT retrained: their 100-epoch numbers are historical references, not equal-training comparisons; no claim against those controls at 300 epochs.
- 10 validation spatial blocks, single seed: CIs are exploratory and do not represent seed variability.
- Concat arms have more parameters than SP-B0 (1,055,044 vs 428,356).
- Single file, in-file spatial split; full-rate references include measurement noise.
