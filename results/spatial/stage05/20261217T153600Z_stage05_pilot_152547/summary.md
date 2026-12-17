# Stage 0.5 summary — run `20261217T153600Z_stage05_pilot_152547` (pilot)

Generated automatically from this run's CSV files (draft material for Research Log 08; no conclusions are drawn automatically).

## Data contract
- Stage 0 run: `20261217T141549Z_stage0_pilot_126264`; contract ok: **True**; subset: none (full manifest)
- Budgets [16, 32, 64, 128], primary [16, 32]; segments ['scan_forward', 'scan_backward']; test: geometry only (not read).
- P device: cuda (AMD Radeon(TM) 780M Graphics); fallback: none
- OOF folds: fold 0: 505 training centers, 14 removed by buffer, min Chebyshev to predicted = 3; fold 1: 494 training centers, 11 removed by buffer, min Chebyshev to predicted = 3

## P direct (validation, full P; train = OOF)

| K | val P_DIRECT (mV) | train OOF P_DIRECT (mV) | val LIN (mV) |
|---|---|---|---|
| 16 | 33.528 | 41.276 | 53.061 |
| 32 | 26.347 | 27.189 | 30.496 |
| 64 | 8.297 | 9.208 | 10.063 |
| 128 | 4.011 | 4.218 | 3.314 |

## Similarity vs ORACLE-E (validation, local R1, own-valid pairs)

| K | descriptor | valid | frac >= 0.99 | Pearson | Spearman | AUC local>random |
|---|---|---|---|---|---|---|
| 16 | RAW | 1.000 | 1.000 | 0.709 | 0.801 | 0.985 |
| 16 | RES | 1.000 | 0.779 | 0.584 | 0.627 | 0.943 |
| 16 | POD8 | 1.000 | 0.381 | 0.565 | 0.619 | 0.962 |
| 16 | PRES | 1.000 | 0.479 | 0.621 | 0.660 | 0.941 |
| 16 | LOORES | 1.000 | 0.711 | 0.600 | 0.697 | 0.949 |
| 32 | RAW | 1.000 | 1.000 | 0.562 | 0.542 | 0.986 |
| 32 | RES | 1.000 | 0.604 | 0.563 | 0.481 | 0.942 |
| 32 | POD8 | 1.000 | 0.625 | 0.490 | 0.565 | 0.978 |
| 32 | PRES | 1.000 | 0.606 | 0.404 | 0.413 | 0.951 |
| 32 | LOORES | 1.000 | 0.208 | 0.507 | 0.364 | 0.895 |

Neighbour ranking (val, R1, all-valid centers): mean Spearman / top-1 rate

- K=16: RAW 0.735 / 0.564, RES 0.549 / 0.443, POD8 0.543 / 0.438, PRES 0.600 / 0.410, LOORES 0.629 / 0.441
- K=32: RAW 0.575 / 0.453, RES 0.533 / 0.441, POD8 0.610 / 0.449, PRES 0.535 / 0.400, LOORES 0.539 / 0.432

## Probe A: primary = mean of K=[16, 32] validation pooled missing RMSE (operational arms)

| rank | arm | primary (mV) | K16 (mV) | K32 (mV) | K64 (mV) | K128 (mV) |
|---|---|---|---|---|---|---|
| 1 | LOCAL_RAW_R1 | 19.618 | 23.966 | 15.271 | 2.549 | 2.020 |
| 2 | LOCAL_MEAN_R1 | 19.619 | 23.967 | 15.271 | 2.549 | 2.020 |
| 3 | LOCAL_RES_R1 | 19.634 | 23.971 | 15.298 | 2.546 | 2.019 |
| 4 | LOCAL_POD8_R1 | 19.638 | 24.034 | 15.243 | 2.548 | 2.019 |
| 5 | LOCAL_LOORES_R1 | 19.694 | 23.983 | 15.405 | 2.536 | 2.016 |
| 6 | LOCAL_PRES_R1 | 19.719 | 24.013 | 15.425 | 2.541 | 2.018 |
| 7 | CENTER_DUP | 19.755 | 24.476 | 15.035 | 2.424 | 1.953 |
| 8 | CENTER | 20.890 | 25.710 | 16.069 | 2.600 | 2.060 |
| 9 | RAND_RES_R1 | 20.946 | 25.783 | 16.108 | 2.609 | 2.065 |
| 10 | RAND_RAW_R1 | 20.957 | 25.780 | 16.133 | 2.614 | 2.068 |
| 11 | RAND_MEAN_R1 | 20.957 | 25.782 | 16.132 | 2.614 | 2.067 |
| 12 | RAND_LOORES_R1 | 20.981 | 25.837 | 16.125 | 2.619 | 2.070 |
| 13 | RAND_POD8_R1 | 21.144 | 26.115 | 16.173 | 2.602 | 2.060 |
| 14 | RAND_PRES_R1 | 21.299 | 26.458 | 16.141 | 2.609 | 2.065 |
| 15 | P_DIRECT | 29.937 | 33.528 | 26.347 | 8.297 | 4.011 |
| 16 | LIN | 41.779 | 53.061 | 30.496 | 10.063 | 3.314 |
| 17 | PCHIP | 43.235 | 53.656 | 32.813 | 7.121 | 2.526 |

## Probe B: primary = mean of K=[16, 32] validation pooled missing RMSE (operational arms)

| rank | arm | primary (mV) | K16 (mV) | K32 (mV) | K64 (mV) | K128 (mV) |
|---|---|---|---|---|---|---|
| 1 | P_DIRECT | 29.937 | 33.528 | 26.347 | 8.297 | 4.011 |
| 2 | P_CORR_CENTER | 87.238 | 89.381 | 85.095 | 11.855 | 5.041 |
| 3 | P_CORR_RAND_PRES_R1 | 89.928 | 92.448 | 87.409 | 12.661 | 6.046 |
| 4 | P_CORR_RAND_RAW_R1 | 91.226 | 94.511 | 87.941 | 14.194 | 8.006 |
| 5 | P_CORR_RAND_MEAN_R1 | 91.245 | 94.508 | 87.981 | 14.144 | 8.085 |
| 6 | P_CORR_RAND_RES_R1 | 93.029 | 98.205 | 87.853 | 12.546 | 6.676 |
| 7 | P_CORR_RAND_POD8_R1 | 94.524 | 96.111 | 92.937 | 12.103 | 5.626 |
| 8 | P_CORR_RAND_LOORES_R1 | 96.235 | 97.736 | 94.734 | 12.531 | 5.973 |
| 9 | P_CORR_CENTER_DUP | 100.942 | 105.373 | 96.510 | 12.842 | 5.957 |
| 10 | P_CORR_LOCAL_LOORES_R1 | 105.142 | 107.066 | 103.218 | 12.604 | 5.936 |
| 11 | P_CORR_LOCAL_POD8_R1 | 105.158 | 102.773 | 107.543 | 12.977 | 5.580 |
| 12 | P_CORR_LOCAL_PRES_R1 | 105.707 | 103.526 | 107.888 | 12.863 | 5.554 |
| 13 | P_CORR_LOCAL_RES_R1 | 106.286 | 106.636 | 105.935 | 13.035 | 5.537 |
| 14 | P_CORR_LOCAL_MEAN_R1 | 106.928 | 106.351 | 107.506 | 13.090 | 5.438 |
| 15 | P_CORR_LOCAL_RAW_R1 | 106.929 | 106.356 | 107.502 | 13.089 | 5.439 |

## Key paired comparisons (validation, primary; RMSE difference CI by spatial-block bootstrap)

| probe | arm | reference | Δ RMSE (mV) | rel. gain | 95% CI Δ (mV) | blocks |
|---|---|---|---|---|---|---|
| A | P_DIRECT | LIN | -11.841 | +28.34% | [-14.562, -8.848] | 10 |
| A | P_DIRECT | CENTER | 9.048 | -43.31% | [5.703, 13.666] | 10 |
| A | LOCAL_MEAN_R1 | RAND_MEAN_R1 | -1.338 | +6.38% | [-1.741, -0.974] | 10 |
| A | LOCAL_MEAN_R1 | CENTER | -1.271 | +6.08% | [-1.682, -0.904] | 10 |
| A | LOCAL_MEAN_R1 | CENTER_DUP | -0.137 | +0.69% | [-0.444, 0.138] | 10 |
| A | LOCAL_RAW_R1 | LOCAL_MEAN_R1 | -0.001 | +0.00% | [-0.001, 0.000] | 10 |
| A | LOCAL_RAW_R1 | RAND_RAW_R1 | -1.338 | +6.39% | [-1.739, -0.977] | 10 |
| A | LOCAL_RAW_R1 | CENTER | -1.271 | +6.09% | [-1.681, -0.905] | 10 |
| A | LOCAL_RAW_R1 | CENTER_DUP | -0.137 | +0.69% | [-0.444, 0.138] | 10 |
| A | LOCAL_RES_R1 | LOCAL_MEAN_R1 | 0.015 | -0.08% | [-0.084, 0.134] | 10 |
| A | LOCAL_RES_R1 | RAND_RES_R1 | -1.311 | +6.26% | [-1.636, -1.037] | 10 |
| A | LOCAL_RES_R1 | CENTER | -1.255 | +6.01% | [-1.622, -0.956] | 10 |
| A | LOCAL_RES_R1 | CENTER_DUP | -0.121 | +0.61% | [-0.377, 0.098] | 10 |
| A | LOCAL_POD8_R1 | LOCAL_MEAN_R1 | 0.019 | -0.10% | [-0.077, 0.117] | 10 |
| A | LOCAL_POD8_R1 | RAND_POD8_R1 | -1.505 | +7.12% | [-2.120, -1.059] | 10 |
| A | LOCAL_POD8_R1 | CENTER | -1.251 | +5.99% | [-1.620, -0.943] | 10 |
| A | LOCAL_POD8_R1 | CENTER_DUP | -0.117 | +0.59% | [-0.352, 0.084] | 10 |
| A | LOCAL_PRES_R1 | LOCAL_MEAN_R1 | 0.100 | -0.51% | [-0.055, 0.318] | 10 |
| A | LOCAL_PRES_R1 | RAND_PRES_R1 | -1.580 | +7.42% | [-2.015, -1.119] | 10 |
| A | LOCAL_PRES_R1 | CENTER | -1.170 | +5.60% | [-1.572, -0.801] | 10 |
| A | LOCAL_PRES_R1 | CENTER_DUP | -0.036 | +0.18% | [-0.316, 0.227] | 10 |
| A | LOCAL_LOORES_R1 | LOCAL_MEAN_R1 | 0.075 | -0.38% | [-0.125, 0.272] | 10 |
| A | LOCAL_LOORES_R1 | RAND_LOORES_R1 | -1.288 | +6.14% | [-1.641, -1.000] | 10 |
| A | LOCAL_LOORES_R1 | CENTER | -1.196 | +5.72% | [-1.503, -0.937] | 10 |
| A | LOCAL_LOORES_R1 | CENTER_DUP | -0.062 | +0.31% | [-0.251, 0.103] | 10 |
| A | RAND_RAW_R1 | RAND_MEAN_R1 | -0.000 | +0.00% | [-0.003, 0.002] | 10 |
| A | RAND_RES_R1 | RAND_MEAN_R1 | -0.011 | +0.05% | [-0.070, 0.046] | 10 |
| A | RAND_POD8_R1 | RAND_MEAN_R1 | 0.187 | -0.89% | [-0.049, 0.516] | 10 |
| A | RAND_PRES_R1 | RAND_MEAN_R1 | 0.342 | -1.63% | [0.065, 0.708] | 10 |
| A | RAND_LOORES_R1 | RAND_MEAN_R1 | 0.025 | -0.12% | [-0.058, 0.110] | 10 |
| B | P_CORR_CENTER | P_DIRECT | 57.300 | -191.40% | [52.344, 63.049] | 10 |
| B | P_CORR_CENTER_DUP | P_DIRECT | 71.004 | -237.18% | [64.555, 77.960] | 10 |
| B | P_CORR_LOCAL_MEAN_R1 | P_DIRECT | 76.991 | -257.17% | [70.585, 83.516] | 10 |
| B | P_CORR_LOCAL_MEAN_R1 | P_CORR_CENTER | 19.691 | -22.57% | [16.945, 22.023] | 10 |
| B | P_CORR_LOCAL_MEAN_R1 | P_CORR_CENTER_DUP | 5.987 | -5.93% | [3.244, 8.622] | 10 |
| B | P_CORR_LOCAL_MEAN_R1 | P_CORR_RAND_MEAN_R1 | 15.684 | -17.19% | [12.781, 18.286] | 10 |
| B | P_CORR_LOCAL_RAW_R1 | P_DIRECT | 76.992 | -257.18% | [70.593, 83.511] | 10 |
| B | P_CORR_LOCAL_RAW_R1 | P_CORR_CENTER | 19.692 | -22.57% | [16.949, 22.021] | 10 |
| B | P_CORR_LOCAL_RAW_R1 | P_CORR_CENTER_DUP | 5.988 | -5.93% | [3.248, 8.622] | 10 |
| B | P_CORR_LOCAL_RAW_R1 | P_CORR_LOCAL_MEAN_R1 | 0.001 | -0.00% | [-0.005, 0.008] | 10 |
| B | P_CORR_LOCAL_RAW_R1 | P_CORR_RAND_RAW_R1 | 15.703 | -17.21% | [12.836, 18.267] | 10 |
| B | P_CORR_LOCAL_RES_R1 | P_DIRECT | 76.348 | -255.03% | [70.429, 82.554] | 10 |
| B | P_CORR_LOCAL_RES_R1 | P_CORR_CENTER | 19.048 | -21.83% | [16.688, 21.007] | 10 |
| B | P_CORR_LOCAL_RES_R1 | P_CORR_CENTER_DUP | 5.344 | -5.29% | [2.915, 7.827] | 10 |
| B | P_CORR_LOCAL_RES_R1 | P_CORR_LOCAL_MEAN_R1 | -0.643 | +0.60% | [-1.157, -0.086] | 10 |
| B | P_CORR_LOCAL_RES_R1 | P_CORR_RAND_RES_R1 | 13.257 | -14.25% | [10.466, 15.769] | 10 |
| B | P_CORR_LOCAL_POD8_R1 | P_DIRECT | 75.221 | -251.26% | [68.876, 81.920] | 10 |
| B | P_CORR_LOCAL_POD8_R1 | P_CORR_CENTER | 17.921 | -20.54% | [15.343, 20.124] | 10 |
| B | P_CORR_LOCAL_POD8_R1 | P_CORR_CENTER_DUP | 4.217 | -4.18% | [1.697, 6.649] | 10 |
| B | P_CORR_LOCAL_POD8_R1 | P_CORR_LOCAL_MEAN_R1 | -1.770 | +1.66% | [-2.097, -1.435] | 10 |
| B | P_CORR_LOCAL_POD8_R1 | P_CORR_RAND_POD8_R1 | 10.634 | -11.25% | [7.991, 12.890] | 10 |
| B | P_CORR_LOCAL_PRES_R1 | P_DIRECT | 75.770 | -253.10% | [69.630, 82.321] | 10 |
| B | P_CORR_LOCAL_PRES_R1 | P_CORR_CENTER | 18.470 | -21.17% | [15.950, 20.589] | 10 |
| B | P_CORR_LOCAL_PRES_R1 | P_CORR_CENTER_DUP | 4.766 | -4.72% | [2.491, 6.991] | 10 |
| B | P_CORR_LOCAL_PRES_R1 | P_CORR_LOCAL_MEAN_R1 | -1.221 | +1.14% | [-1.743, -0.651] | 10 |
| B | P_CORR_LOCAL_PRES_R1 | P_CORR_RAND_PRES_R1 | 15.779 | -17.55% | [13.132, 18.235] | 10 |
| B | P_CORR_LOCAL_LOORES_R1 | P_DIRECT | 75.204 | -251.21% | [69.966, 80.839] | 10 |
| B | P_CORR_LOCAL_LOORES_R1 | P_CORR_CENTER | 17.904 | -20.52% | [15.996, 19.590] | 10 |
| B | P_CORR_LOCAL_LOORES_R1 | P_CORR_CENTER_DUP | 4.200 | -4.16% | [1.816, 6.767] | 10 |
| B | P_CORR_LOCAL_LOORES_R1 | P_CORR_LOCAL_MEAN_R1 | -1.786 | +1.67% | [-3.173, -0.302] | 10 |
| B | P_CORR_LOCAL_LOORES_R1 | P_CORR_RAND_LOORES_R1 | 8.907 | -9.26% | [6.671, 10.806] | 10 |
| B | P_CORR_RAND_MEAN_R1 | P_DIRECT | 61.307 | -204.79% | [56.342, 66.972] | 10 |
| B | P_CORR_RAND_MEAN_R1 | P_CORR_CENTER | 4.007 | -4.59% | [3.645, 4.303] | 10 |
| B | P_CORR_RAND_MEAN_R1 | P_CORR_CENTER_DUP | -9.697 | +9.61% | [-12.401, -6.773] | 10 |
| B | P_CORR_RAND_RAW_R1 | P_DIRECT | 61.289 | -204.72% | [56.317, 67.013] | 10 |
| B | P_CORR_RAND_RAW_R1 | P_CORR_CENTER | 3.988 | -4.57% | [3.668, 4.248] | 10 |
| B | P_CORR_RAND_RAW_R1 | P_CORR_CENTER_DUP | -9.716 | +9.63% | [-12.357, -6.859] | 10 |
| B | P_CORR_RAND_RAW_R1 | P_CORR_RAND_MEAN_R1 | -0.019 | +0.02% | [-0.098, 0.066] | 10 |
| B | P_CORR_RAND_RES_R1 | P_DIRECT | 63.091 | -210.74% | [58.607, 68.631] | 10 |
| B | P_CORR_RAND_RES_R1 | P_CORR_CENTER | 5.791 | -6.64% | [4.859, 6.734] | 10 |
| B | P_CORR_RAND_RES_R1 | P_CORR_CENTER_DUP | -7.913 | +7.84% | [-10.566, -4.837] | 10 |
| B | P_CORR_RAND_RES_R1 | P_CORR_RAND_MEAN_R1 | 1.784 | -1.96% | [0.912, 2.694] | 10 |
| B | P_CORR_RAND_POD8_R1 | P_DIRECT | 64.587 | -215.74% | [58.446, 71.638] | 10 |
| B | P_CORR_RAND_POD8_R1 | P_CORR_CENTER | 7.286 | -8.35% | [5.750, 9.259] | 10 |
| B | P_CORR_RAND_POD8_R1 | P_CORR_CENTER_DUP | -6.418 | +6.36% | [-9.491, -3.250] | 10 |
| B | P_CORR_RAND_POD8_R1 | P_CORR_RAND_MEAN_R1 | 3.279 | -3.59% | [1.515, 5.572] | 10 |
| B | P_CORR_RAND_PRES_R1 | P_DIRECT | 59.991 | -200.39% | [53.895, 67.241] | 10 |
| B | P_CORR_RAND_PRES_R1 | P_CORR_CENTER | 2.691 | -3.08% | [1.122, 4.666] | 10 |
| B | P_CORR_RAND_PRES_R1 | P_CORR_CENTER_DUP | -11.013 | +10.91% | [-14.393, -7.835] | 10 |
| B | P_CORR_RAND_PRES_R1 | P_CORR_RAND_MEAN_R1 | -1.316 | +1.44% | [-3.007, 0.906] | 10 |
| B | P_CORR_RAND_LOORES_R1 | P_DIRECT | 66.298 | -221.45% | [61.365, 72.093] | 10 |
| B | P_CORR_RAND_LOORES_R1 | P_CORR_CENTER | 8.997 | -10.31% | [8.157, 9.736] | 10 |
| B | P_CORR_RAND_LOORES_R1 | P_CORR_CENTER_DUP | -4.707 | +4.66% | [-7.708, -1.461] | 10 |
| B | P_CORR_RAND_LOORES_R1 | P_CORR_RAND_MEAN_R1 | 4.990 | -5.47% | [4.198, 5.834] | 10 |

## Oracle diagnostics (diagnostic only; not deployable, not ranked)

- A ORACLE_LOCAL_E_R1 vs LOCAL_MEAN_R1: Δ -0.188 mV (+0.96%)
- B P_CORR_ORACLE_E_R1 vs P_DIRECT: Δ 77.223 mV (-257.95%)
- B P_CORR_ORACLE_E_R1 vs P_CORR_CENTER: Δ 19.923 mV (-22.84%)
- B P_CORR_ORACLE_E_R1 vs P_CORR_CENTER_DUP: Δ 6.219 mV (-6.16%)
- B P_CORR_ORACLE_E_R1 vs P_CORR_LOCAL_MEAN_R1: Δ 0.232 mV (-0.22%)

## Checks

- stage0_contract_ok: True
- geometry_ok: True
- fb_pairing_ok: True
- patch_split_purity: True
- split_context_disjoint: True
- masks_match_stage0: True
- masks_match_p_forward: True
- no_test_waveform_read: True
- no_test_evaluation: True
- same_centers_all_arms: True
- same_masks_all_positions: True
- sparse_input_only: True
- p_cache_matches_live_inference: True
- p_dc_exact: True
- hard_dc_exact: True
- pres_oracle_same_J: True
- loo_linear_zero: True
- weights_finite_sum1: True
- oof_fb_same_fold: True
- oof_block_excluded: True
- oof_buffer_ok: True
- oof_norm_train_only: True
- oof_coverage_complete: True
- cache_provenance_ok: True
- probe_feature_dims_matched: True
- probe_b_requires_oof: True
- oracle_arms_diagnostic_only: True
- oracle_excluded_from_ranking: True
- metrics_finite_for_operational_arms: True
- oracle_changes_under_perturbation: True

## Reading guide / limits

- 1 % relative gain is an exploratory heuristic (Stage 0 continuity), not a significance test or an adoption rule.
- Similarity-estimation advantage (vs ORACLE-E) and reconstruction advantage are separate results.
- ORACLE-E is computed from the measured full-rate waveform (includes measurement noise); it is not a noise-free physical ground truth, and ORACLE arms show the current weighting only, not an upper bound of all methods.
- Train P-RES / Probe B features use 2-fold cross-fitted P; mixed-fold pairs combine two different models (see similarity_summary fold_pair rows). Fold models see fewer samples / updates than the full P.
- P_CORR_CENTER_DUP duplicates features (dimension control); it adds no independent information.
- Single explored file, in-file spatial split (not a held-out file).
