# Spatial Stage 2 (multi-scale concatenation) — run `20261217T195350Z_stage2_pilot_250636` (pilot)

Automatically generated factual tables (draft material for Research Log 10). No hypothesis is decided automatically.

## Data / parents

- Parent `20261217T171345Z_stage1_pilot_185526` (data `ff42778b5fb4d3a6…`); extension `20261217T183735Z_stage1ext_pilot_213852` (plan `5fc81af0cd1f2451…`)
- Used: train 1024 / val 256 XY groups (F + B); new EXT context digests {'train': '143c85710589', 'val': '9ccc4d76eafc'}
- Arms ['MS-CONCAT-S4-S16', 'MS-CONCAT-S16-EXT'] (16 slots each); references ['SP-B0', 'SP-CONCAT-S4', 'SP-CONCAT-S16'] reused, not retrained; primary epoch 300 (fixed), K [16, 32]; validation spatial blocks: 10

## Primary ranking at epoch 300 (val pooled missing RMSE, mean of K16/K32, mV)

| rank | arm | source | epoch | params | primary | K16 | K32 | K64 | K128 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | SP-CONCAT-S16 | reference (extension) | 300 | 1055044 | 21.381 | 26.965 | 15.798 | 6.498 | 3.319 |
| 2 | MS-CONCAT-S4-S16 | new | 300 | 1681732 | 22.842 | 27.493 | 18.191 | 6.876 | 3.237 |
| 3 | SP-B0 | reference (extension) | 300 | 428356 | 22.905 | 29.656 | 16.154 | 6.001 | 3.201 |
| 4 | MS-CONCAT-S16-EXT | new | 300 | 1681732 | 22.907 | 27.896 | 17.919 | 7.169 | 3.371 |
| 5 | SP-CONCAT-S1 | historical (extension) | 300 | 1055044 | 24.844 | 31.252 | 18.435 | 6.378 | 3.674 |
| 6 | SP-CONCAT-S4 | reference (extension) | 300 | 1055044 | 25.612 | 31.426 | 19.798 | 6.509 | 3.670 |
| 7 | LIN | baseline | — | — | 43.332 | 54.258 | 32.407 | 10.455 | 3.394 |
| 8 | PCHIP | baseline | — | — | 44.645 | 54.720 | 34.570 | 7.364 | 2.541 |

## Primary metric per milestone (mV)

| arm | e25 | e50 | e100 | e150 | e200 | e250 | e300 |
|---|---|---|---|---|---|---|---|
| MS-CONCAT-S4-S16 | 36.691 | 30.350 | 26.596 | 24.504 | 27.127 | 23.126 | 22.842 |
| MS-CONCAT-S16-EXT | 36.539 | 30.562 | 26.127 | 24.089 | 26.473 | 23.811 | 22.907 |
| SP-B0 | 35.449 | 30.534 | 26.081 | 24.461 | 26.059 | 22.971 | 22.905 |
| SP-CONCAT-S4 | 35.963 | 30.683 | 25.731 | 25.201 | 25.216 | 23.158 | 25.612 |
| SP-CONCAT-S16 | 35.386 | 30.458 | 26.036 | 24.753 | 26.012 | 23.519 | 21.381 |
| LIN | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 |
| PCHIP | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 |

## Paired comparisons at epoch 300 (arm − reference, primary; 95% spatial-block bootstrap, exploratory)

| arm | reference | question | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |
|---|---|---|---|---|---|---|
| MS-CONCAT-S4-S16 | MS-CONCAT-S16-EXT | 1 multi-scale vs matched single-perimeter control (primary contrast) | -0.065 | +0.28% | [-1.169, 1.361] | 61.3% |
| MS-CONCAT-S4-S16 | SP-CONCAT-S16 | 2 incremental vs strongest single-scale | 1.461 | -6.83% | [0.130, 3.003] | 28.9% |
| MS-CONCAT-S16-EXT | SP-CONCAT-S16 | 2 incremental vs strongest single-scale | 1.526 | -7.14% | [-0.463, 3.369] | 19.1% |
| MS-CONCAT-S4-S16 | SP-CONCAT-S4 | 3 context / practical gain (not capacity-matched) | -2.770 | +10.82% | [-4.387, -1.219] | 77.7% |
| MS-CONCAT-S4-S16 | SP-B0 | 3 context / practical gain (not capacity-matched) | -0.063 | +0.28% | [-1.885, 2.127] | 56.2% |
| MS-CONCAT-S16-EXT | SP-B0 | 4 secondary (not capacity-matched) | 0.002 | -0.01% | [-1.686, 1.892] | 54.7% |
| MS-CONCAT-S16-EXT | SP-CONCAT-S4 | 4 secondary (not capacity-matched) | -2.705 | +10.56% | [-5.131, -0.501] | 72.7% |

## Reference reuse checks

| arm | epoch | stored per-wave | checkpoint | max rel Δ per-wave | aggregate reproduced | paired available |
|---|---|---|---|---|---|---|
| SP-B0 | 25 | True | True | 0 | True | True |
| SP-B0 | 50 | True | True | 0 | True | True |
| SP-B0 | 100 | True | True | 0 | True | True |
| SP-B0 | 150 | True | True | 0 | True | True |
| SP-B0 | 200 | True | True | 0 | True | True |
| SP-B0 | 250 | True | True | 0 | True | True |
| SP-B0 | 300 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 25 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 50 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 100 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 150 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 200 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 250 | True | True | 0 | True | True |
| SP-CONCAT-S4 | 300 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 25 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 50 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 100 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 150 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 200 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 250 | True | True | 0 | True | True |
| SP-CONCAT-S16 | 300 | True | True | 0 | True | True |

## Train / validation primary (mV)

| arm | epoch | val | train | val − train |
|---|---|---|---|---|
| MS-CONCAT-S4-S16 | 25 | 36.691 | 33.821 | 2.870 |
| MS-CONCAT-S4-S16 | 50 | 30.350 | 27.659 | 2.690 |
| MS-CONCAT-S4-S16 | 100 | 26.596 | 22.374 | 4.222 |
| MS-CONCAT-S4-S16 | 150 | 24.504 | 21.700 | 2.803 |
| MS-CONCAT-S4-S16 | 200 | 27.127 | 24.036 | 3.091 |
| MS-CONCAT-S4-S16 | 250 | 23.126 | 19.515 | 3.611 |
| MS-CONCAT-S4-S16 | 300 | 22.842 | 19.512 | 3.331 |
| MS-CONCAT-S16-EXT | 25 | 36.539 | 33.748 | 2.791 |
| MS-CONCAT-S16-EXT | 50 | 30.562 | 27.975 | 2.586 |
| MS-CONCAT-S16-EXT | 100 | 26.127 | 22.409 | 3.718 |
| MS-CONCAT-S16-EXT | 150 | 24.089 | 21.112 | 2.977 |
| MS-CONCAT-S16-EXT | 200 | 26.473 | 23.571 | 2.902 |
| MS-CONCAT-S16-EXT | 250 | 23.811 | 20.588 | 3.223 |
| MS-CONCAT-S16-EXT | 300 | 22.907 | 19.387 | 3.520 |

## Last-window logging curves (val primary logging, approx. mV = normalized × σ; NOT the milestone metric)

| arm | window | epochs | mean | std | min | max | slope / epoch (norm.) |
|---|---|---|---|---|---|---|---|
| MS-CONCAT-S4-S16 | 10 | 291–300 | 22.902 | 1.373 | 21.114 | 26.073 | 6.74e-05 |
| MS-CONCAT-S4-S16 | 25 | 276–300 | 22.627 | 1.311 | 20.991 | 26.202 | 3.92e-05 |
| MS-CONCAT-S4-S16 | 50 | 251–300 | 22.793 | 1.306 | 20.991 | 26.250 | -1.24e-05 |
| MS-CONCAT-S16-EXT | 10 | 291–300 | 23.042 | 1.451 | 21.021 | 25.363 | 0.000184 |
| MS-CONCAT-S16-EXT | 25 | 276–300 | 22.729 | 1.544 | 21.021 | 26.728 | 1.31e-05 |
| MS-CONCAT-S16-EXT | 50 | 251–300 | 22.858 | 1.443 | 21.021 | 26.728 | -1.01e-05 |
| SP-B0 | 10 | 291–300 | 23.156 | 2.126 | 20.470 | 28.319 | 5.77e-05 |
| SP-B0 | 25 | 276–300 | 23.180 | 1.839 | 20.470 | 28.319 | -1.06e-07 |
| SP-B0 | 50 | 251–300 | 22.940 | 1.720 | 20.470 | 28.991 | 5.21e-06 |
| SP-CONCAT-S4 | 10 | 291–300 | 23.960 | 1.774 | 20.970 | 26.333 | 0.000171 |
| SP-CONCAT-S4 | 25 | 276–300 | 23.378 | 1.618 | 20.970 | 26.333 | 3.76e-05 |
| SP-CONCAT-S4 | 50 | 251–300 | 23.365 | 1.651 | 20.970 | 29.274 | -4.29e-06 |
| SP-CONCAT-S16 | 10 | 291–300 | 22.559 | 1.372 | 21.040 | 25.946 | -0.000106 |
| SP-CONCAT-S16 | 25 | 276–300 | 22.282 | 1.406 | 20.203 | 25.946 | -7.57e-07 |
| SP-CONCAT-S16 | 50 | 251–300 | 22.433 | 1.405 | 20.203 | 27.534 | -1.72e-05 |

## OOD ablation (slot groups zeroed at the primary epoch; no training; not causal importance)

| ablation | K | missing RMSE (mV) |
|---|---|---|
| zero_S16_slots_0_7 | 16 | 80.139 |
| zero_S16_slots_0_7 | 32 | 51.240 |
| zero_S16_slots_0_7 | 64 | 23.147 |
| zero_S16_slots_0_7 | 128 | 7.870 |
| zero_S4_slots_8_15 | 16 | 71.813 |
| zero_S4_slots_8_15 | 32 | 48.608 |
| zero_S4_slots_8_15 | 64 | 20.111 |
| zero_S4_slots_8_15 | 128 | 8.354 |

## Runtime

| arm | params | updates | train s | infer waves/s | peak GPU MB |
|---|---|---|---|---|---|
| MS-CONCAT-S4-S16 | 1681732 | 9600 | 176.7 | 13871 | 290 |
| MS-CONCAT-S16-EXT | 1681732 | 9600 | 168.4 | 14570 | 290 |

## Checks

- parent_contract_ok: True
- parent_data_sha_expected: True
- parent_complete: True
- extension_complete: True
- extension_parent_is_parent: True
- extension_data_digest_equal: True
- config_matches_extension: True
- normalization_recomputed_equal: True
- masks_equal_parent: True
- center_rings_exact: True
- segments_fb: True
- plan_prefix_digest_ok: True
- plan_equals_extension: True
- plan_extension_histories_ok: True
- geometry_ok: True
- input_positions_ok: True
- new_context_qc_ok: True
- no_test_waveform_read: True
- init_ok: True
- initial_output_equals_p: True
- references_available: True
- run_plan_equals_extension: True
- milestones_in_extension: True
- all_arms_complete: True
- all_milestones_complete: True
- history_monotone: True
- same_plan_all_arms: True
- same_init_all_arms: True
- context_columns_zero_init: True
- param_counts_match: True
- checkpoints_complete: True
- sparse_only: True
- hard_dc_exact: True
- metrics_finite: True
- new_vs_new_paired_present: True
- parent_references_verified: True
- no_test_evaluation: True

## Reading guide / limits

- MS-CONCAT-S4-S16 vs MS-CONCAT-S16-EXT is the central contrast: same neighbour count, parameters, initialization and training; sampling geometry differs (angular sampling, distance distribution, redundancy). A difference supports complementarity under these geometries, not a physical mechanism.
- New arms use more input observations (17K per center per segment) and more parameters (1,681,732) than SP-B0 / single-scale concat; no capacity-only or random control is trained here.
- Fixed 300 epochs is a fair budget, not proof of convergence. Single NHF, single seed, in-file validation previously used to choose candidates, 10 validation blocks: exploratory CIs; no test evaluation.
- The ablation is out-of-distribution (zeroed inputs at inference) and is not a causal importance estimate.
