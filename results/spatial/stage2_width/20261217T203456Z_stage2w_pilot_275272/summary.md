# Spatial Stage 2 width extension (hidden 256) — run `20261217T203456Z_stage2w_pilot_275272` (pilot)

Automatically generated factual tables (draft material for Research Log 10-1).

## Primary ranking at epoch 300 (val pooled missing RMSE, mean of K16/K32, mV)

| rank | arm | source | epoch | params | primary | K16 | K32 | K64 | K128 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | SP-CONCAT-S16 | reference (width 128) | 300 | 1055044 | 21.381 | 26.965 | 15.798 | 6.498 | 3.319 |
| 2 | MS-W256 | new | 300 | 3557956 | 22.089 | 26.886 | 17.293 | 6.496 | 3.310 |
| 3 | P-W256 | new | 300 | 1051204 | 22.199 | 29.254 | 15.145 | 6.032 | 3.298 |
| 4 | S16-W256 | new | 300 | 2304580 | 22.581 | 27.468 | 17.693 | 6.777 | 3.436 |
| 5 | MS-CONCAT-S4-S16 | reference (width 128) | 300 | 1681732 | 22.842 | 27.493 | 18.191 | 6.876 | 3.237 |
| 6 | SP-B0 | reference (width 128) | 300 | 428356 | 22.905 | 29.656 | 16.154 | 6.001 | 3.201 |
| 7 | LIN | baseline | — | — | 43.332 | 54.258 | 32.407 | 10.455 | 3.394 |
| 8 | PCHIP | baseline | — | — | 44.645 | 54.720 | 34.570 | 7.364 | 2.541 |

## Primary metric per milestone (mV)

| arm | e25 | e50 | e100 | e150 | e200 | e250 | e300 |
|---|---|---|---|---|---|---|---|
| P-W256 | 39.169 | 33.018 | 27.745 | 24.123 | 26.636 | 25.127 | 22.199 |
| S16-W256 | 38.929 | 33.131 | 28.628 | 24.993 | 26.126 | 24.185 | 22.581 |
| MS-W256 | 38.999 | 33.618 | 28.520 | 25.430 | 25.616 | 24.889 | 22.089 |
| SP-B0 | 35.449 | 30.534 | 26.081 | 24.461 | 26.059 | 22.971 | 22.905 |
| SP-CONCAT-S16 | 35.386 | 30.458 | 26.036 | 24.753 | 26.012 | 23.519 | 21.381 |
| MS-CONCAT-S4-S16 | 36.691 | 30.350 | 26.596 | 24.504 | 27.127 | 23.126 | 22.842 |
| LIN | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 | 43.332 |
| PCHIP | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 | 44.645 |

## Paired comparisons at epoch 300 (arm − reference, primary; 95% spatial-block bootstrap, exploratory)

| arm | reference | question | Δ (mV) | rel. gain | 95% CI (mV) | groups improved |
|---|---|---|---|---|---|---|
| P-W256 | SP-B0 | 1 width effect: center-only | -0.706 | +3.08% | [-1.866, 0.307] | 69.9% |
| S16-W256 | SP-CONCAT-S16 | 1 width effect: S16 context | 1.199 | -5.61% | [0.061, 2.722] | 31.6% |
| MS-W256 | MS-CONCAT-S4-S16 | 1 width effect: S4 + S16 context | -0.753 | +3.30% | [-1.585, 0.012] | 67.6% |
| S16-W256 | P-W256 | 2 context effect at width 256 | 0.381 | -1.72% | [-1.340, 2.734] | 53.1% |
| MS-W256 | P-W256 | 2 context effect at width 256 | -0.110 | +0.50% | [-1.407, 1.980] | 59.8% |
| MS-W256 | S16-W256 | 3 multi-scale vs single-scale at width 256 | -0.491 | +2.18% | [-1.389, 0.288] | 59.0% |

## Reference reuse checks

| arm | run | epoch | stored | checkpoint | max rel Δ per-wave | aggregate reproduced |
|---|---|---|---|---|---|---|
| SP-B0 | extension | 25 | True | True | 0 | True |
| SP-B0 | extension | 50 | True | True | 0 | True |
| SP-B0 | extension | 100 | True | True | 0 | True |
| SP-B0 | extension | 150 | True | True | 0 | True |
| SP-B0 | extension | 200 | True | True | 0 | True |
| SP-B0 | extension | 250 | True | True | 0 | True |
| SP-B0 | extension | 300 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 25 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 50 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 100 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 150 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 200 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 250 | True | True | 0 | True |
| SP-CONCAT-S16 | extension | 300 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 25 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 50 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 100 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 150 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 200 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 250 | True | True | 0 | True |
| MS-CONCAT-S4-S16 | stage2 | 300 | True | True | 0 | True |

## Train / validation primary (mV)

| arm | epoch | val | train | val − train |
|---|---|---|---|---|
| P-W256 | 25 | 39.169 | 36.462 | 2.707 |
| P-W256 | 50 | 33.018 | 31.660 | 1.358 |
| P-W256 | 100 | 27.745 | 24.639 | 3.106 |
| P-W256 | 150 | 24.123 | 21.291 | 2.832 |
| P-W256 | 200 | 26.636 | 23.401 | 3.234 |
| P-W256 | 250 | 25.127 | 21.218 | 3.908 |
| P-W256 | 300 | 22.199 | 19.356 | 2.844 |
| S16-W256 | 25 | 38.929 | 36.326 | 2.603 |
| S16-W256 | 50 | 33.131 | 31.871 | 1.261 |
| S16-W256 | 100 | 28.628 | 26.378 | 2.250 |
| S16-W256 | 150 | 24.993 | 21.864 | 3.129 |
| S16-W256 | 200 | 26.126 | 22.841 | 3.285 |
| S16-W256 | 250 | 24.185 | 21.013 | 3.172 |
| S16-W256 | 300 | 22.581 | 20.140 | 2.441 |
| MS-W256 | 25 | 38.999 | 36.520 | 2.479 |
| MS-W256 | 50 | 33.618 | 32.044 | 1.575 |
| MS-W256 | 100 | 28.520 | 25.622 | 2.898 |
| MS-W256 | 150 | 25.430 | 22.491 | 2.939 |
| MS-W256 | 200 | 25.616 | 22.639 | 2.977 |
| MS-W256 | 250 | 24.889 | 21.034 | 3.855 |
| MS-W256 | 300 | 22.089 | 19.070 | 3.019 |

## Runtime

| arm | params | train s | peak GPU MB |
|---|---|---|---|
| P-W256 | 1051204 | 132.8 | 122 |
| S16-W256 | 2304580 | 193.2 | 209 |
| MS-W256 | 3557956 | 244.1 | 319 |

## Checks

- parent_contract_ok: True
- parent_data_sha_expected: True
- parent_complete: True
- extension_complete: True
- stage2_complete: True
- extension_parent_is_parent: True
- stage2_same_parents: True
- config_matches_references: True
- model_differs_only_in_hidden: True
- normalization_recomputed_equal: True
- masks_equal_parent: True
- center_rings_exact: True
- input_positions_ok: True
- plan_prefix_digest_ok: True
- plan_equals_references: True
- plan_reference_histories_ok: True
- init_ok: True
- initial_output_equals_p: True
- references_available: True
- no_test_waveform_read: True
- run_plan_equals_extension: True
- milestones_in_references: True
- all_arms_complete: True
- all_milestones_complete: True
- history_monotone: True
- same_plan_all_arms: True
- same_base_init_all_arms: True
- context_columns_zero_init: True
- param_counts_match: True
- checkpoints_complete: True
- sparse_only: True
- hard_dc_exact: True
- metrics_finite: True
- parent_references_verified: True
- no_test_evaluation: True

## Limits

- Only the hidden width differs from the width-128 references (same data, plan, seed rule, optimizer, loss); initial states are equal within a width, not across widths.
- Single NHF, single seed, in-file validation, 10 validation blocks: exploratory CIs; no test evaluation; 300 epochs is a fixed budget, not proof of convergence.
