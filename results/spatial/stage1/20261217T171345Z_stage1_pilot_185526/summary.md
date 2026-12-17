# Spatial Stage 1 summary — run `20261217T171345Z_stage1_pilot_185526` (pilot)

Automatically generated factual tables (draft material for Research Log 09). No hypothesis is decided automatically.

## Data

- Stage 0 run: `20261217T141549Z_stage0_pilot_126264` (commit 7c392e773db249ff82edf7006ac6650499be14f1); NHF `fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf`
- Centers: train 1024 / val 256 XY (2048 / 512 waveforms); selection `block_stratified_seeded`; common pool {'train': 102860, 'val': 10028, 'test': 9368}
- NEW common center set: Stage 0 / 0.5 RMSE are historical references only (not directly comparable)
- Strides [1, 4, 16]; masks nested_uniform + endpoints; eval K [16, 32, 64, 128], primary [16, 32]; primary epoch 100 (fixed)
- Validation spatial blocks for the bootstrap: 10 (single seed; exploratory CIs)

## Primary table (validation pooled missing RMSE, mean of K16/K32)

| rank | arm | status | params | primary (mV) | K16 (mV) | K32 (mV) | K64 (mV) | K128 (mV) | gain vs SP-B0 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | SP-CONCAT-S4 | complete | 1055044 | 25.731 | 31.629 | 19.833 | 7.169 | 3.269 | +1.34% |
| 2 | SP-CONCAT-S16 | complete | 1055044 | 26.036 | 31.385 | 20.687 | 7.711 | 3.603 | +0.17% |
| 3 | SP-B0 | complete | 428356 | 26.081 | 32.162 | 20.000 | 7.491 | 3.686 | +0.00% |
| 4 | SP-WMEAN-S1 | complete | 506700 | 26.177 | 31.838 | 20.516 | 7.117 | 3.321 | -0.37% |
| 5 | SP-WMEAN-S16 | complete | 506700 | 26.611 | 32.773 | 20.448 | 7.356 | 3.631 | -2.03% |
| 6 | SP-CONCAT-S1 | complete | 1055044 | 26.803 | 32.566 | 21.040 | 7.177 | 3.520 | -2.77% |
| 7 | SP-RAND-CONCAT | complete | 1055044 | 26.944 | 32.309 | 21.578 | 7.936 | 3.702 | -3.31% |
| 8 | SP-CAP-MEAN | complete | 508384 | 27.076 | 32.373 | 21.779 | 7.183 | 3.576 | -3.81% |
| 9 | SP-UNIFORM-S1 | complete | 506692 | 27.544 | 33.104 | 21.984 | 7.592 | 3.786 | -5.61% |
| 10 | SP-WMEAN-S4 | complete | 506700 | 29.033 | 34.272 | 23.794 | 8.035 | 4.166 | -11.32% |
| 11 | SP-CAP-CONCAT | complete | 1056844 | 29.318 | 34.242 | 24.394 | 8.179 | 4.106 | -12.41% |
| 12 | LIN | baseline |  | 43.332 | 54.258 | 32.407 | 10.455 | 3.394 | -66.14% |
| 13 | PCHIP | baseline |  | 44.645 | 54.720 | 34.570 | 7.364 | 2.541 | -71.18% |

## Pre-specified paired comparisons (primary; arm − reference; 95% spatial-block bootstrap CI)

| question | arm | reference | Δ RMSE (mV) | rel. gain | 95% CI (mV) | groups improved |
|---|---|---|---|---|---|---|
| spatial utility vs center-only P | SP-UNIFORM-S1 | SP-B0 | 1.463 | -5.61% | [0.025, 3.454] | 36.7% |
| spatial utility vs capacity-matched widened P | SP-UNIFORM-S1 | SP-CAP-MEAN | 0.468 | -1.73% | [-1.662, 2.888] | 52.7% |
| spatial utility vs center-only P | SP-WMEAN-S1 | SP-B0 | 0.096 | -0.37% | [-0.732, 1.123] | 61.7% |
| spatial utility vs capacity-matched widened P | SP-WMEAN-S1 | SP-CAP-MEAN | -0.899 | +3.32% | [-2.822, 0.767] | 68.0% |
| spatial utility vs center-only P | SP-WMEAN-S4 | SP-B0 | 2.952 | -11.32% | [0.203, 6.518] | 37.5% |
| spatial utility vs capacity-matched widened P | SP-WMEAN-S4 | SP-CAP-MEAN | 1.957 | -7.23% | [0.014, 4.453] | 41.4% |
| spatial utility vs center-only P | SP-WMEAN-S16 | SP-B0 | 0.530 | -2.03% | [-0.428, 1.765] | 42.2% |
| spatial utility vs capacity-matched widened P | SP-WMEAN-S16 | SP-CAP-MEAN | -0.465 | +1.72% | [-0.949, 0.010] | 55.1% |
| spatial utility vs center-only P | SP-CONCAT-S1 | SP-B0 | 0.722 | -2.77% | [-0.080, 1.750] | 39.1% |
| spatial utility vs capacity-matched widened P | SP-CONCAT-S1 | SP-CAP-CONCAT | -2.515 | +8.58% | [-4.187, -1.096] | 79.7% |
| spatial utility vs center-only P | SP-CONCAT-S4 | SP-B0 | -0.350 | +1.34% | [-1.769, 0.472] | 54.7% |
| spatial utility vs capacity-matched widened P | SP-CONCAT-S4 | SP-CAP-CONCAT | -3.587 | +12.24% | [-5.361, -2.105] | 87.1% |
| spatial utility vs center-only P | SP-CONCAT-S16 | SP-B0 | -0.045 | +0.17% | [-0.912, 1.018] | 52.7% |
| spatial utility vs capacity-matched widened P | SP-CONCAT-S16 | SP-CAP-CONCAT | -3.282 | +11.19% | [-4.548, -2.288] | 89.1% |
| mean weighting: learnable vs uniform | SP-WMEAN-S1 | SP-UNIFORM-S1 | -1.367 | +4.96% | [-2.392, -0.559] | 73.0% |
| aggregation: concat vs weighted mean (same stride / hidden) | SP-CONCAT-S1 | SP-WMEAN-S1 | 0.626 | -2.39% | [-1.055, 2.311] | 37.5% |
| aggregation: concat vs weighted mean (same stride / hidden) | SP-CONCAT-S4 | SP-WMEAN-S4 | -3.302 | +11.37% | [-6.797, -0.720] | 63.3% |
| aggregation: concat vs weighted mean (same stride / hidden) | SP-CONCAT-S16 | SP-WMEAN-S16 | -0.575 | +2.16% | [-1.827, 0.562] | 52.7% |
| spatial range (wmean): stride 4 vs 1 | SP-WMEAN-S4 | SP-WMEAN-S1 | 2.856 | -10.91% | [-0.492, 7.010] | 28.9% |
| spatial range (wmean): stride 16 vs 1 | SP-WMEAN-S16 | SP-WMEAN-S1 | 0.434 | -1.66% | [-0.975, 2.153] | 30.5% |
| spatial range (wmean): stride 16 vs 4 | SP-WMEAN-S16 | SP-WMEAN-S4 | -2.422 | +8.34% | [-4.913, -0.407] | 69.1% |
| spatial range (concat): stride 4 vs 1 | SP-CONCAT-S4 | SP-CONCAT-S1 | -1.072 | +4.00% | [-2.269, -0.193] | 67.6% |
| spatial range (concat): stride 16 vs 1 | SP-CONCAT-S16 | SP-CONCAT-S1 | -0.767 | +2.86% | [-1.607, -0.060] | 67.6% |
| spatial range (concat): stride 16 vs 4 | SP-CONCAT-S16 | SP-CONCAT-S4 | 0.305 | -1.19% | [-0.733, 1.676] | 54.3% |
| real vs random neighbours (concat) | SP-CONCAT-S1 | SP-RAND-CONCAT | -0.141 | +0.52% | [-1.222, 1.308] | 50.0% |
| real vs random neighbours (concat) | SP-CONCAT-S4 | SP-RAND-CONCAT | -1.213 | +4.50% | [-2.436, -0.167] | 67.2% |
| real vs random neighbours (concat) | SP-CONCAT-S16 | SP-RAND-CONCAT | -0.908 | +3.37% | [-2.212, 0.643] | 61.3% |
| model capacity: widened P vs center-only P | SP-CAP-MEAN | SP-B0 | 0.995 | -3.81% | [-0.071, 2.393] | 43.4% |
| model capacity: widened P vs center-only P | SP-CAP-CONCAT | SP-B0 | 3.237 | -12.41% | [1.834, 5.057] | 18.0% |
| reference: center-only P vs linear interpolation | SP-B0 | LIN | -17.251 | +39.81% | [-21.800, -12.921] | 96.1% |

## Learned mean weights (primary epoch)

- SP-UNIFORM-S1: w = [0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250, 0.1250], n_eff 8.000, L1 to uniform 0.0000
- SP-WMEAN-S1: w = [0.0588, 0.0685, 0.0584, 0.4519, 0.2305, 0.0453, 0.0460, 0.0406], n_eff 3.640, L1 to uniform 0.8647
- SP-WMEAN-S4: w = [0.0600, 0.0717, 0.0889, 0.2124, 0.3372, 0.0547, 0.0825, 0.0926], n_eff 5.159, L1 to uniform 0.5992
- SP-WMEAN-S16: w = [0.0326, 0.0500, 0.0720, 0.0792, 0.4282, 0.0528, 0.1123, 0.1729], n_eff 4.104, L1 to uniform 0.7022

## Capacity matching

- SP-CAP-MEAN: width 147, params 508384 vs target 506700 (SP-WMEAN-S1), mismatch +0.332% (tolerance ±2.0%)
- SP-CAP-CONCAT: width 257, params 1056844 vs target 1055044 (SP-CONCAT-S1), mismatch +0.171% (tolerance ±2.0%)

## Checks

- stage0_contract_ok: True
- geometry_ok: True
- fb_pairing_ok: True
- unit_volt: True
- label_map_matches: True
- masks_match_stage0: True
- nhf_metadata_matches_stage0: True
- max_stride_eligible: True
- stride_rings_exact: True
- selection_targets_met: True
- qc_inputs_valid: True
- split_context_disjoint: True
- random_controls_ok: True
- eval_masks_equal_forward: True
- masks_nested: True
- norm_train_only: True
- no_test_waveform_read: True
- capacity_within_tolerance: True
- all_arms_complete: True
- all_milestones_complete: True
- same_plan_all_arms: True
- same_hidden_init_equal: True
- context_columns_zero_init: True
- concat_init_equal_local_random: True
- param_counts_match: True
- weights_valid: True
- wmean_logits_updated: True
- wmean_logits_note: None
- sparse_only: True
- hard_dc_exact: True
- metrics_finite: True
- no_test_evaluation: True

## Reading guide / limits

- 1 % relative gain is an exploratory effect-size reference, not a significance test or an adoption rule.
- Local vs random differs in distance, arrangement and correlation, not only in 'spatial-ness'.
- CONCAT vs WMEAN have different parameter counts at the same hidden width; widened P controls are a different architecture. Information preservation is not isolated.
- Stride 16 is a dilated 3x3 context, not a whole-map global context.
- Learned direction weights are not physical material properties.
- Single file, single seed, in-file spatial split (not a held-out file); full-rate references include measurement noise.
