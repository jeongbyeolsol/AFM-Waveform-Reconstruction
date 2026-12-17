# Sparse-Sampling Reconstruction of AFM WaveMode Waveforms

**ML for Microscopy Hackathon 3 — Challenge 1.14: Force Curve Reconstruction**

High-speed AFM force spectroscopy records a full waveform at every XY position. This repository asks
how few samples per waveform are needed: if only *K* of the *N* = 612 samples are measured, how well can
the full-rate waveform be recovered?

We studied two directions:

1. **Progressive track.** Single-position reconstruction with a shared, budget-conditioned network.
   Inspired by Cold Diffusion and DiracDiffusion, it compares one-shot ("direct") restoration with
   iterative ("progressive") restoration.
2. **Spatial track.** The centre waveform is reconstructed using the sparse observations of
   neighbouring XY positions, all measured with the *same* sparse temporal mask.

**Final model: Single-Scale Concatenation, stride 16, hidden 128 (`SP-CONCAT-S16`).** It is an
interpolation-residual MLP. Its input is the sparse centre waveform plus the sparse waveforms of the
8 neighbours at a grid distance of 16 positions, concatenated into one vector. On the in-file
validation set it gives the lowest mean missing-sample RMSE at K = 16 and 32: **21.38 mV**, against
22.91 mV for the matched centre-only model and 43.33 mV for linear interpolation. Many other variants
did not improve on simpler baselines; those results are reported below as findings, not left out.

> **Scope of the evidence.** All results come from **one NHF file**, a **single training seed** and
> an **in-file spatial-block split**. Spatial-track numbers are *validation* numbers; the spatial
> test blocks were never read. The progressive-track test blocks come from the same file, which had
> already been explored during data analysis. None of these numbers is a holdout result on an unseen
> file.

> **Published material.** The data provider's terms for redistributing derived material have not been
> confirmed. For that reason this repository does **not** publish figures or files that directly contain
> measured values: waveform plots, reconstruction overlays, spatial feature maps, per-position /
> per-waveform feature tables, residual profiles, spectra or measured XY coordinates. Aggregated metrics,
> comparison tables, learning curves, bootstrap results, sampling masks and index-only split manifests are
> included. All omitted files can be regenerated with the NHF file; see
> [results/README.md](results/README.md#withheld-data-derived-material).

---

## Contents

1. [Problem](#1-problem)
2. [Dataset and sampling protocol](#2-dataset-and-sampling-protocol)
3. [Methodology](#3-methodology)
4. [Progressive reconstruction experiments](#4-progressive-reconstruction-experiments)
5. [Spatial reconstruction experiments](#5-spatial-reconstruction-experiments)
6. [Main quantitative results](#6-main-quantitative-results)
7. [Installation and environment](#7-installation-and-environment)
8. [Dataset preparation](#8-dataset-preparation)
9. [Reproduction](#9-reproduction)
10. [Repository structure](#10-repository-structure)
11. [Limitations](#11-limitations)
12. [References and acknowledgements](#12-references-and-acknowledgements)

---

## 1. Problem

Each XY position *p* yields a full-rate deflection waveform $X_p \in \mathbb{R}^N$ (*N* = 612 samples
per position in the data used here). A measurement budget *K* keeps only the samples in an
index set $\Omega_K$ of size *K*:

$$Y_p = S_K X_p, \qquad |\Omega_K| = K, \qquad m_K \in \{0,1\}^N .$$

The task is to estimate $X_p$ from $(Y_p, m_K)$, and in the spatial track also from the neighbours'
$(Y_q, m_K)$. Observed samples are copied back exactly (**hard data consistency**, DC), so the error
comes only from the unobserved samples.

- **Primary metric:** RMSE over the unobserved samples ("missing RMSE"), in volts (V) or millivolts (mV)
  of calibrated deflection. A missing RMSE is undefined when K = N.
- **What the target is not:** the full-rate waveform is a *measured* signal that contains noise. It is
  neither a noise-free ground truth nor a force–distance curve. Reducing the number of samples per
  waveform is also not the same as a verified reduction in instrument acquisition time.

## 2. Dataset and sampling protocol

| Item | Value (checked for the file used) |
|---|---|
| Format | NHF (HDF5-based), read-only access through `h5py` |
| File used | `fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf` (PS–LDPE in air, according to the file name) |
| Signal | `fast_in_deflection_16bit`, int16, chunk 612 |
| Layout | Forward and Backward scan segments, each 512 × 512 positions × 612 samples |
| Calibration | int16 [−32767, 32767] → [−5, 5] V (checked per file and segment; out-of-range positions are dropped, never clipped) |
| Sample axis | WaveMode sample index. It is **not** a spatial axis. The metadata lists a WaveMode frequency of 4.9 kHz, but the sampling rate was not verified. |

The local data folder holds seven NHF files. **Every reported experiment uses the single file above.**

**Splits (fixed before any preprocessing):**

- 512 × 512 grid split into 64 × 64 spatial blocks.
- Train / val / test fractions of 0.70 / 0.15 / 0.15, with a 2-position buffer at split borders (seed 42).
- The Forward and Backward waveforms of one XY position always share a split.
- Spatial track: an input patch is valid only if *every* input position (centre and all neighbours)
  falls inside the same split.
- Normalization statistics are computed on training waveforms only.
- Index-only split manifests are stored with the runs (`data/split_manifest.csv`, `data/center_manifest.csv`,
  Stage 2 `data/context_manifest.csv.gz`). The Stage 0 / Stage 1 context manifests also contain measured
  XY coordinates in nm and are therefore not published; they are regenerated by re-running those stages.

**Sampling masks:**

- `nested_uniform`: budgets are nested ($\Omega_{K} \subset \Omega_{K'}$ for $K < K'$), endpoints are
  included, and each new sample bisects the longest gap.
- `independent_uniform`: an evenly spaced, non-nested grid drawn separately for each *K*. This is a
  mask family the models never saw during training.
- Training budgets: K ∈ {16, 32, 39, 64, 77, 128, 153, 306}.
- Evaluation budgets: K ∈ {16, 32, 64, 128}, plus the held-out budgets {24, 48, 96} (progressive track only).
- The spatial track uses the same mask for all positions in a patch, so no neighbour provides a sample
  at an index that the centre did not measure.

## 3. Methodology

**Shared reconstruction network ("P").** Introduced as the `interpolation_residual` model.

- Linear interpolation of the observed samples gives a baseline *p*.
- An MLP predicts a correction from `[zero-filled observations, mask, p]` and an embedding of log *K*:

$$\hat{x} = \mathrm{DC}_{m}\big(p + R_\theta([z, m, p], c(K))\big).$$

- Size: hidden 128, depth 3; 428,356 parameters for N = 612.
- The output layer is initialised to zero, so the untrained model equals linear interpolation.
- Training: AdamW (lr 1e-3, batch 64, gradient clip 1.0), MSE on normalized waveforms, teacher-forced
  over all training budgets.
- Inference: a single forward pass (1 network function evaluation, NFE).

**Progressive (reverse) inference.** The same checkpoint is run along an increasing path
K_obs → … → N, with hard DC after every step.

- *Cold-inspired*: fills only the newly activated positions.
- *Refresh*: re-predicts every non-observed position at each step.

Both report their extra NFE. Neither treats generated values as real measurements.

**Spatial context (Single-Scale Concatenation).** Neighbours are the 8 positions
$q_i = p + s\cdot o_i$, with grid stride *s* ∈ {1, 4, 16} and offsets $o_i$ in the 3 × 3 ring.

- Their zero-filled sparse observations $C_i = \mathrm{where}(m, \tilde{x}_{q_i}, 0)$ enter through an
  extra input projection, added before the first hidden layer:

$$h = W_{in}[z, m, p] + b + W_{ctx}\,[C_1,\dots,C_8].$$

- $W_{ctx}$ is initialised to zero, so the spatial model starts identical to the centre-only model and
  trains from the same initial weights and batch order.
- Contexts use only actually observed samples. A test checks that changing unobserved values does not
  change the output.

All code lives in [src/progressive/](src/progressive/) and [src/spatial/](src/spatial/). Docstrings give
tensor shapes, units and mask semantics.

## 4. Progressive reconstruction experiments

The question: does measurement-aware progressive degradation, combined with iterative restoration,
beat one-shot restoration on the same observations and the same checkpoint?

| Version | Experiment | Result folder |
|---|---|---|
| v0.2 | Model and training variants, 5 epochs: plain MLP (A), Dirac-inspired incremental loss (I), rollout training (R), interpolation-residual (P) | `results/progressive/20261216-21*_pilot_*_59788_nhf` |
| v0.3 | Supervision of intermediate reverse states (P0 / U-F / U-M / D-M), 5 epochs | `results/progressive_multistep/` |
| v0.4 | Sign-separated Progressive Degradation (SPD): the missing-value fill is encoded as `0`, `−t` or `−t·ε` (S0–S3), 5 epochs | `results/progressive_spd/` |
| v0.4.1 | SPD with 25 / 50 epochs and fill-amplitude controls (A01, A025); checkpoints locked on validation before test evaluation | `results/progressive_spd_extended/` |
| 06-1 | A / I / R / P retrained with matched settings for 100 epochs; evaluated at 25 / 50 / 100-epoch validation-best checkpoints | `results/progressive_airp_extended/` |

**Findings (in-file test set: 614 XY groups, 1,228 waveforms):**

- **The interpolation-residual design matters most.** At 100 epochs, P reaches 21.1 mV at K = 16 and
  13.2 mV at K = 32 (direct). The plain MLP (A) is close on trained budgets (23.2 / 18.5 mV) but fails
  on held-out budgets: 172.7 mV at K = 24, against 36.7 mV for linear interpolation.
- **Progressive inference gives no meaningful gain on trained budgets.** For P at 100 epochs, K = 16:
  direct 21.07 mV, cold (2 NFE) 20.99 mV, refresh (2 NFE) 20.98 mV.
  - On held-out budgets, refresh along the full path helps P (K = 24: direct 31.73 → 25.60 mV), at the
    cost of 5–8 NFE.
- **Intermediate-state supervision (v0.3) did not help.** At 5 epochs, U-F / U-M / D-M gave no consistent
  improvement over teacher-forced P0. At K = 16 they were worse with every inference method, and
  multi-step refresh degraded most.
  - Source: `results/progressive_multistep/20261216T143449Z_pilot_P_nfe2_86538/summary/test_summary.csv`.
- **SPD did not beat the baseline encoding.** 50-epoch mean missing RMSE over 7 budgets with nested masks:
  - P0 14.44 mV, S0 14.49 mV, A025 14.50 mV.
  - A01 15.51 mV, S3 15.86 mV, S2 15.95 mV, S1 16.53 mV.
  - Linear interpolation 20.63 mV, PCHIP 19.68 mV.
- **Failure under an unseen mask family.** With `independent_uniform` masks, P0 (20.57 mV) is *worse*
  than PCHIP (17.66 mV). The trained models do not transfer to sampling patterns they were not trained on.

These results moved the project from *how to restore* to *what extra information to use*: the spatial track.

## 5. Spatial reconstruction experiments

The question: given a fixed sparse centre observation, do the sparse observations of real XY neighbours,
taken with the same mask, reduce the error on the missing samples?

| Stage | Content | Result folder |
|---|---|---|
| 0 | Geometry check, split, sparse similarity descriptors, ridge probes on interpolation residuals (no neural network) | `results/spatial/stage0/` |
| 0.5 | Retrained centre P, 2-fold out-of-fold residual similarity, Probes A/B | `results/spatial/stage05/` |
| 1 | 11 arms, 100 epochs: centre-only `SP-B0`, uniform / learned-weight mean / concatenation of neighbours at stride 1 / 4 / 16, random non-local neighbours, capacity-matched wider centre-only models | `results/spatial/stage1/` |
| 1-ext | `SP-B0`, `SP-CONCAT-S1/S4/S16` continued to 300 epochs on the same plan | `results/spatial/stage1_extension/` |
| 2 | Multi-scale concatenation (S4 + S16, 16 slots) and a matched single-perimeter control (S16-EXT), 300 epochs | `results/spatial/stage2/` |
| 2-width | Hidden 256 for P, S16 and multi-scale (P-W256, S16-W256, MS-W256), 300 epochs | `results/spatial/stage2_width/` |

**Common setup:**

- 1,024 training and 256 validation XY groups (Forward + Backward).
- Every arm uses the same centres, masks, normalization, initialization and batch plan.
- Evaluation always uses the fixed final epoch, never a best-epoch checkpoint.
- Primary metric: validation pooled missing RMSE averaged over K = 16 and 32.
- Paired 95% CIs come from a spatial-block bootstrap (64 × 64 blocks, 10 validation blocks, 2,000 draws).
  These CIs are exploratory: they do not capture training-seed variance.

**Findings:**

- **Neighbours help only with the right geometry and enough training.**
  - At 100 epochs, no context arm clearly beat `SP-B0`. For `SP-CONCAT-S16`: Δ = −0.05 mV, CI [−0.91, 1.02].
  - At 300 epochs, `SP-CONCAT-S16` beats `SP-B0` by **−1.52 mV (6.7%)**, 95% CI [−3.12, −0.19], with
    64.8% of validation groups improved.
  - Stride 1 and stride 4 concatenation are *worse* than `SP-B0` at 300 epochs (+1.94 and +2.71 mV).
- **Simple aggregation does not work.**
  - Uniform and learned-weight neighbour means did not beat `SP-B0`.
  - Random non-local neighbours were not better than real neighbours (Stage 1).
- **More capacity alone hurts.** Centre-only models widened to the parameter count of the context models
  were worse than `SP-B0` (`SP-CAP-CONCAT`: +3.24 mV at 100 epochs).
- **Multi-scale context did not help** (Stage 2).
  - `MS-CONCAT-S4-S16` is +1.46 mV worse than `SP-CONCAT-S16`, CI [0.13, 3.00].
  - It is indistinguishable from its matched single-perimeter control (−0.07 mV).
- **Wider networks did not help S16** (Stage 2-width). `S16-W256` is +1.20 mV worse than `SP-CONCAT-S16`,
  CI [0.06, 2.72].
- **The gain is limited to the lowest budgets.** At K = 64 and 128, `SP-B0` is slightly better than
  `SP-CONCAT-S16`. At K = 128, PCHIP is the best method overall.
- **Validation curves are not monotone.** Most arms are worse at epoch 200 than at epoch 150, so
  single-epoch rankings carry noticeable optimisation noise.
- **Not tested.** The original complex-phase similarity encoding (SCSE) was never implemented or tested.
  Stage 2 was redirected to multi-scale concatenation after the Stage 1 results.

## 6. Main quantitative results

### Spatial track: validation, epoch 300 (missing RMSE, mV)

Source: [`results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272/summary.md`](results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272/summary.md)
and [`results/spatial/stage2/20261217T195350Z_stage2_pilot_250636/summary.md`](results/spatial/stage2/20261217T195350Z_stage2_pilot_250636/summary.md).

| Model | Params | **Primary (K16/K32 mean)** | K = 16 | K = 32 | K = 64 | K = 128 |
|---|---:|---:|---:|---:|---:|---:|
| **SP-CONCAT-S16 (final; stride 16, hidden 128)** | 1,055,044 | **21.381** | 26.965 | 15.798 | 6.498 | 3.319 |
| MS-W256 (S4 + S16, hidden 256) | 3,557,956 | 22.089 | 26.886 | 17.293 | 6.496 | 3.310 |
| P-W256 (centre-only, hidden 256) | 1,051,204 | 22.199 | 29.254 | 15.145 | 6.032 | 3.298 |
| S16-W256 (stride 16, hidden 256) | 2,304,580 | 22.581 | 27.468 | 17.693 | 6.777 | 3.436 |
| MS-CONCAT-S4-S16 (hidden 128) | 1,681,732 | 22.842 | 27.493 | 18.191 | 6.876 | 3.237 |
| SP-B0 (centre-only P, hidden 128) | 428,356 | 22.905 | 29.656 | 16.154 | 6.001 | 3.201 |
| MS-CONCAT-S16-EXT (hidden 128) | 1,681,732 | 22.907 | 27.896 | 17.919 | 7.169 | 3.371 |
| SP-CONCAT-S1 (hidden 128) | 1,055,044 | 24.844 | 31.252 | 18.435 | 6.378 | 3.674 |
| SP-CONCAT-S4 (hidden 128) | 1,055,044 | 25.612 | 31.426 | 19.798 | 6.509 | 3.670 |
| Linear interpolation | — | 43.332 | 54.258 | 32.407 | 10.455 | 3.394 |
| PCHIP interpolation | — | 44.645 | 54.720 | 34.570 | 7.364 | 2.541 |

Paired differences at epoch 300 (arm − reference, primary metric, 95% spatial-block bootstrap CI):

| Comparison | Δ (mV) | 95% CI (mV) | Groups improved |
|---|---:|---|---:|
| SP-CONCAT-S16 − SP-B0 | −1.524 | [−3.117, −0.194] | 64.8% |
| SP-CONCAT-S16 − SP-CONCAT-S1 | −3.463 | [−5.101, −2.142] | 69.9% |
| SP-CONCAT-S16 − SP-CONCAT-S4 | −4.231 | [−6.334, −2.577] | 87.1% |
| MS-CONCAT-S4-S16 − SP-CONCAT-S16 | +1.461 | [0.130, 3.003] | 28.9% |
| S16-W256 − SP-CONCAT-S16 | +1.199 | [0.061, 2.722] | 31.6% |

`SP-CONCAT-S16` was selected on this same validation set, which was also used to choose candidates across
stages. Its 21.38 mV is therefore optimistic. A locked test evaluation, ideally on an unexplored file, is
still outstanding.

### Progressive track: in-file test, 50 epochs, nested masks, direct inference (missing RMSE, mV)

Source: [`results/progressive_spd_extended/20261217T111259Z_spdx_evaluate_e50_73469/eval_summary/primary_endpoint.csv`](results/progressive_spd_extended/20261217T111259Z_spdx_evaluate_e50_73469/eval_summary/primary_endpoint.csv).
Columns marked † are budgets held out from training.

| Model | K = 16 | 24† | 32 | 48† | 64 | 96† | 128 | Mean of 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 (interpolation-residual) | 26.60 | 30.15 | 15.81 | 13.58 | 6.99 | 5.00 | 2.93 | **14.44** |
| S0 (SPD, positive/zero) | 24.04 | 31.73 | 15.83 | 14.64 | 6.94 | 5.43 | 2.85 | 14.49 |
| A025 (SPD, amplitude 0.25) | 24.78 | 30.45 | 16.06 | 14.17 | 6.84 | 6.28 | 2.93 | 14.50 |
| S1 (SPD, −t) | 29.43 | 33.44 | 20.19 | 15.14 | 7.73 | 6.66 | 3.15 | 16.53 |
| Linear | 47.56 | 36.69 | 27.28 | 15.49 | 9.01 | 5.45 | 2.91 | 20.63 |
| PCHIP | 46.44 | 36.92 | 28.95 | 13.48 | 6.31 | 3.51 | 2.15 | 19.68 |

Direct vs progressive inference (P, 100-epoch validation-best checkpoint, in-file test, mV;
source: [`results/progressive_airp_extended/…/test_summary.csv`](results/progressive_airp_extended/20261217T133830Z_airp_sweep_e100_110862/test_summary.csv)):

| K | Direct (1 NFE) | Cold (2 NFE) | Refresh (2 NFE) | Refresh (full path) |
|---|---:|---:|---:|---:|
| 16 | 21.07 | 20.99 | 20.98 | 21.75 |
| 24† | 31.73 | 31.40 | 31.34 | 25.60 |
| 32 | 13.20 | 13.19 | 13.23 | 14.79 |
| 64 | 5.22 | 5.34 | 5.39 | 6.24 |

The progressive and spatial numbers come from different splits, centre sets and epoch budgets. **Do not
compare them directly.**

## 7. Installation and environment

All reported runs used:

- Python 3.12.16
- PyTorch 2.14.0 (ROCm 10.1 build, AMD Radeon 780M under WSL2)
- NumPy 2.5.3, SciPy 1.18.1, h5py 3.16.0, PyYAML 6.0.5, Matplotlib 3.11.2, tqdm 4.70.1

```bash
# 1) Create an environment (any name; the launchers default to "microscopy")
conda create -n microscopy python=3.12
conda activate microscopy

# 2) Install PyTorch for your hardware (CPU, CUDA or ROCm), e.g. CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3) Install the remaining dependencies
pip install -r requirements.txt
```

- **Frozen environment.** The exact environment is in [lock/microscopy/](lock/microscopy/)
  (`environment_final.yml`, `conda_explicit_final.txt`, `requirements_final.txt`).
  - It pins AMD ROCm wheels (`torch==2.14.0+rocm10.1.0`, gfx1103) that need AMD's package index; the
    index URL is not recorded in the lock files.
  - It sets `HSA_OVERRIDE_GFX_VERSION=11.0.3` for the Radeon 780M. On other hardware, use
    `requirements.txt` instead.
- **Devices.** Training uses `device: auto`: it tests a real GPU kernel and falls back to CPU.
  - ROCm builds expose AMD GPUs as `cuda`.
  - CPU runs work but are slower. On the reference machine, `cpu_threads: 1` was fastest for these small MLPs.
- **Launchers.** The `scripts/*.sh` launchers call Python through `conda run -n "$MICROSCOPY_ENV"`.
  - The default environment name is `microscopy`; set `MICROSCOPY_ENV=<name>` to use another.
  - They locate the repository root with `git rev-parse`, so they must run inside a git checkout.
- **Tests.** The tests use a built-in runner. `pytest` is not required.

## 8. Dataset preparation

The NHF data is **not** included in this repository. Obtain it from the hackathon / data provider and place
or symlink the files here:

```text
datasets/Polzmer_WMNMA/fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf
```

- **Other locations.** Change `data.root` in [configs/progressive.yaml](configs/progressive.yaml) and
  [configs/spatial.yaml](configs/spatial.yaml), or pass `--set data.root=<dir>`.
- **Read-only access.** Files are only opened read-only.
- **Data analysis scripts.** The scripts in [datasets/scripts/](datasets/scripts/) (01–09) take
  `--data-dir`. They reproduce the analysis behind the design: file structure, metadata, calibration,
  reference-fit decomposition, spatial feature maps and frequency content. They write their outputs to
  `datasets/logs/` and `datasets/figures/`. These outputs are **not published** because they contain
  measured waveforms and measurement-derived features. To regenerate them for the file used:

  ```bash
  F=datasets/Polzmer_WMNMA/fast_WNMA_self_adjust_air_PS-LDPE_104.875deg_2026-02-22_19-28-08.nhf
  for s in 04_visualize_raw_waveforms 05_signal_calibration 06_calibrated_waveforms \
           07_waveform_decomposition 08_spatial_feature_mapping 09_frequency_analysis; do
    python datasets/scripts/$s.py --file "$F" || break
  done
  ```

  Step 08 reads the outputs of step 07, so keep this order.

## 9. Reproduction

Run everything from the repository root. Each run writes a new, uniquely named directory and never
overwrites earlier results. Checkpoints and large arrays go to `runs/`, which git ignores.

### 9.1 Without the dataset: tests and synthetic smoke runs

```bash
# Unit / regression / invariant tests (synthetic fixtures, CPU, no NHF needed)
for t in tests/test_*.py; do python "$t" || break; done

# End-to-end synthetic pipeline check (generated waveforms; not a research result)
python experiments/01_progressive_benchmark.py --synthetic
```

The tests check:

- budget schedules, nesting and exact-K masks
- hard data consistency and the difference between a missing value and a measured zero
- the synthetic oracle reverse process and checkpoint compatibility
- split leakage (including whole spatial patches), calibration and sentinel handling
- invariance to unobserved values
- CLI resume and refusal behaviour for the spatial stages

### 9.2 Progressive track (requires the NHF file)

```bash
python experiments/01_progressive_benchmark.py                      # short real-data smoke
bash scripts/run_progressive_pilot.sh A I R P                       # v0.2 pilots (5 epochs)
bash scripts/run_progressive_multistep.sh --model P --nfe 2 P0 U-F U-M D-M   # v0.3 suite
bash scripts/run_progressive_spd.sh                                 # v0.4 SPD pilot
bash scripts/run_progressive_spd_extended.sh --stage core --epochs 50        # v0.4.1: train + validation only
bash scripts/run_progressive_spd_extended.sh --stage evaluate --base-suite <core_suite_id> --progressive
bash scripts/run_progressive_airp_budget_sweep.sh --epochs 100      # 06-1: A/I/R/P, 25/50/100 milestones
```

In the v0.4.1 extended suite, test evaluation is a separate step. It runs only after the validation-based
checkpoint choice has been written to `selection_manifest.json`.

### 9.3 Spatial track (requires the NHF file)

Each stage reuses the data contract of its parent run: centres, normalization, masks and initialization.
It refuses to start if any of these differ.

**Run the stages in this order:**

```text
stage0 → stage05 → stage1 → stage1_extension → stage2 → stage2_width
```

**Point each config at your new parent runs.** The parent path fields in
`configs/spatial_stage05.yaml`, `spatial_stage1.yaml`, `spatial_stage1_extension.yaml`,
`spatial_stage2.yaml` and `spatial_stage2_width.yaml` (`stage0.run_dir`, `parent.run_dir`, …) currently
name the published reference runs. Those published runs do not contain checkpoints or cached arrays, so
for a from-scratch reproduction each field must point to the run you just produced.

```bash
bash scripts/run_spatial_stage0.sh --pilot
bash scripts/run_spatial_stage05.sh --pilot
bash scripts/run_spatial_stage1.sh --pilot                       # 11 arms, 100 epochs
bash scripts/run_spatial_stage1_extension.sh --pilot             # 4 arms, 300 epochs (includes the final model)
bash scripts/run_spatial_stage2.sh --pilot
bash scripts/run_spatial_stage2_width.sh --pilot
```

- **Smoke runs.** Every launcher accepts `--smoke`: tests, then a small real-data run, then a check that an
  interrupted-and-resumed run equals an uninterrupted one.
- **Smoke gate.** `--pilot` runs a smoke gate first, unless you pass `--gate <smoke_run>`.
- **Exit codes** (Stage 1 and later launchers):

  | Code | Meaning |
  |---|---|
  | 0 | Success |
  | 1 | Invariant failure |
  | 2 | Configuration error |
  | 3 | Prepare blocker |
  | 4 | Resume refused or gate invalid |

- **Final model only.** `SP-CONCAT-S16` is trained in `stage1` (epochs 1–100) and continued in
  `stage1_extension` (to epoch 300). To obtain only the final model, run stages 0, 0.5, 1 and 1-ext.
- **Run time on the reference machine:** 2–4 minutes of GPU training per spatial arm (300 epochs, 3,200 to
  9,600 updates) and a few minutes per progressive arm.

## 10. Repository structure

```text
.
├── README.md
├── requirements.txt, pyproject.toml
├── lock/microscopy/            # frozen conda / pip environment of the reported runs
├── configs/                    # progressive.yaml, spatial*.yaml (all settings; CLI --set overrides)
├── src/
│   ├── progressive/            # forward masks, model P, losses, direct / cold / refresh inference, training, metrics
│   └── spatial/                # geometry, guarded block reader, contexts, spatial models, stages 0–2
├── experiments/                # entry points (01_progressive_benchmark.py, spatial_stage*.py, summarizers)
├── scripts/                    # suite launchers (tests → smoke → run → summary, with provenance)
├── tests/                      # built-in-runner tests (no NHF needed)
├── datasets/
│   ├── scripts/                # data analysis 01–09
│   ├── logs/, figures/         # (not included) their outputs; regenerate with the scripts (§8)
│   └── Polzmer_WMNMA/          # (not included) place the NHF files here
└── results/                    # aggregated results of the reported runs (see results/README.md)
    ├── progressive*/           # run directories and suite summaries; BENCHMARK_NOTES.md
    └── spatial/                # stage pilot runs (summary.md, checks.json, figures); STAGE*_NOTES.md
```

Each run directory holds its resolved config, provenance (git commit, library versions, device), split
and subset manifests, mask indices, metric tables (CSV/JSON) and figures. Figures that show measured or
reconstructed waveforms were removed before publication (see [results/README.md](results/README.md#withheld-data-derived-material)).

The implementation notes (`results/progressive/BENCHMARK_NOTES.md`, `results/spatial/STAGE*_NOTES.md`)
are the original research records. Several are written in Korean, and they mention internal instruction
documents that are not part of this repository. See [results/README.md](results/README.md) for what was
removed or anonymised for publication.

## 11. Limitations

- **One file, one seed, in-file evaluation.**
  - Every result uses one NHF file (PS–LDPE in air) that was also used for the exploratory data analysis.
  - The spatial results are validation results, and the validation set was also used to pick candidates.
  - There is no evaluation on an unexplored file and no repeat over training seeds. Bootstrap CIs reflect
    spatial sampling only.
- **Fixed training budgets.** The 100 / 300-epoch budgets are fixed and do not prove convergence.
  Validation curves are non-monotone (most arms are worse at epoch 200 than at 150).
- **Small gain from the final model.** The improvement of `SP-CONCAT-S16` over centre-only P (1.5 mV) is
  small next to the gap to interpolation (≈ 22 mV). It appears only at K ≤ 32 and only after 300 epochs.
  At K ≥ 64, centre-only P and PCHIP are as good or better.
- **Measurement cost of spatial context.** It assumes that the neighbours are measured anyway with the same
  mask, as in a full map. For an isolated measurement, the neighbours would add 8K samples.
- **Mask-family dependence.** Models trained on nested-uniform masks lose to PCHIP under
  independent-uniform masks.
- **No physical claims.** Errors are in calibrated deflection volts.
  - Force, indentation, contact point, modulus and material labels were not derived or validated.
  - Response features such as reference-fit shift and amplitude are proxies only.
  - The sampling rate and the real acquisition-time savings were not verified.
- **Partly implemented research plan.** The complex-phase similarity encoding (SCSE) and learnable
  sampling were planned but not implemented.

## 12. References and acknowledgements

1. G. Shen *et al.*, "Learning to reconstruct accelerated MRI through K-space cold diffusion without noise,"
   *Scientific Reports* 14, 21877 (2024). https://doi.org/10.1038/s41598-024-72820-2
2. Z. Fabian, B. Tinaz, M. Soltanolkotabi, "DiracDiffusion: Denoising and Incremental Reconstruction with
   Assured Data-Consistency," *ICML 2024*, PMLR 235. https://proceedings.mlr.press/v235/fabian24b.html
3. A. Bansal *et al.*, "Cold Diffusion: Inverting Arbitrary Image Transforms Without Noise," *NeurIPS 2023*.
   https://arxiv.org/abs/2208.09392

The progressive track borrows *ideas* from [1–3]: measurement-domain degradation, incremental
reconstruction and data consistency. It does not reproduce their probabilistic models, guarantees or
reported numbers. No code was copied from their official repositories, which had no license when checked
on 2026-12-16. MRI results are not used as AFM baselines.

The spatial track was informed by work on phase-aware token mixing (Wave-MLP, CVPR 2022), non-local
networks (CVPR 2018) and spatio-temporal imputation (GRIN, ICLR 2022; SPIN, NeurIPS 2022). None of their
code is used.

We thank the organizers of the ML for Microscopy Hackathon 3 and the providers of the Challenge 1.14 dataset.

**License:** not yet specified. Until a license is added, all rights are reserved by the authors. The NHF
data is subject to the data provider's terms and is not redistributed here.
