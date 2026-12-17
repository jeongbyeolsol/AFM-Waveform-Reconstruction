"""Spatial / SCSE track (Stage 0): spatial context of shared-mask sparse AFM waveforms.

Independent of `src/progressive/` (which is only imported for verified, unchanged helpers:
NHF inspection / calibration, spatial_block_labels, AffineNorm, the nested_uniform mask
rule, linear interpolation weights and the full-rate ReferenceFitBatch).

Modules
    data        -- NHF XY geometry check, patch offsets, split / eligible centers, guarded
                   bounded block reader (never reads test-labelled positions), random controls
    sparse      -- shared temporal masks and SparseView (the only path from full-rate to inputs)
    similarity  -- RAW / RES (sparse Free-Wave fit residual) / POD descriptors, cosine, phase maps
    probes      -- interpolation, softmax context weights, train-only ridge probe, metrics
    synthetic   -- fixture NHF writer (pipeline tests only; not a result)

Units: waveforms in calibrated deflection voltage (V). Index axis = waveform sample index,
not XY and not verified time. Stage 0 contains no neural network and no test evaluation.
"""
__version__ = "0.1.0"
