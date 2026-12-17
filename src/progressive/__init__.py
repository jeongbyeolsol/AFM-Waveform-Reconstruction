"""Progressive (Cold/Dirac-inspired) reconstruction track for 1-D AFM waveforms.

Track-local package: the spatial track (`src/spatial/`) imports a few verified
helpers from here, but this package does not depend on it.

Modules (each replaceable independently):
    forward     -- budget schedule, priority order, hard masks, degradation D_t
    data        -- read-only NHF access, calibration, spatial/file split, normalization
    model       -- shared budget-conditioned restoration network R_theta
    objectives  -- training losses (full / missing-only / Dirac-inspired incremental)
    reverse     -- inference algorithms: direct, cold-inspired, refresh + DC
    train       -- training loop, validation-only checkpoint selection
    features    -- batched re-implementation of the step-07 reference fit
    evaluation  -- interpolation baselines and metrics (original units)
    plots       -- figures
    utils       -- config, seeding, run directory, provenance
"""

__version__ = "0.2.0"
