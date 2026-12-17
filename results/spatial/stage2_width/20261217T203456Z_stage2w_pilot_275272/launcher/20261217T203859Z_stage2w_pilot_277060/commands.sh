#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# verify_gate | 2026-12-17T20:38:59Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2_width.py --config <REPO>/runs/spatial/suites/20261217T203859Z_stage2w_pilot_277060/spatial_stage2_width.yaml --verify-gate <REPO>/results/spatial/stage2_width/20261217T202329Z_stage2w_smoke_261974 
# pilot_resume | 2026-12-17T20:39:03Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2_width.py --config <REPO>/runs/spatial/suites/20261217T203859Z_stage2w_pilot_277060/spatial_stage2_width.yaml --mode pilot --resume <REPO>/results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272 
