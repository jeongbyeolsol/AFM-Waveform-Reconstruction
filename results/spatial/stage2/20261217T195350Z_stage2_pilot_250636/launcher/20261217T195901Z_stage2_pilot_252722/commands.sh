#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# verify_gate | 2026-12-17T19:59:01Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2.py --config <REPO>/runs/spatial/suites/20261217T195901Z_stage2_pilot_252722/spatial_stage2.yaml --verify-gate <REPO>/results/spatial/stage2/20261217T194126Z_stage2_smoke_239377 
# pilot_resume | 2026-12-17T19:59:07Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2.py --config <REPO>/runs/spatial/suites/20261217T195901Z_stage2_pilot_252722/spatial_stage2.yaml --mode pilot --resume <REPO>/results/spatial/stage2/20261217T195350Z_stage2_pilot_250636 
