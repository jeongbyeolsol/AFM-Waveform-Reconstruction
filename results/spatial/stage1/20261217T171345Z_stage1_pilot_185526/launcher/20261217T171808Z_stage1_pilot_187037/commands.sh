#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# verify_gate | 2026-12-17T17:18:09Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage1.py --config <REPO>/runs/spatial/suites/20261217T171808Z_stage1_pilot_187037/spatial_stage1.yaml --verify-gate <REPO>/results/spatial/stage1/20261217T170558Z_stage1_smoke_180132 
# pilot_all_resume | 2026-12-17T17:18:13Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage1.py --config <REPO>/runs/spatial/suites/20261217T171808Z_stage1_pilot_187037/spatial_stage1.yaml --mode pilot --stage all --resume <REPO>/results/spatial/stage1/20261217T171345Z_stage1_pilot_185526 
