#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# pilot_prepare | 2026-12-17T17:13:45Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage1.py --config <REPO>/runs/spatial/suites/20261217T171345Z_stage1_pilot_185526/spatial_stage1.yaml --mode pilot --run-id 20261217T171345Z_stage1_pilot_185526 --stage prepare 
