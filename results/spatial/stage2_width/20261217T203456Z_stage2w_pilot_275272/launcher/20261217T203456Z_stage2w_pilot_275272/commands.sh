#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# pilot_prepare | 2026-12-17T20:34:56Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2_width.py --config <REPO>/runs/spatial/suites/20261217T203456Z_stage2w_pilot_275272/spatial_stage2_width.yaml --mode pilot --run-id 20261217T203456Z_stage2w_pilot_275272 --stage prepare 
