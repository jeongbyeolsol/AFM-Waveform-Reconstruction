#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# pilot_prepare | 2026-12-17T19:53:50Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage2.py --config <REPO>/runs/spatial/suites/20261217T195350Z_stage2_pilot_250636/spatial_stage2.yaml --mode pilot --run-id 20261217T195350Z_stage2_pilot_250636 --stage prepare 
