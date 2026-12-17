#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# test_spatial_stage0 | 2026-12-17T14:15:49Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage0.py 
# test_progressive | 2026-12-17T14:16:23Z
conda run --no-capture-output -n microscopy python tests/test_progressive.py 
# test_progressive_v02 | 2026-12-17T14:16:30Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v02.py 
# test_progressive_v03 | 2026-12-17T14:16:36Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v03.py 
# test_progressive_v04 | 2026-12-17T14:16:41Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v04.py 
# test_progressive_v041 | 2026-12-17T14:16:47Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v041.py 
# smoke_gate | 2026-12-17T14:17:33Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage0.py --config <REPO>/runs/spatial/suites/20261217T141549Z_stage0_pilot_126264/spatial.yaml --mode smoke --source nhf --run-id 20261217T141549Z_stage0_pilot_126264_smokegate 
# pilot | 2026-12-17T14:17:59Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage0.py --config <REPO>/runs/spatial/suites/20261217T141549Z_stage0_pilot_126264/spatial.yaml --mode pilot --source nhf --run-id 20261217T141549Z_stage0_pilot_126264 
