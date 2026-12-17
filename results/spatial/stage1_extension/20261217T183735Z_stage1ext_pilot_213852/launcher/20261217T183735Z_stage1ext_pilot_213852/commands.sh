#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# test_spatial_stage1_extension | 2026-12-17T18:37:35Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage1_extension.py 
# test_spatial_stage1 | 2026-12-17T18:40:17Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage1.py 
# test_spatial_stage05 | 2026-12-17T18:41:51Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage05.py 
# test_spatial_stage0 | 2026-12-17T18:44:53Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage0.py 
# test_progressive | 2026-12-17T18:45:32Z
conda run --no-capture-output -n microscopy python tests/test_progressive.py 
# test_progressive_v02 | 2026-12-17T18:45:39Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v02.py 
# test_progressive_v03 | 2026-12-17T18:45:46Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v03.py 
# test_progressive_v04 | 2026-12-17T18:45:54Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v04.py 
# test_progressive_v041 | 2026-12-17T18:46:01Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v041.py 
# verify_gate | 2026-12-17T18:46:51Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage1_extension.py --config <REPO>/runs/spatial/suites/20261217T183735Z_stage1ext_pilot_213852/spatial_stage1_extension.yaml --verify-gate <REPO>/results/spatial/stage1_extension/20261217T181347Z_stage1ext_smoke_204058 
# pilot | 2026-12-17T18:46:58Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage1_extension.py --config <REPO>/runs/spatial/suites/20261217T183735Z_stage1ext_pilot_213852/spatial_stage1_extension.yaml --mode pilot --run-id 20261217T183735Z_stage1ext_pilot_213852 
