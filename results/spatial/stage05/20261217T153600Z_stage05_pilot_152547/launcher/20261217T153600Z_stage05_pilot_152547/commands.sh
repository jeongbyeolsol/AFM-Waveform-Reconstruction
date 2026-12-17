#!/usr/bin/env bash
# Run from the repository root (source: source_snapshot.tar.gz / git_commit).
set -Eeuo pipefail
# test_spatial_stage05 | 2026-12-17T15:36:00Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage05.py 
# test_spatial_stage0 | 2026-12-17T15:38:20Z
conda run --no-capture-output -n microscopy python tests/test_spatial_stage0.py 
# test_progressive | 2026-12-17T15:38:50Z
conda run --no-capture-output -n microscopy python tests/test_progressive.py 
# test_progressive_v02 | 2026-12-17T15:38:55Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v02.py 
# test_progressive_v03 | 2026-12-17T15:39:02Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v03.py 
# test_progressive_v04 | 2026-12-17T15:39:07Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v04.py 
# test_progressive_v041 | 2026-12-17T15:39:13Z
conda run --no-capture-output -n microscopy python tests/test_progressive_v041.py 
# smoke_gate | 2026-12-17T15:39:55Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage05.py --config <REPO>/runs/spatial/suites/20261217T153600Z_stage05_pilot_152547/spatial_stage05.yaml --mode smoke --run-id 20261217T153600Z_stage05_pilot_152547_smokegate 
# pilot_all | 2026-12-17T15:41:15Z
conda run --no-capture-output -n microscopy python experiments/spatial_stage05.py --config <REPO>/runs/spatial/suites/20261217T153600Z_stage05_pilot_152547/spatial_stage05.yaml --mode pilot --run-id 20261217T153600Z_stage05_pilot_152547 --stage all 
