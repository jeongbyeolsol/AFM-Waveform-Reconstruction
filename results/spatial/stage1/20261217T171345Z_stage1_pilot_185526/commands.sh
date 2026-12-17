#!/usr/bin/env bash
# commands of this run (repository root)
python experiments/spatial_stage1.py --config <REPO>/runs/spatial/suites/20261217T171345Z_stage1_pilot_185526/spatial_stage1.yaml --mode pilot --run-id 20261217T171345Z_stage1_pilot_185526 --stage prepare
python experiments/spatial_stage1.py --config <REPO>/runs/spatial/suites/20261217T171808Z_stage1_pilot_187037/spatial_stage1.yaml --mode pilot --stage all --resume <REPO>/results/spatial/stage1/20261217T171345Z_stage1_pilot_185526
