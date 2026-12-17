#!/usr/bin/env bash
# commands of this run (repository root)
python experiments/spatial_stage2.py --config <REPO>/runs/spatial/suites/20261217T195350Z_stage2_pilot_250636/spatial_stage2.yaml --mode pilot --run-id 20261217T195350Z_stage2_pilot_250636 --stage prepare
python experiments/spatial_stage2.py --config <REPO>/runs/spatial/suites/20261217T195901Z_stage2_pilot_252722/spatial_stage2.yaml --mode pilot --resume <REPO>/results/spatial/stage2/20261217T195350Z_stage2_pilot_250636
