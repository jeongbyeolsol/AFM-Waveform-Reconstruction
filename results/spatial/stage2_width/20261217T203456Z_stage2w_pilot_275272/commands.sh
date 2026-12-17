#!/usr/bin/env bash
# commands of this run (repository root)
python experiments/spatial_stage2_width.py --config <REPO>/runs/spatial/suites/20261217T203456Z_stage2w_pilot_275272/spatial_stage2_width.yaml --mode pilot --run-id 20261217T203456Z_stage2w_pilot_275272 --stage prepare
python experiments/spatial_stage2_width.py --config <REPO>/runs/spatial/suites/20261217T203859Z_stage2w_pilot_277060/spatial_stage2_width.yaml --mode pilot --resume <REPO>/results/spatial/stage2_width/20261217T203456Z_stage2w_pilot_275272
