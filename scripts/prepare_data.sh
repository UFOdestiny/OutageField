#!/bin/bash
# Data preparation (CPU; several days for the weather archives).
# Usage: bash scripts/prepare_data.sh [STEP ...]
#
#   sources     public sources of configs/sources.json (place the two "manual" entries by hand first)
#   panel       county registry and the county x 15-minute outage panel (2014-2025)
#   manifests   quality masks, storm catalogue, forecast windows, pretraining pool, normalizer
#   weather     issued weather (GEFSv12 reforecast, operational GEFS, GFS), two- and ten-weather-year stores
#   variants    ten-weather-year adaptation manifests and their 10/30/60% label budgets
#   warnings    county NWS warnings packed per origin day
#
# Without arguments all steps run in this order.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

step_sources() {
  $PY scripts/download_sources.py
}

step_panel() {
  $PY scripts/build_county_registry.py
  $PY -m outagefield prepare --config configs/data.yaml
}

step_manifests() {
  for phase in quality events tropical outages manifests; do
    $PY -m outagefield.data.dataset --config configs/data.yaml --phase $phase
  done
  $PY scripts/build_transfer_splits.py
  $PY -m outagefield.data.dataset --config configs/data.yaml --phase normalizer
}

step_weather() {
  local workers=${WEATHER_WORKERS:-8}
  $PY scripts/prepare_gefs_reforecast.py --start-date 2013-12-31 --end-date 2019-12-31 --workers "$workers"
  $PY scripts/prepare_gefs_operational.py --start-date 2020-01-01 --end-date 2021-02-26 --workers "$workers"
  $PY scripts/prepare_gfs_forecasts.py --start-date 2021-02-27 --end-date 2025-12-30 --workers "$workers"
  # Two (from 2022) and ten (from 2014) weather years.
  $PY scripts/pack_gfs_forecasts.py --start-date 2021-12-17 --end-date 2025-12-30 --output packed
  $PY scripts/pack_gfs_forecasts.py --start-date 2013-12-31 --end-date 2025-12-30 --output packed-wall \
    --source datasets/processed/gefs-reforecast-county:2013-12-31:2019-12-31 \
    --source datasets/processed/gefs-operational-county:2020-01-01:2021-02-26
  $PY scripts/audit_gfs_forecasts.py --packed-dir datasets/processed/gfs-county-forecasts/packed
}

step_variants() {
  $PY scripts/extend_adaptation_manifests.py 2014-01-15 datasets/manifests/foundation-v2-wall
  $PY scripts/build_label_budgets.py --manifest-dir datasets/manifests/foundation-v2-wall
}

step_warnings() {
  $PY scripts/build_warning_catalog.py
  $PY scripts/pack_warnings.py
}

steps=${*:-sources panel manifests weather variants warnings}
for step in $steps; do
  declare -F "step_$step" > /dev/null || { echo "Unknown step: $step" >&2; exit 1; }
  note "step $step"
  "step_$step"
done
