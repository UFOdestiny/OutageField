# Data card

OutageField is trained and evaluated only on public sources. This release contains the scripts that rebuild the
processed data (`scripts/prepare_data.sh`); it does not contain the data.

## Sources and terms

| Source | Provider | Terms |
|---|---|---|
| EAGLE-I recorded electricity outages 2014-2025, v4 (doi:10.6084/m9.figshare.24237376.v4) | Oak Ridge National Laboratory, via figshare | CC BY 4.0 (as recorded in the figshare metadata) |
| EAGLE-I NWS VTEC warnings 2015-2024 (doi:10.5281/zenodo.22651795) | Zenodo | see provider terms |
| NWS VTEC archives 2014 and 2025 | Iowa Environmental Mesonet | see provider terms |
| NWS zone-county correlation files (bp18mr25, bp16ap26) | National Weather Service | see provider terms |
| GEFSv12 reforecast; operational GEFS; GFS | NOAA, via the AWS Open Data buckets `noaa-gefs-retrospective`, `noaa-gefs-pds`, `noaa-gfs-bdp-pds` | see provider terms |
| Storm Events database (details files) | NOAA NCEI | see provider terms |
| IBTrACS v04r01 (NA, EP) | NOAA NCEI | see provider terms |
| County gazetteer files (2014, 2018, 2022, 2025) | U.S. Census Bureau | see provider terms |

Exact URLs, file versions and byte sizes are in `configs/sources.json`. Two entries (the Zenodo VTEC table and the
zone-county files) have no stable direct link and must be placed by hand.

## Coverage

- **Units:** 3,259 historical county identities in the EAGLE-I panel (FIPS codes kept separately). The tests cover
  the contiguous states and DC.
- **Time:** 15-minute steps, 2014-2025 (420,768 timestamps). Forecast origins are daily at 00 UTC; target windows
  are 48 hours (192 steps) and 168 hours (672 steps); inputs include 14 days of history.
- **Targets:** customers out per county and step. Unknown and invalid targets are masked. Windows need at least 95%
  valid history and 80% valid targets.
- **Issued weather:** nine fields at the grid point nearest each county centroid (2-m temperature and relative
  humidity, 10-m u/v wind, gust, precipitation rate, snow depth, categorical snow and freezing rain). GEFSv12
  reforecast 2014-2019, operational GEFS control from 2020 to February 2021, GFS afterwards. A 00 UTC origin reads
  the previous day's cycle; leads published after the origin are masked.
- **Warnings:** county-resolved NWS watches, warnings and advisories, used only if issued by the origin.
- **Storm Events and IBTrACS:** used to remove storm events that span split boundaries and to label hazards in the
  discovery analysis; never used as forecast inputs.

## Splits

| Split | Period | Counties |
|---|---|---|
| Pretraining (outage only, no weather) | 2014-2021 | training states |
| Adaptation (with issued weather and warnings) | 2014-2023 | training states |
| Development | 2024 | training states (temporal); Colorado (geographic) |
| Temporal test | 2025 | contiguous states and DC except the held-out states |
| Geographic test | 2025 | Florida, Michigan, New York, Washington |

A 21-day guard separates periods, and storm events that span split boundaries are removed. Counties in held-out
states are never used as neighbors during training. The 2025 temporal test has 855,592 windows at 48 hours and
842,839 at 168 hours; the geographic test has 80,350 and 79,130.

## Known limitations

- Reporting coverage varies across utilities, states and years. EAGLE-I collects counts from utilities' public
  outage maps, so a county's count covers only the utilities reported for it (state coverage rates are in
  `coverage_history.csv`).
- Records before 2022 lack explicit zeros. Missing rows between a county-year's first and last valid records are
  reconstructed as zeros, so earlier years are partly reconstructed. Historical inputs are filled only from already
  available observations.
- Static customer-scale estimates come from reference years and are features, not exact time-varying customer totals.
- The issued-weather source changes over the training years, with different grid spacing, precipitation averaging
  and available variables; the reforecast lacks snow depth and categorical precipitation (masked). Weather is
  sampled at one grid point per county, not averaged over its area.
- NOAA republishes Storm Events files; the recorded versions are needed to reproduce the splits exactly. Many outages
  have no Storm Events or IBTrACS record, which reflects catalog coverage, not the absence of weather.
