# OutageField

Code for *OutageField: Learning Transferable Outage Forecasts from Outage Persistence and Event Risk*.

Preparing for power outages needs two county-level forecasts: how many customers will stay without power during an
ongoing outage, and whether a large outage will start within a planning window. Ongoing outages persist, whereas new
outages are brief and their onset is spread over days, so per-step forecasts summarize window risk with opposite
biases. The first-passage hazard, the chance that a threshold is first crossed at each step, determines the risk at
every lead without either bias. OutageField is a county-level forecaster with two heads on a shared encoder: one
predicts count quantiles as offsets from the current count, the other predicts first-passage hazards for nested
thresholds, using only weather forecasts and NWS warnings issued before each forecast origin.

![OutageField overview](assets/overview.png)

## Method

- **Shared regional encoder (Section 4.1).** A Transformer reads a context token (current count, history statistics,
  static attributes, horizon, NWS warnings in force), 4-hour patches of 14 days of local history, one token for each
  of the 32 nearest counties (pre-origin counts only; held-out states are never neighbours in training), and 4-hour
  patches of issued weather, warning coverage and calendar variables.
- **Count-anchored quantile head (Section 4.2).** For every quarter hour the head predicts a shift of the median from
  log(1 + y0) and positive gaps between the nine quantiles 0.1, ..., 0.9, so an ongoing outage is a reference rather
  than a quantity to relearn, and quantiles never cross.
- **First-passage head (Section 4.3).** Each future token, with the pooled context, emits nonnegative hazard
  increments for the 16 steps it covers and a ladder of 7 thresholds (10 to 5,000 customers). Summing them over
  earlier steps and higher thresholds gives the cumulative hazard, so the risk 1 - exp(-Lambda) of every threshold at
  every lead increases with lead and decreases with threshold by construction. The head is trained jointly with the
  encoder by the censored first-passage likelihood.
- **Training (Section 4.4).** Historical pretraining on 2014-2021 outage windows without weather, then adaptation on
  2014-2023 windows with issued weather and warnings: log-count and raw-count pinball losses, the first-passage loss,
  and an auxiliary 800-customer endpoint event loss. The final model is a single 5.8M-parameter S model.

## Contents

Included in this release:

- the `outagefield` package: panel and window construction, issued-weather store, model, training, sharded
  mask-aware evaluation, and the frozen-backbone risk and control heads;
- scripts that download the public sources, build the panel, issued weather and NWS warning features, rebuild the
  frozen splits and verify them field by field against the frozen manifests;
- one config per OutageField run reported in the paper and a driver (`scripts/run_experiments.sh`) that trains and
  evaluates them: the final model, the configuration selection, training seeds, ablations, pretraining data,
  retrained attribution, the exposure-matched model, OutageField-base, weather years and model size, label budgets,
  risk-head structures, head-level controls, the window-supervision control, the 2023 backtest and local adaptation.

Not included in this release:

- the baselines (persistence and anchored empirical quantiles, hurdle and event LightGBM, Chronos-2, TimesFM, TiRex,
  Timestral, T0, Sundial, DeepAR, PatchTST, the graph model) and their configs;
- the analysis scripts that turn evaluation outputs into the paper's tables and figures (block-bootstrap
  significance, storm days and warnings, comparisons with NWS warnings and SPC outlooks, decision value, the
  discovery analyses of Section 6, the head-level control analyses of Appendix D.5, onset-timing scores of the
  window-supervision control, social vulnerability, case studies);
- the raw and processed data, trained checkpoints and evaluation outputs, and the paper sources.

## Installation

Python 3.11 or newer. The reported runs used PyTorch 2.13 with CUDA 13.0 on NVIDIA H200 and B200 GPUs.

```bash
git clone https://github.com/UFOdestiny/OutageField.git
cd OutageField
python -m venv .venv && . .venv/bin/activate
pip install -e ".[data]"    # [data]: GRIB decoding (eccodes) and the IEM warning shapefiles (pyogrio)
```

## Configuration

Run settings live in `configs/` (YAML with `extends:` inheritance):

| File | Content |
|---|---|
| `configs/data.yaml` | Panel, forecast windows and the frozen splits; must match the `summary.json` of the built manifests |
| `configs/weather.yaml` | Issued weather fields and their fixed physical scaling |
| `configs/outagefield/base.yaml`, `adapt.yaml` | Encoder and heads, pretraining defaults and the weather-adaptation recipe |
| `configs/outagefield/**/*.yaml` | One file per run (table below); `output_dir` is `runs/<run key>` |
| `configs/eval/2y.yaml`, `10y.yaml` | Evaluation of models adapted on two and ten weather years (64 copula paths) |
| `configs/eval/10y-passage.yaml` | As `10y.yaml`, with the window event probability taken from the first-passage head |
| `configs/eval/bt23.yaml`, `bt23-passage.yaml` | As `10y.yaml` and `10y-passage.yaml`, on the 2023 backtest manifests |
| `configs/sources.json` | Public raw sources with their URLs and byte sizes |

Adaptation runs start from `training.init_checkpoint` (`null` trains from random initialization; `--init-checkpoint`
overrides it). The shell drivers read optional settings from `.env` (copy [`.env.example`](.env.example)); the
`outagefield` package also exports `.env` entries on import without overriding variables that are already set.

| Variable | Default | Content |
|---|---|---|
| `PYTHON` | `python` | Interpreter with `outagefield` installed |
| `NGPU` | all visible GPUs | GPUs for training and evaluation |
| `GLOBAL_BATCH` | `8192` | Global batch; per-GPU batch and gradient accumulation follow from it |
| `WEATHER_WORKERS` | `8` | Parallel downloads of the weather archives |

## Data and models

All inputs are public; [DATA.md](DATA.md) lists the sources, their terms, coverage and known limitations.

| Source | Role |
|---|---|
| EAGLE-I v4 county outage records, 2014-2025 (figshare) | Targets and outage history (quarter-hour panel of 3,259 county identities) |
| GEFSv12 reforecast (2014-2019), operational GEFS control (2020 to February 2021), GFS (from February 2021) | Issued weather: nine county fields per forecast hour, from a cycle issued before the origin |
| NWS VTEC watches, warnings and advisories (EAGLE-I VTEC table, IEM archives) | Warnings in force at the origin and issued for the window |
| NOAA Storm Events, IBTrACS | Removal of storm events that span split boundaries (never forecast inputs) |
| Census county gazetteers | County coordinates and geography vintages |

| Model | Role in the paper |
|---|---|
| OutageField (`final`) | The reported model: S backbone, ten weather years, warnings, first-passage head |
| OutageField without first-passage supervision (`final-nofp`) | Ablation and reference of the configuration selection |
| OutageField-base (`S-10y-warn`, `S-2y`) | Base recipe (historical replay, no first-passage loss): full baseline tables, label budgets, head-level controls, local adaptation |
| Pretrained S, M, L backbones (`pretrain-S`, `-M`, `-L`) | Initialization of every adapted model; M and L for model size |

Data preparation runs on CPU (several days for the weather archives):

```bash
bash scripts/prepare_data.sh            # all steps; or a subset: sources panel manifests weather variants warnings
python scripts/verify_manifests.py runs/verify-2y             # rebuild the splits and compare them field by field
python scripts/verify_manifests.py runs/verify-10y --adaptation-start 2014-01-15 \
  --frozen datasets/manifests/foundation-v2-wall
```

The splits are fixed by `configs/data.yaml`: daily 00 UTC origins; 2014-2021 for pretraining, adaptation windows up to
2023, 2024 for development and 2025 for testing, separated by a 21-day guard; Florida, Michigan, New York and
Washington form the geographic test, Colorado the geographic development set, and the other contiguous states and DC
the temporal test. Windows need 95% valid history and 80% valid targets. The NWS zone-county correlation files and the
EAGLE-I VTEC table have no stable direct link and are listed under `manual` in `configs/sources.json`; NOAA
republishes Storm Events files, so the recorded file versions are needed to reproduce the splits exactly.

## Running the pipeline

```bash
bash scripts/run_experiments.sh pretrain final selection
```

trains and evaluates the paper's main model:

1. `pretrain`: historical pretraining of the S backbone (`python -m outagefield.train --stage pretrain`);
2. `final`: OutageField and its variant without first-passage supervision, their 2025 temporal and geographic tests
   (Tables 1-2), and the first-passage risk of all 21 lead-threshold cells on 2024 and 2025 data
   (`scripts/evaluate_risk_field.py`; Figure 3b, Table 5);
3. `selection`: the selection candidates on the full 2024 temporal development set and the selection rule of
   Appendix B.3 (`scripts/select_by_development.py`: candidates within 0.5% WQL and log-WQL of the first candidate,
   largest mean zero-outage-origin AP gain over the model without first-passage loss at 48 and 168 hours).

Further stages reproduce the remaining experiments: `seeds` (Appendix C.3), `ablations` (Table 2), `pretrain_data`
(Appendix D.3), `attribution` (Section 6), `exposure` (Appendix C.1), `base` (OutageField-base and its risk head with
Platt recalibration and order restoration), `scale` (weather years and model size), `budgets` (Figure 6),
`structure` (Appendix C.4), `controls` (Appendix D.5), `supervision` (Appendix D.6), `backtest` (Appendix D.8,
after `scripts/build_backtest_manifests.py`, which the stage runs if needed) and `local` (Table 13). All runs use seed
42 except the seed replicates. Every stage is a sequence of the commands below, which can also be run on their own:

```bash
# Training (here 2 GPUs; the global batch of 8,192 is kept with gradient accumulation if needed)
python -m torch.distributed.run --standalone --nproc-per-node=2 -m outagefield.train \
  --config configs/outagefield/final.yaml --stage adapt --device cuda --batch-size 4096 --global-batch-size 8192
# Sharded evaluation (4 shards round-robin over the visible GPUs); writes <output>/h<H>/<split>/metrics.json
python scripts/evaluate_sharded.py configs/eval/10y-passage.yaml runs/final/best.pt runs/final/test \
  test,geo_test 48,168
# All lead-threshold cells of the first-passage risk (AP, Brier, reliability, first-exceedance intervals)
python scripts/evaluate_risk_field.py runs/final/best.pt test runs/final/risk/test --save-probabilities
```

`metrics.json` reports WQL, log-WQL, median MAE, RMSE (average of the nine quantiles) and, for windows that start
with zero customers out (`window_event.quiet`), AP and Brier score of the 800-customer window event.

Pretraining and `S-2y` stop at a wall-clock budget (`training.max_seconds`) and fix the cosine length from the update
rate measured after 300 updates, so their update counts depend on the hardware (29,652 S pretraining updates on
4 x H200); the other runs stop at `training.max_updates` (15,658 for OutageField, about 1.1 hours on 2 x B200). A run
resumes with `--resume runs/<run key>/last.pt` on the world size it started with.

## Variants

| Run key | Meaning |
|---|---|
| `pretrain-S`, `pretrain-M`, `pretrain-L` | Historical pretraining (S, M 33.5M and L 103M parameters) |
| `final` | **OutageField**: S, ten weather years (2014-2023), warnings, first-passage head on the 7-threshold ladder with loss weight 1 |
| `final-nofp` | OutageField without first-passage supervision (endpoint event head) |
| `selection/fp-w{0.5,1,2}` | Selection candidates: first-passage head on thresholds 100/800/5,000 with loss weight 0.5, 1 or 2 |
| `seeds/final-s{43,44}`, `seeds/final-nofp-s{43,44}` | Training seeds 43 and 44 |
| `ablation/final-noanchor` | No count anchor (initialized from `ablation/pretrain-S-noanchor`) |
| `ablation/final-scratch` | No historical pretraining |
| `ablation/final-noissued` | No issued weather or warnings in training and testing |
| `pretrain-data/pretrain-S-{25,50}pct`, `pretrain-data/final-{25,50}pct` | Pretraining on nested 25% and 50% of the county histories, then the OutageField recipe |
| `attribution/drop-{wind,thermo,precipwinter,gust,temperature}` | Retrained without the wind family, temperature and humidity, the precipitation and winter family, gusts, or temperature (`-s43`, `-s44`: seed replicates of the three families) |
| `exposure/final-1m` | OutageField recipe with 3,993 updates of 256 windows on one GPU |
| `S-10y-warn` | **OutageField-base**: ten weather years, warnings, historical replay, no first-passage loss |
| `S-2y` | OutageField-base with two weather years (2022-2023), no warnings; initialization of `local/*` |
| `S-10y`, `M-10y`, `M-10y-warn`, `L-10y` | Weather years and model size |
| `budget/S-10y-warn-{10,30,60}pct` | Nested label budgets of the ten-year adaptation pool |
| `risk/S-10y-warn`, `risk/M-10y-warn` | Risk head (21 cells, nested cumulative hazard) on the frozen backbone |
| `risk/S-2y-{cumsum,independent,lattice}` | Risk-head structures on the frozen `S-2y`: nested, unconstrained, max-predecessor |
| `control/marginal-{S,M}-10y-warn` | Dense per-step marginal head on the frozen backbone |
| `control/trajectory-S-10y-warn` | Trajectory generator trained with the energy score on the frozen backbone |
| `supervision/window-w{2,4,8}` | First-passage head of `final` trained with per-cell window losses instead of the censored likelihood, loss weight 2, 4 or 8 |
| `supervision/window-w4-s{43,44}`, `supervision/{final,window-w4}-{10,30}pct` | Seed replicates of `window-w4`; both supervisions on the nested 10% and 30% label subsets |
| `backtest/final-bt23` | The `final` recipe adapted through June 2022, selected on July-December 2022 and tested on 2023 |
| `local/{full,head}-{FL,MI,NY,WA}-{7,30,90}d` | Local adaptation of `S-2y`: all parameters or heads only |

## Repository layout

```text
src/outagefield/       OutageField package
  model.py             encoder, anchored quantile head, first-passage head, endpoint event head, frozen-backbone
                       risk and control heads
  risk_field.py        nested cumulative-hazard structures and loss of the frozen-backbone risk head
  neighbourhood.py     neighbouring-county histories (pre-origin only)
  train.py             pretraining, weather adaptation and frozen-backbone head fitting
  evaluate.py, merge.py, scoring.py, metrics.py   sharded, mask-aware evaluation
  data/                panel, manifests and datasets, issued-weather store, GPU input cache, downloads
scripts/
  prepare_data.sh, run_experiments.sh, common.sh   shell drivers
  download_sources.py, build_county_registry.py, build_transfer_splits.py, extend_adaptation_manifests.py,
  build_label_budgets.py, build_backtest_manifests.py, verify_manifests.py        outage data and splits
  prepare_gefs_reforecast.py, prepare_gefs_operational.py, prepare_gfs_forecasts.py,
  pack_gfs_forecasts.py, audit_gfs_forecasts.py                                   issued weather
  build_warning_catalog.py, pack_warnings.py                                      NWS warnings
  evaluate_sharded.py, evaluate_risk_field.py, merge_risk_field.py,
  recalibrate_risk_field.py, select_by_development.py                             evaluation and selection
configs/               data, weather, OutageField runs and evaluation settings
assets/                overview figure
```

## License

Code is released under the [MIT license](LICENSE). EAGLE-I, NOAA, NWS and Census data keep their upstream terms
([DATA.md](DATA.md)).
