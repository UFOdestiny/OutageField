#!/bin/bash
# OutageField experiments, one stage per group of paper results.
# Usage: bash scripts/run_experiments.sh STAGE [...]
# Needs the data of scripts/prepare_data.sh. Stages read earlier outputs; run them in this order.
#
#   pretrain       S backbone pretraining                                  -> runs/pretrain-S
#   final          OutageField and its no-first-passage variant (Tables 1-2, 5, Figure 3b)
#   selection      first-passage candidates and the selection rule (Appendix B.3)
#   seeds          seeds 43 and 44 (Appendix C.3)                          -> runs/seeds/*
#   ablations      no anchor, no pretraining, no issued forecasts (Table 2, Figure 3a, Table 12)
#   pretrain_data  pretraining on 25% and 50% of counties (Appendix D.3)   -> runs/pretrain-data/*
#   attribution    retrained attribution (Section 6)                       -> runs/attribution/*
#   exposure       OutageField at the Chronos-2 control's exposure (Appendix C.1)
#   base           OutageField-base and its recalibrated risk head (Tables 8-11, Appendices B.3, D.5)
#   scale          weather years and model size (Appendix D.3)
#   budgets        10/30/60% label budgets (Appendix D.3, Figure 6)
#   structure      risk-head structures on frozen S-2y (Appendix C.4)
#   controls       head-level controls on frozen S and M (Appendix D.5)
#   supervision    window-supervision control (Appendix D.6, Table 14)     -> runs/supervision/*
#   backtest       2023 temporal backtest (Appendix D.8, Table 16)         -> runs/backtest/*
#   local          local adaptation to FL, MI, NY, WA (Appendix D.4, Table 13)
#
# Pretraining and S-2y stop at a wall-clock budget, so their update counts depend on the hardware.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

C=configs/outagefield
TESTS=test,geo_test
# Window events from the first-passage head.
PASSAGE=configs/eval/10y-passage.yaml

# fit_and_test NAME: adapt and score on the 2025 tests.
fit_and_test() {
  train $C/$1.yaml adapt 4096
  evaluate $PASSAGE runs/$1/best.pt runs/$1/test $TESTS 48,168
}

# risk_cells NAME SPLIT...: risk of all lead-threshold cells.
risk_cells() {
  local name=$1 split
  shift
  for split in "$@"; do
    $PY scripts/evaluate_risk_field.py runs/$name/best.pt $split runs/$name/risk/$split --save-probabilities --workers 1
  done
}

stage_pretrain() {
  train $C/pretrain-S.yaml pretrain 4096
}

stage_final() {
  train $C/final-nofp.yaml adapt 4096
  evaluate configs/eval/10y.yaml runs/final-nofp/best.pt runs/final-nofp/test $TESTS 48,168
  fit_and_test final
  risk_cells final validation test geo_test
}

stage_selection() {
  # Full 2024 development set (no --development subset).
  evaluate configs/eval/10y.yaml runs/final-nofp/best.pt runs/final-nofp/val-full validation 48,168
  for c in fp-w0.5 fp-w1 fp-w2; do
    train $C/selection/$c.yaml adapt 4096
    evaluate $PASSAGE runs/selection/$c/best.pt runs/selection/$c/val-full validation 48,168
  done
  evaluate $PASSAGE runs/final/best.pt runs/final/val-full validation 48,168
  $PY scripts/select_by_development.py runs/final-nofp/val-full \
    $(for c in fp-w0.5 fp-w1 fp-w2; do echo runs/selection/$c/val-full; done) runs/final/val-full
}

stage_seeds() {
  for s in 43 44; do
    fit_and_test seeds/final-s$s
    train $C/seeds/final-nofp-s$s.yaml adapt 4096
    evaluate configs/eval/10y.yaml runs/seeds/final-nofp-s$s/best.pt runs/seeds/final-nofp-s$s/test $TESTS 48,168
  done
}

stage_ablations() {
  train $C/ablation/pretrain-S-noanchor.yaml pretrain 4096
  for a in final-noanchor final-scratch final-noissued; do fit_and_test ablation/$a; done
}

stage_pretrain_data() {
  for pct in 25 50; do
    train $C/pretrain-data/pretrain-S-${pct}pct.yaml pretrain 4096
    fit_and_test pretrain-data/final-${pct}pct
  done
}

stage_attribution() {
  for f in wind thermo precipwinter gust temperature; do fit_and_test attribution/drop-$f; done
  for f in wind thermo precipwinter; do for s in 43 44; do fit_and_test attribution/drop-$f-s$s; done; done
}

stage_exposure() {
  # 3,993 updates of 256 windows on one GPU.
  GLOBAL_BATCH=256 NGPU=1 train $C/exposure/final-1m.yaml adapt 256
  evaluate $PASSAGE runs/exposure/final-1m/best.pt runs/exposure/final-1m/test $TESTS 48,168
}

stage_base() {
  train $C/S-2y.yaml adapt 4096
  evaluate configs/eval/2y.yaml runs/S-2y/best.pt runs/S-2y/test $TESTS 48,168
  train $C/S-10y-warn.yaml adapt 4096
  evaluate configs/eval/10y.yaml runs/S-10y-warn/best.pt runs/S-10y-warn/test $TESTS 48,168
  risk_head S-10y-warn 4096
  for split in validation test geo_test; do
    $PY scripts/evaluate_risk_field.py runs/risk/S-10y-warn/merged.pt $split runs/risk/S-10y-warn/risk/$split \
      --save-probabilities --workers 1
  done
  # Per-cell Platt maps on 2024 data, then order restoration.
  $PY scripts/recalibrate_risk_field.py runs/risk/S-10y-warn/risk runs/risk/S-10y-warn/risk-recalibrated
}

stage_scale() {
  train $C/pretrain-M.yaml pretrain 2048
  train $C/pretrain-L.yaml pretrain 1024
  for m in S-10y M-10y M-10y-warn L-10y; do
    case $m in M-*) max=2048 ;; L-*) max=1024 ;; *) max=4096 ;; esac
    train $C/$m.yaml adapt $max
    evaluate configs/eval/10y.yaml runs/$m/best.pt runs/$m/val-full validation 48,168
    evaluate configs/eval/10y.yaml runs/$m/best.pt runs/$m/test $TESTS 48,168
  done
  evaluate configs/eval/2y.yaml runs/S-2y/best.pt runs/S-2y/val-full validation 48,168
}

stage_budgets() {
  for pct in 10 30 60; do
    train $C/budget/S-10y-warn-${pct}pct.yaml adapt 4096
    evaluate configs/eval/10y.yaml runs/budget/S-10y-warn-${pct}pct/best.pt runs/budget/S-10y-warn-${pct}pct/test \
      $TESTS 48,168
  done
}

stage_structure() {
  for s in lattice cumsum independent; do
    train $C/risk/S-2y-$s.yaml adapt 4096
    $PY scripts/merge_risk_field.py runs/S-2y/best.pt runs/risk/S-2y-$s/best.pt runs/risk/S-2y-$s/merged.pt
    for split in validation test geo_test; do
      $PY scripts/evaluate_risk_field.py runs/risk/S-2y-$s/merged.pt $split runs/risk/S-2y-$s/risk/$split \
        --save-probabilities --workers 1
    done
  done
}

stage_controls() {
  # Needs stages base (S risk head) and scale (M backbone).
  risk_head M-10y-warn 2048
  for split in validation test geo_test; do
    $PY scripts/evaluate_risk_field.py runs/risk/M-10y-warn/merged.pt $split runs/risk/M-10y-warn/risk/$split \
      --save-probabilities --workers 1
  done
  train $C/control/marginal-S-10y-warn.yaml adapt 4096
  train $C/control/marginal-M-10y-warn.yaml adapt 4096
  train $C/control/trajectory-S-10y-warn.yaml adapt 2048
}

stage_local() {
  # Global batch 128, 300 updates; last.pt is evaluated.
  for kind in full head; do for state in FL MI NY WA; do for days in 7 30 90; do
    name=local/$kind-$state-${days}d
    GLOBAL_BATCH=128 train $C/$name.yaml adapt 32
    evaluate configs/eval/2y.yaml runs/$name/last.pt runs/$name/geo-test geo_test 48,168
  done; done; done
}

stage_supervision() {
  for w in 2 4 8; do
    fit_and_test supervision/window-w$w
    evaluate $PASSAGE runs/supervision/window-w$w/best.pt runs/supervision/window-w$w/val-full validation 48,168
    risk_cells supervision/window-w$w test geo_test
  done
  # Selection rule (Appendix B.3), OutageField first.
  $PY scripts/select_by_development.py runs/final-nofp/val-full runs/final/val-full \
    $(for w in 2 4 8; do echo runs/supervision/window-w$w/val-full; done)
  for s in 43 44; do
    fit_and_test supervision/window-w4-s$s
    risk_cells supervision/window-w4-s$s test geo_test
    risk_cells seeds/final-s$s test geo_test
  done
  # 10% and 30% label subsets for both supervisions.
  for pct in 10 30; do for model in final window-w4; do
    fit_and_test supervision/$model-${pct}pct
    risk_cells supervision/$model-${pct}pct test geo_test
  done; done
}

stage_backtest() {
  [ -f datasets/manifests/backtest-2023/summary.json ] || $PY scripts/build_backtest_manifests.py
  train $C/backtest/final-bt23.yaml adapt 4096
  evaluate configs/eval/bt23-passage.yaml runs/backtest/final-bt23/best.pt runs/backtest/final-bt23/test test 48,168
}

[ $# -gt 0 ] || { sed -n '2,23p' "$0"; exit 1; }
for stage in "$@"; do
  declare -F "stage_$stage" > /dev/null || { echo "Unknown stage: $stage" >&2; exit 1; }
  note "stage $stage"
  "stage_$stage"
done
