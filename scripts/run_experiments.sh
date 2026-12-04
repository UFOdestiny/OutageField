#!/bin/bash
# OutageField experiments, one stage per group of paper results. Usage: bash scripts/run_experiments.sh STAGE [...]
#
# Prerequisites: the panel, frozen manifests, packed weather stores and packed NWS warnings from
# scripts/prepare_data.sh (the label-budget stage also needs scripts/build_label_budgets.py); GPUs visible to
# PyTorch (NGPU defaults to all; the reported runs used 4 x H200 for pretraining and 2 x B200 otherwise, with a
# global batch of 8,192). Stages read the outputs of earlier stages; run them in the order below.
#
#   pretrain    historical pretraining of the S backbone                            -> runs/pretrain-S
#   final       OutageField and OutageField without first-passage supervision: 2025 tests (Tables 1-2) and the
#               first-passage risk of all lead-threshold cells (Figure 3b, Table 5)  -> runs/final, runs/final-nofp
#   selection   first-passage candidates on the full 2024 development set and the selection rule (Appendix B.3)
#   seeds       training seeds 43 and 44 of both models (Appendix C.3)              -> runs/seeds/*
#   ablations   no count anchor, no historical pretraining, no issued forecasts (Table 2, Figure 3a, Table 11)
#   pretrain_data  pretraining on 25% and 50% of the county histories (Appendix D.3)  -> runs/pretrain-data/*
#   attribution retrained attribution without issued variable families (Section 6)  -> runs/attribution/*
#   exposure    the OutageField recipe at the training exposure of the Chronos-2 control (Appendix C.1)
#   base        OutageField-base with two and ten weather years (Tables 7-10) and its risk head with Platt
#               recalibration and order restoration (Appendices B.3, D.5)           -> runs/S-2y, runs/S-10y-warn
#   scale       weather years and model size: S-10y, M and L backbones (Appendix D.3)
#   budgets     label budgets of 10/30/60% on OutageField-base (Appendix D.3, Figure 6)
#   structure   nested and independent risk heads on the frozen S-2y backbone (Appendix C.4)
#   controls    risk, dense-marginal and trajectory-generator heads on the frozen S and M backbones (Appendix D.5)
#   local       local adaptation to FL, MI, NY and WA with 7/30/90 days of 2024 origins (Appendix D.4, Table 12)
#
# Training stops at each config's update or wall-clock budget; pretraining and S-2y use wall-clock budgets
# (training.max_seconds), so their update counts depend on the hardware (see README).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

C=configs/outagefield
TESTS=test,geo_test
# Window events of first-passage models come from the first-passage head (configs/eval/10y-passage.yaml).
PASSAGE=configs/eval/10y-passage.yaml

# fit_and_test CONFIG_NAME: adapt a first-passage model and score it on the 2025 tests.
fit_and_test() {
  train $C/$1.yaml adapt 4096
  evaluate $PASSAGE runs/$1/best.pt runs/$1/test $TESTS 48,168
}

stage_pretrain() {
  train $C/pretrain-S.yaml pretrain 4096
}

stage_final() {
  train $C/final-nofp.yaml adapt 4096
  evaluate configs/eval/10y.yaml runs/final-nofp/best.pt runs/final-nofp/test $TESTS 48,168
  fit_and_test final
  for split in validation test geo_test; do
    $PY scripts/evaluate_risk_field.py runs/final/best.pt $split runs/final/risk/$split --save-probabilities --workers 1
  done
}

stage_selection() {
  # Full 2024 temporal development set (no --development: every validation window, not the 32,768-window subset).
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
  # 3,993 updates of 256 windows on one GPU (the config's batch); the global batch is set to match.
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
  # Platt maps per lead and threshold fitted on the full 2024 temporal development set, then order restoration.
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
  # The S risk head is fitted in stage base; the M backbone comes from stage scale.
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
  # Global batch 128 (32 per GPU on 4 GPUs), 300 updates; the final weights (last.pt) are evaluated.
  for kind in full head; do for state in FL MI NY WA; do for days in 7 30 90; do
    name=local/$kind-$state-${days}d
    GLOBAL_BATCH=128 train $C/$name.yaml adapt 32
    evaluate configs/eval/2y.yaml runs/$name/last.pt runs/$name/geo-test geo_test 48,168
  done; done; done
}

[ $# -gt 0 ] || { sed -n '2,28p' "$0"; exit 1; }
for stage in "$@"; do
  declare -F "stage_$stage" > /dev/null || { echo "Unknown stage: $stage" >&2; exit 1; }
  note "stage $stage"
  "stage_$stage"
done
