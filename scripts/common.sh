# Shared settings of the shell drivers; changes into the repository root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && set -a && . ./.env && set +a

PY=${PYTHON:-python}
# GPUs used for training and evaluation (default: all visible).
NGPU=${NGPU:-$($PY -c "import torch; print(torch.cuda.device_count())")}
# Global batch of the reported runs.
GLOBAL_BATCH=${GLOBAL_BATCH:-8192}
mkdir -p runs/logs

note() { echo "$(date '+%F %T') $*"; }

# train CONFIG STAGE MAX_PER_GPU [train.py arguments]: global batch $GLOBAL_BATCH, per-GPU batch at most
#   MAX_PER_GPU (reported: S 4096, M 2048, L 1024), gradient accumulation for the rest.
train() {
  local config=$1 stage=$2 max_per_gpu=$3
  shift 3
  local per_gpu=$((GLOBAL_BATCH / NGPU))
  [ "$per_gpu" -gt "$max_per_gpu" ] && per_gpu=$max_per_gpu
  local name=${config#configs/outagefield/}
  name=${name%.yaml}
  note "train $name ($stage, $NGPU GPU x $per_gpu, global $GLOBAL_BATCH)"
  $PY -m torch.distributed.run --standalone --nproc-per-node="$NGPU" -m outagefield.train \
    --config "$config" --stage "$stage" --device cuda --batch-size "$per_gpu" --global-batch-size "$GLOBAL_BATCH" \
    "$@" > "runs/logs/${name//\//-}.log" 2>&1
}

# evaluate CONFIG CHECKPOINT OUTPUT SPLITS HOURS [--development]: 4 shards, as for every reported result.
evaluate() {
  note "evaluate $2 -> $3 ($4, $5 h)"
  $PY scripts/evaluate_sharded.py "$@" --shards 4 --workers 1
}

# risk_head BACKBONE MAX_PER_GPU: fit risk/BACKBONE.yaml on the frozen backbone and merge the two.
risk_head() {
  train "configs/outagefield/risk/$1.yaml" adapt "$2"
  $PY scripts/merge_risk_field.py "runs/$1/best.pt" "runs/risk/$1/best.pt" "runs/risk/$1/merged.pt"
}
