#!/usr/bin/env bash
# Reproduce the paper's KeypointNet table: 16 categories, three 100-model subsets each
# (all 38 Cap / 90 Helmet models), 44 runs in total.
#
#   bash scripts/reproduce_keypointnet.sh /path/to/KeypointNet [runs_dir] [gpu ids, e.g. "0 1 2 3"]
#
# Every run is split into one shard per GPU; all stages are resumable, so the script can be
# re-launched after an interruption. Registration dominates the cost (~10 s per pair on one
# GPU, ~3.5K retained pairs per 100-model subset).
set -euo pipefail
KPN_ROOT=${1:?usage: reproduce_keypointnet.sh /path/to/KeypointNet [runs_dir] [gpus]}
RUNS=${2:-runs/keypointnet}
GPUS=(${3:-0})
HERE=$(cd "$(dirname "$0")/.." && pwd)
SPLITS=$HERE/data/keypointnet_splits

RUN_LIST=()
for c in airplane bathtub bed bottle car chair guitar knife laptop motorcycle mug skateboard table vessel; do
  for s in 42 52 89; do RUN_LIST+=("$c ${c}_${s}"); done
done
RUN_LIST+=("cap cap_all" "helmet helmet_all")

for run in "${RUN_LIST[@]}"; do
  set -- $run; cat=$1; split=$2; work=$RUNS/$split
  [ -f "$work/results.json" ] && { echo "[$split] done"; continue; }
  echo "[$split] features + correspondences on ${#GPUS[@]} GPU(s)"
  pids=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python "$HERE/scripts/eval_keypointnet.py" --keypointnet_root "$KPN_ROOT" \
      --category "$cat" --split "$SPLITS/$split.txt" --work_dir "$work" \
      --stage features --num_shards "${#GPUS[@]}" --shard_id "$i" & pids+=($!)
  done
  wait "${pids[@]}"; pids=()
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} python "$HERE/scripts/eval_keypointnet.py" --keypointnet_root "$KPN_ROOT" \
      --category "$cat" --split "$SPLITS/$split.txt" --work_dir "$work" \
      --stage correspondences --num_shards "${#GPUS[@]}" --shard_id "$i" & pids+=($!)
  done
  wait "${pids[@]}"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python "$HERE/scripts/eval_keypointnet.py" --keypointnet_root "$KPN_ROOT" \
    --category "$cat" --split "$SPLITS/$split.txt" --work_dir "$work" --stage evaluate
done
python "$HERE/scripts/keypointnet_table.py" --runs_dir "$RUNS" --out "$RUNS/keypointnet_table.md"
