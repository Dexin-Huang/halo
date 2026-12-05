#!/usr/bin/env bash
# Offline GRPO of the voice thinker (ops/grpo_job.py: sample -> rows -> merge -> halo launch grpo/offline) on one Modal
# H200 in the off-image Halo environment. Detached. Every step's output lives on the Volume halo-runs under out/NAME
# (samples and their per-index cache, rows, the merged SFT model, the GRPO run), and grpo_job.py skips finished steps,
# so a rerun continues. Before the first run, put the GRPO call pool on the Volume:
#   modal volume put halo-runs data/release/calls/train.jsonl out/NAME/calls-train.jsonl
# Usage: bash ops/run_grpo_modal.sh NAME ADAPTER_ON_VOLUME HOURS [EXTRA_GRPO_JOB_ARGS]   (from the planning checkout)
#   ADAPTER_ON_VOLUME: the SFT adapter's Volume path, e.g. out/halo-sft-1/ckpt/sft/checkpoint-183
# Fetch: modal volume get halo-runs out/NAME/grpo/train data/modal/NAME/
set -euo pipefail
NAME="$1"; ADAPTER="$2"; HOURS="$3"; EXTRA="${4:-}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE="$HERE/data/modal-bundles/$NAME.tar.gz"
mkdir -p "$(dirname "$BUNDLE")"
bash "$HERE/ops/make_halo_src.sh" "$BUNDLE" >/dev/null
OUT="/vol/out/$NAME"
cd "$HERE"
nohup modal run --detach ops/modal_jobs.py::run_bundle --bundle "$BUNDLE" --hours "$HOURS" --venv \
  --entry "set -o pipefail; pip install -q --no-deps -e . && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $OUT/grpo.log && python ops/grpo_job.py --halo-root . --adapter /vol/$ADAPTER --calls $OUT/calls-train.jsonl --out $OUT/grpo --merged $OUT/sft-merged $EXTRA 2>&1 | tee -a $OUT/grpo.log" \
  > "$HERE/data/$NAME.modal.log" 2>&1 < /dev/null &
echo "client pid $! log data/$NAME.modal.log"
