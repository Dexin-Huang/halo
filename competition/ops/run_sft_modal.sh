#!/usr/bin/env bash
# Halo SFT of Inkling-2-Mini (ops/sft_job.py) on one Modal H200 in the off-image Halo environment. Detached; the
# output directory is on the Volume halo-runs (out/NAME/ckpt/sft), and Halo resumes from its newest complete step dir,
# so a rerun continues. Before the first run, put the data at out/NAME/sft-train.jsonl, and to continue a run started
# elsewhere, its checkpoint directory at out/NAME/ckpt:
#   modal volume put halo-runs data/release/sft/train.jsonl out/NAME/sft-train.jsonl
#   modal volume put halo-runs <local ckpt dir> out/NAME/ckpt
# Usage: bash ops/run_sft_modal.sh NAME MAX_STEPS HOURS   (from the planning checkout; MAX_STEPS -1 = one full epoch)
# Fetch: modal volume get halo-runs out/NAME data/modal/
set -euo pipefail
NAME="$1"; MAX_STEPS="$2"; HOURS="$3"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BUNDLE="$HERE/data/modal-bundles/$NAME.tar.gz"
mkdir -p "$(dirname "$BUNDLE")"
bash "$HERE/ops/make_halo_src.sh" "$BUNDLE" >/dev/null
OUT="/vol/out/$NAME"
cd "$HERE"
nohup modal run --detach ops/modal_jobs.py::run_bundle --bundle "$BUNDLE" --hours "$HOURS" --venv \
  --entry "set -o pipefail; pip install -q --no-deps -e . && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $OUT/sft.log && python ops/sft_job.py --halo-root . --data $OUT/sft-train.jsonl --out $OUT/ckpt/sft --max-steps $MAX_STEPS 2>&1 | tee -a $OUT/sft.log" \
  > "$HERE/data/$NAME.modal.log" 2>&1 < /dev/null &
echo "client pid $! log data/$NAME.modal.log"
