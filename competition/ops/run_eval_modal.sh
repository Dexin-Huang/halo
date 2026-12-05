#!/usr/bin/env bash
# The entry's eval command (voice_thinker.evaluate) on one Modal H200 in the off-image Halo environment, for the base
# model and optionally an adapter. Detached: the run survives this shell and the local client (log in data/NAME.modal.log).
# Resumable: reports and per-seed caches live on the Volume halo-runs under out/NAME; a rerun skips finished ones.
# Usage: bash ops/run_eval_modal.sh NAME ADAPTER_DIR SPLIT SEEDS HOURS [EXTRA_EVAL_ARGS]   (from the planning checkout)
#   ADAPTER_DIR: a local PEFT adapter directory, or "none" for the base only; SPLIT: dev | test | test_t2;
#   SEEDS: e.g. "0 1 2". With SKIP_BASE=1 only the adapter runs (run the base in its own app, in parallel).
#   Fetch results: modal volume get halo-runs out/NAME data/modal/
set -euo pipefail
NAME="$1"; ADAPTER="$2"; SPLIT="$3"; SEEDS="$4"; HOURS="$5"; EXTRA="${6:-}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
BUNDLE="$HERE/data/modal-bundles/$NAME.tar.gz"
mkdir -p "$(dirname "$BUNDLE")"
bash "$HERE/ops/make_halo_src.sh" "$TMP/src.tar.gz" >/dev/null
mkdir "$TMP/b" && tar xzf "$TMP/src.tar.gz" -C "$TMP/b"
cp "$HERE/data/release/eval/$SPLIT.jsonl" "$TMP/b/eval-$SPLIT.jsonl"
OUT="/vol/out/$NAME"
EV="python -m voice_thinker.evaluate --items eval-$SPLIT.jsonl --seeds $SEEDS --batch-size 64 --max-batch-tokens 49152 $EXTRA"
CMD="true"
[ "${SKIP_BASE:-0}" = 1 ] || CMD="([ -f $OUT/base-$SPLIT.json ] || $EV --out $OUT/base-$SPLIT.json --outputs $OUT/base-$SPLIT.outputs.jsonl --cache $OUT/base-$SPLIT.cache)"
if [ "$ADAPTER" != "none" ]; then
  mkdir "$TMP/b/adapter" && cp "$ADAPTER"/adapter_config.json "$ADAPTER"/adapter_model.safetensors "$TMP/b/adapter/"
  CMD="$CMD && ([ -f $OUT/ours-$SPLIT.json ] || $EV --adapter adapter --out $OUT/ours-$SPLIT.json --outputs $OUT/ours-$SPLIT.outputs.jsonl --cache $OUT/ours-$SPLIT.cache)"
fi
tar czf "$BUNDLE" -C "$TMP/b" .
cd "$HERE"
nohup modal run --detach ops/modal_jobs.py::run_bundle --bundle "$BUNDLE" --hours "$HOURS" --venv \
  --entry "set -o pipefail; mkdir -p $OUT && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $OUT/eval.log && ( $CMD ) 2>&1 | tee -a $OUT/eval.log" \
  > "$HERE/data/$NAME.modal.log" 2>&1 < /dev/null &
echo "client pid $! log data/$NAME.modal.log"
