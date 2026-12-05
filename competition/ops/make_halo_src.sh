#!/usr/bin/env bash
# Pack halo-private's committed `work` tree (code, recipes, templates; no docs or tests) with ops/halo_env and the
# entry's job scripts, for off-image GPU runs. Usage: bash ops/make_halo_src.sh OUT.tar.gz   (from the planning checkout)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
TMP="$(mktemp -d)"
git -C "$HERE/halo-private" archive work halo scripts examples jinja-templates launcher-configs voice_thinker \
  pyproject.toml README.md LICENSE APACHE-2.0.txt | tar -x -C "$TMP"
mkdir -p "$TMP/ops"
cp -R "$HERE/ops/halo_env" "$TMP/ops/"
cp "$HERE/ops/sft_job.py" "$HERE/ops/grpo_job.py" "$TMP/ops/"
tar -czf "$OUT" -C "$TMP" .
rm -rf "$TMP"
ls -la "$OUT"
