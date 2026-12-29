#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/mnt/dumbprime/cancer"
cd "$REPO_DIR"

export UV_CACHE_DIR="$REPO_DIR/.cache/uv"
export npm_config_cache="$REPO_DIR/.cache/npm"
export TMPDIR="$REPO_DIR/.tmp"
export DUCKDB_TEMP_DIRECTORY="$REPO_DIR/.tmp/duckdb"

echo "=== [1/4] Running full multi-omic ingest, scoring, QC, enrichment & export ==="
uv run opa run-all "$@"

echo "=== [2/4] Building Astro static site for cancerplebs.com ==="
(cd site && npm run build)

echo "=== [3/4] Disk space check ==="
df -h / /mnt/dumbprime
du -sh "$REPO_DIR/data" "$REPO_DIR/site/dist"

echo "=== [4/4] Done! Deploy live with: uv run opa deploy-pages --apply ==="
