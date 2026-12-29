#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/mnt/dumbprime/cancer"
cd "$REPO_DIR"

export UV_CACHE_DIR="$REPO_DIR/.cache/uv"
export npm_config_cache="$REPO_DIR/.cache/npm"
export TMPDIR="$REPO_DIR/.tmp"
export DUCKDB_TEMP_DIRECTORY="$REPO_DIR/.tmp/duckdb"
export PATH="/home/daniel/.local/bin:/mnt/dumbprime/form/google-cloud-sdk/bin:$PATH"

echo "=== [1/3] Running daily 24h ClinicalTrials.gov + Europe PMC diff & lab log ==="
uv run opa daily-update

echo "=== [2/3] Rebuilding Astro static site ==="
(cd site && npm run build)

echo "=== [3/3] Deploying daily update to cancerplebs.com via GSM ==="
uv run opa deploy-pages --apply --no-bind-domain
