# cancerplebs.com (OpenProstateAtlas)

> **Non-Clinical Research Notice**: `cancerplebs.com` publishes deterministic **preclinical computational research hypotheses** for wet-lab validation in lethal male prostate cancer (mCRPC & NEPC). It is **not** clinical decision support or medical advice.

A modern Craigslist-style open-science directory combining 100% open, no-login functional genomics, drug sensitivity, primary & metastatic human tumor multi-omics, a 3-layer open proteomics & normal-tissue safety stack, and daily (05:45 AEST / 19:45 UTC) ClinicalTrials.gov & Europe PMC lab logs.

## Quickstart (Local Linux Workstation)

All caches and DuckDB spill directories are pinned inside `/mnt/dumbprime/cancer/` to protect the root partition.

```bash
export UV_CACHE_DIR=/mnt/dumbprime/cancer/.cache/uv
export TMPDIR=/mnt/dumbprime/cancer/.tmp
uv sync --extra dev

# Verify tests and Cloudflare GSM access (read-only)
uv run pytest -v
uv run opa check-cloudflare

# Run the full multi-omic ingestion, scoring, enrichment, QC gate, and site export
./scripts/run_full_release.sh

# Run a daily 24-hour update (ClinicalTrials.gov + Europe PMC + rotating robustness check)
./scripts/run_daily_update.sh
```

## Optional Broad DepMap / PRISM Drop-In

If you manually download Broad DepMap (`CRISPRGeneEffect.csv`) or PRISM Repurposing CSV files from `depmap.org` in a browser, drop them into `data/raw/dropin/`. The pipeline automatically hashes them into `manifest.json` and incorporates them as cross-validation columns.

## Licenses
- Code: [MIT](LICENSE)
- Published score tables, dossiers, and daily logs: [CC-BY-4.0](DATA_LICENSE)
