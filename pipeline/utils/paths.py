"""Repository paths, config loaders, and root-partition disk protection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_DROPIN = DATA_RAW / "dropin"
PDB_RAW_DIR = DATA_RAW / "pdb"
DATA_PROCESSED = DATA_DIR / "processed"
CELL_LINES_DIR = DATA_PROCESSED / "cell_lines"
PATIENTS_DIR = DATA_PROCESSED / "patients"
SCORES_DIR = DATA_PROCESSED / "scores"
ENRICH_DIR = DATA_PROCESSED / "enrich"
MOLECULES_DIR = DATA_PROCESSED / "molecules"
CACHE_DIR = REPO_ROOT / ".cache"
TMP_DIR = REPO_ROOT / ".tmp"
DUCKDB_TMP_DIR = TMP_DIR / "duckdb"
MANIFEST_PATH = DATA_DIR / "manifest.json"

SITE_DIR = REPO_ROOT / "site"
SITE_DATA_DIR = SITE_DIR / "src" / "data" / "releases" / "latest"
SITE_DAILY_DIR = SITE_DIR / "src" / "data" / "daily"
SITE_DOWNLOADS_DIR = SITE_DIR / "public" / "downloads"
SITE_MOLECULES_DIR = SITE_DIR / "public" / "molecules"


def configure_local_env() -> None:
    """Pin temp and cache dirs inside /mnt/dumbprime/cancer to protect /."""
    for d in (
        CACHE_DIR,
        TMP_DIR,
        DUCKDB_TMP_DIR,
        DATA_RAW,
        DATA_DROPIN,
        PDB_RAW_DIR,
        DATA_PROCESSED,
        CELL_LINES_DIR,
        PATIENTS_DIR,
        SCORES_DIR,
        ENRICH_DIR,
        MOLECULES_DIR,
        SITE_DATA_DIR,
        SITE_DAILY_DIR,
        SITE_DOWNLOADS_DIR,
        SITE_MOLECULES_DIR,
        SITE_MOLECULES_DIR / "figures",
        SITE_MOLECULES_DIR / "structures",
    ):
        d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TMPDIR", str(TMP_DIR))
    os.environ.setdefault("DUCKDB_TEMP_DIRECTORY", str(DUCKDB_TMP_DIR))
    os.environ.setdefault("UV_CACHE_DIR", str(CACHE_DIR / "uv"))
    os.environ.setdefault("npm_config_cache", str(CACHE_DIR / "npm"))


def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
