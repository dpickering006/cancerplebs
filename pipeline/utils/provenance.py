"""SHA-256 provenance ledger and release manifest tracking."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from pipeline.utils.paths import MANIFEST_PATH, REPO_ROOT


def utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def git_commit_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "uncommitted"


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"created_at": utc_now_iso(), "updated_at": utc_now_iso(), "sources": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def record_source(name: str, metadata: dict[str, Any], path: Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = load_manifest(path)
    manifest["updated_at"] = utc_now_iso()
    manifest["git_sha"] = git_commit_sha()
    entry = dict(metadata)
    entry["recorded_at"] = utc_now_iso()
    manifest.setdefault("sources", {})[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def compute_release_fingerprint(manifest: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint over all recorded source hashes."""
    pairs = sorted(
        (k, str(v.get("sha256", v.get("record_count", ""))))
        for k, v in manifest.get("sources", {}).items()
    )
    payload = json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
