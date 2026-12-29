"""Streaming HTTP downloader and polite JSON/GraphQL API helpers."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import httpx

USER_AGENT = "cancerplebs-open-prostate-atlas/0.1 (+https://cancerplebs.com)"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    timeout: float = 300.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Stream a remote file to disk without loading into RAM and return provenance metadata."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return {
            "url": url,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "cached": True,
        }

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            h = hashlib.sha256()
            total_bytes = 0
            headers = {"User-Agent": USER_AGENT}
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    etag = resp.headers.get("ETag")
                    last_mod = resp.headers.get("Last-Modified")
                    with tmp_dest.open("wb") as out:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            out.write(chunk)
                            h.update(chunk)
                            total_bytes += len(chunk)
            tmp_dest.replace(dest)
            return {
                "url": url,
                "path": str(dest),
                "bytes": total_bytes,
                "sha256": h.hexdigest(),
                "etag": etag,
                "last_modified": last_mod,
                "cached": False,
            }
        except Exception as exc:
            last_err = exc
            if tmp_dest.exists():
                tmp_dest.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed downloading {url} after {max_retries} attempts: {last_err}") from last_err


def request_json(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: Any | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
    max_retries: int = 3,
    pause_seconds: float = 0.0,
) -> Any:
    """Polite JSON HTTP client with retry/backoff."""
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if pause_seconds > 0:
                time.sleep(pause_seconds)
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=req_headers) as client:
                resp = client.request(method.upper(), url, params=params, json=json_body)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(2.5 * attempt)
                    continue
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"{method} {url} failed after {max_retries} attempts: {last_err}") from last_err
