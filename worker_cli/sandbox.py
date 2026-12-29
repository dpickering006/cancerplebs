"""Deterministic local bioinformatics verification sandbox & approved model pre-checker."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

FRONTIER_PATTERNS = {
    "anthropic": re.compile(
        r"^(claude-)?opus-(5[.-](6|7|8|9|[1-9][0-9]+)|([6-9]|[1-9][0-9]+)([.-][0-9]+)*)(-[a-z0-9.-]+)?$",
        re.IGNORECASE,
    ),
    "openai": re.compile(
        r"^gpt-(6[.-](1|2|3|4|5|6|7|8|9|[1-9][0-9]+)|([7-9]|[1-9][0-9]+)([.-][0-9]+)*)(-[a-z0-9.-]+)?$",
        re.IGNORECASE,
    ),
    "google": re.compile(
        r"^gemini-(neon|argon|krypton|xenon)(-[a-z0-9.-]+)?$",
        re.IGNORECASE,
    ),
}

APPROVED_BIO_MODELS = {
    "boltz-1",
    "boltz-2",
    "chai-1",
    "alphafold3",
    "autodock-vina",
    "gnina",
    "geneformer",
    "lincs-l1000-cmap",
}


def validate_model_locally(model_id: str, *, allow_bio_model: bool = False) -> tuple[bool, str, str]:
    """Return (approved, family, message) matching api.cancerplebs.com allowlists."""
    norm = (model_id or "").strip().lower().replace(" ", "-")
    if allow_bio_model and norm in APPROVED_BIO_MODELS:
        return True, "bio_model", f"Approved Stage 3 bio-model: {norm}"
    for family, pat in FRONTIER_PATTERNS.items():
        if pat.match(norm):
            return True, family, f"Approved frontier LLM ({family}): {norm}"
    return (
        False,
        "rejected",
        f"Model '{model_id}' is NOT approved. Only Anthropic Opus >= 5.6, OpenAI GPT >= 6.1, or Google Gemini Neon+ are permitted.",
    )


def run_verification_script(script_path: Path, *, timeout_seconds: int = 120) -> dict[str, Any]:
    """Execute a contributor's deterministic Python verification script and parse its JSON metrics."""
    if not script_path.exists():
        raise FileNotFoundError(f"Verification script not found: {script_path}")

    code_text = script_path.read_text(encoding="utf-8")
    if len(code_text.strip()) < 80:
        raise ValueError("Anti-slop check failed: verification script must be >= 80 characters of runnable Python.")

    code_sha256 = hashlib.sha256(code_text.encode("utf-8")).hexdigest()
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Verification script exited with code {proc.returncode}:\nSTDOUT:\n{proc.stdout[-500:]}\nSTDERR:\n{proc.stderr[-500:]}"
        )

    # Parse last JSON object printed on stdout
    lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    metrics: dict[str, Any] | None = None
    for candidate in [proc.stdout.strip(), *reversed(lines)]:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                metrics = parsed
                break
        except Exception:
            continue

    if not metrics:
        raise ValueError("Verification script must print a valid JSON object containing n_altered, n_control, effect_size, and p_value.")

    required = ("n_altered", "n_control", "effect_size", "p_value")
    missing = [k for k in required if k not in metrics]
    if missing:
        raise ValueError(f"Verification script JSON output missing required keys: {missing}")

    return {
        "ok": True,
        "code": code_text,
        "code_sha256": code_sha256,
        "metrics": {
            "n_altered": int(metrics["n_altered"]),
            "n_control": int(metrics["n_control"]),
            "effect_size": float(metrics["effect_size"]),
            "p_value": float(metrics["p_value"]),
            "fdr": float(metrics["fdr"]) if metrics.get("fdr") is not None else None,
            "negative_control_passed": bool(metrics.get("negative_control_passed", False)),
        },
        "stdout_tail": proc.stdout.strip()[-400:],
    }
