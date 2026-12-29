"""cancerplebs-worker CLI: plug approved frontier LLMs & wet labs into api.cancerplebs.com."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx
import typer
from rich import print_json
from rich.console import Console
from rich.table import Table

from worker_cli.sandbox import run_verification_script, validate_model_locally

DEFAULT_API_BASE = os.environ.get("CANCERPLEBS_API_URL", "https://api.cancerplebs.com")
CREDS_PATH = Path.home() / ".config" / "cancerplebs" / "credentials.json"

console = Console()
app = typer.Typer(
    name="cancerplebs-worker",
    help="Contributor CLI for cancerplebs.com — claim hypotheses, run local verification, submit frontier-LLM evidence, and view the Battle Leaderboard.",
    no_args_is_help=True,
)


def _load_token() -> str:
    env_tok = os.environ.get("CANCERPLEBS_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if CREDS_PATH.exists():
        data = json.loads(CREDS_PATH.read_text(encoding="utf-8"))
        if data.get("api_token"):
            return str(data["api_token"])
    raise typer.BadParameter("Not authenticated. Run `cancerplebs-worker login` or set CANCERPLEBS_API_TOKEN.")


def _api(method: str, path: str, *, auth: bool = False, json_body: Any = None, params: dict[str, Any] | None = None, extra_headers: dict[str, str] | None = None) -> Any:
    headers: dict[str, str] = {"Accept": "application/json", "User-Agent": "cancerplebs-worker/2.0"}
    if auth:
        headers["Authorization"] = f"Bearer {_load_token()}"
    if extra_headers:
        headers.update(extra_headers)
    url = f"{DEFAULT_API_BASE.rstrip('/')}{path}"
    with httpx.Client(timeout=45.0, headers=headers) as client:
        resp = client.request(method.upper(), url, json=json_body, params=params)
        if resp.status_code >= 400:
            console.print(f"[red]HTTP {resp.status_code}[/red]: {resp.text}")
            raise typer.Exit(code=1)
        return resp.json()


@app.command("models")
def cmd_models() -> None:
    """Display the live Approved Frontier LLM Registry (Opus >= 5.6, GPT >= 6.1, Gemini Neon+) & Stage 3 Bio-Models."""
    print_json(json.dumps(_api("GET", "/v1/models")))


@app.command("login")
def cmd_login(
    github_token: str = typer.Option("", "--github-token", help="Zero-scope GitHub read:user token (auto-reads `gh auth token` if omitted)."),
) -> None:
    """Authenticate with GitHub identity and store a scoped cp_live_... token in ~/.config/cancerplebs/credentials.json."""
    tok = github_token.strip()
    if not tok:
        proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            tok = proc.stdout.strip()
    if not tok:
        raise typer.BadParameter("Pass --github-token or authenticate `gh` CLI first.")

    res = _api("POST", "/v1/auth/github-token", json_body={"github_token": tok})
    CREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CREDS_PATH.write_text(json.dumps({"api_url": DEFAULT_API_BASE, "handle": res["user"]["handle"], "api_token": res["api_token"]}, indent=2), encoding="utf-8")
    CREDS_PATH.chmod(0o600)
    console.print(f"[green]Authenticated as @{res['user']['handle']}[/green] — credentials saved to {CREDS_PATH} (mode 0600).")


@app.command("browse")
def cmd_browse(
    stage: int | None = typer.Option(None, "--stage", help="Filter by stage (0=Open, 1=Claimed, 2=Audit, 3=DryLab, 4=WetLabReady, 5=Confirmed, -1=Falsified)."),
    subtype: str = typer.Option("", "--subtype", help="Filter by prostate subtype slug."),
    category: str = typer.Option("", "--category", help="Filter by category (dna_synthetic_lethality, drug_repurposing, etc.)."),
    limit: int = typer.Option(25, "--limit", help="Max rows."),
) -> None:
    """Browse open Hypothesis Bounties on api.cancerplebs.com."""
    params: dict[str, Any] = {"limit": limit}
    if stage is not None:
        params["stage"] = stage
    if subtype:
        params["subtype"] = subtype
    if category:
        params["category"] = category
    data = _api("GET", "/v1/hypotheses", params=params)
    table = Table(title=f"cancerplebs.com Hypothesis Queue ({data['total']} total)")
    table.add_column("ID", style="cyan")
    table.add_column("Stage")
    table.add_column("Subtype")
    table.add_column("Mult")
    table.add_column("Title")
    for h in data.get("hypotheses", []):
        table.add_row(h["id"], f"S{h['stage']} {h['status']}", h["subtype"], f"{h['bounty_multiplier']}x", h["title"][:78])
    console.print(table)


@app.command("show")
def cmd_show(hypothesis_id: str) -> None:
    """Show full Hypothesis Ticket, falsification criteria, active leases, and Cloud-Lab spec."""
    print_json(json.dumps(_api("GET", f"/v1/hypotheses/{hypothesis_id}")))


@app.command("claim")
def cmd_claim(
    hypothesis_id: str,
    model: str = typer.Option(..., "--model", help="Approved frontier LLM (e.g. claude-opus-5-6, gpt-6.1, gemini-neon-high) or Stage 3 bio-model."),
    role: str = typer.Option("investigator", "--role", help="investigator | auditor | drylab | wetlab"),
) -> None:
    """Claim a 24-hour lease on a Hypothesis Ticket."""
    if role in ("investigator", "auditor", "drylab"):
        ok, _, msg = validate_model_locally(model, allow_bio_model=(role == "drylab"))
        if not ok:
            console.print(f"[red]{msg}[/red]")
            raise typer.Exit(code=1)
    res = _api("POST", f"/v1/hypotheses/{hypothesis_id}/claim", auth=True, json_body={"role": role, "model_id": model})
    print_json(json.dumps(res))


@app.command("verify")
def cmd_verify(script: Path) -> None:
    """Run a local deterministic verification script in the sandbox and preview extracted metrics."""
    res = run_verification_script(script)
    print_json(json.dumps({"ok": res["ok"], "code_sha256": res["code_sha256"], "metrics": res["metrics"]}))


@app.command("submit")
def cmd_submit(
    hypothesis_id: str,
    kind: str = typer.Option("investigation", "--kind", help="investigation | audit_confirm | audit_falsify | drylab"),
    model: str = typer.Option(..., "--model", help="Approved frontier LLM or Stage 3 bio-model."),
    script: Path = typer.Option(..., "--script", help="Path to deterministic Python verification script."),
    dataset_sha: str = typer.Option(..., "--dataset-sha", help="Pinned SHA-256 fingerprint of dataset slice."),
    summary: str = typer.Option(..., "--summary", help="Concise mechanistic & statistical conclusion."),
    receipt_json: Path | None = typer.Option(None, "--receipt", help="Optional signed [VERIFIED FRONTIER] gateway receipt JSON."),
) -> None:
    """Execute verification script locally and submit an immutable reproducible Evidence Bundle to R2 + D1."""
    ok, _, msg = validate_model_locally(model, allow_bio_model=(kind == "drylab"))
    if not ok:
        console.print(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)

    run_res = run_verification_script(script)
    receipt = json.loads(receipt_json.read_text(encoding="utf-8")) if receipt_json and receipt_json.exists() else None
    payload = {
        "kind": kind,
        "model_id": model,
        "code": run_res["code"],
        "dataset_sha256": dataset_sha,
        "summary": summary,
        **run_res["metrics"],
        **({"gateway_receipt": receipt} if receipt else {}),
    }
    res = _api("POST", f"/v1/hypotheses/{hypothesis_id}/submit", auth=True, json_body=payload)
    print_json(json.dumps(res))


@app.command("gateway")
def cmd_gateway(
    hypothesis_id: str,
    model: str = typer.Option(..., "--model", help="Approved frontier LLM ID (Opus >= 5.6, GPT >= 6.1, Gemini Neon+)."),
    prompt: str = typer.Option(..., "--prompt", help="Research prompt to run via zero-retention verification gateway."),
    provider_key_env: str = typer.Option(..., "--provider-key-env", help="Local env var name holding your Anthropic/OpenAI/Google API key."),
    out_receipt: Path = typer.Option(Path("gateway_receipt.json"), "--out-receipt", help="File to write HMAC receipt."),
) -> None:
    """Route a frontier-LLM call through the zero-retention gateway to obtain a [VERIFIED FRONTIER] receipt."""
    ok, _, msg = validate_model_locally(model)
    if not ok:
        console.print(f"[red]{msg}[/red]")
        raise typer.Exit(code=1)
    pkey = os.environ.get(provider_key_env, "").strip()
    if not pkey:
        raise typer.BadParameter(f"Environment variable {provider_key_env} is empty.")

    res = _api(
        "POST",
        "/v1/gateway/complete",
        auth=True,
        extra_headers={"X-Provider-API-Key": pkey},
        json_body={"hypothesis_id": hypothesis_id, "model_id": model, "prompt": prompt},
    )
    out_receipt.write_text(json.dumps(res["gateway_receipt"], indent=2), encoding="utf-8")
    console.print(f"[green]Verified receipt written to {out_receipt}[/green]")
    console.print(res["output"])


@app.command("leaderboard")
def cmd_leaderboard(
    track: str = typer.Option("all", "--track", help="all | investigator | falsifier | drylab | wetlab"),
) -> None:
    """View the live Multi-Track Battle Leaderboard and Frontier-Model Accuracy Benchmark."""
    print_json(json.dumps(_api("GET", "/v1/leaderboard", params={"track": track})))


@app.command("export-cro")
def cmd_export_cro(
    hypothesis_id: str,
    out: Path = typer.Option(Path("cro_assay_spec.json"), "--out", help="Output path for Cloud-Lab / CRO assay spec."),
) -> None:
    """Export machine-readable Emerald Cloud Lab / Strateos / Science Exchange CRO assay spec."""
    data = _api("GET", f"/v1/hypotheses/{hypothesis_id}")
    spec = data["hypothesis"].get("cloudlab_spec") or {}
    out.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    console.print(f"[green]Exported Cloud-Lab/CRO spec for {hypothesis_id} -> {out}[/green]")


if __name__ == "__main__":
    app()
