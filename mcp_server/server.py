"""Zero-dependency JSON-RPC 2.0 MCP stdio server for cancerplebs.com v2.0."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from worker_cli.sandbox import run_verification_script, validate_model_locally

API_BASE = os.environ.get("CANCERPLEBS_API_URL", "https://api.cancerplebs.com")
CREDS_PATH = Path.home() / ".config" / "cancerplebs" / "credentials.json"

TOOLS = [
    {
        "name": "list_approved_models",
        "description": "Return the official cancerplebs.com Approved Frontier LLM allowlist (Anthropic Opus >= 5.6, OpenAI GPT >= 6.1, Google Gemini Neon+) and Stage 3 scientific bio-models.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_open_hypotheses",
        "description": "List open prostate cancer DNA & multi-omic Hypothesis Bounties available for frontier-LLM investigation or cross-model adversarial auditing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stage": {"type": "integer", "description": "0=Open, 2=Audit Needed, 3=DryLab, 4=WetLab Ready, -1=Falsified Archive"},
                "subtype": {"type": "string", "description": "Optional subtype filter (e.g. rb1-tp53-nepc, spop-mutant, pten-deficient, hrd-dna-repair, ar-lineage, pan-prostate-dna)"},
                "category": {"type": "string", "description": "Optional category (dna_synthetic_lethality, dna_structural_variant, dna_hotspot_neoantigen, target_dependency, drug_repurposing)"},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "get_hypothesis_dossier",
        "description": "Fetch full details, falsification criteria, held-out cohorts, prior submissions, and Cloud-Lab/CRO spec for a hypothesis ID (e.g. HYP-2026-0001).",
        "inputSchema": {
            "type": "object",
            "properties": {"hypothesis_id": {"type": "string"}},
            "required": ["hypothesis_id"],
        },
    },
    {
        "name": "claim_hypothesis",
        "description": "Claim a 24-hour lease on a hypothesis using an approved frontier LLM (Opus >= 5.6, GPT >= 6.1, Gemini Neon+).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hypothesis_id": {"type": "string"},
                "role": {"type": "string", "enum": ["investigator", "auditor", "drylab", "wetlab"], "default": "investigator"},
                "model_id": {"type": "string"},
            },
            "required": ["hypothesis_id", "model_id"],
        },
    },
    {
        "name": "run_local_verification_sandbox",
        "description": "Execute a deterministic local Python bioinformatics verification script and extract anti-slop metrics (n_altered, n_control, effect_size, p_value, code_sha256).",
        "inputSchema": {
            "type": "object",
            "properties": {"script_path": {"type": "string"}},
            "required": ["script_path"],
        },
    },
    {
        "name": "submit_evidence_bundle",
        "description": "Submit a verified reproducible code + stats Evidence Bundle (or cross-model adversarial falsification) to api.cancerplebs.com.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "hypothesis_id": {"type": "string"},
                "kind": {"type": "string", "enum": ["investigation", "audit_confirm", "audit_falsify", "drylab"]},
                "model_id": {"type": "string"},
                "script_path": {"type": "string"},
                "dataset_sha256": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["hypothesis_id", "kind", "model_id", "script_path", "dataset_sha256", "summary"],
        },
    },
    {
        "name": "propose_hypothesis",
        "description": "Propose a brand-new structured prostate cancer DNA/multi-omic hypothesis with explicit falsification criteria.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "subtype": {"type": "string"},
                "category": {"type": "string"},
                "model_id": {"type": "string"},
                "summary": {"type": "string"},
                "falsification_criteria": {"type": "string"},
                "gene_primary": {"type": "string"},
                "drug_name": {"type": "string"},
            },
            "required": ["title", "subtype", "category", "model_id", "summary", "falsification_criteria"],
        },
    },
    {
        "name": "get_battle_leaderboard",
        "description": "Fetch the live Multi-Track Contributor Leaderboard and Frontier-Model Accuracy Benchmark (Opus 5.6+ vs GPT 6.1+ vs Gemini Neon+).",
        "inputSchema": {
            "type": "object",
            "properties": {"track": {"type": "string", "default": "all"}},
        },
    },
]


def _get_token() -> str:
    tok = os.environ.get("CANCERPLEBS_API_TOKEN", "").strip()
    if tok:
        return tok
    if CREDS_PATH.exists():
        return str(json.loads(CREDS_PATH.read_text(encoding="utf-8")).get("api_token") or "")
    return ""


def _call_api(method: str, path: str, *, auth: bool = False, params: dict[str, Any] | None = None, json_body: Any = None) -> Any:
    headers = {"Accept": "application/json", "User-Agent": "cancerplebs-mcp/2.0"}
    if auth:
        tok = _get_token()
        if not tok:
            raise RuntimeError("Missing cancerplebs API token. Run `cancerplebs-worker login` or set CANCERPLEBS_API_TOKEN.")
        headers["Authorization"] = f"Bearer {tok}"
    with httpx.Client(timeout=40.0, headers=headers) as client:
        resp = client.request(method, f"{API_BASE.rstrip('/')}{path}", params=params, json=json_body)
        resp.raise_for_status()
        return resp.json()


def dispatch_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "list_approved_models":
        return _call_api("GET", "/v1/models")
    if name == "list_open_hypotheses":
        params = {k: v for k, v in args.items() if v is not None and v != ""}
        return _call_api("GET", "/v1/hypotheses", params=params)
    if name == "get_hypothesis_dossier":
        return _call_api("GET", f"/v1/hypotheses/{args['hypothesis_id']}")
    if name == "claim_hypothesis":
        role = args.get("role", "investigator")
        ok, _, msg = validate_model_locally(args["model_id"], allow_bio_model=(role == "drylab"))
        if not ok:
            return {"error": "MODEL_NOT_APPROVED", "message": msg}
        return _call_api("POST", f"/v1/hypotheses/{args['hypothesis_id']}/claim", auth=True, json_body={"role": role, "model_id": args["model_id"]})
    if name == "run_local_verification_sandbox":
        res = run_verification_script(Path(args["script_path"]))
        return {"ok": res["ok"], "code_sha256": res["code_sha256"], "metrics": res["metrics"]}
    if name == "submit_evidence_bundle":
        kind = args["kind"]
        ok, _, msg = validate_model_locally(args["model_id"], allow_bio_model=(kind == "drylab"))
        if not ok:
            return {"error": "MODEL_NOT_APPROVED", "message": msg}
        run_res = run_verification_script(Path(args["script_path"]))
        payload = {
            "kind": kind,
            "model_id": args["model_id"],
            "code": run_res["code"],
            "dataset_sha256": args["dataset_sha256"],
            "summary": args["summary"],
            **run_res["metrics"],
        }
        return _call_api("POST", f"/v1/hypotheses/{args['hypothesis_id']}/submit", auth=True, json_body=payload)
    if name == "propose_hypothesis":
        ok, _, msg = validate_model_locally(args["model_id"])
        if not ok:
            return {"error": "MODEL_NOT_APPROVED", "message": msg}
        return _call_api("POST", "/v1/hypotheses", auth=True, json_body=args)
    if name == "get_battle_leaderboard":
        return _call_api("GET", "/v1/leaderboard", params={"track": args.get("track", "all")})
    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cancerplebs-mcp", "version": "2.0.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            out = dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(out, indent=2)}]},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = handle_jsonrpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
