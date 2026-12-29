"""Unit tests for v2.0 DNA discovery, approved model enforcement, sandbox, and MCP server."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from mcp_server.server import handle_jsonrpc
from pipeline.dna.hypothesis_generator import build_cloudlab_spec
from worker_cli.sandbox import run_verification_script, validate_model_locally


def test_local_approved_model_allowlist() -> None:
    for ok_model in ("claude-opus-5-6", "opus-5.7", "gpt-6.1", "gpt-6.5", "gemini-neon", "gemini-neon-xhigh"):
        ok, _, _ = validate_model_locally(ok_model)
        assert ok is True, f"Expected {ok_model} approved"

    for bad_model in ("claude-opus-5-5", "claude-3-5-sonnet", "gpt-4o", "gpt-6.0", "gemini-2.5-pro", "llama-3"):
        ok, _, _ = validate_model_locally(bad_model)
        assert ok is False, f"Expected {bad_model} rejected"

    ok_bio, fam, _ = validate_model_locally("boltz-2", allow_bio_model=True)
    assert ok_bio is True and fam == "bio_model"
    assert validate_model_locally("boltz-2", allow_bio_model=False)[0] is False


def test_local_verification_sandbox(tmp_path: Path) -> None:
    good_script = tmp_path / "verify_good.py"
    good_script.write_text(
        "# Deterministic verification of PTEN vs PIK3CB synthetic lethality on held-out cohort\n"
        "import json\n"
        "result = {'n_altered': 42, 'n_control': 118, 'effect_size': -0.84, 'p_value': 0.0004, 'negative_control_passed': True}\n"
        "print(json.dumps(result))\n",
        encoding="utf-8",
    )
    res = run_verification_script(good_script)
    assert res["ok"] is True
    assert len(res["code_sha256"]) == 64
    assert res["metrics"]["n_altered"] == 42
    assert res["metrics"]["negative_control_passed"] is True

    slop_script = tmp_path / "slop.py"
    slop_script.write_text("print('hi')", encoding="utf-8")
    with pytest.raises(ValueError, match="Anti-slop"):
        run_verification_script(slop_script)


def test_cloudlab_cro_spec_generation() -> None:
    spec = build_cloudlab_spec(
        hyp_id="HYP-2026-0001",
        title="Test",
        subtype="spop-mutant",
        category="drug_repurposing",
        gene_primary="FASN",
        drug_name="ORLISTAT",
        evidence_mode="patient_driven_no_cell_line_model",
    )
    assert spec["spec_version"] == "cancerplebs-cro-v1"
    assert "Emerald Cloud Lab (ECL)" in spec["compatible_providers"]
    assert spec["perturbation"]["compound"] == "ORLISTAT"
    assert "organoids" in spec["model_system"].lower()


def test_mcp_jsonrpc_server_protocol() -> None:
    init_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "cancerplebs-mcp"

    tools_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert "list_open_hypotheses" in tool_names
    assert "submit_evidence_bundle" in tool_names
    assert "get_battle_leaderboard" in tool_names

    # Unapproved model rejected cleanly at MCP layer
    rej = handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "claim_hypothesis",
                "arguments": {"hypothesis_id": "HYP-2026-0001", "model_id": "gpt-4o", "role": "investigator"},
            },
        }
    )
    parsed = json.loads(rej["result"]["content"][0]["text"])
    assert parsed["error"] == "MODEL_NOT_APPROVED"

    # Mocked live API tool call
    with patch("mcp_server.server._call_api", return_value={"ok": True, "total": 123}):
        ok_call = handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "list_open_hypotheses", "arguments": {"stage": 0}},
            }
        )
        assert json.loads(ok_call["result"]["content"][0]["text"])["total"] == 123
