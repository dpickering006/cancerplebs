"""Unit tests for Cloudflare GSM deployment helpers (mocked, no live mutation)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from pipeline.deploy.cloudflare import CloudflareCredentials, check_cloudflare, deploy_pages


def test_deploy_pages_dry_run(tmp_path: Path, monkeypatch) -> None:
    dist = tmp_path / "site" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    monkeypatch.setattr("pipeline.deploy.cloudflare.REPO_ROOT", tmp_path)

    res = deploy_pages(apply=False, bind_domain=True)
    assert res["mode"] == "dry_run"
    assert res["pages_project"] == "cancerplebs"
    assert "cancerplebs.com" in res["custom_domains"]


def test_check_cloudflare_mocked() -> None:
    fake_creds = CloudflareCredentials(
        account_id="a" * 32,
        api_token="fake-token",
        token_secret_name="DUMBPRIME_CLOUDFLARE_API_TOKEN",
        gcp_project="sovereign-478723",
    )

    def fake_cf_request(method: str, path: str, token: str, **kwargs):
        if path.startswith("/zones?name="):
            return 200, {"success": True, "result": [{"id": "1234567890", "name": "cancerplebs.com", "status": "active"}]}
        if path.endswith("/dns_records"):
            return 200, {"success": True, "result": [{"type": "CNAME", "name": "cancerplebs.com", "content": "cancerplebs.pages.dev", "proxied": True}]}
        if path.endswith("/pages/projects"):
            return 200, {"success": True, "result": [{"name": "cancerplebs"}]}
        raise AssertionError(f"Unexpected path: {path}")

    with (
        patch("pipeline.deploy.cloudflare.load_cloudflare_credentials", return_value=fake_creds),
        patch("pipeline.deploy.cloudflare._cf_request", side_effect=fake_cf_request),
    ):
        res = check_cloudflare()
        assert res["ok"] is True
        assert res["pages_project_exists"] is True
        assert res["zone"]["name"] == "cancerplebs.com"
