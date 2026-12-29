"""Cloudflare Pages & DNS operations using Google Secret Manager (zero secrets on disk)."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any

import httpx

from pipeline.utils.paths import REPO_ROOT, configure_local_env, load_yaml

CF_API_BASE = "https://api.cloudflare.com/client/v4"


@dataclass
class CloudflareCredentials:
    account_id: str
    api_token: str
    token_secret_name: str
    gcp_project: str


def _access_gsm_secret(secret_name: str, gcp_project: str) -> str | None:
    proc = subprocess.run(
        [
            "gcloud",
            "secrets",
            "versions",
            "access",
            "latest",
            f"--secret={secret_name}",
            f"--project={gcp_project}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    val = proc.stdout.strip()
    return val or None


def _cf_request(
    method: str, path: str, token: str, *, json_body: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=30.0, headers=headers) as client:
        resp = client.request(method.upper(), f"{CF_API_BASE}{path}", json=json_body)
        try:
            payload = resp.json()
        except Exception:
            payload = {"success": False, "errors": [{"message": resp.text[:300]}]}
        return resp.status_code, payload


def load_cloudflare_credentials() -> CloudflareCredentials:
    cfg = load_yaml("cloudflare.yaml")
    gcp_project = cfg["gcp_project"]
    account_id = _access_gsm_secret(cfg["account_id_secret"], gcp_project)
    if not account_id:
        raise RuntimeError(
            f"Could not read GSM secret '{cfg['account_id_secret']}' in project '{gcp_project}'."
        )

    for sec_name in cfg["api_token_secrets"]:
        token = _access_gsm_secret(sec_name, gcp_project)
        if not token:
            continue
        status, data = _cf_request("GET", "/user/tokens/verify", token)
        if status == 200 and data.get("success") and data.get("result", {}).get("status") == "active":
            return CloudflareCredentials(
                account_id=account_id,
                api_token=token,
                token_secret_name=sec_name,
                gcp_project=gcp_project,
            )

    raise RuntimeError(
        f"No active Cloudflare API token found among GSM secrets {cfg['api_token_secrets']}."
    )


def check_cloudflare() -> dict[str, Any]:
    """Read-only verification of GSM credentials, cancerplebs.com zone, and Pages access."""
    cfg = load_yaml("cloudflare.yaml")
    creds = load_cloudflare_credentials()
    domain = cfg["domain"]
    project_name = cfg["pages_project"]

    z_status, z_data = _cf_request("GET", f"/zones?name={domain}", creds.api_token)
    zones = z_data.get("result") or []
    zone_info = None
    dns_records: list[dict[str, Any]] = []
    if zones:
        z = zones[0]
        zone_info = {"name": z["name"], "status": z["status"], "id_prefix": z["id"][:8]}
        _, dns_data = _cf_request("GET", f"/zones/{z['id']}/dns_records", creds.api_token)
        dns_records = [
            {
                "type": r["type"],
                "name": r["name"],
                "content": r["content"],
                "proxied": r.get("proxied"),
            }
            for r in (dns_data.get("result") or [])
        ]

    p_status, p_data = _cf_request(
        "GET", f"/accounts/{creds.account_id}/pages/projects", creds.api_token
    )
    pages_projects = [p["name"] for p in (p_data.get("result") or [])]

    return {
        "ok": bool(z_status == 200 and p_status == 200 and zone_info and zone_info["status"] == "active"),
        "gcp_project": creds.gcp_project,
        "token_secret_name": creds.token_secret_name,
        "account_id_len": len(creds.account_id),
        "zone": zone_info,
        "dns_records": dns_records,
        "pages_project_exists": project_name in pages_projects,
        "pages_projects_count": len(pages_projects),
    }


def deploy_pages(*, apply: bool = False, bind_domain: bool = True) -> dict[str, Any]:
    """Deploy site/dist to Cloudflare Pages and optionally bind cancerplebs.com DNS/domains."""
    configure_local_env()
    cfg = load_yaml("cloudflare.yaml")
    dist_path = REPO_ROOT / cfg["dist_dir"]
    if not (dist_path / "index.html").exists():
        raise FileNotFoundError(
            f"Built site missing at {dist_path / 'index.html'}. Run 'npm run build' in site/ first."
        )

    project_name = cfg["pages_project"]
    branch = cfg["production_branch"]
    domain = cfg["domain"]
    www_domain = cfg["www_domain"]
    pages_host = f"{project_name}.pages.dev"

    if not apply:
        return {
            "mode": "dry_run",
            "pages_project": project_name,
            "dist_dir": str(dist_path),
            "pages_host": pages_host,
            "custom_domains": [domain, www_domain] if bind_domain else [],
            "hint": "Pass --apply to execute deployment via Google Secret Manager.",
        }

    creds = load_cloudflare_credentials()

    # 1. Ensure Pages project exists
    st, existing = _cf_request(
        "GET", f"/accounts/{creds.account_id}/pages/projects/{project_name}", creds.api_token
    )
    if st != 200 or not existing.get("success"):
        c_st, created = _cf_request(
            "POST",
            f"/accounts/{creds.account_id}/pages/projects",
            creds.api_token,
            json_body={"name": project_name, "production_branch": branch},
        )
        if c_st not in (200, 201) or not created.get("success"):
            raise RuntimeError(f"Failed creating Pages project '{project_name}': {created}")

    # 2. Deploy static build with wrangler (credentials injected strictly via child env)
    wrangler_bin = REPO_ROOT / "site" / "node_modules" / ".bin" / "wrangler"
    if not wrangler_bin.exists():
        raise FileNotFoundError(f"Wrangler CLI not found at {wrangler_bin}. Run npm install in site/.")

    child_env = dict(os.environ)
    child_env["CLOUDFLARE_API_TOKEN"] = creds.api_token
    child_env["CLOUDFLARE_ACCOUNT_ID"] = creds.account_id
    child_env["WRANGLER_SEND_METRICS"] = "false"

    proc = subprocess.run(
        [
            str(wrangler_bin),
            "pages",
            "deploy",
            str(dist_path),
            f"--project-name={project_name}",
            f"--branch={branch}",
            "--commit-dirty=true",
        ],
        cwd=REPO_ROOT,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"wrangler pages deploy failed:\n{proc.stdout}\n{proc.stderr}")

    bound_domains: list[dict[str, Any]] = []
    dns_updates: list[dict[str, Any]] = []

    if bind_domain:
        # 3. Attach custom domains to Pages project
        for dom in (domain, www_domain):
            d_st, d_res = _cf_request(
                "POST",
                f"/accounts/{creds.account_id}/pages/projects/{project_name}/domains",
                creds.api_token,
                json_body={"name": dom},
            )
            bound_domains.append({"domain": dom, "status_code": d_st, "success": bool(d_res.get("success"))})

        # 4. Ensure proxied CNAME DNS records point to cancerplebs.pages.dev
        _, z_data = _cf_request("GET", f"/zones?name={domain}", creds.api_token)
        zones = z_data.get("result") or []
        if not zones:
            raise RuntimeError(f"Cloudflare zone '{domain}' not found.")
        zone_id = zones[0]["id"]
        _, cur_dns = _cf_request("GET", f"/zones/{zone_id}/dns_records", creds.api_token)
        existing_by_name = {
            (r["type"], r["name"]): r for r in (cur_dns.get("result") or [])
        }
        for rec_name in (domain, www_domain):
            payload = {
                "type": "CNAME",
                "name": rec_name,
                "content": pages_host,
                "ttl": 1,
                "proxied": True,
            }
            existing_rec = existing_by_name.get(("CNAME", rec_name))
            if existing_rec:
                if existing_rec["content"] != pages_host or not existing_rec.get("proxied"):
                    u_st, u_res = _cf_request(
                        "PUT",
                        f"/zones/{zone_id}/dns_records/{existing_rec['id']}",
                        creds.api_token,
                        json_body=payload,
                    )
                    dns_updates.append({"name": rec_name, "action": "updated", "ok": u_st == 200 and u_res.get("success")})
                else:
                    dns_updates.append({"name": rec_name, "action": "unchanged", "ok": True})
            else:
                c_st, c_res = _cf_request(
                    "POST",
                    f"/zones/{zone_id}/dns_records",
                    creds.api_token,
                    json_body=payload,
                )
                dns_updates.append({"name": rec_name, "action": "created", "ok": c_st == 200 and c_res.get("success")})

    return {
        "mode": "applied",
        "pages_project": project_name,
        "pages_url": f"https://{pages_host}",
        "custom_url": f"https://{domain}",
        "bound_domains": bound_domains,
        "dns_updates": dns_updates,
        "wrangler_output_tail": proc.stdout.strip().splitlines()[-6:],
    }
