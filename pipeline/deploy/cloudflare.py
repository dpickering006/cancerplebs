"""Cloudflare Pages & DNS operations using Google Secret Manager (zero secrets on disk)."""

from __future__ import annotations

import json
import os
import secrets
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


def ensure_gsm_secret(secret_name: str, gcp_project: str) -> str:
    """Read an existing GSM secret or create a fresh 32-byte random secret strictly in GSM (never on disk)."""
    existing = _access_gsm_secret(secret_name, gcp_project)
    if existing:
        return existing
    new_val = secrets.token_hex(32)
    create_p = subprocess.run(
        [
            "gcloud",
            "secrets",
            "create",
            secret_name,
            f"--project={gcp_project}",
            "--replication-policy=automatic",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    # Secret might already exist without an enabled version
    if create_p.returncode != 0 and "ALREADY_EXISTS" not in create_p.stderr:
        raise RuntimeError(f"Failed creating GSM secret {secret_name}: {create_p.stderr}")
    add_p = subprocess.run(
        [
            "gcloud",
            "secrets",
            "versions",
            "add",
            secret_name,
            f"--project={gcp_project}",
            "--data-file=-",
        ],
        input=new_val,
        capture_output=True,
        text=True,
        check=False,
    )
    if add_p.returncode != 0:
        raise RuntimeError(f"Failed adding GSM secret version for {secret_name}: {add_p.stderr}")
    return new_val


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


def _load_token_from_list(secret_names: list[str]) -> CloudflareCredentials:
    cfg = load_yaml("cloudflare.yaml")
    gcp_project = cfg["gcp_project"]
    account_id = _access_gsm_secret(cfg["account_id_secret"], gcp_project)
    if not account_id:
        raise RuntimeError(
            f"Could not read GSM secret '{cfg['account_id_secret']}' in project '{gcp_project}'."
        )

    for sec_name in secret_names:
        token = _access_gsm_secret(sec_name, gcp_project)
        if not token:
            continue
        for verify_path in ("/user/tokens/verify", f"/accounts/{account_id}/tokens/verify"):
            status, data = _cf_request("GET", verify_path, token)
            if status == 200 and data.get("success") and data.get("result", {}).get("status") == "active":
                return CloudflareCredentials(
                    account_id=account_id,
                    api_token=token,
                    token_secret_name=sec_name,
                    gcp_project=gcp_project,
                )

    raise RuntimeError(f"No active Cloudflare API token found among GSM secrets {secret_names}.")


def load_cloudflare_credentials() -> CloudflareCredentials:
    cfg = load_yaml("cloudflare.yaml")
    return _load_token_from_list(cfg["api_token_secrets"])


def load_edge_credentials() -> CloudflareCredentials:
    cfg = load_yaml("cloudflare.yaml")
    return _load_token_from_list(cfg.get("edge_api_token_secrets", cfg["api_token_secrets"]))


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


def deploy_edge_api(*, apply: bool = False) -> dict[str, Any]:
    """Provision Cloudflare D1, R2, KV, schema, secrets, and deploy worker to https://api.cancerplebs.com."""
    configure_local_env()
    cfg = load_yaml("cloudflare.yaml")
    worker_dir = REPO_ROOT / "worker"
    wrangler_bin = worker_dir / "node_modules" / ".bin" / "wrangler"

    worker_name = cfg["worker_name"]
    d1_name = cfg["d1_database_name"]
    r2_name = cfg["r2_bucket_name"]
    kv_title = cfg["kv_namespace_title"]
    api_domain = cfg["api_domain"]

    if not apply:
        return {
            "mode": "dry_run",
            "worker_name": worker_name,
            "api_domain": api_domain,
            "d1_database_name": d1_name,
            "r2_bucket_name": r2_name,
            "kv_namespace_title": kv_title,
        }

    if not wrangler_bin.exists():
        raise FileNotFoundError(f"Wrangler CLI not found at {wrangler_bin}. Run npm install in worker/.")

    creds = load_edge_credentials()
    acct = creds.account_id
    tok = creds.api_token

    # 1. Ensure D1 database
    _, d1_list = _cf_request("GET", f"/accounts/{acct}/d1/database", tok)
    d1_match = next((d for d in (d1_list.get("result") or []) if d.get("name") == d1_name), None)
    if d1_match:
        d1_id = d1_match["uuid"]
    else:
        st, created = _cf_request("POST", f"/accounts/{acct}/d1/database", tok, json_body={"name": d1_name})
        if st not in (200, 201) or not created.get("success"):
            raise RuntimeError(f"Failed creating D1 database {d1_name}: {created}")
        d1_id = created["result"]["uuid"]

    # 2. Ensure R2 bucket
    _, r2_list = _cf_request("GET", f"/accounts/{acct}/r2/buckets", tok)
    buckets = (r2_list.get("result") or {}).get("buckets") or []
    if not any(b.get("name") == r2_name for b in buckets):
        st, created = _cf_request("POST", f"/accounts/{acct}/r2/buckets", tok, json_body={"name": r2_name})
        if st not in (200, 201) or not created.get("success"):
            raise RuntimeError(f"Failed creating R2 bucket {r2_name}: {created}")

    # 3. Ensure KV namespace
    _, kv_list = _cf_request("GET", f"/accounts/{acct}/storage/kv/namespaces?per_page=100", tok)
    kv_match = next((k for k in (kv_list.get("result") or []) if k.get("title") == kv_title), None)
    if kv_match:
        kv_id = kv_match["id"]
    else:
        st, created = _cf_request("POST", f"/accounts/{acct}/storage/kv/namespaces", tok, json_body={"title": kv_title})
        if st not in (200, 201) or not created.get("success"):
            raise RuntimeError(f"Failed creating KV namespace {kv_title}: {created}")
        kv_id = created["result"]["id"]

    # 4. Write wrangler.toml (non-secret binding IDs only — never tokens!)
    wrangler_toml = f'''name = "{worker_name}"
main = "src/index.ts"
compatibility_date = "2025-04-10"
workers_dev = true

routes = [
  {{ pattern = "{api_domain}", custom_domain = true }}
]

[[d1_databases]]
binding = "DB"
database_name = "{d1_name}"
database_id = "{d1_id}"

[[r2_buckets]]
binding = "ARTIFACTS"
bucket_name = "{r2_name}"

[[kv_namespaces]]
binding = "CACHE"
id = "{kv_id}"
'''
    (worker_dir / "wrangler.toml").write_text(wrangler_toml, encoding="utf-8")

    child_env = dict(os.environ)
    child_env["CLOUDFLARE_API_TOKEN"] = tok
    child_env["CLOUDFLARE_ACCOUNT_ID"] = acct
    child_env["WRANGLER_SEND_METRICS"] = "false"

    # 5. Apply D1 schema remotely
    p_schema = subprocess.run(
        [str(wrangler_bin), "d1", "execute", d1_name, "--remote", "--file=schema.sql", "--yes"],
        cwd=worker_dir,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if p_schema.returncode != 0:
        raise RuntimeError(f"D1 schema apply failed:\n{p_schema.stdout}\n{p_schema.stderr}")

    # 6. Deploy Worker
    p_dep = subprocess.run(
        [str(wrangler_bin), "deploy"],
        cwd=worker_dir,
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if p_dep.returncode != 0:
        raise RuntimeError(f"Worker deploy failed:\n{p_dep.stdout}\n{p_dep.stderr}")

    # 7. Sync HMAC & Admin Seed secrets strictly from GSM -> Worker secrets (never on disk!)
    hmac_secret = ensure_gsm_secret("cancerplebs-gateway-hmac-secret", creds.gcp_project)
    admin_seed_token = ensure_gsm_secret("cancerplebs-admin-seed-token", creds.gcp_project)

    for s_name, s_val in [
        ("GATEWAY_HMAC_SECRET", hmac_secret),
        ("ADMIN_SEED_TOKEN", admin_seed_token),
    ]:
        p_sec = subprocess.run(
            [str(wrangler_bin), "secret", "put", s_name],
            input=s_val,
            cwd=worker_dir,
            env=child_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if p_sec.returncode != 0:
            raise RuntimeError(f"Failed setting Worker secret {s_name}:\n{p_sec.stdout}\n{p_sec.stderr}")

    return {
        "mode": "applied",
        "worker_name": worker_name,
        "api_url": f"https://{api_domain}",
        "d1_database_name": d1_name,
        "d1_id_prefix": d1_id[:8],
        "r2_bucket_name": r2_name,
        "kv_id_prefix": kv_id[:8],
        "wrangler_tail": p_dep.stdout.strip().splitlines()[-6:],
    }


def seed_hypotheses_remote(hypotheses: list[dict[str, Any]]) -> dict[str, Any]:
    """Push auto-mined DNA & omics hypotheses to https://api.cancerplebs.com/v1/admin/seed."""
    cfg = load_yaml("cloudflare.yaml")
    admin_token = ensure_gsm_secret("cancerplebs-admin-seed-token", cfg["gcp_project"])
    api_url = f"https://{cfg['api_domain']}/v1/admin/seed"
    seeded_total = 0
    # Batch 25 hypotheses per POST to stay fast & well within Worker CPU limits
    with httpx.Client(timeout=45.0) as client:
        for i in range(0, len(hypotheses), 25):
            batch = hypotheses[i : i + 25]
            resp = client.post(
                api_url,
                headers={"X-Admin-Seed-Token": admin_token, "Content-Type": "application/json"},
                content=json.dumps({"hypotheses": batch}),
            )
            resp.raise_for_status()
            seeded_total += int(resp.json().get("seeded", 0))
    return {"ok": True, "api_url": api_url, "seeded_total": seeded_total}
