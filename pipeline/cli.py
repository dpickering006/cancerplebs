"""Unified CLI for cancerplebs.com (OpenProstateAtlas)."""

from __future__ import annotations

import json

import typer
from rich import print_json

from pipeline.deploy.cloudflare import check_cloudflare, deploy_pages
from pipeline.utils.paths import configure_local_env

app = typer.Typer(
    name="opa",
    help="cancerplebs.com (OpenProstateAtlas) deterministic computational oncology CLI.",
    no_args_is_help=True,
)


@app.command("check-cloudflare")
def cmd_check_cloudflare() -> None:
    """Read-only verification of GSM credentials, cancerplebs.com zone, and Pages API."""
    configure_local_env()
    res = check_cloudflare()
    print_json(json.dumps(res))
    if not res["ok"]:
        raise typer.Exit(code=1)


@app.command("deploy-pages")
def cmd_deploy_pages(
    apply: bool = typer.Option(False, "--apply", help="Execute live Cloudflare Pages & DNS deploy."),
    bind_domain: bool = typer.Option(True, "--bind-domain/--no-bind-domain", help="Bind cancerplebs.com custom domains & DNS."),
) -> None:
    """Deploy built Astro site (site/dist) to Cloudflare Pages via Google Secret Manager."""
    configure_local_env()
    res = deploy_pages(apply=apply, bind_domain=bind_domain)
    print_json(json.dumps(res))


if __name__ == "__main__":
    app()
