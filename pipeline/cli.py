"""Unified CLI for cancerplebs.com (OpenProstateAtlas)."""

from __future__ import annotations

import json
import resource

import typer
from rich import print_json

from pipeline.cohorts.subtypes import run_cohort_harmonization
from pipeline.deploy.cloudflare import (
    check_cloudflare,
    deploy_edge_api,
    deploy_pages,
    seed_hypotheses_remote,
)
from pipeline.dna.analyze_dna import analyze_dna_cohorts
from pipeline.dna.hypothesis_generator import generate_hypothesis_queue
from pipeline.dna.ingest_dna_cohorts import ingest_dna_cohorts
from pipeline.enrich.clinical_trials import refresh_clinical_trials
from pipeline.enrich.daily_log import write_daily_log
from pipeline.enrich.europe_pmc import refresh_europe_pmc
from pipeline.export.release import collect_top_terms_for_enrichment, export_release
from pipeline.ingest.cbioportal import ingest_cbioportal
from pipeline.ingest.depmap_dropin import ingest_depmap_dropin
from pipeline.ingest.gdsc import ingest_gdsc
from pipeline.ingest.hpa_clinvar import ingest_hpa_clinvar
from pipeline.ingest.opentargets_chembl import ingest_opentargets_chembl
from pipeline.ingest.sanger import ingest_sanger
from pipeline.molecules.run import run_molecules_pipeline
from pipeline.qc.gates import evaluate_qc_gates
from pipeline.scoring.drugs import score_drugs
from pipeline.scoring.targets import score_targets
from pipeline.utils.paths import configure_local_env

app = typer.Typer(
    name="opa",
    help="cancerplebs.com (OpenProstateAtlas) deterministic computational oncology CLI.",
    no_args_is_help=True,
)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


@app.command("ingest")
def cmd_ingest(
    force: bool = typer.Option(False, "--force", help="Re-download cached raw archives."),
    cleanup_raw: bool = typer.Option(False, "--cleanup-raw", help="Delete heavy raw Sanger zips after Parquet slicing."),
) -> None:
    """Ingest all 100% open multi-omic datasets into compact prostate Parquet tables."""
    configure_local_env()
    out = {
        "sanger": ingest_sanger(force=force, cleanup_raw=cleanup_raw),
        "gdsc": ingest_gdsc(force=force),
        "depmap_dropin": ingest_depmap_dropin(),
        "hpa_clinvar": ingest_hpa_clinvar(force=force),
        "opentargets_chembl": ingest_opentargets_chembl(),
        "cbioportal": ingest_cbioportal(),
        "peak_rss_mb": _peak_rss_mb(),
    }
    print_json(json.dumps(out))


@app.command("cohorts")
def cmd_cohorts() -> None:
    """Harmonize prostate cell lines & 4 patient tumor cohorts into 5 subtypes."""
    configure_local_env()
    print_json(json.dumps(run_cohort_harmonization()))


@app.command("score")
def cmd_score() -> None:
    """Run Track A (novel genetic targets) & Track B (drug repurposing) scoring."""
    configure_local_env()
    out = {"targets": score_targets(), "drugs": score_drugs(), "peak_rss_mb": _peak_rss_mb()}
    print_json(json.dumps(out))


@app.command("enrich")
def cmd_enrich() -> None:
    """Refresh live ClinicalTrials.gov v2 & Europe PMC citations for all top candidates."""
    configure_local_env()
    terms = collect_top_terms_for_enrichment()
    out = {
        "clinical_trials": refresh_clinical_trials(terms),
        "europe_pmc": refresh_europe_pmc(terms),
    }
    print_json(json.dumps(out))


@app.command("qc")
def cmd_qc() -> None:
    """Run strict positive-control & pan-essentiality scientific QC gates."""
    configure_local_env()
    rep = evaluate_qc_gates()
    print_json(json.dumps(rep))
    if rep["status"] != "PASS":
        raise typer.Exit(code=1)


@app.command("export")
def cmd_export(
    allow_failed_qc: bool = typer.Option(False, "--allow-failed-qc", help="Export even if QC gates failed (debug only)."),
) -> None:
    """Export release JSONs, ~150+ wet-lab dossiers, and bulk CSV/Parquet files to site/."""
    configure_local_env()
    print_json(json.dumps(export_release(allow_failed_qc=allow_failed_qc)))


@app.command("molecules")
def cmd_molecules() -> None:
    """Build 36-lead prostate structural atlas, 4 vector figures, offline 3D WebGL2 station & notebook."""
    configure_local_env()
    print_json(json.dumps(run_molecules_pipeline()))


@app.command("daily-update")
def cmd_daily_update() -> None:
    """Run daily 24-hour ClinicalTrials.gov + Europe PMC diff, structural station refresh, and lab log."""
    configure_local_env()
    terms = collect_top_terms_for_enrichment()
    ct = refresh_clinical_trials(terms)
    ep = refresh_europe_pmc(terms)
    exp = export_release(allow_failed_qc=False)
    mol_summary = run_molecules_pipeline()["summary"]
    log_entry = write_daily_log()
    print_json(
        json.dumps(
            {
                "clinical_trials": ct,
                "europe_pmc": ep,
                "export": exp,
                "molecules": mol_summary,
                "daily_log_date": log_entry["date"],
            }
        )
    )


@app.command("run-all")
def cmd_run_all(
    cleanup_raw: bool = typer.Option(False, "--cleanup-raw", help="Prune heavy raw archives after slicing."),
) -> None:
    """Run end-to-end ingestion, cohort harmonization, scoring, QC, enrichment, export, and daily log."""
    configure_local_env()
    ing = {
        "sanger": ingest_sanger(cleanup_raw=cleanup_raw),
        "gdsc": ingest_gdsc(),
        "depmap_dropin": ingest_depmap_dropin(),
        "hpa_clinvar": ingest_hpa_clinvar(),
        "opentargets_chembl": ingest_opentargets_chembl(),
        "cbioportal": ingest_cbioportal(),
    }
    coh = run_cohort_harmonization()
    sc = {"targets": score_targets(), "drugs": score_drugs()}
    qc = evaluate_qc_gates()
    if qc["status"] != "PASS":
        print_json(json.dumps({"qc": qc, "peak_rss_mb": _peak_rss_mb()}))
        raise typer.Exit(code=1)
    terms = collect_top_terms_for_enrichment()
    enr = {
        "clinical_trials": refresh_clinical_trials(terms),
        "europe_pmc": refresh_europe_pmc(terms),
    }
    exp = export_release(allow_failed_qc=False)
    mol_res = run_molecules_pipeline()
    daily = write_daily_log()
    print_json(
        json.dumps(
            {
                "ingest": ing,
                "cohorts_cell_lines": {k: v["evidence_mode"] for k, v in coh["cell_lines"].items()},
                "scoring_counts": {k: v["total_genes_scored"] for k, v in sc["targets"].items()},
                "qc": {"status": qc["status"], "passed": qc["passed"], "total": qc["total"]},
                "enrich": enr,
                "export": exp,
                "molecules": mol_res["summary"],
                "daily_log": daily["date"],
                "peak_rss_mb": _peak_rss_mb(),
            }
        )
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


@app.command("deploy-worker")
def cmd_deploy_worker(
    apply: bool = typer.Option(False, "--apply", help="Provision D1/R2/KV and deploy api.cancerplebs.com Worker."),
) -> None:
    """Provision Cloudflare Edge Backend (Workers, D1, R2, KV) and deploy api.cancerplebs.com."""
    configure_local_env()
    res = deploy_edge_api(apply=apply)
    print_json(json.dumps(res))


@app.command("dna-run")
def cmd_dna_run(
    seed_remote: bool = typer.Option(True, "--seed-remote/--local-only", help="Seed generated hypotheses to api.cancerplebs.com."),
) -> None:
    """Ingest 3,161+ additional DNA tumors (5,678 total), run DNA discovery, and seed 100+ hypotheses."""
    configure_local_env()
    ing = ingest_dna_cohorts()
    ana = analyze_dna_cohorts()
    hyps = generate_hypothesis_queue()
    seeded = seed_hypotheses_remote(hyps) if seed_remote else {"skipped": True}
    print_json(json.dumps({"ingest": ing, "analysis": ana, "hypotheses_generated": len(hyps), "seeded": seeded}))


if __name__ == "__main__":
    app()
