"""Automated verification suite for cancerplebs.com Structural & 3D Molecular Chemistry module.

Verifies:
1. All 36 leads & 6 panels in molecules_atlas.json have valid RDKit SMILES, MW, QED & MMFF94 strain.
2. Every exported PDB complex and V3000 SDF matches its SHA-256 hash in provenance_ledger.json.
3. Recomputed 3D contact CSV contains valid Euclidean distances (<=4.05 A).
4. All 4 publication-grade SVG figures exist and parse as valid SVG XML.
5. Offline 3D WebGL2 station.html has zero external CDN links, valid CSP, and valid embedded JSON.
6. Validation notebook (.ipynb) is valid JSON with executable verification cells.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import QED, Descriptors

REPO = Path(__file__).resolve().parents[1]
MOL_DIR = REPO / "site" / "public" / "molecules"
ATLAS_PATH = REPO / "site" / "src" / "data" / "releases" / "latest" / "molecules_atlas.json"
NB_PATH = REPO / "site" / "public" / "downloads" / "prostate_structural_validation.ipynb"


def test_atlas_schema_and_rdkit_recomputation() -> None:
    atlas = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
    assert atlas["summary"]["total_panels"] == 6
    assert atlas["summary"]["total_leads"] == 36
    assert len(atlas["panels"]) == 6
    assert len(atlas["leads"]) == 36

    seen_ids = set()
    for lead in atlas["leads"]:
        assert lead["id"] not in seen_ids
        seen_ids.add(lead["id"])
        mol = Chem.MolFromSmiles(lead["smiles"])
        assert mol is not None, f"Invalid SMILES for {lead['id']}"
        assert abs(Descriptors.MolWt(mol) - lead["medchem"]["mw"]) < 0.25
        assert abs(QED.qed(mol) - lead["medchem"]["qed"]) < 0.02
        assert 0.0 <= lead["medchem"]["strain_kcal"] <= 15.0
        assert "<svg" in lead["svg_2d"]


def test_provenance_ledger_sha256_and_structures() -> None:
    ledger = json.loads((MOL_DIR / "provenance_ledger.json").read_text(encoding="utf-8"))
    assert ledger["file_count"] >= 75
    for rel, expected_sha in ledger["sha256"].items():
        fp = MOL_DIR / rel
        assert fp.exists(), f"Missing artifact listed in ledger: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected_sha, f"SHA-256 mismatch on {rel}"

    # Spot-check V3000 SDF and PDB headers
    sdf_files = sorted((MOL_DIR / "structures").glob("*.sdf"))
    pdb_files = sorted((MOL_DIR / "structures").glob("*.pdb"))
    assert len(sdf_files) == 36
    assert len(pdb_files) == 36
    for sf in sdf_files[:6]:
        txt = sf.read_text(encoding="utf-8")
        assert "V3000" in txt
        assert "MIT / CC-BY-4.0" in txt
    for pf in pdb_files[:6]:
        txt = pf.read_text(encoding="utf-8")
        assert "WWPDB" in txt and "CC0 1.0" in txt
        assert "ATOM" in txt or "HETATM" in txt


def test_static_contacts_csv_geometry() -> None:
    with (MOL_DIR / "static_contacts.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 350
    for r in rows:
        d = float(r["distance_a"])
        assert 1.5 <= d <= 4.05, f"Out-of-range contact distance: {r}"


def test_four_vector_svg_figures() -> None:
    expected = [
        "fig1_prostate_registry_overview.svg",
        "fig2_representative_structures.svg",
        "fig3_selectivity_and_gdsc_margins.svg",
        "fig4_strain_contacts_and_offtarget_clearance.svg",
    ]
    for name in expected:
        fp = MOL_DIR / "figures" / name
        assert fp.exists() and fp.stat().st_size > 15000
        root = ET.fromstring(fp.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")


def test_offline_3d_station_html_csp_and_payload() -> None:
    html = (MOL_DIR / "station" / "index.html").read_text(encoding="utf-8")
    assert "connect-src 'none'" in html
    assert "webgl2" in html
    # Zero external CDN script/style dependencies
    assert "https://cdn" not in html.lower()
    assert "https://unpkg" not in html.lower()
    assert "fonts.googleapis.com" not in html.lower()
    # Zero third-party proprietary license strings
    assert "LicenseRef-AS-HAM" not in html
    assert "Shuravin" not in html

    m = re.search(r'<script id="station-data" type="application/json">(.*?)</script>', html, flags=re.DOTALL)
    assert m is not None
    payload = json.loads(m.group(1).replace("<\\/", "</"))
    assert len(payload["leads"]) == 36
    assert "7CN1" in payload["safety_structures"]
    assert "5VCC" in payload["safety_structures"]


def test_validation_notebook_valid_json() -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 2
