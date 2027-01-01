"""Generate 4 publication-grade vector SVG (+ PNG) figures for cancerplebs.com /molecules/.

100% original MIT-licensed visualization module using Matplotlib + RDKit MolDraw2DSVG.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

from pipeline.utils.paths import SITE_DATA_DIR, SITE_MOLECULES_DIR

PANEL_COLORS = {
    "P01": "#087669",  # deep teal - AR
    "P02": "#1d4ed8",  # royal blue - HRD
    "P03": "#7c3aed",  # violet - CDK4/6
    "P04": "#b45309",  # amber - EZH2/BET
    "P05": "#be185d",  # rose - PI3K/AKT
    "P06": "#0f766e",  # slate-teal - Apoptosis/PSMA
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#fcfcfa",
        "axes.facecolor": "#ffffff",
        "svg.fonttype": "none",
    }
)


def _fig1_registry_overview(atlas: dict[str, Any], out_dir: Path) -> Path:
    """Fig 1: 6-Panel Structural Registry & Multi-Omic Readiness Matrix (36 leads)."""
    leads = atlas["leads"]
    panels = {p["id"]: p for p in atlas["panels"]}

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#fcfcfa")

    for idx, pid in enumerate(["P01", "P02", "P03", "P04", "P05", "P06"]):
        ax = axes[idx // 3][idx % 3]
        p = panels[pid]
        pleads = [item for item in leads if item["panel_id"] == pid]
        y_pos = np.arange(len(pleads))[::-1]
        scores = [item["readiness_score"] for item in pleads]
        col = PANEL_COLORS[pid]

        bars = ax.barh(y_pos, scores, height=0.62, color=col, alpha=0.84, edgecolor="#1e293b", linewidth=0.5)
        ax.set_xlim(0, 146)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{item['id']}  {item['name'][:14]}" for item in pleads], fontsize=8.5, fontweight="bold", color="#0f172a")
        ax.set_title(f"{pid}: {p['short_name']}", fontsize=10.5, fontweight="bold", color=col, loc="left", pad=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Structural-Multiomic Readiness (0-100)", fontsize=7.8, color="#475569")

        for bar, item in zip(bars, pleads):
            w = bar.get_width()
            pdb = item["primary_pdb"]
            ph = f"P{item['clinical_phase']}" if item["clinical_phase"] < 4 else "FDA"
            m = item["gdsc"]["selectivity_margin_fold"]
            m_txt = f"{m:.1f}x" if m is not None else "no-GDSC"
            ax.text(
                w + 1.8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.0f} | {pdb} | {ph} | {m_txt}",
                va="center",
                ha="left",
                fontsize=7.0,
                family="DejaVu Sans Mono",
                color="#334155",
            )

    fig.suptitle(
        "cancerplebs.com Structural Registry — 36 Prostate Oncology Leads Across 6 Panels & 37 CC0 wwPDB Crystals",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    fig.text(
        0.5,
        0.948,
        "Readiness combines experimental GDSC malignant/benign margin, HPA vital-organ safety, CRISPR pan-essentiality, QED, wwPDB H-bonds & hERG/CYP3A4 clearance",
        ha="center",
        fontsize=9.0,
        color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.935])
    svg_path = out_dir / "fig1_prostate_registry_overview.svg"
    png_path = out_dir / "fig1_prostate_registry_overview.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=150)
    plt.close(fig)
    return svg_path


def _fig2_representative_structures(atlas: dict[str, Any], out_dir: Path) -> Path:
    """Fig 2: Crisp 4x3 RDKit 2D Vector Grid of 12 Representative Leads (2 per panel)."""
    leads = atlas["leads"]
    # Pick 2 signature leads per panel (12 total)
    pick_ids = [
        "P01_01", "P01_06",
        "P02_01", "P02_06",
        "P03_01", "P03_04",
        "P04_01", "P04_03",
        "P05_01", "P05_04",
        "P06_01", "P06_04",
    ]
    by_id = {item["id"]: item for item in leads}
    chosen = [by_id[i] for i in pick_ids if i in by_id]

    cols, rows = 4, 3
    card_w, card_h = 310, 228
    pad_x, pad_y = 18, 18
    header_h = 68
    total_w = cols * card_w + (cols + 1) * pad_x
    total_h = header_h + rows * card_h + (rows + 1) * pad_y

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w}" height="{total_h}">',
        f'<rect width="{total_w}" height="{total_h}" fill="#fcfcfa"/>',
        '<text x="24" y="30" font-family="DejaVu Sans, sans-serif" font-size="18" font-weight="bold" fill="#0f172a">Representative Prostate Oncology Scaffolds Across Structural Panels P01–P06</text>',
        '<text x="24" y="50" font-family="DejaVu Sans, sans-serif" font-size="11.5" fill="#475569">Pure RDKit 2D vector depictions · Experimental CC0 wwPDB co-crystal ID · MW · cLogP · QED · MMFF94 conformational strain · GDSC IC50</text>',
    ]

    for idx, item in enumerate(chosen):
        r, c = idx // cols, idx % cols
        x0 = pad_x + c * (card_w + pad_x)
        y0 = header_h + pad_y + r * (card_h + pad_y)
        col = PANEL_COLORS[item["panel_id"]]

        mol = Chem.MolFromSmiles(item["smiles"])
        AllChem.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(card_w - 16, 134)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        opts.bondLineWidth = 1.5
        opts.padding = 0.08
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        inner = drawer.GetDrawingText()
        inner = re.sub(r"<\?xml[^>]*\?>\s*", "", inner)
        # Extract inner <svg> body cleanly
        m_body = re.search(r"<svg[^>]*>(.*)</svg>", inner, flags=re.DOTALL)
        mol_body = m_body.group(1) if m_body else ""

        mc = item["medchem"]
        pr = item["primary_complex"]
        gdsc_txt = (
            f"GDSC {item['gdsc']['malignant_min_ic50_uM']} µM"
            if item["gdsc"]["malignant_min_ic50_uM"] is not None
            else f"Phase {item['clinical_phase']}"
        )

        parts.append(
            f'<g transform="translate({x0},{y0})">'
            f'<rect width="{card_w}" height="{card_h}" rx="6" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>'
            f'<rect width="{card_w}" height="28" rx="6" fill="{col}" fill-opacity="0.10"/>'
            f'<rect y="22" width="{card_w}" height="6" fill="{col}" fill-opacity="0.10"/>'
            f'<text x="10" y="18" font-family="DejaVu Sans Mono, monospace" font-size="11" font-weight="bold" fill="{col}">{item["id"]} · {item["name"]}</text>'
            f'<text x="{card_w-10}" y="18" text-anchor="end" font-family="DejaVu Sans Mono, monospace" font-size="10" fill="#334155">{item["target_gene"]} · {item["primary_pdb"]}</text>'
            f'<g transform="translate(8,32)">{mol_body}</g>'
            f'<line x1="10" y1="172" x2="{card_w-10}" y2="172" stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="10" y="189" font-family="DejaVu Sans Mono, monospace" font-size="9.6" fill="#0f172a">MW {mc["mw"]:.0f} Da · cLogP {mc["clogp"]:.1f} · TPSA {mc["tpsa"]:.0f} · QED {mc["qed"]:.2f}</text>'
            f'<text x="10" y="205" font-family="DejaVu Sans Mono, monospace" font-size="9.4" fill="#475569">Strain {mc["strain_kcal"]:.2f} kcal/mol · HB {pr["n_hbonds"]} · {gdsc_txt}</text>'
            f'<text x="10" y="220" font-family="DejaVu Sans, sans-serif" font-size="8.8" fill="#64748b">hERG {mc["herg_risk_flag"]} ({mc["herg_clearance_score"]:.0f}) · CYP3A4 {mc["cyp3a4_risk_flag"]} ({mc["cyp3a4_clearance_score"]:.0f})</text>'
            f"</g>"
        )

    parts.append("</svg>")
    svg_path = out_dir / "fig2_representative_structures.svg"
    svg_path.write_text("\n".join(parts), encoding="utf-8")
    return svg_path


def _fig3_selectivity_and_gdsc_margins(atlas: dict[str, Any], out_dir: Path) -> Path:
    """Fig 3: GDSC Malignant vs Benign Therapeutic Margin & HPA vs CRISPR Safety Quadrant."""
    leads = atlas["leads"]
    with_margin = [
        item for item in leads if item["gdsc"]["selectivity_margin_fold"] is not None
    ]
    with_margin.sort(key=lambda item: item["gdsc"]["selectivity_margin_fold"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.8), dpi=160, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#fcfcfa")

    # Left panel: log2(Benign_min / Malignant_min IC50)
    def _short_line(s: str | None) -> str:
        if not s:
            return "n/a"
        return s.replace("-Clone-FGC", "").replace("NCI-H660", "H660")

    names = [f"{item['id']} {item['name']} ({_short_line(item['gdsc']['malignant_best_line'])})" for item in with_margin]
    log2_m = [math.log2(max(0.05, item["gdsc"]["selectivity_margin_fold"])) for item in with_margin]
    colors = [
        "#087669" if v >= 1.0 else ("#d97706" if v >= 0.0 else "#dc2626")
        for v in log2_m
    ]
    y = np.arange(len(with_margin))
    ax1.barh(y, log2_m, color=colors, alpha=0.86, edgecolor="#1e293b", linewidth=0.5, height=0.68)
    ax1.axvline(0.0, color="#0f172a", linewidth=1.2)
    ax1.axvline(1.0, color="#087669", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xlim(-4.6, 10.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.0, family="DejaVu Sans Mono")
    ax1.set_xlabel("log2 ( Benign Min IC50 / Malignant Min IC50 )  [ >0 = Malignant-Selective | <0 = Benign Collapse ]", fontsize=8.3, fontweight="bold")
    ax1.set_title("A. Experimental GDSC1/2 Prostate Selectivity Margin vs Benign (BPH-1 / PWR-1E)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for yi, v, item in zip(y, log2_m, with_margin):
        m = item["gdsc"]["selectivity_margin_fold"]
        ha = "left" if v >= 0 else "right"
        off = 0.14 if v >= 0 else -0.14
        ax1.text(v + off, yi, f"{m:.2f}x", va="center", ha=ha, fontsize=7.5, family="DejaVu Sans Mono", color="#0f172a")

    # Right panel: Unique target genes HPA vital_rna_max_ntpm vs Sanger CRISPR pan_essential_frac
    gene_pts: dict[str, tuple[float, float, str]] = {}
    for item in leads:
        g = item["target_gene"]
        vr = item["hpa"]["vital_rna_max_ntpm"]
        pe = item["crispr"]["pan_essential_frac"]
        if vr is not None and pe is not None and g not in gene_pts:
            gene_pts[g] = (float(vr), float(pe), item["panel_id"])

    x_thresh = math.log10(35.0 + 1.0)
    # Shaded safe quadrant in log10(nTPM+1) coordinates!
    ax2.fill_between([0.0, x_thresh], [-0.04, -0.04], [0.30, 0.30], color="#10b981", alpha=0.11, label="Clean Window (HPA <=35 nTPM & pan_ess <=0.30)")
    ax2.axvline(x_thresh, color="#087669", linestyle="--", linewidth=0.9, alpha=0.65)
    ax2.axhline(0.30, color="#087669", linestyle="--", linewidth=0.9, alpha=0.65)

    custom_off = {
        "MTOR": (6, 4),
        "ATR": (6, -10),
        "BRD4": (6, 3),
        "AURKA": (6, 3),
        "PIK3CA": (6, 5),
        "CDK2": (6, -10),
        "MCL1": (-42, 6),
        "CDK4": (6, 3),
        "MDM2": (6, 3),
        "EZH2": (8, 12),
        "MET": (-32, 10),
        "BCL2": (10, -2),
        "AR": (-22, -12),
        "PARP1": (8, -12),
        "AKT1": (8, 18),
        "CYP17A1": (8, -16),
        "FOLH1": (-40, -2),
        "TNKS": (8, 4),
    }

    for g, (vr, pe, pid) in gene_pts.items():
        x_plot = math.log10(max(0.0, vr) + 1.0)
        ax2.scatter(x_plot, pe, s=86, color=PANEL_COLORS[pid], edgecolor="#0f172a", linewidth=0.8, zorder=4)
        dx, dy = custom_off.get(g, (6, 4))
        ax2.annotate(
            g,
            (x_plot, pe),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6} if abs(dx) > 10 or abs(dy) > 10 else None,
        )

    xticks_raw = [0, 5, 15, 35, 100, 300, 700]
    ax2.set_xticks([math.log10(v + 1.0) for v in xticks_raw])
    ax2.set_xticklabels([str(v) for v in xticks_raw], fontsize=8.0)
    ax2.set_xlim(-0.08, 3.05)
    ax2.set_ylim(-0.04, 0.96)
    ax2.set_xlabel("HPA Vital-Organ Max Expression (nTPM, log scale)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Sanger CRISPR Pan-Essentiality Fraction (0 = Selective, 1 = Pan-Toxic)", fontsize=8.8, fontweight="bold")
    ax2.set_title("B. Target Safety Ceiling: HPA Normal Organs vs Pan-Essentiality", fontsize=10.5, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Therapeutic Window Audit: Honest Experimental Separation of Selective Leads vs Toxic Failures",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    svg_path = out_dir / "fig3_selectivity_and_gdsc_margins.svg"
    png_path = out_dir / "fig3_selectivity_and_gdsc_margins.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=150)
    plt.close(fig)
    return svg_path


def _fig4_strain_contacts_and_offtarget(atlas: dict[str, Any], out_dir: Path) -> Path:
    """Fig 4: MMFF94 Strain vs Pocket Polar Contacts + Cardiac hERG (7CN1) / CYP3A4 (5VCC) Clearance."""
    leads = atlas["leads"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.6), dpi=160)
    fig.patch.set_facecolor("#fcfcfa")

    # Left panel: MMFF94 strain (kcal/mol) vs H-bonds + metal coords, sized by QED
    for pid in ["P01", "P02", "P03", "P04", "P05", "P06"]:
        sub = [item for item in leads if item["panel_id"] == pid]
        xs = [item["medchem"]["strain_kcal"] for item in sub]
        ys = [item["primary_complex"]["n_hbonds"] + item["primary_complex"]["n_metal_coords"] for item in sub]
        sz = [40 + 180 * item["medchem"]["qed"] for item in sub]
        ax1.scatter(xs, ys, s=sz, color=PANEL_COLORS[pid], alpha=0.82, edgecolor="#0f172a", linewidth=0.7, label=pid, zorder=4)

    annotate_offsets = {
        "P01_06": (8, 16),      # Abiraterone
        "P02_01": (8, -14),     # Olaparib
        "P03_01": (-72, 16),    # Abemaciclib
        "P04_01": (12, 2),      # Tazemetostat
        "P05_01": (-76, -16),   # Capivasertib
        "P05_04": (-58, 12),    # Alpelisib
        "P06_01": (-70, -14),   # Venetoclax
        "P06_06": (-118, -6),   # Vipivotide tetraxetan
    }
    for item in leads:
        if item["id"] in annotate_offsets:
            x = item["medchem"]["strain_kcal"]
            y = item["primary_complex"]["n_hbonds"] + item["primary_complex"]["n_metal_coords"]
            dx, dy = annotate_offsets[item["id"]]
            short_nm = "PSMA-617" if "Vipivotide" in item["name"] else item["name"]
            ax1.annotate(
                f"{short_nm} ({item['primary_pdb']})",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                fontweight="bold",
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.7},
            )

    ax1.axvline(3.5, color="#087669", linestyle="--", linewidth=0.9, alpha=0.65)
    ax1.text(3.7, 15.2, "Low-strain threshold (<3.5 kcal/mol)", fontsize=7.6, color="#087669")
    ax1.set_xlim(-0.6, 13.0)
    ax1.set_ylim(0.0, 17.5)
    ax1.set_xlabel("RDKit MMFF94s Conformational Strain Energy (kcal/mol)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Experimental wwPDB Polar H-Bonds + Metal Coordinations", fontsize=8.8, fontweight="bold")
    ax1.set_title("A. 3D Conformational Strain vs Crystallographic Pocket Contacts (size = QED)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(title="Panel", ncol=3, fontsize=7.6, title_fontsize=7.8, loc="upper left", bbox_to_anchor=(0.01, 0.99))

    # Right panel: hERG (7CN1) vs CYP3A4 (5VCC) clearance scores across all 36 leads
    ax2.fill_between([65, 102], [65, 65], [102, 102], color="#10b981", alpha=0.10, label="Dual Low-Risk Clearance (>=65)")
    ax2.axvline(65, color="#087669", linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.axhline(65, color="#087669", linestyle="--", linewidth=0.9, alpha=0.6)
    ax2.axvline(42, color="#dc2626", linestyle=":", linewidth=0.8, alpha=0.5)
    ax2.axhline(42, color="#dc2626", linestyle=":", linewidth=0.8, alpha=0.5)

    for pid in ["P01", "P02", "P03", "P04", "P05", "P06"]:
        sub = [item for item in leads if item["panel_id"] == pid]
        xs = [item["medchem"]["herg_clearance_score"] for item in sub]
        ys = [item["medchem"]["cyp3a4_clearance_score"] for item in sub]
        ax2.scatter(xs, ys, s=75, color=PANEL_COLORS[pid], alpha=0.85, edgecolor="#0f172a", linewidth=0.7, label=pid, zorder=4)

    rt_offsets = {
        "P05_01": (-48, 8),     # Capivasertib
        "P02_01": (-54, 6),     # Olaparib
        "P03_04": (-68, -14),   # Atirmociclib
        "P04_03": (7, -2),      # Mevrometostat
        "P01_01": (7, -10),     # Enzalutamide
        "P04_06": (7, -3),      # Entinostat
        "P01_06": (7, -2),      # Abiraterone
        "P06_03": (7, -2),      # AZD5991
        "P06_01": (10, 12),     # Venetoclax
        "P06_02": (10, -2),     # Navitoclax
        "P02_05": (7, 2),       # Ceralasertib
    }
    for item in leads:
        if item["id"] in rt_offsets:
            hx = item["medchem"]["herg_clearance_score"]
            cy = item["medchem"]["cyp3a4_clearance_score"]
            dx, dy = rt_offsets[item["id"]]
            ax2.annotate(
                item["name"],
                (hx, cy),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6},
            )

    ax2.set_xlim(8, 102)
    ax2.set_ylim(8, 102)
    ax2.set_xlabel("Cardiac hERG (7CN1) Physicochemical Clearance Score (0-100, higher = safer)", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Hepatic CYP3A4 (5VCC) Clearance Score (0-100, higher = safer)", fontsize=8.5, fontweight="bold")
    ax2.set_title("B. Off-Target Safety Triage: Cardiac hERG (7CN1) vs Hepatic CYP3A4 (5VCC)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Structural Strain, Experimental Pocket Contacts & Off-Target Cardiac/Hepatic Triage",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.945])
    svg_path = out_dir / "fig4_strain_contacts_and_offtarget_clearance.svg"
    png_path = out_dir / "fig4_strain_contacts_and_offtarget_clearance.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=150)
    plt.close(fig)
    return svg_path


def generate_all_figures() -> dict[str, str]:
    """Generate all 4 publication-grade SVG (+ PNG) figures from molecules_atlas.json."""
    atlas = json.loads((SITE_DATA_DIR / "molecules_atlas.json").read_text(encoding="utf-8"))
    out_dir = SITE_MOLECULES_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = _fig1_registry_overview(atlas, out_dir)
    f2 = _fig2_representative_structures(atlas, out_dir)
    f3 = _fig3_selectivity_and_gdsc_margins(atlas, out_dir)
    f4 = _fig4_strain_contacts_and_offtarget(atlas, out_dir)
    return {
        "fig1": f1.name,
        "fig2": f2.name,
        "fig3": f3.name,
        "fig4": f4.name,
    }
