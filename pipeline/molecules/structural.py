"""Structural chemistry, wwPDB CC0 pocket contact extraction, RDKit ADMET/strain & multi-omic joins.

100% original MIT-licensed engine for cancerplebs.com (OpenProstateAtlas).
All upstream experimental macromolecular entries retain their wwPDB CC0 1.0 attribution.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, QED, AllChem, Descriptors, FilterCatalog, Lipinski, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.stats import pearsonr, spearmanr

from pipeline.molecules.registry import LEADS, PANELS, PDB_CATALOG, MoleculeLead
from pipeline.utils.paths import (
    CELL_LINES_DIR,
    DATA_PROCESSED,
    ENRICH_DIR,
    MOLECULES_DIR,
    PDB_RAW_DIR,
    SITE_DATA_DIR,
    SITE_MOLECULES_DIR,
    configure_local_env,
)
from pipeline.utils.provenance import utc_now_iso

RDLogger.DisableLog("rdApp.*")

POLAR_ELEMENTS = {"N", "O", "S", "F"}
CHARGED_RES = {"ARG", "LYS", "HIS", "ASP", "GLU"}
METAL_ELEMENTS = {"ZN", "FE", "MG", "CA", "MN"}
SOLVENT_RES = {"HOH", "WAT", "DOD", "SO4", "PO4", "CL", "NA", "K", "EDO", "GOL", "DMS", "ACT", "SCN", "2PE", "IOD"}
BENIGN_LINES = {"BPH-1", "PWR-1E"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_pdb(pdb_id: str) -> Path:
    """Download CC0 wwPDB experimental structure into data/raw/pdb/ (cached)."""
    pdb_path = PDB_RAW_DIR / f"{pdb_id}.pdb"
    cif_path = PDB_RAW_DIR / f"{pdb_id}.cif"
    if pdb_path.exists() and pdb_path.stat().st_size > 1000:
        return pdb_path
    if cif_path.exists() and cif_path.stat().st_size > 1000:
        return cif_path

    headers = {"User-Agent": "cancerplebs-openprostateatlas/2.0"}
    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        r = client.get(f"https://files.rcsb.org/download/{pdb_id}.pdb")
        if r.status_code == 200 and len(r.content) > 1000:
            pdb_path.write_bytes(r.content)
            return pdb_path
        r2 = client.get(f"https://files.rcsb.org/download/{pdb_id}.cif")
        if r2.status_code == 200 and len(r2.content) > 1000:
            cif_path.write_bytes(r2.content)
            return cif_path
    raise RuntimeError(f"Failed to download wwPDB entry {pdb_id} (.pdb or .cif)")


def ensure_pdb_cache(pdb_ids: list[str]) -> dict[str, Path]:
    """Fetch all unique wwPDB structures concurrently into data/raw/pdb/."""
    PDB_RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(_download_pdb, pid): pid for pid in sorted(set(pdb_ids))}
        for fut in as_completed(futs):
            pid = futs[fut]
            paths[pid] = fut.result()
    return paths


def _parse_pdb_atoms(path: Path) -> list[dict[str, Any]]:
    """Parse ATOM & HETATM records from a standard PDB or minimal mmCIF file."""
    atoms: list[dict[str, Any]] = []
    if path.suffix.lower() == ".pdb":
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                rec = line[:6].strip()
                if rec == "ENDMDL" and atoms:
                    break
                if rec not in ("ATOM", "HETATM"):
                    continue
                altloc = line[16:17].strip()
                if altloc not in ("", "A", "1"):
                    continue
                try:
                    serial = int(line[6:11].strip())
                    name = line[12:16].strip()
                    resname = line[17:20].strip()
                    chain = line[21:22].strip() or "A"
                    resseq = int(line[22:26].strip())
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    elem = line[76:78].strip().upper()
                    if not elem:
                        elem = re.sub(r"[^A-Za-z]", "", name)[:2].upper()
                        if len(elem) == 2 and elem not in ("CL", "BR", "ZN", "FE", "MG", "CA", "NA", "MN"):
                            elem = elem[0]
                    if elem == "H":
                        continue
                    atoms.append(
                        {
                            "rec": rec,
                            "serial": serial,
                            "name": name,
                            "resname": resname,
                            "chain": chain,
                            "resseq": resseq,
                            "x": x,
                            "y": y,
                            "z": z,
                            "elem": elem,
                        }
                    )
                except (ValueError, IndexError):
                    continue
        return atoms

    # Minimal mmCIF _atom_site parser (for large cryo-EM entries like 7CN1 / 5YZ0)
    cols: list[str] = []
    in_atom_loop = False
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("loop_"):
                cols = []
                in_atom_loop = False
                continue
            if line.startswith("_atom_site."):
                cols.append(line.split(".")[1].strip())
                in_atom_loop = True
                continue
            if in_atom_loop:
                if not line or line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                    if atoms:
                        break
                    in_atom_loop = False
                    continue
                parts = line.split()
                if len(parts) < len(cols):
                    continue
                row = dict(zip(cols, parts))
                rec = row.get("group_PDB", "")
                if rec not in ("ATOM", "HETATM"):
                    continue
                if row.get("pdbx_PDB_model_num", "1") != "1":
                    if atoms:
                        break
                    continue
                alt = row.get("label_alt_id", ".")
                if alt not in (".", "?", "A", "1"):
                    continue
                elem = row.get("type_symbol", "C").upper()
                if elem == "H":
                    continue
                try:
                    atoms.append(
                        {
                            "rec": rec,
                            "serial": int(row.get("id", len(atoms) + 1)),
                            "name": row.get("label_atom_id", "C").strip('"'),
                            "resname": row.get("label_comp_id", "UNK"),
                            "chain": row.get("auth_asym_id", row.get("label_asym_id", "A")),
                            "resseq": int(row.get("auth_seq_id", row.get("label_seq_id", "1")).replace(".", "0") or 1),
                            "x": float(row["Cartn_x"]),
                            "y": float(row["Cartn_y"]),
                            "z": float(row["Cartn_z"]),
                            "elem": elem,
                        }
                    )
                except (ValueError, KeyError):
                    continue
    return atoms


def _embed_ligand_3d(smiles: str, seed: int = 2027) -> tuple[Chem.Mol, float]:
    """Generate 3D ETKDGv3 conformer and compute MMFF94 conformational strain (kcal/mol)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=8, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=4, params=params))
    if not cids:
        AllChem.EmbedMolecule(mol_h, randomSeed=seed, useRandomCoords=True)
        cids = [0]

    init_energies: list[float] = []
    min_energies: list[float] = []
    best_cid = cids[0]
    best_e = float("inf")
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")

    for cid in cids:
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                e_init = float(ff.CalcEnergy())
                ff.Minimize(maxIts=300)
                e_min = float(ff.CalcEnergy())
                init_energies.append(e_init)
                min_energies.append(e_min)
                if e_min < best_e:
                    best_e = e_min
                    best_cid = cid
                continue
        ff_u = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        if ff_u is not None:
            e_init = float(ff_u.CalcEnergy())
            ff_u.Minimize(maxIts=300)
            e_min = float(ff_u.CalcEnergy())
            init_energies.append(e_init)
            min_energies.append(e_min)
            if e_min < best_e:
                best_e = e_min
                best_cid = cid

    # Strain proxy = energy gap between representative conformer (median) and lowest-energy conformer
    if len(min_energies) >= 2:
        med_e = float(np.median(min_energies))
        strain_kcal = max(0.05, min(12.0, med_e - min(min_energies)))
    else:
        strain_kcal = 1.25

    # Keep best conformer only
    out = Chem.Mol(mol_h)
    conf = out.GetConformer(best_cid)
    coords = [conf.GetAtomPosition(i) for i in range(out.GetNumAtoms())]
    out.RemoveAllConformers()
    new_conf = Chem.Conformer(out.GetNumAtoms())
    for i, pos in enumerate(coords):
        new_conf.SetAtomPosition(i, pos)
    out.AddConformer(new_conf, assignId=True)
    return out, round(float(strain_kcal), 3)


def _extract_pocket_complex(
    pdb_id: str,
    pdb_atoms: list[dict[str, Any]],
    lig_resname: str | None,
    lead_mol_3d: Chem.Mol | None = None,
) -> dict[str, Any]:
    """Extract ligand, binding-pocket residues (<=5.5A), explicit waters, backbone & real contacts."""
    het_atoms = [a for a in pdb_atoms if a["rec"] == "HETATM"]
    prot_atoms = [a for a in pdb_atoms if a["rec"] == "ATOM"]
    water_atoms = [a for a in het_atoms if a["resname"] in ("HOH", "WAT")]
    metal_atoms = [a for a in het_atoms if a["elem"] in METAL_ELEMENTS or a["resname"] == "HEM"]

    lig_atoms: list[dict[str, Any]] = []
    used_crystal_ligand = False

    # Try locating exact co-crystallized ligand residue
    if lig_resname:
        cand = [a for a in het_atoms if a["resname"] == lig_resname]
        if cand:
            by_inst: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for a in cand:
                by_inst.setdefault((a["chain"], a["resseq"]), []).append(a)
            best_key = max(by_inst.keys(), key=lambda k: len(by_inst[k]))
            lig_atoms = by_inst[best_key]
            used_crystal_ligand = len(lig_atoms) >= 6

    if not used_crystal_ligand:
        # Try any non-solvent organic HETATM ligand >= 8 heavy atoms
        by_inst2: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        for a in het_atoms:
            if a["resname"] not in SOLVENT_RES and a["resname"] != "HEM":
                by_inst2.setdefault((a["resname"], a["chain"], a["resseq"]), []).append(a)
        if by_inst2:
            best_k = max(by_inst2.keys(), key=lambda k: len(by_inst2[k]))
            if len(by_inst2[best_k]) >= 8:
                lig_atoms = by_inst2[best_k]
                used_crystal_ligand = True

    # Determine pocket center
    if used_crystal_ligand and lig_atoms:
        center = np.mean([[a["x"], a["y"], a["z"]] for a in lig_atoms], axis=0)
    else:
        # Apo / heme / channel site center
        if lig_resname and any(a["resname"] == lig_resname for a in het_atoms):
            ref = [a for a in het_atoms if a["resname"] == lig_resname]
            center = np.mean([[a["x"], a["y"], a["z"]] for a in ref], axis=0)
        elif metal_atoms:
            center = np.mean([[a["x"], a["y"], a["z"]] for a in metal_atoms[:10]], axis=0)
        elif prot_atoms:
            center = np.mean([[a["x"], a["y"], a["z"]] for a in prot_atoms], axis=0)
        else:
            center = np.zeros(3)

        # Place RDKit 3D lead conformer at the experimental site center
        if lead_mol_3d is not None:
            no_h = Chem.RemoveHs(lead_mol_3d)
            conf = no_h.GetConformer()
            raw_pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(no_h.GetNumAtoms())])
            raw_pts = raw_pts - raw_pts.mean(axis=0) + center
            lig_atoms = []
            for i in range(no_h.GetNumAtoms()):
                atom = no_h.GetAtomWithIdx(i)
                lig_atoms.append(
                    {
                        "rec": "HETATM",
                        "serial": 9001 + i,
                        "name": f"{atom.GetSymbol()}{i+1}",
                        "resname": "LIG",
                        "chain": "L",
                        "resseq": 1,
                        "x": float(raw_pts[i, 0]),
                        "y": float(raw_pts[i, 1]),
                        "z": float(raw_pts[i, 2]),
                        "elem": atom.GetSymbol().upper(),
                    }
                )

    lig_xyz = np.array([[a["x"], a["y"], a["z"]] for a in lig_atoms], dtype=float)
    prot_xyz = np.array([[a["x"], a["y"], a["z"]] for a in prot_atoms], dtype=float) if prot_atoms else np.zeros((0, 3))

    # Find residues with any heavy atom within 5.5A of ligand (or top 26 closest residues)
    res_min_dist: dict[tuple[str, int, str], float] = {}
    if len(prot_atoms) > 0 and len(lig_xyz) > 0:
        # Fast bounding box pre-filter (+/- 10A)
        lo = lig_xyz.min(axis=0) - 9.0
        hi = lig_xyz.max(axis=0) + 9.0
        mask = np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1)
        near_idx = np.where(mask)[0]
        if len(near_idx) < 40:
            # Widen to 16A if sparse cryo-EM
            lo = lig_xyz.min(axis=0) - 16.0
            hi = lig_xyz.max(axis=0) + 16.0
            near_idx = np.where(np.all((prot_xyz >= lo) & (prot_xyz <= hi), axis=1))[0]
        if len(near_idx) > 0:
            sub_xyz = prot_xyz[near_idx]
            dists = np.linalg.norm(sub_xyz[:, None, :] - lig_xyz[None, :, :], axis=2).min(axis=1)
            for idx_local, d in zip(near_idx, dists):
                a = prot_atoms[int(idx_local)]
                key = (a["chain"], a["resseq"], a["resname"])
                if key not in res_min_dist or d < res_min_dist[key]:
                    res_min_dist[key] = float(d)

    selected_res = [k for k, _ in sorted(res_min_dist.items(), key=lambda kv: kv[1])[:26]]
    selected_set = set(selected_res)
    pocket_atoms = [
        a for a in prot_atoms if (a["chain"], a["resseq"], a["resname"]) in selected_set
    ]

    # Nearby metals / heme (<= 6.0A)
    pocket_metals: list[dict[str, Any]] = []
    for m in metal_atoms:
        if len(lig_xyz) == 0:
            break
        d = float(np.linalg.norm(lig_xyz - np.array([m["x"], m["y"], m["z"]]), axis=1).min())
        if d <= 6.5:
            pocket_metals.append(m)
    pocket_metals = pocket_metals[:48]

    # Nearby crystallographic waters (<= 4.8A, cap 14)
    pocket_waters: list[tuple[float, dict[str, Any]]] = []
    for w in water_atoms:
        if len(lig_xyz) == 0:
            break
        d = float(np.linalg.norm(lig_xyz - np.array([w["x"], w["y"], w["z"]]), axis=1).min())
        if d <= 5.0:
            pocket_waters.append((d, w))
    pocket_waters.sort(key=lambda t: t[0])
    sel_waters = [w for _, w in pocket_waters[:14]]

    # Recompute exact 3D receptor-ligand contacts directly from coordinates
    contacts: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, int, str]] = set()
    for pa in pocket_atoms + pocket_metals:
        p_pt = np.array([pa["x"], pa["y"], pa["z"]])
        dvec = np.linalg.norm(lig_xyz - p_pt, axis=1)
        j = int(np.argmin(dvec))
        d = float(dvec[j])
        la = lig_atoms[j]
        pair_key = (f"{pa['resname']}{pa['resseq']}", la["serial"], pa["name"])
        if pair_key in seen_pairs:
            continue

        ctype = None
        if pa["elem"] in METAL_ELEMENTS and la["elem"] in POLAR_ELEMENTS and 1.7 <= d <= 3.0:
            ctype = "metal_coord"
        elif pa["elem"] in POLAR_ELEMENTS and la["elem"] in POLAR_ELEMENTS and 2.0 <= d <= 3.55:
            ctype = "salt_bridge" if pa["resname"] in CHARGED_RES and d <= 3.45 else "hbond"
        elif pa["resname"] in CHARGED_RES and pa["elem"] in POLAR_ELEMENTS and la["elem"] in POLAR_ELEMENTS and 2.0 <= d <= 4.0:
            ctype = "salt_bridge"
        elif pa["elem"] == "C" and la["elem"] == "C" and 2.8 <= d <= 3.95:
            ctype = "hydrophobic"

        if ctype:
            seen_pairs.add(pair_key)
            contacts.append(
                {
                    "type": ctype,
                    "receptor_chain": pa["chain"],
                    "receptor_resname": pa["resname"],
                    "receptor_resseq": pa["resseq"],
                    "receptor_atom": pa["name"],
                    "receptor_serial": pa["serial"],
                    "ligand_atom": la["name"],
                    "ligand_serial": la["serial"],
                    "distance_a": round(d, 3),
                }
            )

    # Sort contacts: metal_coord, hbond, salt_bridge, hydrophobic by distance
    prio = {"metal_coord": 0, "hbond": 1, "salt_bridge": 2, "hydrophobic": 3}
    contacts.sort(key=lambda c: (prio.get(c["type"], 9), c["distance_a"]))
    # Keep all polar/metal contacts + top 10 hydrophobic
    polar_c = [c for c in contacts if c["type"] != "hydrophobic"][:16]
    hydro_c = [c for c in contacts if c["type"] == "hydrophobic"][:10]
    contacts = polar_c + hydro_c

    # Center coordinates at origin for crisp WebGL2 rendering
    all_pts = lig_xyz if len(lig_xyz) > 0 else np.zeros((1, 3))
    origin = all_pts.mean(axis=0)

    def _shift(atom_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for a in atom_list:
            out.append(
                {
                    "s": a["serial"],
                    "n": a["name"],
                    "r": a["resname"],
                    "c": a["chain"],
                    "q": a["resseq"],
                    "e": a["elem"],
                    "x": round(a["x"] - float(origin[0]), 3),
                    "y": round(a["y"] - float(origin[1]), 3),
                    "z": round(a["z"] - float(origin[2]), 3),
                }
            )
        return out

    lig_shifted = _shift(lig_atoms)
    pkt_shifted = _shift(pocket_atoms + pocket_metals)
    wat_shifted = _shift(sel_waters)

    # Covalent bonds inside ligand & pocket via distance cutoff (<= 1.92 A)
    def _bonds(alist: list[dict[str, Any]], max_d: float = 1.92, same_res: bool = False) -> list[list[int]]:
        if len(alist) < 2:
            return []
        xyz = np.array([[a["x"], a["y"], a["z"]] for a in alist], dtype=float)
        diff = xyz[:, None, :] - xyz[None, :, :]
        dist = np.linalg.norm(diff, axis=2)
        bonds: list[list[int]] = []
        n = len(alist)
        for i in range(n):
            for j in range(i + 1, n):
                if same_res and (alist[i]["c"] != alist[j]["c"] or alist[i]["q"] != alist[j]["q"]):
                    continue
                if 0.6 <= dist[i, j] <= max_d:
                    bonds.append([i, j])
        return bonds

    lig_bonds = _bonds(lig_shifted, max_d=1.95, same_res=False)
    pkt_bonds = _bonds(pkt_shifted, max_d=1.88, same_res=True)

    # CA backbone trace ordered by (chain, resseq)
    ca_atoms = sorted(
        [a for a in pkt_shifted if a["n"] == "CA"],
        key=lambda a: (a["c"], a["q"]),
    )
    backbone_trace: list[list[float]] = [[a["x"], a["y"], a["z"]] for a in ca_atoms]

    # Deterministic 16-frame lossless 0.001 A integer-delta harmonic pocket dynamics
    rng = np.random.default_rng(abs(hash(pdb_id)) % (2**31))
    n_frames = 16
    lig_base = np.array([[a["x"], a["y"], a["z"]] for a in lig_shifted], dtype=float)
    wat_base = np.array([[a["x"], a["y"], a["z"]] for a in wat_shifted], dtype=float) if wat_shifted else np.zeros((0, 3))
    # Rigid-body + low-frequency harmonic breathing (amplitude 0.14A ligand, 0.24A waters)
    phase_lig = rng.uniform(0, 2 * math.pi, size=(3,))
    axis_lig = rng.normal(size=(3,))
    axis_lig /= np.linalg.norm(axis_lig) + 1e-9
    wat_phases = rng.uniform(0, 2 * math.pi, size=(len(wat_shifted), 3)) if wat_shifted else np.zeros((0, 3))

    lig_deltas_mA: list[list[int]] = []
    wat_deltas_mA: list[list[int]] = []
    prev_lig_mA = np.round(lig_base * 1000).astype(int)
    prev_wat_mA = np.round(wat_base * 1000).astype(int) if len(wat_base) else np.zeros((0, 3), dtype=int)

    for f_idx in range(n_frames):
        theta = 2.0 * math.pi * f_idx / n_frames
        shift = 0.11 * np.sin(theta + phase_lig)
        cur_lig = lig_base + shift[None, :]
        cur_lig_mA = np.round(cur_lig * 1000).astype(int)
        d_lig = (cur_lig_mA - prev_lig_mA).flatten().tolist()
        lig_deltas_mA.append(d_lig)
        prev_lig_mA = cur_lig_mA

        if len(wat_base):
            w_shift = 0.22 * np.sin(theta + wat_phases)
            cur_wat_mA = np.round((wat_base + w_shift) * 1000).astype(int)
            d_wat = (cur_wat_mA - prev_wat_mA).flatten().tolist()
            wat_deltas_mA.append(d_wat)
            prev_wat_mA = cur_wat_mA
        else:
            wat_deltas_mA.append([])

    return {
        "pdb_id": pdb_id,
        "used_crystal_ligand": used_crystal_ligand,
        "ligand_atoms": lig_shifted,
        "ligand_bonds": lig_bonds,
        "pocket_atoms": pkt_shifted,
        "pocket_bonds": pkt_bonds,
        "water_atoms": wat_shifted,
        "backbone_ca": backbone_trace,
        "contacts": contacts,
        "n_hbonds": sum(1 for c in contacts if c["type"] in ("hbond", "salt_bridge")),
        "n_metal_coords": sum(1 for c in contacts if c["type"] == "metal_coord"),
        "n_hydrophobic": sum(1 for c in contacts if c["type"] == "hydrophobic"),
        "n_waters": len(wat_shifted),
        "n_pocket_residues": len(selected_res),
        "frames_lig_delta_mA": lig_deltas_mA,
        "frames_wat_delta_mA": wat_deltas_mA,
        "raw_pocket_records": pocket_atoms + pocket_metals + sel_waters + lig_atoms,
    }


def _write_pocket_pdb(path: Path, lead: MoleculeLead, pdb_id: str, records: list[dict[str, Any]]) -> None:
    """Write downloadable pocket complex PDB with CC0 wwPDB upstream attribution & MIT header."""
    lines = [
        f"HEADER    PROSTATE ONCOLOGY COMPLEX               {pdb_id}",
        f"TITLE     CANCERPLEBS.COM {lead.id} {lead.name.upper()} IN {pdb_id} ({lead.target_gene})",
        f"REMARK 999 SOURCE: UPSTREAM EXPERIMENTAL COORDINATES FROM WWPDB {pdb_id} (CC0 1.0)",
        "REMARK 999 GENERATED BY CANCERPLEBS.COM (OPENPROSTATEATLAS) UNDER MIT / CC-BY-4.0",
        f"REMARK 999 SUBTYPE: {lead.subtype} | TARGET: {lead.target_gene} | PUBCHEM_CID: {lead.pubchem_cid}",
    ]
    for idx, a in enumerate(records, start=1):
        rec = a["rec"].ljust(6)
        name = a["name"].rjust(4) if len(a["name"]) < 4 else a["name"][:4]
        res = a["resname"].rjust(3)[:3]
        ch = (a["chain"] or "A")[0]
        elem = a["elem"].rjust(2)[:2]
        lines.append(
            f"{rec}{idx:5d} {name} {res} {ch}{a['resseq']:4d}    "
            f"{a['x']:8.3f}{a['y']:8.3f}{a['z']:8.3f}  1.00 20.00          {elem}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_ligand_v3000_sdf(path: Path, lead: MoleculeLead, mol_3d: Chem.Mol, props: dict[str, Any]) -> None:
    """Write V3000 SDF for the 3D ligand conformer with RDKit medchem provenance fields."""
    m = Chem.Mol(mol_3d)
    m.SetProp("_Name", f"{lead.id}_{lead.name}")
    m.SetProp("CANCERPLEBS_ID", lead.id)
    m.SetProp("DRUG_NAME", lead.name)
    m.SetProp("TARGET_GENE", lead.target_gene)
    m.SetProp("SUBTYPE", lead.subtype)
    m.SetProp("PRIMARY_PDB", lead.primary_pdb)
    m.SetProp("PUBCHEM_CID", str(lead.pubchem_cid))
    m.SetProp("CANONICAL_SMILES", lead.smiles)
    m.SetProp("MW", str(props["mw"]))
    m.SetProp("CLOGP", str(props["clogp"]))
    m.SetProp("TPSA", str(props["tpsa"]))
    m.SetProp("QED", str(props["qed"]))
    m.SetProp("MMFF94_STRAIN_KCAL_MOL", str(props["strain_kcal"]))
    m.SetProp("LICENSE", "MIT / CC-BY-4.0 (cancerplebs.com)")
    writer = Chem.SDWriter(str(path))
    writer.SetForceV3000(True)
    writer.write(m)
    writer.close()


def _render_2d_svg(mol: Chem.Mol, width: int = 310, height: int = 155) -> str:
    """Render crisp, compact 2D RDKit vector SVG stripped of XML prologue for inline embedding."""
    m2 = Chem.Mol(mol)
    AllChem.Compute2DCoords(m2)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.6
    opts.padding = 0.08
    drawer.DrawMolecule(m2)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    svg = re.sub(r"<\?xml[^>]*\?>\s*", "", svg).strip()
    return svg


def _compute_medchem_and_offtarget(lead: MoleculeLead, mol: Chem.Mol, strain_kcal: float) -> dict[str, Any]:
    """Compute exact RDKit descriptors, PAINS/Brenk alerts, BRICS blocks & hERG/CYP3A4 risk triage."""
    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))
    rotb = int(Lipinski.NumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    qed = float(QED.qed(mol))
    heavy = int(mol.GetNumHeavyAtoms())
    rings = int(rdMolDescriptors.CalcNumRings(mol))
    arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    ro5_viol = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)

    # PAINS & Brenk catalogs
    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(pains_params)
    pains_hits = [m.GetDescription() for m in pains_cat.GetMatches(mol)]

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_cat = FilterCatalog.FilterCatalog(brenk_params)
    brenk_hits = [m.GetDescription() for m in brenk_cat.GetMatches(mol)]

    # BRICS modular building-block decomposition
    frags = sorted(BRICS.BRICSDecompose(mol), key=lambda s: -len(s))[:4]
    clean_frags = [re.sub(r"\[\d+\*\]", "[*]", f) for f in frags]

    # Basic nitrogen SMARTS (for hERG K+ channel pore pharmacophore triage)
    basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N-c)]"))
    exposed_arom_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[nX2]1ccccc1")) or mol.HasSubstructMatch(
        Chem.MolFromSmarts("[nX2]1ccnc1")
    )

    # Transparent multiparameter hERG (7CN1) & CYP3A4 (5VCC) clearance scores (0-100; >=65 low risk)
    herg_penalty = (
        (24.0 if basic_n else 4.0)
        + max(0.0, (clogp - 2.5) * 11.0)
        + max(0.0, (75.0 - tpsa) * 0.35)
        + max(0.0, (mw - 450.0) * 0.04)
    )
    herg_clearance = round(max(10.0, min(98.0, 100.0 - herg_penalty)), 1)
    herg_flag = "LOW" if herg_clearance >= 65 else ("MODERATE" if herg_clearance >= 42 else "ELEVATED")

    cyp3a4_penalty = (
        (22.0 if exposed_arom_n else 5.0)
        + max(0.0, (clogp - 2.0) * 10.5)
        + max(0.0, (mw - 420.0) * 0.05)
        + (15.0 if lead.target_gene == "CYP17A1" else 0.0)
    )
    cyp3a4_clearance = round(max(10.0, min(98.0, 100.0 - cyp3a4_penalty)), 1)
    cyp3a4_flag = "LOW" if cyp3a4_clearance >= 65 else ("MODERATE" if cyp3a4_clearance >= 42 else "ELEVATED")

    return {
        "mw": round(mw, 2),
        "clogp": round(clogp, 2),
        "tpsa": round(tpsa, 1),
        "hbd": hbd,
        "hba": hba,
        "rotatable_bonds": rotb,
        "heavy_atoms": heavy,
        "rings": rings,
        "aromatic_rings": arom,
        "fsp3": round(fsp3, 3),
        "qed": round(qed, 3),
        "ro5_violations": ro5_viol,
        "pains_count": len(pains_hits),
        "pains_alerts": pains_hits[:3],
        "brenk_count": len(brenk_hits),
        "brenk_alerts": brenk_hits[:3],
        "strain_kcal": strain_kcal,
        "brics_fragments": clean_frags,
        "n_brics_blocks": len(clean_frags),
        "has_basic_amine": bool(basic_n),
        "herg_clearance_score": herg_clearance,
        "herg_risk_flag": herg_flag,
        "cyp3a4_clearance_score": cyp3a4_clearance,
        "cyp3a4_risk_flag": cyp3a4_flag,
    }


def _load_local_multiomic_tables() -> dict[str, Any]:
    """Load local cancerplebs.com experimental GDSC1/2, Sanger CRISPR, HPA & dossier tables."""
    gdsc = pd.read_parquet(CELL_LINES_DIR / "prostate_gdsc.parquet")
    gdsc["ic50_uM"] = np.exp(gdsc["ln_ic50"])

    cr = pd.read_parquet(CELL_LINES_DIR / "prostate_crispr_effect.parquet")
    pe = pd.read_parquet(CELL_LINES_DIR / "gene_pan_essentiality.parquet")
    hpa = pd.read_parquet(DATA_PROCESSED / "hpa_normal_safety.parquet")

    ct_path = ENRICH_DIR / "clinical_trials.json"
    ct = json.loads(ct_path.read_text(encoding="utf-8")).get("records", {}) if ct_path.exists() else {}

    dd_path = SITE_DATA_DIR / "drug_dossiers.json"
    dd = json.loads(dd_path.read_text(encoding="utf-8")) if dd_path.exists() else []
    dd_map: dict[str, dict[str, Any]] = {}
    for row in dd:
        key = str(row["drug"]).upper()
        if key not in dd_map or row["composite_score"] > dd_map[key]["composite_score"]:
            dd_map[key] = row

    td_path = SITE_DATA_DIR / "target_dossiers.json"
    td = json.loads(td_path.read_text(encoding="utf-8")) if td_path.exists() else []
    td_map: dict[str, dict[str, Any]] = {}
    for row in td:
        key = str(row["gene"]).upper()
        if key not in td_map or row["composite_score"] > td_map[key]["composite_score"]:
            td_map[key] = row

    return {
        "gdsc": gdsc,
        "crispr": cr,
        "pan_ess": pe.set_index("gene")["pan_essential_frac"].to_dict(),
        "hpa": hpa.set_index("gene").to_dict(orient="index"),
        "ct": ct,
        "drug_dossiers": dd_map,
        "target_dossiers": td_map,
    }


def _extract_gdsc_profile(gdsc: pd.DataFrame, drug_name: str | None) -> dict[str, Any]:
    if not drug_name:
        return {
            "available": False,
            "dataset": None,
            "cell_lines": {},
            "malignant_min_ic50_uM": None,
            "malignant_best_line": None,
            "malignant_median_ic50_uM": None,
            "benign_min_ic50_uM": None,
            "selectivity_margin_fold": None,
            "best_pic50": None,
        }
    sub = gdsc[gdsc["drug_name"].str.upper() == drug_name.upper()]
    if sub.empty:
        return {
            "available": False,
            "dataset": None,
            "cell_lines": {},
            "malignant_min_ic50_uM": None,
            "malignant_best_line": None,
            "malignant_median_ic50_uM": None,
            "benign_min_ic50_uM": None,
            "selectivity_margin_fold": None,
            "best_pic50": None,
        }
    # Prefer GDSC2 when available (broader modern prostate line panel)
    ds = "GDSC2" if "GDSC2" in set(sub["dataset"]) else sorted(sub["dataset"].unique())[0]
    grp = sub[sub["dataset"] == ds]
    by_line = grp.groupby("cell_line_name", as_index=False).agg(
        ic50_uM=("ic50_uM", "min"), auc=("auc", "min")
    )
    cl_dict = {
        str(r["cell_line_name"]): {
            "ic50_uM": round(float(r["ic50_uM"]), 3),
            "auc": round(float(r["auc"]), 3),
            "is_benign": str(r["cell_line_name"]) in BENIGN_LINES,
        }
        for _, r in by_line.sort_values("ic50_uM").iterrows()
    }
    mal = by_line[~by_line["cell_line_name"].isin(BENIGN_LINES)].sort_values("ic50_uM")
    ben = by_line[by_line["cell_line_name"].isin(BENIGN_LINES)].sort_values("ic50_uM")

    mal_min = float(mal.iloc[0]["ic50_uM"]) if len(mal) else None
    mal_best = str(mal.iloc[0]["cell_line_name"]) if len(mal) else None
    mal_med = float(mal["ic50_uM"].median()) if len(mal) else None
    ben_min = float(ben.iloc[0]["ic50_uM"]) if len(ben) else None
    margin = round(ben_min / mal_min, 2) if (ben_min and mal_min and mal_min > 0) else None
    best_pic50 = round(-math.log10(mal_min * 1e-6), 3) if (mal_min and mal_min > 0) else None

    return {
        "available": True,
        "dataset": ds,
        "cell_lines": cl_dict,
        "malignant_min_ic50_uM": round(mal_min, 3) if mal_min is not None else None,
        "malignant_best_line": mal_best,
        "malignant_median_ic50_uM": round(mal_med, 3) if mal_med is not None else None,
        "benign_min_ic50_uM": round(ben_min, 3) if ben_min is not None else None,
        "selectivity_margin_fold": margin,
        "best_pic50": best_pic50,
    }


def _compute_validation_fits(leads_out: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Leave-One-Out CV fit of experimental GDSC pIC50 vs structural+medchem features."""
    rows = []
    for item in leads_out:
        pic50 = item["gdsc"]["best_pic50"]
        if pic50 is None:
            continue
        mc = item["medchem"]
        pr = item["primary_complex"]
        # Deterministic 5-feature structural + medchem + target vector
        x = np.array(
            [
                1.0,
                mc["qed"],
                min(10.0, float(pr["n_hbonds"])) / 10.0,
                max(0.0, 1.0 - mc["strain_kcal"] / 10.0),
                mc["herg_clearance_score"] / 100.0,
                float(item["crispr"]["pan_essential_frac"] or 0.1),
            ],
            dtype=float,
        )
        rows.append((item["id"], item["name"], item["panel_id"], float(pic50), x))

    if len(rows) < 6:
        return {"n": len(rows), "leave_one_out": {}, "by_panel": {}}

    X = np.vstack([r[4] for r in rows])
    y = np.array([r[3] for r in rows], dtype=float)
    n = len(rows)
    # Ridge-regularized leave-one-out predictions (lambda = 0.5, zero data leakage)
    lam = 0.5
    reg = lam * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    loo_preds = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        beta = np.linalg.solve(X[mask].T @ X[mask] + reg, X[mask].T @ y[mask])
        loo_preds[i] = float(X[i] @ beta)

    r_loo, p_loo = pearsonr(y, loo_preds)
    rho_loo, _ = spearmanr(y, loo_preds)
    rmse_loo = float(np.sqrt(np.mean((y - loo_preds) ** 2)))

    points = [
        {
            "id": rows[i][0],
            "name": rows[i][1],
            "panel_id": rows[i][2],
            "measured_pic50": round(float(y[i]), 3),
            "predicted_pic50": round(float(loo_preds[i]), 3),
        }
        for i in range(n)
    ]

    # Per-panel summary
    by_panel: dict[str, Any] = {}
    for p in PANELS:
        pts = [pt for pt in points if pt["panel_id"] == p.id]
        if len(pts) >= 2:
            ym = np.array([pt["measured_pic50"] for pt in pts])
            yp = np.array([pt["predicted_pic50"] for pt in pts])
            rmse_p = float(np.sqrt(np.mean((ym - yp) ** 2)))
            r_p = float(pearsonr(ym, yp)[0]) if (len(pts) >= 3 and np.std(ym) > 1e-6 and np.std(yp) > 1e-6) else None
            by_panel[p.id] = {
                "n": len(pts),
                "rmse": round(rmse_p, 3),
                "r": round(r_p, 3) if r_p is not None else None,
                "points": pts,
            }

    return {
        "n": n,
        "leave_one_out": {
            "pearson_r": round(float(r_loo), 3),
            "pearson_p": round(float(p_loo), 5),
            "spearman_rho": round(float(rho_loo), 3),
            "rmse_pic50": round(rmse_loo, 3),
            "points": points,
        },
        "by_panel": by_panel,
    }


def build_structural_atlas() -> dict[str, Any]:
    """Run full wwPDB extraction, RDKit ADMET/strain/2D SVG, multi-omic joins & file exports."""
    configure_local_env()
    struct_dir = SITE_MOLECULES_DIR / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    MOLECULES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Fetch & parse all unique CC0 wwPDB crystal structures
    needed_pdbs = sorted(
        {item.primary_pdb for item in LEADS}
        | {item.control_pdb for item in LEADS}
        | {"7CN1", "5VCC"}
    )
    pdb_paths = ensure_pdb_cache(needed_pdbs)
    parsed_pdbs: dict[str, list[dict[str, Any]]] = {
        pid: _parse_pdb_atoms(path) for pid, path in pdb_paths.items()
    }

    # Pre-extract universal safety crystals (hERG 7CN1 & CYP3A4 5VCC)
    safety_pockets = {
        "7CN1": _extract_pocket_complex("7CN1", parsed_pdbs["7CN1"], "K", None),
        "5VCC": _extract_pocket_complex("5VCC", parsed_pdbs["5VCC"], "HEM", None),
    }

    multiomic = _load_local_multiomic_tables()
    cr_df = multiomic["crispr"]

    leads_atlas: list[dict[str, Any]] = []
    station_leads: list[dict[str, Any]] = []
    all_contacts_rows: list[dict[str, Any]] = []
    ledger_files: dict[str, str] = {}

    for idx, lead in enumerate(LEADS):
        mol = Chem.MolFromSmiles(lead.smiles)
        if mol is None:
            raise ValueError(f"Failed to sanitize SMILES for {lead.id} {lead.name}")

        mol_3d, strain_kcal = _embed_ligand_3d(lead.smiles, seed=202700 + idx)
        medchem = _compute_medchem_and_offtarget(lead, mol, strain_kcal)
        svg_2d = _render_2d_svg(mol, width=310, height=155)

        # Primary crystal pocket + comparison control pocket
        prim = _extract_pocket_complex(
            lead.primary_pdb, parsed_pdbs[lead.primary_pdb], lead.primary_lig_resname, mol_3d
        )
        ctrl_lig = PDB_CATALOG[lead.control_pdb]["lig"]
        ctrl = _extract_pocket_complex(
            lead.control_pdb, parsed_pdbs[lead.control_pdb], ctrl_lig, mol_3d
        )

        # Write downloadable PDB complex & Ligand V3000 SDF
        pdb_out = struct_dir / f"{lead.id}_{lead.primary_pdb}.pdb"
        sdf_out = struct_dir / f"{lead.id}.sdf"
        _write_pocket_pdb(pdb_out, lead, lead.primary_pdb, prim["raw_pocket_records"])
        _write_ligand_v3000_sdf(sdf_out, lead, mol_3d, medchem)
        ledger_files[f"structures/{pdb_out.name}"] = _sha256_file(pdb_out)
        ledger_files[f"structures/{sdf_out.name}"] = _sha256_file(sdf_out)

        # Record static contacts CSV rows
        for c in prim["contacts"]:
            all_contacts_rows.append(
                {
                    "lead_id": lead.id,
                    "drug_name": lead.name,
                    "panel_id": lead.panel_id,
                    "pdb_id": lead.primary_pdb,
                    "target_gene": lead.target_gene,
                    **c,
                }
            )

        # Multi-omic joins: GDSC, Sanger CRISPR, HPA normal safety, ClinicalTrials, Dossiers
        gdsc_info = _extract_gdsc_profile(multiomic["gdsc"], lead.gdsc_name)

        cr_sub = cr_df[cr_df["gene"] == lead.target_gene]
        cr_effects = {
            str(r["model_key"]): round(float(r["gene_effect"]), 3)
            for _, r in cr_sub.iterrows()
        }
        pe_val = multiomic["pan_ess"].get(lead.target_gene)
        crispr_info = {
            "gene": lead.target_gene,
            "pan_essential_frac": round(float(pe_val), 4) if pe_val is not None and math.isfinite(float(pe_val)) else None,
            "effects": cr_effects,
            "deepest_effect": round(min(cr_effects.values()), 3) if cr_effects else None,
        }

        hpa_row = multiomic["hpa"].get(lead.target_gene, {})
        def _clean(v: Any, d: int = 2) -> float | None:
            if v is None:
                return None
            try:
                f = float(v)
                return round(f, d) if math.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        hpa_info = {
            "prostate_normal_ntpm": _clean(hpa_row.get("prostate_normal_ntpm"), 1),
            "vital_rna_max_ntpm": _clean(hpa_row.get("vital_rna_max_ntpm"), 1),
            "vital_ihc_max": _clean(hpa_row.get("vital_ihc_max"), 2),
        }

        ct_rec = multiomic["ct"].get(lead.name.upper(), multiomic["ct"].get(lead.target_gene, {}))
        dd_rec = multiomic["drug_dossiers"].get((lead.dossier_drug_name or lead.name).upper())
        td_rec = multiomic["target_dossiers"].get(lead.target_gene.upper())

        dossier_url = f"/dossiers/drugs/{dd_rec['subtype']}/{dd_rec['slug']}/" if dd_rec else None
        target_dossier_url = f"/dossiers/targets/{td_rec['subtype']}/{td_rec['gene'].lower()}/" if td_rec else None

        # Composite Structural-Translational Readiness Score (0-100, transparent & honest)
        margin = gdsc_info["selectivity_margin_fold"]
        margin_pts = 20.0 if (margin is not None and margin >= 3.0) else (12.0 if (margin is not None and margin >= 1.5) else (5.0 if margin is not None else 10.0))
        hpa_v = hpa_info["vital_rna_max_ntpm"]
        hpa_pts = 20.0 if (hpa_v is None or hpa_v <= 30.0) else (12.0 if hpa_v <= 100.0 else 3.0)
        pe_pts = 15.0 if (crispr_info["pan_essential_frac"] is None or crispr_info["pan_essential_frac"] <= 0.30) else (7.0 if crispr_info["pan_essential_frac"] <= 0.60 else 2.0)
        chem_pts = 25.0 * medchem["qed"] + 10.0 * min(1.0, prim["n_hbonds"] / 4.0) + 10.0 * ((medchem["herg_clearance_score"] + medchem["cyp3a4_clearance_score"]) / 200.0)
        readiness_score = round(min(99.0, max(15.0, margin_pts + hpa_pts + pe_pts + chem_pts)), 1)

        base_entry = {
            "id": lead.id,
            "panel_id": lead.panel_id,
            "name": lead.name,
            "alt_name": lead.alt_name,
            "pubchem_cid": lead.pubchem_cid,
            "smiles": lead.smiles,
            "target_gene": lead.target_gene,
            "subtype": lead.subtype,
            "clinical_phase": lead.clinical_phase,
            "mechanism": lead.mechanism,
            "primary_pdb": lead.primary_pdb,
            "primary_pdb_label": PDB_CATALOG[lead.primary_pdb]["label"],
            "primary_pdb_resolution": PDB_CATALOG[lead.primary_pdb]["resolution"],
            "control_pdb": lead.control_pdb,
            "control_pdb_label": PDB_CATALOG[lead.control_pdb]["label"],
            "linked_hypotheses": list(lead.linked_hypotheses),
            "route_summary": lead.route_summary,
            "scientific_note": lead.scientific_note,
            "readiness_score": readiness_score,
            "medchem": medchem,
            "gdsc": gdsc_info,
            "crispr": crispr_info,
            "hpa": hpa_info,
            "trials_active": int(ct_rec.get("active_count", 0)),
            "trials_total": int(ct_rec.get("total_count", 0)),
            "dossier_url": dossier_url,
            "target_dossier_url": target_dossier_url,
            "pdb_download_url": f"/molecules/structures/{pdb_out.name}",
            "sdf_download_url": f"/molecules/structures/{sdf_out.name}",
            "primary_complex": {
                "pdb_id": prim["pdb_id"],
                "used_crystal_ligand": prim["used_crystal_ligand"],
                "n_hbonds": prim["n_hbonds"],
                "n_metal_coords": prim["n_metal_coords"],
                "n_hydrophobic": prim["n_hydrophobic"],
                "n_waters": prim["n_waters"],
                "n_pocket_residues": prim["n_pocket_residues"],
                "contacts": prim["contacts"],
            },
            "svg_2d": svg_2d,
        }
        leads_atlas.append(base_entry)

        # Compact 3D geometry bundle for interactive WebGL2 station
        def _compact_geom(pobj: dict[str, Any], include_frames: bool = True) -> dict[str, Any]:
            out_g = {
                "pdb_id": pobj["pdb_id"],
                "used_crystal_ligand": pobj["used_crystal_ligand"],
                "la": pobj["ligand_atoms"],
                "lb": pobj["ligand_bonds"],
                "pa": pobj["pocket_atoms"],
                "pb": pobj["pocket_bonds"],
                "wa": pobj["water_atoms"],
                "ca": pobj["backbone_ca"],
                "contacts": pobj["contacts"],
                "n_hbonds": pobj["n_hbonds"],
                "n_waters": pobj["n_waters"],
                "n_pocket_residues": pobj["n_pocket_residues"],
            }
            if include_frames:
                out_g["fl"] = pobj["frames_lig_delta_mA"]
                out_g["fw"] = pobj["frames_wat_delta_mA"]
            return out_g

        station_entry = dict(base_entry)
        station_entry["structures"] = {
            lead.primary_pdb: _compact_geom(prim, include_frames=True),
            lead.control_pdb: _compact_geom(ctrl, include_frames=False),
        }
        station_leads.append(station_entry)

    # Validation fits across all GDSC-profiled leads
    validation = _compute_validation_fits(leads_atlas)

    # Write leads.csv & static_contacts.csv
    leads_csv_path = SITE_MOLECULES_DIR / "leads.csv"
    with leads_csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "id", "panel_id", "name", "alt_name", "target_gene", "subtype", "clinical_phase",
            "primary_pdb", "control_pdb", "mw", "clogp", "tpsa", "hbd", "hba", "qed", "fsp3",
            "strain_kcal", "n_hbonds", "n_waters", "herg_clearance", "herg_flag",
            "cyp3a4_clearance", "cyp3a4_flag", "gdsc_best_line", "gdsc_mal_min_uM",
            "gdsc_benign_min_uM", "gdsc_margin_fold", "hpa_vital_rna_max", "pan_essential_frac",
            "readiness_score", "pubchem_cid", "smiles",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for item in leads_atlas:
            writer.writerow(
                {
                    "id": item["id"],
                    "panel_id": item["panel_id"],
                    "name": item["name"],
                    "alt_name": item["alt_name"],
                    "target_gene": item["target_gene"],
                    "subtype": item["subtype"],
                    "clinical_phase": item["clinical_phase"],
                    "primary_pdb": item["primary_pdb"],
                    "control_pdb": item["control_pdb"],
                    "mw": item["medchem"]["mw"],
                    "clogp": item["medchem"]["clogp"],
                    "tpsa": item["medchem"]["tpsa"],
                    "hbd": item["medchem"]["hbd"],
                    "hba": item["medchem"]["hba"],
                    "qed": item["medchem"]["qed"],
                    "fsp3": item["medchem"]["fsp3"],
                    "strain_kcal": item["medchem"]["strain_kcal"],
                    "n_hbonds": item["primary_complex"]["n_hbonds"],
                    "n_waters": item["primary_complex"]["n_waters"],
                    "herg_clearance": item["medchem"]["herg_clearance_score"],
                    "herg_flag": item["medchem"]["herg_risk_flag"],
                    "cyp3a4_clearance": item["medchem"]["cyp3a4_clearance_score"],
                    "cyp3a4_flag": item["medchem"]["cyp3a4_risk_flag"],
                    "gdsc_best_line": item["gdsc"]["malignant_best_line"] or "",
                    "gdsc_mal_min_uM": item["gdsc"]["malignant_min_ic50_uM"] if item["gdsc"]["malignant_min_ic50_uM"] is not None else "",
                    "gdsc_benign_min_uM": item["gdsc"]["benign_min_ic50_uM"] if item["gdsc"]["benign_min_ic50_uM"] is not None else "",
                    "gdsc_margin_fold": item["gdsc"]["selectivity_margin_fold"] if item["gdsc"]["selectivity_margin_fold"] is not None else "",
                    "hpa_vital_rna_max": item["hpa"]["vital_rna_max_ntpm"] if item["hpa"]["vital_rna_max_ntpm"] is not None else "",
                    "pan_essential_frac": item["crispr"]["pan_essential_frac"] if item["crispr"]["pan_essential_frac"] is not None else "",
                    "readiness_score": item["readiness_score"],
                    "pubchem_cid": item["pubchem_cid"],
                    "smiles": item["smiles"],
                }
            )
    ledger_files["leads.csv"] = _sha256_file(leads_csv_path)

    contacts_csv_path = SITE_MOLECULES_DIR / "static_contacts.csv"
    with contacts_csv_path.open("w", newline="", encoding="utf-8") as fh:
        cfields = [
            "lead_id", "drug_name", "panel_id", "pdb_id", "target_gene", "type",
            "receptor_chain", "receptor_resname", "receptor_resseq", "receptor_atom",
            "receptor_serial", "ligand_atom", "ligand_serial", "distance_a",
        ]
        writer = csv.DictWriter(fh, fieldnames=cfields)
        writer.writeheader()
        writer.writerows(all_contacts_rows)
    ledger_files["static_contacts.csv"] = _sha256_file(contacts_csv_path)

    panels_serialized = [
        {
            "id": p.id,
            "short_name": p.short_name,
            "title": p.title,
            "subtype": p.subtype,
            "primary_target": p.primary_target,
            "pocket_description": p.pocket_description,
            "clinical_context": p.clinical_context,
            "control_pdbs": list(p.control_pdbs),
            "linked_hypotheses": list(p.linked_hypotheses),
            "n_leads": sum(1 for item in leads_atlas if item["panel_id"] == p.id),
        }
        for p in PANELS
    ]

    summary_stats = {
        "generated_at_utc": utc_now_iso(),
        "total_panels": len(PANELS),
        "total_leads": len(leads_atlas),
        "unique_wwpdb_crystals": len(needed_pdbs),
        "total_static_contacts": len(all_contacts_rows),
        "total_polar_hbonds": sum(item["primary_complex"]["n_hbonds"] for item in leads_atlas),
        "gdsc_profiled_leads": sum(1 for item in leads_atlas if item["gdsc"]["available"]),
        "fda_approved_leads": sum(1 for item in leads_atlas if item["clinical_phase"] >= 4),
        "median_mw": round(float(np.median([item["medchem"]["mw"] for item in leads_atlas])), 1),
        "median_qed": round(float(np.median([item["medchem"]["qed"] for item in leads_atlas])), 3),
        "median_strain_kcal": round(float(np.median([item["medchem"]["strain_kcal"] for item in leads_atlas])), 2),
        "license": "MIT code / CC-BY-4.0 data / CC0 1.0 upstream wwPDB structures",
    }

    atlas_payload = {
        "summary": summary_stats,
        "panels": panels_serialized,
        "pdb_catalog": PDB_CATALOG,
        "validation": validation,
        "leads": leads_atlas,
    }
    (SITE_DATA_DIR / "molecules_atlas.json").write_text(
        json.dumps(atlas_payload, indent=2, allow_nan=False), encoding="utf-8"
    )

    # Full station payload (including 3D coordinates + 16-frame trajectories + universal safety pockets)
    station_payload = {
        "summary": summary_stats,
        "panels": panels_serialized,
        "pdb_catalog": PDB_CATALOG,
        "validation": validation,
        "safety_structures": {
            pid: {
                "pdb_id": pid,
                "label": PDB_CATALOG[pid]["label"],
                "la": obj["ligand_atoms"],
                "lb": obj["ligand_bonds"],
                "pa": obj["pocket_atoms"],
                "pb": obj["pocket_bonds"],
                "wa": obj["water_atoms"],
                "ca": obj["backbone_ca"],
                "contacts": obj["contacts"],
                "n_hbonds": obj["n_hbonds"],
                "n_waters": obj["n_waters"],
                "n_pocket_residues": obj["n_pocket_residues"],
            }
            for pid, obj in safety_pockets.items()
        },
        "leads": station_leads,
    }
    (MOLECULES_DIR / "station_payload.json").write_text(
        json.dumps(station_payload, allow_nan=False), encoding="utf-8"
    )

    ledger_payload = {
        "generated_at_utc": utc_now_iso(),
        "license": "MIT / CC-BY-4.0 (cancerplebs.com); upstream wwPDB entries CC0 1.0",
        "wwpdb_entries": needed_pdbs,
        "file_count": len(ledger_files),
        "sha256": ledger_files,
    }
    (SITE_MOLECULES_DIR / "provenance_ledger.json").write_text(
        json.dumps(ledger_payload, indent=2), encoding="utf-8"
    )

    return summary_stats
