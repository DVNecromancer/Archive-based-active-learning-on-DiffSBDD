from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from rdkit import Chem
except Exception as _rdkit_import_error:  # pragma: no cover
    Chem = None
    RDKIT_IMPORT_ERROR = _rdkit_import_error
else:
    RDKIT_IMPORT_ERROR = None


CPU_THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]

for _thread_var in CPU_THREAD_ENV_VARS:
    os.environ.setdefault(_thread_var, "1")


RESERVED_GLIDE_KEYS = {
    "LIGANDFILE",
    "GRIDFILE",
    "POSE_OUTTYPE",
    "POSES_PER_LIG",
    "JOBNAME",
    "PRECISION",
    "LIG_VSCALE",
    "LIG_CCUT",
    "POSTDOCK_NPOSE",
    "FORCEFIELD",
    "GLIDE_CONS_FINALONLY",
    "NENHANCED_SAMPLING",
    "POSTDOCKSTRAIN",
}


# Fixed constrained-docking settings for the current DRD2/6CM4 workflow.
# The Glide docking search is constrained specifically to ASP114 OD2.
# The independent post-docking required-interaction check remains unchanged
# and, by default, evaluates either ASP114 OD1 or OD2.
CONSTRAINED_GLIDE_FORCEFIELD = "OPLS4"
CONSTRAINED_GLIDE_DEFAULT_PRECISION = "SP"
CONSTRAINED_GLIDE_DEFAULT_POSTDOCK_NPOSE = 100
CONSTRAINED_GLIDE_ENHANCED_SAMPLING = 4
CONSTRAINED_GLIDE_CONSTRAINT_LABEL = "A:ASP:114:OD2(hbond):1"
# When False, no CONSTRAINT_GROUP / FEATURE block is written and
# GLIDE_CONS_FINALONLY is omitted, so Glide docks into the grid freely.
CONSTRAINED_GLIDE_USE_CONSTRAINT = True


REQUIRED_INTERACTION_FIELDS = [
    "interaction_status",
    "interaction_similarity",
    "required_interaction_score",
    "required_interactions_pass",
    "required_interactions_present_count",
    "required_interactions_total",
    "required_interactions_missing",
    "interaction_message",
    "required_interaction_name",
    "saltbridge_target",
    "saltbridge_rule",
    "required_pass_mode",
    "residue_name",
    "residue_chain",
    "residue_number",
    "residue_atoms",
    "n_target_residue_atoms",
    "n_ligand_atoms",
    "ligand_has_explicit_h",
    "n_cation_atoms",
    "cation_atoms",
    "n_hbond_donor_atoms_with_h",
    "hbond_donor_atoms_with_h",
    "saltbridge_ionic_contact_pass",
    "saltbridge_hbond_pass",
    "saltbridge_ionic_and_hbond_any_pass",
    "saltbridge_same_atom_pass",
    "saltbridge_same_group_pass",
    "best_ionic_distance",
    "best_ionic_lig_atom_idx",
    "best_ionic_lig_atom_symbol",
    "best_ionic_lig_atom_formal_charge",
    "best_ionic_receptor_atom",
    "best_hbond_h_acceptor_distance",
    "best_hbond_donor_acceptor_distance",
    "best_hbond_dha_angle",
    "best_hbond_lig_donor_atom_idx",
    "best_hbond_lig_donor_atom_symbol",
    "best_hbond_h_atom_idx",
    "best_hbond_receptor_atom",
    "same_group_lig_atom_indices",
    "n_ionic_hits",
    "ionic_hits",
    "n_hbond_hits",
    "hbond_hits",
]


SUMMARY_APPEND_FIELDS = [
    "pose_rank",
    "pose_name",
    "pose_file",
    "docking_score",
    "docking_status",
    "docking_message",
] + REQUIRED_INTERACTION_FIELDS


SUMMARY_PRIORITY_FIELDS = [
    "workflow_row_level",
    "parent_index",
    "parent_name",
    "parent_smiles_noh",
    "smiles_noh",
    "molecule_index",
    "molecule_name",
    "validity",
    "accepted_for_ligprep",
    "candidate_status",
    "invalid_reason",
    "duplicate_of_parent_index",
    "ecfp4_tanimoto_to_ref",
    "batch_id",
    "batch_record_index",
    "source_name",
    "parent_source_name",
    "gen_unique_id",
    "variant_index",
    "variant_name",
    "prepared_name",
    "variant_file",
    "ligprep_variant_label",
    "ligprep_status",
    "ligprep_message",
    "predocking_property_status",
    "predocking_property_message",
    "predocking_filter_status",
    "predocking_filter_used",
    "predocking_filter_pass",
    "predocking_filter_failed_reasons",
    "predocking_active_gate_names",
    "eligible_for_docking",
] + SUMMARY_APPEND_FIELDS


TERMINAL_FAILURE_STATUSES = {
    "failed",
    "timeout",
    "exception",
    "no_poses",
    "error",
    "glide_failed",
}


logger = logging.getLogger("dock_prepared_variants")
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logger.setLevel(logging.INFO)
logger.handlers.clear()
logger.addHandler(_handler)


def configure_cpu_threads(num_threads: int) -> None:
    num_threads = max(1, int(num_threads))
    for thread_var in CPU_THREAD_ENV_VARS:
        os.environ[thread_var] = str(num_threads)


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_int(value, default=None):
    try:
        text = clean_str(value)
        if text == "":
            return default
        return int(float(text))
    except Exception:
        return default


def fmt_float(value) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.6f}"
    except Exception:
        return ""


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"



# -----------------------------------------------------------------------------
# Optional targeted required-interaction check during docking
# -----------------------------------------------------------------------------
# This is deliberately not a full interaction fingerprint. It only checks one
# targeted acidic-residue salt-bridge-like rule and appends pass/fail columns to
# each pose row. Current default: H-bond-supported salt bridge to ASP114.

Vec3 = Tuple[float, float, float]


def bool_str(value: bool) -> str:
    return "true" if bool(value) else "false"


def truthy(value) -> bool:
    return clean_str(value).lower() in {"true", "1", "yes", "y", "ok"}


def req_fmt_float(value, ndigits: int = 3) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{ndigits}f}"
    except Exception:
        return ""


def req_parse_pdb_atom_line(line: str) -> Optional[dict]:
    if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
        return None
    try:
        serial = int(line[6:11])
    except Exception:
        serial = -1
    name = line[12:16].strip()
    resname = line[17:20].strip()
    chain = line[21].strip()
    try:
        resnum = int(line[22:26])
    except Exception:
        return None
    icode = line[26].strip()
    try:
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
    except Exception:
        return None
    element = line[76:78].strip()
    if not element:
        element = "".join(c for c in name if c.isalpha())[:1]
    return {
        "serial": serial,
        "name": name,
        "resname": resname,
        "chain": chain,
        "resnum": resnum,
        "icode": icode,
        "element": element.upper(),
        "xyz": xyz,
    }


def req_load_target_atoms(
    receptor_pdb: Path,
    resnum: int,
    resname: str,
    chain: Optional[str],
    icode: Optional[str],
    atom_names: Sequence[str],
) -> List[dict]:
    wanted_names = {x.upper() for x in atom_names}
    out: List[dict] = []
    with receptor_pdb.open("rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            atom = req_parse_pdb_atom_line(line)
            if atom is None:
                continue
            if int(atom["resnum"]) != int(resnum):
                continue
            if resname and str(atom["resname"]).upper() != str(resname).upper():
                continue
            if chain is not None and str(atom["chain"]) != str(chain):
                continue
            if icode is not None and str(atom["icode"]) != str(icode):
                continue
            if str(atom["name"]).upper() in wanted_names:
                out.append(atom)
    return out


def req_receptor_atom_label(atom: dict) -> str:
    chain = str(atom.get("chain", "")) or "_"
    return f"{atom.get('resname', '')}{atom.get('resnum', '')}:{chain}:{atom.get('name', '')}"


def req_dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def req_angle_dha(donor: Vec3, hydrogen: Vec3, acceptor: Vec3) -> float:
    """D-H...A angle in degrees, measured at H. Ideal is 180 degrees."""
    v1 = (donor[0] - hydrogen[0], donor[1] - hydrogen[1], donor[2] - hydrogen[2])
    v2 = (acceptor[0] - hydrogen[0], acceptor[1] - hydrogen[1], acceptor[2] - hydrogen[2])
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    cosang = sum(v1[i] * v2[i] for i in range(3)) / (n1 * n2)
    cosang = max(-1.0, min(1.0, cosang))
    return math.degrees(math.acos(cosang))


def req_iter_sdf_mols(path: Path, sanitize: bool):
    lower = path.name.lower()
    if lower.endswith(".gz") or lower.endswith(".sdfgz") or lower.endswith(".sdf.gz"):
        with gzip.open(path, "rb") as handle:
            supplier = Chem.ForwardSDMolSupplier(handle, sanitize=sanitize, removeHs=False, strictParsing=False)
            for mol in supplier:
                yield mol
    else:
        supplier = Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=False, strictParsing=False)
        for mol in supplier:
            yield mol


def req_read_first_sdf_mol(path: Path):
    if Chem is None:
        raise RuntimeError(f"RDKit import failed: {RDKIT_IMPORT_ERROR!r}")
    last_error = None
    for sanitize in (True, False):
        try:
            for mol in req_iter_sdf_mols(path, sanitize=sanitize):
                if mol is not None:
                    return mol
        except Exception as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    return None


def req_atom_xyz(mol, idx: int) -> Vec3:
    conf = mol.GetConformer()
    pos = conf.GetAtomPosition(idx)
    return (float(pos.x), float(pos.y), float(pos.z))


def req_explicit_h_neighbors(atom) -> List[int]:
    return [nbr.GetIdx() for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 1]


def req_atom_label(mol, idx: int) -> str:
    atom = mol.GetAtomWithIdx(idx)
    charge = atom.GetFormalCharge()
    ch = f"{charge:+d}" if charge else "0"
    return f"{atom.GetSymbol()}{idx + 1}(q={ch})"


def req_is_hbond_donor_with_explicit_h(atom) -> bool:
    # N/O/S donor with at least one explicit H coordinate.
    if atom.GetAtomicNum() not in (7, 8, 16):
        return False
    return bool(req_explicit_h_neighbors(atom))


def req_is_cationic_atom(atom, infer_protonated_n: bool = False) -> bool:
    if atom.GetFormalCharge() > 0:
        return True
    if infer_protonated_n and atom.GetAtomicNum() == 7:
        # Conservative fallback if a file missed formal charges.
        # A neutral N with explicit H and >=4 neighbors is likely protonated.
        if req_explicit_h_neighbors(atom) and len(list(atom.GetNeighbors())) >= 4:
            return True
    return False


def req_cationic_group_atoms(mol, cation_idx: int) -> List[int]:
    """
    Pragmatic same-cationic-group definition.

    Always includes the cationic atom. For amidinium/guanidinium-like N-C(N)N
    motifs, include the central carbon and all attached nitrogens, so that one
    N can make the ionic contact while another N in the same charged group
    donates the H-bond.
    """
    group = {cation_idx}
    atom = mol.GetAtomWithIdx(cation_idx)
    for nbr in atom.GetNeighbors():
        if nbr.GetFormalCharge() > 0:
            group.add(nbr.GetIdx())
        if nbr.GetAtomicNum() == 6:
            n_neighbors = [x.GetIdx() for x in nbr.GetNeighbors() if x.GetAtomicNum() == 7]
            if len(n_neighbors) >= 2:
                group.add(nbr.GetIdx())
                group.update(n_neighbors)
    return sorted(group)


def required_empty_result(required_config: dict, status: str, message: str) -> Dict[str, str]:
    target_atoms = required_config.get("target_atoms", []) or []
    required_name = str(required_config.get("required_interaction_name", "required_saltbridge"))
    residue_atoms = ";".join(req_receptor_atom_label(a) for a in target_atoms)
    out = {field: "" for field in REQUIRED_INTERACTION_FIELDS}
    out.update(
        {
            "interaction_status": status,
            "interaction_message": message,
            "required_interactions_pass": "false",
            "required_interaction_score": "0",
            "required_interactions_present_count": "0",
            "required_interactions_total": "1",
            "required_interactions_missing": required_name,
            "required_interaction_name": required_name,
            "saltbridge_target": str(required_config.get("target_label", "")),
            "saltbridge_rule": str(required_config.get("saltbridge_rule", "")),
            "required_pass_mode": str(required_config.get("pass_mode", "same_group")),
            "residue_name": str(required_config.get("resname", "")),
            "residue_chain": str(required_config.get("chain", "")),
            "residue_number": str(required_config.get("resnum", "")),
            "residue_atoms": residue_atoms,
            "n_target_residue_atoms": str(len(target_atoms)),
        }
    )
    if str(required_config.get("compat_interaction_similarity", "required_score")) == "required_score":
        out["interaction_similarity"] = "0"
    return out


def evaluate_pose_required_interaction(pose: dict, required_config: Optional[dict]) -> Dict[str, str]:
    if not required_config or not required_config.get("enabled", False):
        return {}

    result = required_empty_result(required_config, "error", "not_started")
    target_atoms = required_config.get("target_atoms", []) or []
    pose_path = Path(clean_str(pose.get("pose_file", "")))

    if not target_atoms:
        result["interaction_message"] = "target_residue_atoms_not_found"
        return result
    if not pose_path.exists():
        result["interaction_message"] = "pose_file_not_found"
        return result
    if Chem is None:
        result["interaction_message"] = f"rdkit_import_failed: {RDKIT_IMPORT_ERROR!r}"
        return result

    try:
        mol = req_read_first_sdf_mol(pose_path)
    except Exception as exc:
        result["interaction_message"] = f"failed_to_read_pose: {type(exc).__name__}: {exc}"
        return result

    if mol is None:
        result["interaction_message"] = "no_valid_molecule_in_sdf"
        return result
    if mol.GetNumConformers() == 0:
        result["interaction_message"] = "ligand_has_no_conformer_coordinates"
        return result

    contact_dist_max = float(required_config["contact_dist_max"])
    hbond_h_acceptor_dist_max = float(required_config["hbond_h_acceptor_dist_max"])
    hbond_donor_acceptor_dist_max = float(required_config["hbond_donor_acceptor_dist_max"])
    hbond_angle_min = float(required_config["hbond_angle_min"])
    infer_protonated_n = bool(required_config.get("infer_protonated_n", False))
    pass_mode = str(required_config.get("pass_mode", "same_group"))
    compat_interaction_similarity = str(required_config.get("compat_interaction_similarity", "required_score"))

    result["interaction_status"] = "ok"
    result["n_ligand_atoms"] = str(int(mol.GetNumAtoms()))
    ligand_has_explicit_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    result["ligand_has_explicit_h"] = bool_str(ligand_has_explicit_h)

    cation_idxs = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() != 1 and req_is_cationic_atom(atom, infer_protonated_n=infer_protonated_n)
    ]
    donor_idxs = [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() != 1 and req_is_hbond_donor_with_explicit_h(atom)
    ]

    result["n_cation_atoms"] = str(len(cation_idxs))
    result["cation_atoms"] = ";".join(req_atom_label(mol, i) for i in cation_idxs)
    result["n_hbond_donor_atoms_with_h"] = str(len(donor_idxs))
    result["hbond_donor_atoms_with_h"] = ";".join(req_atom_label(mol, i) for i in donor_idxs)

    ionic_hits: List[Dict[str, object]] = []
    for cidx in cation_idxs:
        cxyz = req_atom_xyz(mol, cidx)
        c_atom = mol.GetAtomWithIdx(cidx)
        group = req_cationic_group_atoms(mol, cidx)
        for rec_atom in target_atoms:
            d = req_dist(cxyz, rec_atom["xyz"])
            if d <= contact_dist_max:
                ionic_hits.append(
                    {
                        "cation_idx": cidx,
                        "cation_symbol": c_atom.GetSymbol(),
                        "cation_label": req_atom_label(mol, cidx),
                        "cation_charge": c_atom.GetFormalCharge(),
                        "receptor_atom": req_receptor_atom_label(rec_atom),
                        "distance": d,
                        "group": group,
                    }
                )

    hbond_hits: List[Dict[str, object]] = []
    for didx in donor_idxs:
        donor_atom = mol.GetAtomWithIdx(didx)
        dxyz = req_atom_xyz(mol, didx)
        for hidx in req_explicit_h_neighbors(donor_atom):
            hxyz = req_atom_xyz(mol, hidx)
            for rec_atom in target_atoms:
                h_a = req_dist(hxyz, rec_atom["xyz"])
                d_a = req_dist(dxyz, rec_atom["xyz"])
                dha = req_angle_dha(dxyz, hxyz, rec_atom["xyz"])
                if (
                    h_a <= hbond_h_acceptor_dist_max
                    and d_a <= hbond_donor_acceptor_dist_max
                    and dha >= hbond_angle_min
                ):
                    hbond_hits.append(
                        {
                            "donor_idx": didx,
                            "donor_symbol": donor_atom.GetSymbol(),
                            "donor_label": req_atom_label(mol, didx),
                            "h_idx": hidx,
                            "h_label": req_atom_label(mol, hidx),
                            "receptor_atom": req_receptor_atom_label(rec_atom),
                            "h_acceptor_distance": h_a,
                            "donor_acceptor_distance": d_a,
                            "dha_angle": dha,
                        }
                    )

    ionic_pass = bool(ionic_hits)
    hbond_pass = bool(hbond_hits)
    same_atom_pairs: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    same_group_pairs: List[Tuple[Dict[str, object], Dict[str, object]]] = []
    for ih in ionic_hits:
        group = set(ih["group"])
        for hh in hbond_hits:
            if ih["cation_idx"] == hh["donor_idx"]:
                same_atom_pairs.append((ih, hh))
            if hh["donor_idx"] in group:
                same_group_pairs.append((ih, hh))

    if pass_mode == "same_atom":
        required_pass = bool(same_atom_pairs)
        best_pair = min(
            same_atom_pairs,
            key=lambda p: (float(p[0]["distance"]), float(p[1]["h_acceptor_distance"]), -float(p[1]["dha_angle"])),
            default=None,
        )
    elif pass_mode == "same_group":
        required_pass = bool(same_group_pairs)
        best_pair = min(
            same_group_pairs,
            key=lambda p: (float(p[0]["distance"]), float(p[1]["h_acceptor_distance"]), -float(p[1]["dha_angle"])),
            default=None,
        )
    elif pass_mode == "ionic_and_hbond_any":
        required_pass = bool(ionic_hits and hbond_hits)
        best_ionic_tmp = min(ionic_hits, key=lambda x: float(x["distance"]), default=None)
        best_hbond_tmp = min(hbond_hits, key=lambda x: (float(x["h_acceptor_distance"]), -float(x["dha_angle"])), default=None)
        best_pair = (best_ionic_tmp, best_hbond_tmp) if best_ionic_tmp and best_hbond_tmp else None
    elif pass_mode == "ionic_only":
        required_pass = bool(ionic_hits)
        best_ionic_tmp = min(ionic_hits, key=lambda x: float(x["distance"]), default=None)
        best_pair = (best_ionic_tmp, None) if best_ionic_tmp else None
    else:
        required_pass = False
        best_pair = None

    best_ionic = min(ionic_hits, key=lambda x: float(x["distance"]), default=None)
    best_hbond = min(hbond_hits, key=lambda x: (float(x["h_acceptor_distance"]), -float(x["dha_angle"])), default=None)

    if best_pair is not None:
        best_ionic_for_report, best_hbond_for_report = best_pair
    else:
        best_ionic_for_report, best_hbond_for_report = best_ionic, best_hbond

    result["saltbridge_ionic_contact_pass"] = bool_str(ionic_pass)
    result["saltbridge_hbond_pass"] = bool_str(hbond_pass)
    result["saltbridge_ionic_and_hbond_any_pass"] = bool_str(bool(ionic_hits and hbond_hits))
    result["saltbridge_same_atom_pass"] = bool_str(bool(same_atom_pairs))
    result["saltbridge_same_group_pass"] = bool_str(bool(same_group_pairs))
    result["required_interactions_pass"] = bool_str(required_pass)
    result["required_interaction_score"] = "1" if required_pass else "0"
    result["required_interactions_present_count"] = "1" if required_pass else "0"
    result["required_interactions_missing"] = "" if required_pass else str(required_config["required_interaction_name"])

    if best_ionic_for_report:
        result["best_ionic_distance"] = req_fmt_float(best_ionic_for_report["distance"], 3)
        result["best_ionic_lig_atom_idx"] = str(int(best_ionic_for_report["cation_idx"]) + 1)
        result["best_ionic_lig_atom_symbol"] = str(best_ionic_for_report["cation_symbol"])
        result["best_ionic_lig_atom_formal_charge"] = str(best_ionic_for_report["cation_charge"])
        result["best_ionic_receptor_atom"] = str(best_ionic_for_report["receptor_atom"])
        result["same_group_lig_atom_indices"] = ";".join(str(int(i) + 1) for i in best_ionic_for_report["group"])
    if best_hbond_for_report:
        result["best_hbond_h_acceptor_distance"] = req_fmt_float(best_hbond_for_report["h_acceptor_distance"], 3)
        result["best_hbond_donor_acceptor_distance"] = req_fmt_float(best_hbond_for_report["donor_acceptor_distance"], 3)
        result["best_hbond_dha_angle"] = req_fmt_float(best_hbond_for_report["dha_angle"], 1)
        result["best_hbond_lig_donor_atom_idx"] = str(int(best_hbond_for_report["donor_idx"]) + 1)
        result["best_hbond_lig_donor_atom_symbol"] = str(best_hbond_for_report["donor_symbol"])
        result["best_hbond_h_atom_idx"] = str(int(best_hbond_for_report["h_idx"]) + 1)
        result["best_hbond_receptor_atom"] = str(best_hbond_for_report["receptor_atom"])

    result["n_ionic_hits"] = str(len(ionic_hits))
    result["ionic_hits"] = "; ".join(
        f"{x['cation_label']}--{x['receptor_atom']} d={float(x['distance']):.3f}A group={','.join(str(int(i) + 1) for i in x['group'])}"
        for x in ionic_hits
    )
    result["n_hbond_hits"] = str(len(hbond_hits))
    result["hbond_hits"] = "; ".join(
        f"{x['donor_label']}-H{int(x['h_idx']) + 1}...{x['receptor_atom']} H-A={float(x['h_acceptor_distance']):.3f}A D-A={float(x['donor_acceptor_distance']):.3f}A angle={float(x['dha_angle']):.1f}"
        for x in hbond_hits
    )

    if required_pass:
        result["interaction_message"] = f"pass_{pass_mode}"
    elif not cation_idxs:
        result["interaction_message"] = "fail_no_ligand_cation_atoms"
    elif not ionic_hits:
        result["interaction_message"] = "fail_no_target_ionic_contact_within_cutoff"
    elif not ligand_has_explicit_h:
        result["interaction_message"] = "fail_no_explicit_ligand_hydrogens_for_hbond_geometry"
    elif not hbond_hits:
        result["interaction_message"] = "fail_no_ligand_to_target_hbond_geometry"
    elif pass_mode in {"same_atom", "same_group"}:
        result["interaction_message"] = f"fail_ionic_and_hbond_exist_but_not_{pass_mode}"
    else:
        result["interaction_message"] = "fail_required_rule"

    if compat_interaction_similarity == "required_score":
        result["interaction_similarity"] = result["required_interaction_score"]
    elif compat_interaction_similarity == "none":
        result["interaction_similarity"] = ""
    else:
        result["interaction_message"] = f"bad_compat_interaction_similarity_{compat_interaction_similarity}"

    return result


def annotate_poses_with_required_interaction(poses: List[dict], required_config: Optional[dict]) -> List[dict]:
    if not required_config or not required_config.get("enabled", False):
        return poses
    out: List[dict] = []
    for pose in poses:
        new_pose = dict(pose)
        new_pose.update(evaluate_pose_required_interaction(new_pose, required_config))
        out.append(new_pose)
    return out


def build_required_interaction_config(args) -> Optional[dict]:
    if not args.check_required_saltbridge:
        return None
    if Chem is None:
        raise RuntimeError(f"RDKit is required for --check_required_saltbridge but could not be imported: {RDKIT_IMPORT_ERROR!r}")
    if args.required_receptor_pdb is None:
        raise RuntimeError("--required_receptor_pdb is required when --check_required_saltbridge is enabled")
    receptor_pdb = args.required_receptor_pdb.expanduser().resolve()
    if not receptor_pdb.is_file():
        raise RuntimeError(f"required receptor PDB not found: {receptor_pdb}")
    target_atoms = req_load_target_atoms(
        receptor_pdb=receptor_pdb,
        resnum=args.required_resnum,
        resname=args.required_resname,
        chain=args.required_chain,
        icode=args.required_icode,
        atom_names=args.required_target_atom_names,
    )
    if not target_atoms:
        raise RuntimeError(
            "No required-interaction target atoms found for "
            f"{args.required_resname}{args.required_resnum} chain={args.required_chain!r} "
            f"atoms={args.required_target_atom_names} in {receptor_pdb}"
        )

    target_label = f"{args.required_resname}{args.required_resnum}"
    if args.required_chain:
        target_label += f":chain{args.required_chain}"
    target_label += ":" + ",".join(args.required_target_atom_names)
    rule = (
        f"cation_to_target <= {args.required_contact_dist_max} A; "
        f"D-H...A H-A <= {args.required_hbond_h_acceptor_dist_max} A; "
        f"D-A <= {args.required_hbond_donor_acceptor_dist_max} A; "
        f"angle >= {args.required_hbond_angle_min} deg; "
        f"pass_mode={args.required_pass_mode}"
    )

    return {
        "enabled": True,
        "receptor_pdb": str(receptor_pdb),
        "target_atoms": target_atoms,
        "target_atom_labels": [req_receptor_atom_label(a) for a in target_atoms],
        "required_interaction_name": args.required_interaction_name,
        "target_label": target_label,
        "saltbridge_rule": rule,
        "pass_mode": args.required_pass_mode,
        "contact_dist_max": args.required_contact_dist_max,
        "hbond_h_acceptor_dist_max": args.required_hbond_h_acceptor_dist_max,
        "hbond_donor_acceptor_dist_max": args.required_hbond_donor_acceptor_dist_max,
        "hbond_angle_min": args.required_hbond_angle_min,
        "infer_protonated_n": bool(args.required_infer_protonated_n),
        "compat_interaction_similarity": args.compat_interaction_similarity,
        "resname": args.required_resname,
        "resnum": args.required_resnum,
        "chain": args.required_chain or "",
        "icode": args.required_icode or "",
        "target_atom_names": list(args.required_target_atom_names),
    }


def atomic_write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    os.replace(tmp, path)


def read_csv_rows(path: Path) -> List[dict]:
    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_summary_fieldnames(rows: List[dict]) -> List[str]:
    seen = set()
    out = []

    for field in SUMMARY_PRIORITY_FIELDS:
        out.append(field)
        seen.add(field)

    for row in rows:
        for key in row.keys():
            if key not in seen:
                out.append(key)
                seen.add(key)

    return out


def log_progress(
    processed: int,
    total: int,
    start_time: float,
    total_pose_files: int,
) -> None:
    elapsed = time.time() - start_time
    remaining = total - processed
    pct = (processed / total * 100.0) if total else 100.0

    avg_per_variant = elapsed / processed if processed > 0 else 0.0
    eta_seconds = avg_per_variant * remaining
    eta_finish = datetime.now() + timedelta(seconds=eta_seconds)

    logger.info(
        "progress: %d/%d | %d remaining | %.1f%% | poses=%d | elapsed %s | avg %s/variant | ETA %s | finish ~ %s",
        processed,
        total,
        remaining,
        pct,
        total_pose_files,
        format_seconds(elapsed),
        format_seconds(avg_per_variant),
        format_seconds(eta_seconds),
        eta_finish.strftime("%Y-%m-%d %H:%M:%S"),
    )


def strip_sdf_like_ext(name: str) -> str:
    for suffix in [
        ".sdfgz",
        ".sdf.gz",
        ".sd.gz",
        ".sdf",
        ".sd",
        ".maegz",
        ".mae.gz",
        ".mae",
        ".mol2",
        ".pdb",
    ]:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def parse_variant_name_from_prepared(path: Path) -> Tuple[str, str, str]:
    name = path.name

    if name.endswith("_prepared.sdf.gz"):
        stem = name[: -len("_prepared.sdf.gz")]
    elif name.endswith("_prepared.sdfgz"):
        stem = name[: -len("_prepared.sdfgz")]
    elif name.endswith("_prepared.sdf"):
        stem = name[: -len("_prepared.sdf")]
    else:
        stem = path.stem
        if stem.endswith("_prepared"):
            stem = stem[: -len("_prepared")]

    m = re.match(r"^(?P<parent>\d+)-(?P<variant>\d+)$", stem)
    if m:
        return stem, m.group("parent"), m.group("variant")

    return stem, stem, ""


def resolve_file(path_text: str, shared_files_dir: Path) -> Path:
    text = clean_str(path_text)
    p = Path(text)

    if p.is_absolute():
        return p

    if p.exists():
        return p.resolve()

    candidate = shared_files_dir / p
    if candidate.exists():
        return candidate.resolve()

    candidate = shared_files_dir / p.name
    return candidate.resolve()


def resolve_existing_pose_file(path_text: str, shared_files_dir: Path) -> Optional[Path]:
    text = clean_str(path_text)
    if not text:
        return None

    p = Path(text)
    candidates = []

    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append((Path.cwd() / p).resolve())
        candidates.append((shared_files_dir / p).resolve())
        candidates.append((shared_files_dir / p.name).resolve())

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    return None


def find_variant_file_from_row(row: dict, shared_files_dir: Path) -> Optional[Path]:
    for key in ("variant_file", "prepared_file", "prepared_variant_file"):
        value = clean_str(row.get(key, ""))
        if value:
            p = resolve_file(value, shared_files_dir)
            if p.exists():
                return p

    variant_name = clean_str(row.get("variant_name", ""))
    prepared_name = clean_str(row.get("prepared_name", ""))

    for name in [variant_name, prepared_name]:
        if not name:
            continue

        candidates = [
            shared_files_dir / f"{name}_prepared.sdf",
            shared_files_dir / f"{name}_prepared.sdfgz",
            shared_files_dir / f"{name}_prepared.sdf.gz",
        ]

        for p in candidates:
            if p.exists():
                return p.resolve()

    return None


def variant_name_from_summary_row(row: dict) -> str:
    variant_name = clean_str(row.get("variant_name", ""))

    if variant_name:
        return variant_name

    prepared_name = clean_str(row.get("prepared_name", ""))
    if re.match(r"^\d+-\d+$", prepared_name):
        return prepared_name

    return ""


def summarize_predocking_filter_rows(rows: List[dict]) -> dict:
    """
    Summarize unique LigPrep-successful variants before docking.

    Backward compatibility:
        If eligible_for_docking is absent from the CSV, every usable LigPrep
        variant is considered a pre-docking pass.
    """
    filter_applied = any("eligible_for_docking" in row for row in rows)
    unique_variants: Dict[str, dict] = {}

    for row in rows:
        variant_name = variant_name_from_summary_row(row)
        if not variant_name:
            continue

        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status and ligprep_status not in {"ok", "skipped_existing"}:
            continue

        unique_variants.setdefault(variant_name, row)

    ligprep_variant_count = len(unique_variants)

    if filter_applied:
        predocking_pass_variant_count = sum(
            1
            for row in unique_variants.values()
            if truthy(row.get("eligible_for_docking", ""))
        )
        predocking_fail_variant_count = (
            ligprep_variant_count - predocking_pass_variant_count
        )
    else:
        predocking_pass_variant_count = ligprep_variant_count
        predocking_fail_variant_count = 0

    return {
        "predocking_filter_applied": bool(filter_applied),
        "ligprep_variant_count": ligprep_variant_count,
        "predocking_pass_variant_count": predocking_pass_variant_count,
        "predocking_fail_variant_count": predocking_fail_variant_count,
    }


def load_variant_tasks_from_summary(
    summary_csv: Path,
    shared_files_dir: Path,
) -> List[dict]:
    rows = read_csv_rows(summary_csv)
    tasks_by_variant: Dict[str, dict] = {}

    # The pre-docking filter writes this column for every row. If the column is
    # absent, preserve the old behavior and dock all LigPrep-successful rows.
    eligibility_column_present = any(
        "eligible_for_docking" in row
        for row in rows
    )

    for row in rows:
        variant_name = variant_name_from_summary_row(row)
        if not variant_name:
            continue

        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status and ligprep_status not in {"ok", "skipped_existing"}:
            continue

        if (
            eligibility_column_present
            and not truthy(row.get("eligible_for_docking", ""))
        ):
            continue

        variant_file = find_variant_file_from_row(row, shared_files_dir)
        if variant_file is None:
            continue

        if variant_name in tasks_by_variant:
            continue

        (
            fallback_variant_name,
            fallback_parent,
            fallback_variant,
        ) = parse_variant_name_from_prepared(variant_file)

        task = {
            "variant_name": variant_name or fallback_variant_name,
            "parent_index": clean_str(
                row.get("parent_index", fallback_parent)
            ),
            "variant_index": clean_str(
                row.get("variant_index", fallback_variant)
            ),
            "variant_file": str(variant_file),
            "base_row": dict(row),
        }

        tasks_by_variant[task["variant_name"]] = task

    tasks = list(tasks_by_variant.values())
    tasks.sort(
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            clean_str(r.get("variant_name", "")),
        )
    )

    return tasks

def iter_sdf_records_raw(path: Path) -> Iterable[bytes]:
    lower = path.name.lower()
    opener = gzip.open if lower.endswith(".gz") or lower.endswith(".sdfgz") else open

    with opener(path, "rb") as fh:
        buf: List[bytes] = []

        for line in fh:
            buf.append(line)

            if line.rstrip(b"\r\n") == b"$$$$":
                yield b"".join(buf)
                buf = []

        if buf:
            yield b"".join(buf)


def write_raw_record_sdfgz(record: bytes, out_gz: Path) -> None:
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wb") as fh:
        fh.write(record)


def parse_sdf_properties_from_record(record: bytes) -> Dict[str, str]:
    """
    Robust SDF property parser.

    Handles headers like:
        >  <r_i_docking_score>  (4)
        -4.14473

    This is intentionally not strict, because Glide may append indices or
    spacing after the property header.
    """
    text = record.decode("utf-8", errors="replace")
    lines = text.splitlines()

    props: Dict[str, str] = {}
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.lstrip().startswith(">"):
            m = re.search(r"<([^>]+)>", line)
            if m:
                prop_name = m.group(1).strip()
                i += 1

                values = []
                while i < len(lines):
                    current = lines[i]

                    if current.strip() == "$$$$":
                        break

                    if current.strip() == "":
                        break

                    values.append(current)
                    i += 1

                props[prop_name] = "\n".join(values).strip()
                continue

        i += 1

    return props


def first_float_from_text(text: str) -> Optional[float]:
    if text is None:
        return None

    m = re.search(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", str(text))
    if not m:
        return None

    try:
        return float(m.group(0))
    except Exception:
        return None


def extract_score_from_record(record: bytes) -> Optional[float]:
    props = parse_sdf_properties_from_record(record)

    if not props:
        return None

    lower_to_original = {k.lower(): k for k in props.keys()}

    priority_exact = [
        "r_i_docking_score",
        "docking_score",
        "r_i_glide_gscore",
        "glide_gscore",
        "r_i_glide_score",
        "glide_score",
    ]

    for key in priority_exact:
        original = lower_to_original.get(key.lower())
        if original is not None:
            score = first_float_from_text(props.get(original, ""))
            if score is not None:
                return score

    for prop_name, value in props.items():
        low = prop_name.lower()
        if "docking_score" in low:
            score = first_float_from_text(value)
            if score is not None:
                return score

    for prop_name, value in props.items():
        low = prop_name.lower()
        if "glide" in low and "score" in low:
            score = first_float_from_text(value)
            if score is not None:
                return score

    for prop_name, value in props.items():
        low = prop_name.lower()
        if low.endswith("_score") or low == "score":
            score = first_float_from_text(value)
            if score is not None:
                return score

    return None


def parse_extra_glide_keywords(items: Sequence[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    seen = set()

    for item in items:
        if "=" not in item:
            raise ValueError(f"Bad --glide_keyword '{item}'. Use KEY=VALUE")

        key, value = item.split("=", 1)
        key = key.strip().upper()
        value = value.strip()

        if not key:
            raise ValueError(f"Bad --glide_keyword '{item}'. Empty KEY")
        if value == "":
            raise ValueError(f"Bad --glide_keyword '{item}'. Empty VALUE")
        if key in RESERVED_GLIDE_KEYS:
            raise ValueError(
                f"Bad --glide_keyword '{item}'. "
                f"{key} is already controlled by the script or by dedicated CLI options."
            )
        if key in seen:
            raise ValueError(f"Duplicate --glide_keyword for {key}")

        out.append((key, value))
        seen.add(key)

    return out


def write_glide_in(
    infile: Path,
    ligand_path: Path,
    grid_zip: Path,
    jobname: str,
    poses_per_lig: int,
    precision: Optional[str] = None,
    lig_vscale: Optional[float] = None,
    lig_ccut: Optional[float] = None,
    postdock_npose: Optional[int] = None,
    extra_keywords: Sequence[Tuple[str, str]] = (),
) -> None:
    """Write one Glide docking input file, constrained or unconstrained.

    Fixed workflow settings:
      - FORCEFIELD OPLS4
      - NENHANCED_SAMPLING 4
      - POSTDOCKSTRAIN True

    When CONSTRAINED_GLIDE_USE_CONSTRAINT is true (the default, and what the
    published campaign used) the file additionally carries:
      - GLIDE_CONS_FINALONLY True
      - a CONSTRAINT_GROUP requiring CONSTRAINED_GLIDE_CONSTRAINT_LABEL
      - ligand donor FEATURE patterns the constraint matches against

    When it is false those three blocks are omitted entirely and Glide docks
    freely into the grid. This requires nothing of the grid, so an
    unconstrained run works against either a plain grid or a grid that happens
    to define constraints. The reverse is not true: USE_CONS against a grid
    with no matching constraint is a Glide error.

    SP and POSTDOCK_NPOSE=100 are the workflow defaults, while the existing
    dedicated CLI options can still explicitly override precision and
    POSTDOCK_NPOSE for compatibility with the outer pipeline.
    """
    effective_precision = (
        precision
        if precision is not None
        else CONSTRAINED_GLIDE_DEFAULT_PRECISION
    )
    effective_postdock_npose = (
        postdock_npose
        if postdock_npose is not None
        else CONSTRAINED_GLIDE_DEFAULT_POSTDOCK_NPOSE
    )

    lines = [
        f"FORCEFIELD   {CONSTRAINED_GLIDE_FORCEFIELD}\n",
        *(["GLIDE_CONS_FINALONLY   True\n"] if CONSTRAINED_GLIDE_USE_CONSTRAINT else []),
        f"GRIDFILE   {grid_zip.resolve()}\n",
        f"LIGANDFILE   {ligand_path.resolve()}\n",
        f"NENHANCED_SAMPLING   {CONSTRAINED_GLIDE_ENHANCED_SAMPLING}\n",
        f"POSES_PER_LIG   {poses_per_lig}\n",
        f"POSTDOCK_NPOSE   {effective_postdock_npose}\n",
        "POSTDOCKSTRAIN   True\n",
        f"PRECISION   {effective_precision}\n",
    ]

    if lig_vscale is not None:
        lines.append(f"LIG_VSCALE   {lig_vscale}\n")
    if lig_ccut is not None:
        lines.append(f"LIG_CCUT   {lig_ccut}\n")

    for key, value in extra_keywords:
        lines.append(f"{key}   {value}\n")

    # Retain the output format/job naming used by the existing workflow so the
    # downstream pose-file discovery and SDF splitting logic are unchanged.
    lines.extend(
        [
            "POSE_OUTTYPE ligandlib_sd\n",
            f"JOBNAME      {jobname}\n",
            "\n",
        ]
    )

    if CONSTRAINED_GLIDE_USE_CONSTRAINT:
        lines.extend(
            [
                "[CONSTRAINT_GROUP:1]\n",
                f"    USE_CONS   {CONSTRAINED_GLIDE_CONSTRAINT_LABEL},\n",
                "    NREQUIRED_CONS   ALL\n",
                "\n",
                "[FEATURE:1]\n",
                '    PATTERN1   "[#1][#7] 1 include"\n',
                '    PATTERN2   "[#1][S;X2] 1 include"\n',
                '    PATTERN3   "[#1][O-] 1 include"\n',
                '    PATTERN4   "[#1][O;X2] 1 include"\n',
                "\n",
            ]
        )

    infile.write_text("".join(lines), encoding="utf-8")


def run_glide(infile: Path, workdir: Path, timeout: int, num_cpu_threads: int) -> Tuple[int, str, str, bool]:
    glide_bin = Path(os.environ["SCHRODINGER"]) / "glide"
    cmd = [str(glide_bin), "-WAIT", "-NOJOBID", "-LOCAL", str(infile)]

    env = os.environ.copy()
    for thread_var in CPU_THREAD_ENV_VARS:
        env[thread_var] = str(max(1, int(num_cpu_threads)))

    timeout_value = timeout if timeout and timeout > 0 else None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(workdir),
        env=env,
        start_new_session=True,
    )

    try:
        out, err = proc.communicate(timeout=timeout_value)
        return proc.returncode, out or "", err or "", False

    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        err = e.stderr or ""

        if isinstance(out, bytes):
            out = out.decode("utf-8", errors="replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")

        timeout_msg = f"Glide timed out after {timeout} seconds"

        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception as kill_error:
            err += f"\nFailed to SIGTERM Glide process group: {kill_error}"

        try:
            more_out, more_err = proc.communicate(timeout=15)
            out += more_out or ""
            err += more_err or ""
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as kill_error:
                err += f"\nFailed to SIGKILL Glide process group: {kill_error}"

            try:
                more_out, more_err = proc.communicate(timeout=5)
                out += more_out or ""
                err += more_err or ""
            except Exception:
                pass

        err = (err or "") + "\n" + timeout_msg
        return -9, out or "", err or "", True


def find_pose_file(jobname: str, workdir: Path) -> Optional[Path]:
    candidates = [
        workdir / f"{jobname}_lib.sdfgz",
        workdir / f"{jobname}_lib.sdf.gz",
        workdir / f"{jobname}_lib.sdf",
        workdir / f"{jobname}.sdfgz",
        workdir / f"{jobname}.sdf.gz",
        workdir / f"{jobname}.sdf",
    ]

    for p in candidates:
        if p.is_file():
            return p

    return None


def split_pose_file(
    pose_file: Path,
    shared_files_dir: Path,
    variant_name: str,
    max_poses: int,
) -> List[dict]:
    written: List[dict] = []

    for pose_idx, record in enumerate(iter_sdf_records_raw(pose_file), start=1):
        if pose_idx > max_poses:
            break

        pose_name = f"{variant_name}_pose_{pose_idx}"
        out_gz = shared_files_dir / f"{pose_name}.sdfgz"

        score = extract_score_from_record(record)
        write_raw_record_sdfgz(record, out_gz)

        written.append(
            {
                "pose_rank": str(pose_idx),
                "pose_name": pose_name,
                "pose_file": str(out_gz.resolve()),
                "docking_score": fmt_float(score),
            }
        )

    return written


def pose_file_preference(path: Path) -> int:
    low = path.name.lower()
    if low.endswith(".sdf"):
        return 30
    if low.endswith(".sdf.gz"):
        return 20
    if low.endswith(".sdfgz"):
        return 10
    return 0


def collect_existing_pose_rows(
    shared_files_dir: Path,
    variant_name: str,
    max_poses: int,
) -> List[dict]:
    candidates = []
    patterns = [
        f"{variant_name}_pose_*.sdfgz",
        f"{variant_name}_pose_*.sdf.gz",
        f"{variant_name}_pose_*.sdf",
    ]

    for pattern in patterns:
        candidates.extend(shared_files_dir.glob(pattern))

    by_rank: Dict[int, Path] = {}

    for pose_file in candidates:
        m = re.search(r"_pose_(\d+)", pose_file.name)
        if not m:
            continue

        pose_idx = int(m.group(1))
        if pose_idx > max_poses:
            continue

        previous = by_rank.get(pose_idx)
        if previous is None or pose_file_preference(pose_file) > pose_file_preference(previous):
            by_rank[pose_idx] = pose_file.resolve()

    rows: List[dict] = []

    for pose_idx in sorted(by_rank):
        pose_file = by_rank[pose_idx]

        score = None
        try:
            records = list(iter_sdf_records_raw(pose_file))
            if records:
                score = extract_score_from_record(records[0])
        except Exception:
            score = None

        rows.append(
            {
                "pose_rank": str(pose_idx),
                "pose_name": strip_sdf_like_ext(pose_file.name),
                "pose_file": str(pose_file.resolve()),
                "docking_score": fmt_float(score),
            }
        )

    return rows


def normalize_status(status: str) -> str:
    return clean_str(status).lower()


def is_terminal_failure_status(status: str) -> bool:
    status = normalize_status(status)

    if not status:
        return False

    if status in TERMINAL_FAILURE_STATUSES:
        return True

    if status.startswith("no_pose_file_rc_"):
        return True

    if "failed" in status:
        return True

    return False


def make_result_from_task_and_poses(task: dict, poses: List[dict], status: str = "skipped_existing") -> dict:
    return {
        "variant_name": clean_str(task.get("variant_name", "")),
        "parent_index": clean_str(task.get("parent_index", "")),
        "variant_index": clean_str(task.get("variant_index", "")),
        "prepared_file": clean_str(task.get("variant_file", "")),
        "status": status,
        "message": "",
        "poses": poses,
    }


def load_previous_docking_results(
    out_dir: Path,
    shared_files_dir: Path,
    max_poses: int,
) -> Dict[str, dict]:
    pose_summary_csv = out_dir / "pose_summary.csv"
    variant_status_csv = out_dir / "variant_status.csv"

    pose_rows_by_variant: Dict[str, List[dict]] = {}

    for row in read_csv_rows(pose_summary_csv):
        variant_name = clean_str(row.get("variant_name", ""))
        if not variant_name:
            continue

        pose_file = resolve_existing_pose_file(row.get("pose_file", ""), shared_files_dir)
        if pose_file is None:
            continue

        pose_rank = safe_int(row.get("pose_rank", ""), None)
        if pose_rank is None:
            m = re.search(r"_pose_(\d+)", pose_file.name)
            pose_rank = int(m.group(1)) if m else 10**12

        if pose_rank > max_poses:
            continue

        pose_row = dict(row)
        pose_row["pose_rank"] = str(pose_rank)
        pose_row["pose_name"] = clean_str(row.get("pose_name", "")) or strip_sdf_like_ext(pose_file.name)
        pose_row["pose_file"] = str(pose_file.resolve())
        pose_row["docking_score"] = clean_str(row.get("docking_score", ""))
        pose_rows_by_variant.setdefault(variant_name, []).append(pose_row)

    for variant_name, rows in pose_rows_by_variant.items():
        rows.sort(key=lambda r: safe_int(r.get("pose_rank", ""), 10**12))

    previous: Dict[str, dict] = {}

    for row in read_csv_rows(variant_status_csv):
        variant_name = clean_str(row.get("variant_name", ""))
        if not variant_name:
            continue

        previous[variant_name] = {
            "variant_name": variant_name,
            "parent_index": clean_str(row.get("parent_index", "")),
            "variant_index": clean_str(row.get("variant_index", "")),
            "prepared_file": clean_str(row.get("prepared_file", "")),
            "status": clean_str(row.get("docking_status", "")),
            "message": clean_str(row.get("docking_message", "")),
            "poses": pose_rows_by_variant.get(variant_name, []),
        }

    for variant_name, poses in pose_rows_by_variant.items():
        if variant_name not in previous:
            fallback_variant_name, fallback_parent, fallback_variant = parse_variant_name_from_prepared(
                Path(f"{variant_name}_prepared.sdf")
            )
            previous[variant_name] = {
                "variant_name": variant_name or fallback_variant_name,
                "parent_index": fallback_parent,
                "variant_index": fallback_variant,
                "prepared_file": "",
                "status": "ok",
                "message": "",
                "poses": poses,
            }

    return previous


def get_resume_result_for_task(
    task: dict,
    previous_by_variant: Dict[str, dict],
    shared_files_dir: Path,
    max_poses: int,
    rerun_failed: bool,
    required_config: Optional[dict] = None,
) -> Optional[dict]:
    variant_name = clean_str(task.get("variant_name", ""))

    existing_poses = collect_existing_pose_rows(shared_files_dir, variant_name, max_poses)
    if existing_poses:
        existing_poses = annotate_poses_with_required_interaction(existing_poses, required_config)
        return make_result_from_task_and_poses(task, existing_poses, status="skipped_existing")

    previous = previous_by_variant.get(variant_name)
    if previous is None:
        return None

    previous_poses = previous.get("poses", [])
    if previous_poses:
        previous_poses = annotate_poses_with_required_interaction(previous_poses, required_config)
        return {
            "variant_name": variant_name,
            "parent_index": clean_str(task.get("parent_index", previous.get("parent_index", ""))),
            "variant_index": clean_str(task.get("variant_index", previous.get("variant_index", ""))),
            "prepared_file": clean_str(task.get("variant_file", previous.get("prepared_file", ""))),
            "status": clean_str(previous.get("status", "skipped_existing")),
            "message": clean_str(previous.get("message", "")),
            "poses": previous_poses,
        }

    previous_status = clean_str(previous.get("status", ""))

    if previous_status and is_terminal_failure_status(previous_status) and not rerun_failed:
        return {
            "variant_name": variant_name,
            "parent_index": clean_str(task.get("parent_index", previous.get("parent_index", ""))),
            "variant_index": clean_str(task.get("variant_index", previous.get("variant_index", ""))),
            "prepared_file": clean_str(task.get("variant_file", previous.get("prepared_file", ""))),
            "status": previous_status,
            "message": clean_str(previous.get("message", "")),
            "poses": [],
        }

    return None


def dock_one_variant(
    task: dict,
    grid_zip: Path,
    jobs_root: Path,
    shared_files_dir: Path,
    target_prefix: str,
    max_poses: int,
    precision: Optional[str],
    lig_vscale: Optional[float],
    lig_ccut: Optional[float],
    postdock_npose: Optional[int],
    extra_keywords: Sequence[Tuple[str, str]],
    dock_timeout: int,
    keep_combined: bool,
    keep_glide_jobs: bool,
    delete_failed_glide_jobs: bool,
    skip_existing: bool,
    clean_existing_job_dir: bool,
    num_cpu_threads: int,
    verbose: bool,
    required_config: Optional[dict] = None,
) -> dict:
    variant_name = clean_str(task["variant_name"])
    parent_index = clean_str(task["parent_index"])
    variant_index = clean_str(task["variant_index"])
    ligand_path = Path(task["variant_file"]).resolve()

    if skip_existing:
        existing = collect_existing_pose_rows(shared_files_dir, variant_name, max_poses)
        if existing:
            existing = annotate_poses_with_required_interaction(existing, required_config)
            return {
                "variant_name": variant_name,
                "parent_index": parent_index,
                "variant_index": variant_index,
                "prepared_file": str(ligand_path),
                "status": "skipped_existing",
                "message": "",
                "poses": existing,
            }

    job_dir = jobs_root / variant_name

    if clean_existing_job_dir and job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)

    ensure_dir(job_dir)

    jobname = f"{target_prefix}-{variant_name}"
    infile = job_dir / f"{jobname}.in"

    write_glide_in(
        infile=infile,
        ligand_path=ligand_path,
        grid_zip=grid_zip,
        jobname=jobname,
        poses_per_lig=max_poses,
        precision=precision,
        lig_vscale=lig_vscale,
        lig_ccut=lig_ccut,
        postdock_npose=postdock_npose,
        extra_keywords=extra_keywords,
    )

    if verbose:
        logger.info("[dock] %s -> %s", ligand_path.name, job_dir)

    rc, out, err, timed_out = run_glide(
        infile=infile,
        workdir=job_dir,
        timeout=dock_timeout,
        num_cpu_threads=num_cpu_threads,
    )

    if verbose and out:
        logger.info("[%s stdout]\n%s", variant_name, out)
    if verbose and err:
        logger.info("[%s stderr]\n%s", variant_name, err)

    if timed_out:
        if delete_failed_glide_jobs and not keep_glide_jobs:
            shutil.rmtree(job_dir, ignore_errors=True)
        return {
            "variant_name": variant_name,
            "parent_index": parent_index,
            "variant_index": variant_index,
            "prepared_file": str(ligand_path),
            "status": "timeout",
            "message": f"Glide timed out after {dock_timeout} seconds",
            "poses": [],
        }

    pose_file = find_pose_file(jobname, job_dir)

    if pose_file is None:
        if delete_failed_glide_jobs and not keep_glide_jobs:
            shutil.rmtree(job_dir, ignore_errors=True)
        return {
            "variant_name": variant_name,
            "parent_index": parent_index,
            "variant_index": variant_index,
            "prepared_file": str(ligand_path),
            "status": f"no_pose_file_rc_{rc}",
            "message": (err or out or "")[-1000:],
            "poses": [],
        }

    poses = split_pose_file(
        pose_file=pose_file,
        shared_files_dir=shared_files_dir,
        variant_name=variant_name,
        max_poses=max_poses,
    )
    poses = annotate_poses_with_required_interaction(poses, required_config)

    if not keep_combined:
        try:
            pose_file.unlink()
        except Exception:
            pass

    if not keep_glide_jobs:
        shutil.rmtree(job_dir, ignore_errors=True)

    return {
        "variant_name": variant_name,
        "parent_index": parent_index,
        "variant_index": variant_index,
        "prepared_file": str(ligand_path),
        "status": "ok",
        "message": "",
        "poses": poses,
    }


def build_pose_summary_rows(results: List[dict]) -> List[dict]:
    pose_summary_rows: List[dict] = []

    for result in results:
        for pose in result.get("poses", []):
            row = {
                "parent_index": clean_str(result.get("parent_index", "")),
                "variant_index": clean_str(result.get("variant_index", "")),
                "variant_name": clean_str(result.get("variant_name", "")),
                "pose_rank": clean_str(pose.get("pose_rank", "")),
                "pose_name": clean_str(pose.get("pose_name", "")),
                "docking_score": clean_str(pose.get("docking_score", "")),
                "prepared_file": clean_str(result.get("prepared_file", "")),
                "pose_file": clean_str(pose.get("pose_file", "")),
                "docking_status": clean_str(result.get("status", "")),
                "docking_message": clean_str(result.get("message", "")),
            }
            skip_pose_keys = set(row.keys()) | {"parent_index", "variant_index", "variant_name", "prepared_file", "docking_status", "docking_message"}
            for key, value in pose.items():
                if key not in skip_pose_keys:
                    row[key] = clean_str(value)
            pose_summary_rows.append(row)

    pose_summary_rows.sort(
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            safe_int(r.get("pose_rank"), 10**12),
            clean_str(r.get("pose_name", "")),
        )
    )

    return pose_summary_rows


def build_variant_status_rows(results: List[dict]) -> List[dict]:
    variant_status_rows: List[dict] = []

    for result in results:
        poses = result.get("poses", [])
        row = {
            "parent_index": clean_str(result.get("parent_index", "")),
            "variant_index": clean_str(result.get("variant_index", "")),
            "variant_name": clean_str(result.get("variant_name", "")),
            "prepared_file": clean_str(result.get("prepared_file", "")),
            "docking_status": clean_str(result.get("status", "")),
            "n_pose_files": str(len(poses)),
            "docking_message": clean_str(result.get("message", "")),
        }
        if any("required_interactions_pass" in p for p in poses):
            n_required_pass = sum(1 for p in poses if truthy(p.get("required_interactions_pass", "")))
            row["required_interaction_variant_pass"] = bool_str(n_required_pass > 0)
            row["n_required_interaction_pass_poses"] = str(n_required_pass)
        variant_status_rows.append(row)

    variant_status_rows.sort(
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            clean_str(r.get("variant_name", "")),
        )
    )

    return variant_status_rows


def build_fieldnames_from_rows(rows: List[dict], priority: Sequence[str]) -> List[str]:
    seen = set()
    fieldnames: List[str] = []
    for field in priority:
        if field not in seen:
            fieldnames.append(field)
            seen.add(field)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    return fieldnames


def write_pose_summary(rows: List[dict], out_csv: Path) -> None:
    priority = [
        "parent_index",
        "variant_index",
        "variant_name",
        "pose_rank",
        "pose_name",
        "docking_score",
        "prepared_file",
        "pose_file",
        "docking_status",
        "docking_message",
    ] + REQUIRED_INTERACTION_FIELDS
    atomic_write_csv(out_csv, rows, build_fieldnames_from_rows(rows, priority))


def write_variant_status(rows: List[dict], out_csv: Path) -> None:
    priority = [
        "parent_index",
        "variant_index",
        "variant_name",
        "prepared_file",
        "docking_status",
        "n_pose_files",
        "required_interaction_variant_pass",
        "n_required_interaction_pass_poses",
        "docking_message",
    ]
    atomic_write_csv(out_csv, rows, build_fieldnames_from_rows(rows, priority))


def write_current_docking_tables(
    results: List[dict],
    pose_summary_csv: Path,
    variant_status_csv: Path,
) -> Tuple[List[dict], List[dict]]:
    pose_summary_rows = build_pose_summary_rows(results)
    variant_status_rows = build_variant_status_rows(results)

    write_pose_summary(pose_summary_rows, pose_summary_csv)
    write_variant_status(variant_status_rows, variant_status_csv)

    return pose_summary_rows, variant_status_rows


def clear_pose_and_docking_fields(row: dict) -> None:
    for field in SUMMARY_APPEND_FIELDS:
        row[field] = ""


def update_summary_with_docking(
    summary_csv: Path,
    out_dir: Path,
    variant_tasks: List[dict],
    results: List[dict],
    keep_failed_variants_in_summary: bool,
) -> Tuple[int, Path]:
    """
    Replace submitted variants with pose rows while preserving variants that
    were rejected by the pre-docking filter.

    Pre-docking failures are always retained for auditability, regardless of
    keep_failed_variants_in_summary. That option continues to control whether
    variants submitted to Glide but producing no poses are retained.
    """
    original_rows = read_csv_rows(summary_csv)

    backup = out_dir / "summary_before_docking.csv"
    if summary_csv.exists():
        shutil.copy2(summary_csv, backup)

    task_by_variant = {
        clean_str(task.get("variant_name", "")): task
        for task in variant_tasks
        if clean_str(task.get("variant_name", ""))
    }

    result_by_variant = {
        clean_str(result.get("variant_name", "")): result
        for result in results
        if clean_str(result.get("variant_name", ""))
    }

    new_rows: List[dict] = []

    # First, replace every submitted variant with its current docking result.
    for variant_name, task in task_by_variant.items():
        base = dict(task["base_row"])
        result = result_by_variant.get(variant_name)

        if result is None:
            if keep_failed_variants_in_summary:
                row = dict(base)
                clear_pose_and_docking_fields(row)
                row["workflow_row_level"] = "variant_docking_not_completed"
                row["variant_name"] = variant_name
                row["parent_index"] = clean_str(
                    task.get("parent_index", row.get("parent_index", ""))
                )
                row["variant_index"] = clean_str(
                    task.get("variant_index", row.get("variant_index", ""))
                )
                row["variant_file"] = clean_str(
                    task.get("variant_file", row.get("variant_file", ""))
                )
                row["prepared_file"] = clean_str(
                    task.get("variant_file", row.get("prepared_file", ""))
                )
                row["docking_status"] = "not_completed"
                row["docking_message"] = "No docking result was produced"
                new_rows.append(row)
            continue

        poses = result.get("poses", [])

        if poses:
            for pose in poses:
                row = dict(base)
                clear_pose_and_docking_fields(row)

                row["workflow_row_level"] = "pose"
                row["variant_name"] = variant_name
                row["parent_index"] = clean_str(
                    task.get("parent_index", row.get("parent_index", ""))
                )
                row["variant_index"] = clean_str(
                    task.get("variant_index", row.get("variant_index", ""))
                )
                row["variant_file"] = clean_str(
                    task.get("variant_file", row.get("variant_file", ""))
                )
                row["prepared_file"] = clean_str(
                    task.get("variant_file", row.get("prepared_file", ""))
                )

                row["pose_rank"] = clean_str(pose.get("pose_rank", ""))
                row["pose_name"] = clean_str(pose.get("pose_name", ""))
                row["pose_file"] = clean_str(pose.get("pose_file", ""))
                row["docking_score"] = clean_str(
                    pose.get("docking_score", "")
                )
                row["docking_status"] = clean_str(
                    result.get("status", "ok")
                )
                row["docking_message"] = clean_str(
                    result.get("message", "")
                )

                skip_pose_keys = {
                    "pose_rank",
                    "pose_name",
                    "pose_file",
                    "docking_score",
                }

                for key, value in pose.items():
                    if key not in skip_pose_keys:
                        row[key] = clean_str(value)

                new_rows.append(row)

        elif keep_failed_variants_in_summary:
            row = dict(base)
            clear_pose_and_docking_fields(row)

            row["workflow_row_level"] = "variant_docking_failed"
            row["variant_name"] = variant_name
            row["parent_index"] = clean_str(
                task.get("parent_index", row.get("parent_index", ""))
            )
            row["variant_index"] = clean_str(
                task.get("variant_index", row.get("variant_index", ""))
            )
            row["variant_file"] = clean_str(
                task.get("variant_file", row.get("variant_file", ""))
            )
            row["prepared_file"] = clean_str(
                task.get("variant_file", row.get("prepared_file", ""))
            )
            row["docking_status"] = clean_str(
                result.get("status", "failed")
            )
            row["docking_message"] = clean_str(
                result.get("message", "")
            )

            new_rows.append(row)

    # Then preserve one row for every variant that was not submitted. This is
    # the critical behavior for pre-docking failures: they remain visible in
    # master_evaluation.csv but contain no pose or docking values.
    preserved_variants = set()

    for original in original_rows:
        variant_name = variant_name_from_summary_row(original)

        if variant_name and variant_name in task_by_variant:
            continue

        if variant_name:
            if variant_name in preserved_variants:
                continue
            preserved_variants.add(variant_name)

        row = dict(original)
        clear_pose_and_docking_fields(row)

        eligibility_column_present = "eligible_for_docking" in original
        rejected_by_predocking = (
            eligibility_column_present
            and not truthy(original.get("eligible_for_docking", ""))
        )

        if rejected_by_predocking:
            row["workflow_row_level"] = "variant_predocking_filtered"
            row["docking_status"] = "not_submitted_predocking_filter"
            row["docking_message"] = (
                clean_str(
                    original.get("predocking_filter_failed_reasons", "")
                )
                or "eligible_for_docking=false"
            )
        else:
            row["workflow_row_level"] = (
                clean_str(original.get("workflow_row_level", ""))
                or "variant_not_submitted_docking"
            )
            row["docking_status"] = "not_submitted_docking"
            row["docking_message"] = (
                clean_str(original.get("docking_message", ""))
                or "Variant was not submitted to docking"
            )

        new_rows.append(row)

    new_rows.sort(
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            safe_int(r.get("pose_rank"), 10**12),
            clean_str(r.get("variant_name", "")),
            clean_str(r.get("pose_name", "")),
        )
    )

    atomic_write_csv(
        summary_csv,
        new_rows,
        build_summary_fieldnames(new_rows),
    )

    return len(new_rows), backup

def apply_glide_overrides(args: argparse.Namespace) -> None:
    """Apply target-specific Glide settings supplied on the command line.

    The defaults reproduce the DRD2 / 6CM4 campaign described in the paper, so
    a run that does not pass these options behaves exactly as before. Docking
    workers run as threads in this process, so assigning the module-level
    constants is sufficient to reach the Glide input writer.
    """
    global CONSTRAINED_GLIDE_CONSTRAINT_LABEL
    global CONSTRAINED_GLIDE_FORCEFIELD
    global CONSTRAINED_GLIDE_ENHANCED_SAMPLING
    global CONSTRAINED_GLIDE_USE_CONSTRAINT

    mode = clean_str(getattr(args, "glide_docking_mode", "")) or "constrained"
    CONSTRAINED_GLIDE_USE_CONSTRAINT = mode != "unconstrained"

    label = clean_str(getattr(args, "glide_constraint_label", "")) or CONSTRAINED_GLIDE_CONSTRAINT_LABEL
    forcefield = clean_str(getattr(args, "glide_forcefield", "")) or CONSTRAINED_GLIDE_FORCEFIELD
    enhanced = getattr(args, "glide_enhanced_sampling", None)

    CONSTRAINED_GLIDE_CONSTRAINT_LABEL = label
    CONSTRAINED_GLIDE_FORCEFIELD = forcefield
    if enhanced is not None:
        if int(enhanced) < 1:
            raise ValueError("--glide_enhanced_sampling must be >= 1")
        CONSTRAINED_GLIDE_ENHANCED_SAMPLING = int(enhanced)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Dock parent-variant LigPrep files, split Glide poses to shared files, "
            "extract docking scores robustly from SDF/SDFGZ properties, and update the master summary CSV."
        )
    )

    parser.add_argument("--shared_files_dir", "--files-dir", dest="shared_files_dir", required=True, type=Path)
    parser.add_argument("--summary_csv", "--summary-csv", dest="summary_csv", required=True, type=Path)
    parser.add_argument("--grid_zip", "--grid-zip", dest="grid_zip", required=True, type=Path)
    parser.add_argument("--out_dir", "--out-dir", dest="out_dir", required=True, type=Path)

    parser.add_argument("--target_prefix", "--target-prefix", dest="target_prefix", default="6CM4")
    parser.add_argument("--max_poses", "--max-poses", dest="max_poses", type=int, default=5)
    parser.add_argument("--n_workers", "--workers", dest="n_workers", type=int, default=20)
    parser.add_argument("--num_cpu_threads", "--num-cpu-threads", dest="num_cpu_threads", type=int, default=1)

    parser.add_argument(
        "--dock_timeout",
        "--dock-timeout",
        dest="dock_timeout",
        type=int,
        default=3600,
        help="Per-variant Glide timeout in seconds. Use 0 to disable. Default: 3600.",
    )
    parser.add_argument(
        "--dock_timeout_minutes",
        "--dock-timeout-minutes",
        dest="dock_timeout_minutes",
        type=float,
        default=None,
        help="Optional per-variant Glide timeout in minutes. Overrides --dock_timeout.",
    )

    parser.add_argument("--precision", choices=["HTVS", "SP", "XP"], default=None)
    parser.add_argument("--lig_vscale", "--lig-vscale", dest="lig_vscale", type=float, default=None)
    parser.add_argument("--lig_ccut", "--lig-ccut", dest="lig_ccut", type=float, default=None)
    parser.add_argument("--postdock_npose", "--postdock-npose", dest="postdock_npose", type=int, default=None)
    parser.add_argument(
        "--glide_docking_mode",
        "--glide-docking-mode",
        dest="glide_docking_mode",
        choices=["constrained", "unconstrained"],
        default="constrained",
        help=(
            "constrained (default, and what the published campaign used) requires "
            "the receptor constraint named by --glide_constraint_label, so --grid_zip "
            "must define it. unconstrained omits the CONSTRAINT_GROUP and FEATURE "
            "blocks and docks freely, which works against any grid."
        ),
    )
    parser.add_argument(
        "--glide_constraint_label",
        "--glide-constraint-label",
        dest="glide_constraint_label",
        default=CONSTRAINED_GLIDE_CONSTRAINT_LABEL,
        help=(
            "Glide USE_CONS label for the receptor constraint defined in the grid, "
            "in Schrodinger's CHAIN:RESNAME:RESNUM:ATOM(type):index form. "
            "Must match a constraint present in --grid_zip. "
            f"Default: {CONSTRAINED_GLIDE_CONSTRAINT_LABEL} (DRD2 6CM4)."
        ),
    )
    parser.add_argument(
        "--glide_forcefield",
        "--glide-forcefield",
        dest="glide_forcefield",
        default=CONSTRAINED_GLIDE_FORCEFIELD,
        help=f"Glide FORCEFIELD keyword. Default: {CONSTRAINED_GLIDE_FORCEFIELD}.",
    )
    parser.add_argument(
        "--glide_enhanced_sampling",
        "--glide-enhanced-sampling",
        dest="glide_enhanced_sampling",
        type=int,
        default=CONSTRAINED_GLIDE_ENHANCED_SAMPLING,
        help=(
            "Glide NENHANCED_SAMPLING keyword. Default: "
            f"{CONSTRAINED_GLIDE_ENHANCED_SAMPLING}."
        ),
    )
    parser.add_argument("--glide_keyword", "--glide-keyword", dest="glide_keyword", action="append", default=[])

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume docking in an existing out_dir. Existing split pose files are treated as completed, "
            "and only missing/incomplete variants are submitted to Glide."
        ),
    )
    parser.add_argument(
        "--rerun_failed",
        "--rerun-failed",
        dest="rerun_failed",
        action="store_true",
        help="In resume mode, rerun variants previously marked as failed, timeout, exception, or no_pose_file.",
    )
    parser.add_argument(
        "--progress_write_every",
        "--progress-write-every",
        dest="progress_write_every",
        type=int,
        default=25,
        help="Write pose_summary.csv and variant_status.csv every N completed new variants. Default: 25.",
    )

    parser.add_argument("--skip_existing", "--skip-existing", dest="skip_existing", action="store_true")
    parser.add_argument("--keep_combined", "--keep-combined", dest="keep_combined", action="store_true")
    parser.add_argument("--keep_glide_jobs", "--keep-glide-jobs", dest="keep_glide_jobs", action="store_true")
    parser.add_argument("--delete_failed_glide_jobs", "--delete-failed-glide-jobs", dest="delete_failed_glide_jobs", action="store_true")
    parser.add_argument("--keep_failed_variants_in_summary", "--keep-failed-variants-in-summary", dest="keep_failed_variants_in_summary", action="store_true")
    parser.add_argument(
        "--no_clean_existing_job_dir",
        "--no-clean-existing-job-dir",
        dest="no_clean_existing_job_dir",
        action="store_true",
        help="Do not delete an existing per-variant Glide job folder before rerunning that variant.",
    )
    parser.add_argument(
        "--mark_timeout_failed",
        "--mark-timeout-failed",
        dest="mark_timeout_failed",
        action="store_true",
        help="Accepted for compatibility. Timeouts are always marked as timeout.",
    )

    req_group = parser.add_argument_group("targeted required saltbridge check")
    req_group.add_argument(
        "--check_required_saltbridge",
        "--check-required-saltbridge",
        dest="check_required_saltbridge",
        action="store_true",
        help=(
            "After each pose is split, check a targeted H-bond-supported acidic-residue saltbridge and append "
            "required_interactions_pass plus diagnostic columns to pose_summary.csv and master_evaluation.csv."
        ),
    )
    req_group.add_argument("--required_receptor_pdb", "--required-receptor-pdb", dest="required_receptor_pdb", type=Path, default=None)
    req_group.add_argument("--required_resnum", "--required-resnum", dest="required_resnum", type=int, default=114)
    req_group.add_argument("--required_resname", "--required-resname", dest="required_resname", default="ASP")
    req_group.add_argument("--required_chain", "--required-chain", dest="required_chain", default=None)
    req_group.add_argument("--required_icode", "--required-icode", dest="required_icode", default=None)
    req_group.add_argument("--required_target_atom_names", "--required-target-atom-names", dest="required_target_atom_names", nargs="+", default=["OD1", "OD2"])
    req_group.add_argument("--required_interaction_name", "--required-interaction-name", dest="required_interaction_name", default="ASP114_hbond_supported_saltbridge")
    req_group.add_argument("--required_contact_dist_max", "--required-contact-dist-max", dest="required_contact_dist_max", type=float, default=4.0)
    req_group.add_argument("--required_hbond_h_acceptor_dist_max", "--required-hbond-h-acceptor-dist-max", dest="required_hbond_h_acceptor_dist_max", type=float, default=2.5)
    req_group.add_argument("--required_hbond_donor_acceptor_dist_max", "--required-hbond-donor-acceptor-dist-max", dest="required_hbond_donor_acceptor_dist_max", type=float, default=3.5)
    req_group.add_argument("--required_hbond_angle_min", "--required-hbond-angle-min", dest="required_hbond_angle_min", type=float, default=120.0)
    req_group.add_argument(
        "--required_pass_mode",
        "--required-pass-mode",
        dest="required_pass_mode",
        choices=["same_group", "same_atom", "ionic_and_hbond", "ionic_and_hbond_any", "ionic_only"],
        default="same_group",
        help=(
            "Pass rule for the required interaction. same_group requires ionic-contact atom and H-bond donor "
            "to belong to the same ligand cationic group. same_atom is stricter. Default: same_group."
        ),
    )
    req_group.add_argument("--required_infer_protonated_n", "--required-infer-protonated-n", dest="required_infer_protonated_n", action="store_true")
    req_group.add_argument(
        "--compat_interaction_similarity",
        "--compat-interaction-similarity",
        dest="compat_interaction_similarity",
        choices=["required_score", "none"],
        default="required_score",
        help=(
            "For compatibility with old DS/IS/SS metrics, write interaction_similarity as 1/0 from this required check. "
            "This is not a dense IFP similarity. Default: required_score."
        ),
    )

    parser.add_argument("--verbose", action="store_true")

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    apply_glide_overrides(args)

    # Backward-compatible spelling used by the outer/scoring controllers.
    if args.required_pass_mode == "ionic_and_hbond":
        args.required_pass_mode = "ionic_and_hbond_any"

    if args.dock_timeout_minutes is not None:
        args.dock_timeout = int(
            round(float(args.dock_timeout_minutes) * 60.0)
        )

    if args.resume:
        args.skip_existing = True

    configure_cpu_threads(args.num_cpu_threads)

    if args.n_workers < 1:
        logger.error("--n_workers must be at least 1")
        return 2
    if args.num_cpu_threads < 1:
        logger.error("--num_cpu_threads must be at least 1")
        return 2
    if args.max_poses < 1:
        logger.error("--max_poses must be at least 1")
        return 2
    if args.dock_timeout < 0:
        logger.error("--dock_timeout must be >= 0")
        return 2
    if args.progress_write_every < 1:
        logger.error("--progress_write_every must be at least 1")
        return 2
    if args.required_contact_dist_max <= 0:
        logger.error("--required_contact_dist_max must be > 0")
        return 2
    if args.required_hbond_h_acceptor_dist_max <= 0:
        logger.error("--required_hbond_h_acceptor_dist_max must be > 0")
        return 2
    if args.required_hbond_donor_acceptor_dist_max <= 0:
        logger.error("--required_hbond_donor_acceptor_dist_max must be > 0")
        return 2

    try:
        extra_keywords = parse_extra_glide_keywords(
            args.glide_keyword
        )
    except ValueError as exc:
        logger.error(str(exc))
        return 2

    shared_files_dir = (
        args.shared_files_dir.expanduser().resolve()
    )
    summary_csv = args.summary_csv.expanduser().resolve()
    grid_zip = args.grid_zip.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not shared_files_dir.is_dir():
        logger.error(
            "shared_files_dir not found: %s",
            shared_files_dir,
        )
        return 2

    if not summary_csv.is_file():
        logger.error(
            "summary_csv not found: %s",
            summary_csv,
        )
        return 2

    jobs_root = out_dir / "glide_jobs"
    ensure_dir(out_dir)
    ensure_dir(jobs_root)

    source_summary_rows = read_csv_rows(summary_csv)
    predocking_stats = summarize_predocking_filter_rows(
        source_summary_rows
    )

    variant_tasks = load_variant_tasks_from_summary(
        summary_csv,
        shared_files_dir,
    )

    pose_summary_csv = out_dir / "pose_summary.csv"
    variant_status_csv = out_dir / "variant_status.csv"
    summary_json = out_dir / "docking_summary.json"

    # A round where all LigPrep variants failed the pre-docking gates is a
    # valid pipeline outcome, not a Glide failure. Preserve the rejected rows,
    # write empty docking tables and a complete summary, then exit successfully.
    if not variant_tasks:
        pose_summary_rows, variant_status_rows = (
            write_current_docking_tables(
                results=[],
                pose_summary_csv=pose_summary_csv,
                variant_status_csv=variant_status_csv,
            )
        )

        summary_rows_written, summary_backup = (
            update_summary_with_docking(
                summary_csv=summary_csv,
                out_dir=out_dir,
                variant_tasks=[],
                results=[],
                keep_failed_variants_in_summary=(
                    args.keep_failed_variants_in_summary
                ),
            )
        )

        zero_eligible = bool(
            predocking_stats["predocking_filter_applied"]
            and predocking_stats[
                "predocking_pass_variant_count"
            ] == 0
        )

        status = (
            "ok_no_eligible_variants"
            if zero_eligible
            else "no_dockable_variant_files"
        )

        docking_summary = {
            "status": status,
            "shared_files_dir": str(shared_files_dir),
            "summary_csv": str(summary_csv),
            "summary_backup_before_docking": str(
                summary_backup
            ),
            "summary_rows_written": summary_rows_written,
            "out_dir": str(out_dir),
            "grid_zip": str(grid_zip),
            "target_prefix": args.target_prefix,
            "constrained_docking_enabled": True,
            "glide_forcefield": CONSTRAINED_GLIDE_FORCEFIELD,
            "glide_constraint_label": CONSTRAINED_GLIDE_CONSTRAINT_LABEL,
            "glide_cons_finalonly": True,
            "glide_enhanced_sampling": CONSTRAINED_GLIDE_ENHANCED_SAMPLING,
            "glide_postdockstrain": True,
            "glide_precision_effective": (
                args.precision
                if args.precision is not None
                else CONSTRAINED_GLIDE_DEFAULT_PRECISION
            ),
            "glide_postdock_npose_effective": (
                args.postdock_npose
                if args.postdock_npose is not None
                else CONSTRAINED_GLIDE_DEFAULT_POSTDOCK_NPOSE
            ),
            **predocking_stats,
            "docking_submitted_variant_count": 0,
            "docking_success_variant_count": 0,
            "docking_failed_variant_count": 0,
            "variant_count": 0,
            "variant_count_carried_forward": 0,
            "variant_count_submitted_this_run": 0,
            "pose_file_count": 0,
            "pose_rows_with_missing_docking_score": 0,
            "pose_summary_csv": str(pose_summary_csv),
            "variant_status_csv": str(variant_status_csv),
            "jobs_root": str(jobs_root),
            "keep_glide_jobs": args.keep_glide_jobs,
            "keep_combined": args.keep_combined,
            "skip_existing": args.skip_existing,
            "resume": args.resume,
            "rerun_failed": args.rerun_failed,
            "workers": args.n_workers,
            "num_cpu_threads": args.num_cpu_threads,
            "dock_timeout_seconds": args.dock_timeout,
            "elapsed_seconds": 0.0,
            "docking_status_counts": {},
            "required_saltbridge_check_enabled": bool(
                args.check_required_saltbridge
            ),
            "required_checked_pose_rows": 0,
            "required_pass_pose_rows": 0,
            "required_ionic_contact_pass_pose_rows": 0,
            "required_hbond_pass_pose_rows": 0,
            "required_same_group_pass_pose_rows": 0,
            "required_same_atom_pass_pose_rows": 0,
        }

        atomic_write_json(
            summary_json,
            docking_summary,
        )

        if zero_eligible:
            logger.warning(
                "Pre-docking filtering left zero eligible variants; "
                "Glide was not started."
            )
            logger.info(
                "Preserved %d pre-docking summary row(s)",
                summary_rows_written,
            )
            logger.info(
                "Docking summary: %s",
                summary_json,
            )
            return 0

        logger.error(
            "No dockable variant files were found, but the pre-docking "
            "filter did not produce a valid zero-eligible outcome."
        )
        logger.info(
            "Docking summary: %s",
            summary_json,
        )
        return 1

    # Glide and the grid are required only when at least one variant will
    # actually be submitted.
    if "SCHRODINGER" not in os.environ:
        logger.error(
            "SCHRODINGER env not set. Source the Schrodinger environment."
        )
        return 2

    glide_bin = Path(os.environ["SCHRODINGER"]) / "glide"
    if not glide_bin.exists():
        logger.error(
            "Glide binary not found at: %s",
            glide_bin,
        )
        return 2

    if not grid_zip.is_file():
        logger.error(
            "grid_zip not found: %s",
            grid_zip,
        )
        return 2

    try:
        required_config = build_required_interaction_config(
            args
        )
    except Exception as exc:
        logger.error(
            "Required-interaction setup failed: %s",
            exc,
        )
        return 2

    glide_overrides = []
    if args.precision is not None:
        glide_overrides.append(
            f"PRECISION={args.precision}"
        )
    if args.lig_vscale is not None:
        glide_overrides.append(
            f"LIG_VSCALE={args.lig_vscale}"
        )
    if args.lig_ccut is not None:
        glide_overrides.append(
            f"LIG_CCUT={args.lig_ccut}"
        )
    if args.postdock_npose is not None:
        glide_overrides.append(
            f"POSTDOCK_NPOSE={args.postdock_npose}"
        )
    for key, value in extra_keywords:
        glide_overrides.append(
            f"{key}={value}"
        )

    logger.info(
        "LigPrep variants before filtering: %d",
        predocking_stats["ligprep_variant_count"],
    )
    logger.info(
        "Pre-docking pass/fail variants: %d/%d",
        predocking_stats["predocking_pass_variant_count"],
        predocking_stats["predocking_fail_variant_count"],
    )
    logger.info(
        "Found %d eligible variant file(s) to dock",
        len(variant_tasks),
    )
    logger.info(
        "Shared files folder: %s",
        shared_files_dir,
    )
    logger.info(
        "Glide job folder: %s",
        jobs_root,
    )
    logger.info("Grid zip: %s", grid_zip)
    logger.info(
        "Constrained Glide docking: forcefield=%s | constraint=%s | "
        "precision=%s | enhanced_sampling=%d | postdock_npose=%d | postdockstrain=True",
        CONSTRAINED_GLIDE_FORCEFIELD,
        CONSTRAINED_GLIDE_CONSTRAINT_LABEL,
        args.precision or CONSTRAINED_GLIDE_DEFAULT_PRECISION,
        CONSTRAINED_GLIDE_ENHANCED_SAMPLING,
        (
            args.postdock_npose
            if args.postdock_npose is not None
            else CONSTRAINED_GLIDE_DEFAULT_POSTDOCK_NPOSE
        ),
    )
    logger.info(
        "Parallel docking workers: %d",
        args.n_workers,
    )
    logger.info(
        "CPU threads per worker: %d",
        args.num_cpu_threads,
    )
    logger.info(
        "Max poses per variant: %d",
        args.max_poses,
    )
    logger.info(
        "Skip existing poses: %s",
        args.skip_existing,
    )
    logger.info("Resume mode: %s", args.resume)
    logger.info(
        "Rerun previous failed variants: %s",
        args.rerun_failed,
    )
    logger.info(
        "Dock timeout seconds: %d",
        args.dock_timeout,
    )
    logger.info(
        "Progress CSV write interval: %d",
        args.progress_write_every,
    )
    logger.info(
        "Glide keyword overrides: %s",
        ", ".join(glide_overrides)
        if glide_overrides
        else "none",
    )
    logger.info(
        "Required saltbridge check enabled: %s",
        bool(required_config),
    )

    if required_config:
        logger.info(
            "Required target atoms: %s",
            required_config.get(
                "target_atom_labels",
                [],
            ),
        )
        logger.info(
            "Required rule: %s",
            required_config.get(
                "saltbridge_rule",
                "",
            ),
        )

    previous_by_variant: Dict[str, dict] = {}
    carried_results: List[dict] = []
    run_tasks: List[dict] = []

    if args.resume:
        previous_by_variant = load_previous_docking_results(
            out_dir=out_dir,
            shared_files_dir=shared_files_dir,
            max_poses=args.max_poses,
        )

        for task in variant_tasks:
            carried = get_resume_result_for_task(
                task=task,
                previous_by_variant=previous_by_variant,
                shared_files_dir=shared_files_dir,
                max_poses=args.max_poses,
                rerun_failed=args.rerun_failed,
                required_config=required_config,
            )

            if carried is not None:
                carried_results.append(carried)
            else:
                run_tasks.append(task)

        carried_pose_count = sum(
            len(result.get("poses", []))
            for result in carried_results
        )

        logger.info(
            "Resume scan: carrying forward %d variant(s) with "
            "%d pose file(s); running %d variant(s)",
            len(carried_results),
            carried_pose_count,
            len(run_tasks),
        )

        write_current_docking_tables(
            results=carried_results,
            pose_summary_csv=pose_summary_csv,
            variant_status_csv=variant_status_csv,
        )

    else:
        run_tasks = variant_tasks

    completed_results: List[dict] = []
    processed = 0
    start_time = time.time()

    if run_tasks:
        with ThreadPoolExecutor(
            max_workers=args.n_workers
        ) as executor:
            future_map = {
                executor.submit(
                    dock_one_variant,
                    task,
                    grid_zip,
                    jobs_root,
                    shared_files_dir,
                    args.target_prefix,
                    args.max_poses,
                    args.precision,
                    args.lig_vscale,
                    args.lig_ccut,
                    args.postdock_npose,
                    extra_keywords,
                    args.dock_timeout,
                    args.keep_combined,
                    args.keep_glide_jobs,
                    args.delete_failed_glide_jobs,
                    args.skip_existing,
                    not args.no_clean_existing_job_dir,
                    args.num_cpu_threads,
                    args.verbose,
                    required_config,
                ): task
                for task in run_tasks
            }

            for future in as_completed(future_map):
                task = future_map[future]

                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "variant_name": clean_str(
                            task.get("variant_name", "")
                        ),
                        "parent_index": clean_str(
                            task.get("parent_index", "")
                        ),
                        "variant_index": clean_str(
                            task.get("variant_index", "")
                        ),
                        "prepared_file": clean_str(
                            task.get("variant_file", "")
                        ),
                        "status": "exception",
                        "message": str(exc),
                        "poses": [],
                    }

                    logger.exception(
                        "%s: docking failed with exception",
                        result["variant_name"],
                    )

                completed_results.append(result)
                processed += 1

                all_so_far = (
                    carried_results
                    + completed_results
                )

                total_pose_files_so_far = sum(
                    len(item.get("poses", []))
                    for item in all_so_far
                )

                log_progress(
                    processed,
                    len(run_tasks),
                    start_time,
                    total_pose_files_so_far,
                )

                if (
                    processed % args.progress_write_every == 0
                    or processed == len(run_tasks)
                ):
                    write_current_docking_tables(
                        results=all_so_far,
                        pose_summary_csv=pose_summary_csv,
                        variant_status_csv=variant_status_csv,
                    )

                    logger.info(
                        "Incremental docking tables updated: %s ; %s",
                        pose_summary_csv,
                        variant_status_csv,
                    )

    results = carried_results + completed_results

    results.sort(
        key=lambda result: (
            safe_int(
                result.get("parent_index"),
                10**12,
            ),
            safe_int(
                result.get("variant_index"),
                10**12,
            ),
            clean_str(
                result.get("variant_name", "")
            ),
        )
    )

    pose_summary_rows, variant_status_rows = (
        write_current_docking_tables(
            results=results,
            pose_summary_csv=pose_summary_csv,
            variant_status_csv=variant_status_csv,
        )
    )

    summary_rows_written, summary_backup = (
        update_summary_with_docking(
            summary_csv=summary_csv,
            out_dir=out_dir,
            variant_tasks=variant_tasks,
            results=results,
            keep_failed_variants_in_summary=(
                args.keep_failed_variants_in_summary
            ),
        )
    )

    elapsed = time.time() - start_time

    total_pose_files = sum(
        len(result.get("poses", []))
        for result in results
    )

    n_missing_scores = sum(
        1
        for row in pose_summary_rows
        if clean_str(row.get("docking_score", "")) == ""
    )

    status_counts: Dict[str, int] = {}
    for row in variant_status_rows:
        status = (
            clean_str(row.get("docking_status", ""))
            or "unknown"
        )
        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    required_checked_rows = [
        row
        for row in pose_summary_rows
        if "required_interactions_pass" in row
    ]

    required_stats = {
        "required_saltbridge_check_enabled": bool(
            required_config
        ),
        "required_checked_pose_rows": len(
            required_checked_rows
        ),
        "required_pass_pose_rows": sum(
            1
            for row in required_checked_rows
            if truthy(
                row.get("required_interactions_pass", "")
            )
        ),
        "required_ionic_contact_pass_pose_rows": sum(
            1
            for row in required_checked_rows
            if truthy(
                row.get("saltbridge_ionic_contact_pass", "")
            )
        ),
        "required_hbond_pass_pose_rows": sum(
            1
            for row in required_checked_rows
            if truthy(
                row.get("saltbridge_hbond_pass", "")
            )
        ),
        "required_same_group_pass_pose_rows": sum(
            1
            for row in required_checked_rows
            if truthy(
                row.get("saltbridge_same_group_pass", "")
            )
        ),
        "required_same_atom_pass_pose_rows": sum(
            1
            for row in required_checked_rows
            if truthy(
                row.get("saltbridge_same_atom_pass", "")
            )
        ),
    }

    if required_config:
        required_stats["required_config"] = {
            key: value
            for key, value in required_config.items()
            if key not in {"target_atoms"}
        }

    docking_success_variant_count = sum(
        1
        for result in results
        if result.get("poses", [])
    )
    docking_failed_variant_count = (
        len(results) - docking_success_variant_count
    )

    docking_summary = {
        "status": (
            "ok"
            if total_pose_files > 0
            else "completed_without_poses"
        ),
        "shared_files_dir": str(shared_files_dir),
        "summary_csv": str(summary_csv),
        "summary_backup_before_docking": str(
            summary_backup
        ),
        "summary_rows_written": summary_rows_written,
        "out_dir": str(out_dir),
        "grid_zip": str(grid_zip),
        "target_prefix": args.target_prefix,
        "constrained_docking_enabled": True,
        "glide_forcefield": CONSTRAINED_GLIDE_FORCEFIELD,
        "glide_constraint_label": CONSTRAINED_GLIDE_CONSTRAINT_LABEL,
        "glide_cons_finalonly": True,
        "glide_enhanced_sampling": CONSTRAINED_GLIDE_ENHANCED_SAMPLING,
        "glide_postdockstrain": True,
        "glide_precision_effective": (
            args.precision
            if args.precision is not None
            else CONSTRAINED_GLIDE_DEFAULT_PRECISION
        ),
        "glide_postdock_npose_effective": (
            args.postdock_npose
            if args.postdock_npose is not None
            else CONSTRAINED_GLIDE_DEFAULT_POSTDOCK_NPOSE
        ),
        **predocking_stats,
        "docking_submitted_variant_count": len(
            variant_tasks
        ),
        "docking_success_variant_count": (
            docking_success_variant_count
        ),
        "docking_failed_variant_count": (
            docking_failed_variant_count
        ),
        "docking_eligible_but_missing_file_count": max(
            0,
            predocking_stats[
                "predocking_pass_variant_count"
            ] - len(variant_tasks),
        ),
        "variant_count": len(variant_tasks),
        "variant_count_carried_forward": len(
            carried_results
        ),
        "variant_count_submitted_this_run": len(
            run_tasks
        ),
        "pose_file_count": total_pose_files,
        "pose_rows_with_missing_docking_score": (
            n_missing_scores
        ),
        "pose_summary_csv": str(pose_summary_csv),
        "variant_status_csv": str(variant_status_csv),
        "jobs_root": str(jobs_root),
        "keep_glide_jobs": args.keep_glide_jobs,
        "keep_combined": args.keep_combined,
        "skip_existing": args.skip_existing,
        "resume": args.resume,
        "rerun_failed": args.rerun_failed,
        "workers": args.n_workers,
        "num_cpu_threads": args.num_cpu_threads,
        "dock_timeout_seconds": args.dock_timeout,
        "elapsed_seconds": elapsed,
        "docking_status_counts": status_counts,
        **required_stats,
    }

    atomic_write_json(
        summary_json,
        docking_summary,
    )

    logger.info(
        "Finished. Wrote or reused %d split pose file(s)",
        total_pose_files,
    )
    logger.info("Pose summary: %s", pose_summary_csv)
    logger.info("Variant status: %s", variant_status_csv)
    logger.info(
        "Updated master summary: %s",
        summary_csv,
    )
    logger.info(
        "Docking summary: %s",
        summary_json,
    )
    logger.info(
        "Docking status counts: %s",
        status_counts,
    )

    if required_config:
        logger.info(
            "Required check: %d/%d pose row(s) passed",
            required_stats["required_pass_pose_rows"],
            required_stats["required_checked_pose_rows"],
        )

    if n_missing_scores:
        logger.warning(
            "%d pose row(s) still have empty docking_score. "
            "Check the SDF property names in those pose files.",
            n_missing_scores,
        )

    # Reaching this point means every eligible variant was processed and all
    # audit tables were written. Zero poses is a valid completed outcome for
    # an --allow_zero_selection smoke test; selection decides whether an empty
    # result is permitted. Setup/input errors still return nonzero above.
    return 0


if __name__ == "__main__":
    sys.exit(main())