"""
variant_properties.py

Shared LigPrep-variant property calculations for the DiffSBDD active-learning
workflow.

This module is deliberately limited to calculations that do not require a
protein-bound docking pose. It reads the prepared LigPrep variant itself and
calculates:

    - RDKit molecular weight
    - RDKit heavy-atom count
    - RDKit MolLogP
    - RDKit TPSA
    - RDKit hydrogen-bond donors
    - Signed formal charge from the prepared LigPrep SDF molecular graph
    - Cationic atom count from the prepared LigPrep SDF molecular graph
    - RDKit strict rotatable-bond count
    - Maximum consecutive rotatable-bond chain length
    - RDKit QED
    - RDKit synthetic-accessibility score, when RDKit SA_Score is available
    - BOILED-Egg GIA-white and BBB-yolk classifications
    - Unfolded sparse bit-based ECFP4 Tanimoto similarity to a reference
    - ChEMBL LACAN result at threshold 0.05
    - ChEMBL ring-system precedent check
    - Combined ChEMBL structural-precedent pass/fail result
    - RDKit structural-alert checks: PAINS_A, PAINS_B, PAINS_C, and NIH
      (combined pass only when none of the four catalogs matches)

The module does not apply gate thresholds and does not select variants. The
separate pre_docking_filter.py stage will use these values to decide which
LigPrep variants are eligible for docking.

ECFP4 definition:
    Morgan radius = 2
    sparse/unfolded bit fingerprint (RDKit SparseBitVect)
    no fixed fpSize and therefore no folding
    Tanimoto similarity
    chirality disabled

BOILED-Egg definition:
    x = RDKit TPSA
    y = RDKit MolLogP
    ellipse constants are retained from the existing shape_similarity.py
    implementation used by this project.

The module can also be tested directly:

    python variant_properties.py \
      --variant_sdf /path/to/ligprep_variant.sdf \
      --ref_sdf /path/to/reference.sdf \
      --output_json /path/to/variant_properties.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem import (
    Crippen,
    Descriptors,
    Lipinski,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
)


# -----------------------------------------------------------------------------
# Definitions retained from the current workflow
# -----------------------------------------------------------------------------

# BOILED-Egg regions. x = TPSA; y = RDKit MolLogP.
GIA_TPSA_CENTER = 71.0274
GIA_TPSA_RADIUS = 71.0027
GIA_WLOGP_CENTER = 2.2945
GIA_WLOGP_RADIUS = 4.5420

BBB_TPSA_CENTER = 38.0686
BBB_TPSA_RADIUS = 41.0304
BBB_WLOGP_CENTER = 3.1849
BBB_WLOGP_RADIUS = 2.7787

ECFP4_RADIUS = 2
ECFP4_INCLUDE_CHIRALITY = False
ECFP4_FINGERPRINT_TYPE = "Morgan_unfolded_sparse_bit"

CHEMBL_LACAN_THRESHOLD = 0.05
CHEMBL_LACAN_MODE = "threshold"

_CHEMBL_THREAD_LOCAL = threading.local()
_CHEMBL_CHECKER_CLASS = None
_CHEMBL_IMPORT_ERROR = ""

STRUCTURAL_ALERT_CATALOG_NAMES = ("PAINS_A", "PAINS_B", "PAINS_C", "NIH")
_RDKIT_ALERT_THREAD_LOCAL = threading.local()


VARIANT_METADATA_FIELDS = [
    "variant_2d_status",
    "variant_2d_message",
    "variant_2d_property_level",
    "variant_2d_property_key",
    "variant_2d_source_name",
    "variant_2d_source_file",
]

RDKIT_DESCRIPTOR_FIELDS = [
    "rdkit_descriptor_status",
    "rdkit_descriptor_message",
    "rdkit_smiles_noh",
    "rdkit_mol_wt",
    "rdkit_heavy_atom_count",
    "rdkit_stereocenter_count",
    "rdkit_stereocenter_assigned_count",
    "rdkit_stereocenter_unassigned_count",
    "rdkit_clogp",
    "rdkit_tpsa",
    "rdkit_hbond_donors",
    "rdkit_formal_charge",
    "rdkit_cation_count",
    "rdkit_rotatable_bonds",
    "rdkit_max_consecutive_rotatable_bonds",
    "rdkit_consecutive_rotatable_bonds_include_ring_connections",
    "rdkit_qed",
    "rdkit_sa_score",
    "rdkit_sa_score_status",
    "rdkit_sa_score_message",
]

STRUCTURAL_ALERT_FIELDS = [
    "rdkit_structural_alerts_status",
    "rdkit_structural_alerts_message",
    "rdkit_structural_alerts_pass",
    "rdkit_structural_alerts_any",
    "rdkit_structural_alerts_total_hits",
    "rdkit_structural_alerts_triggered_catalogs",
    "rdkit_structural_alerts_triggered_alerts",
    "rdkit_pains_a_alert_count",
    "rdkit_pains_a_alerts",
    "rdkit_pains_b_alert_count",
    "rdkit_pains_b_alerts",
    "rdkit_pains_c_alert_count",
    "rdkit_pains_c_alerts",
    "rdkit_nih_alert_count",
    "rdkit_nih_alerts",
]

BOILED_EGG_FIELDS = [
    "boiled_egg_status",
    "boiled_egg_message",
    "boiled_egg_gia_ellipse_value",
    "boiled_egg_bbb_ellipse_value",
    "boiled_egg_in_gia_white",
    "boiled_egg_in_bbb_yolk",
    "boiled_egg_in_shared_white_yolk",
]

ECFP4_REFERENCE_FIELDS = [
    "ecfp4_ref_status",
    "ecfp4_ref_message",
    "ecfp4_unfolded_bit_tanimoto_to_ref",
    "ecfp4_radius",
    "ecfp4_fingerprint_type",
    "ecfp4_include_chirality",
    "ecfp4_reference_smiles_noh",
]

CHEMBL_GATE_FIELDS = [
    "chembl_check_status",
    "chembl_check_message",
    "chembl_valid_smiles",
    "chembl_canonical_smiles",
    "chembl_has_rings",
    "chembl_rdkit_ring_count",
    "chembl_ring_system_status",
    "chembl_ring_system_pass",
    "chembl_lacan_status",
    "chembl_lacan_threshold",
    "chembl_lacan_mode",
    "chembl_lacan_result",
    "chembl_lacan_pass",
    "chembl_combined_gate_pass",
    "chembl_combined_gate_status",
]

VARIANT_2D_FIELDS = (
    VARIANT_METADATA_FIELDS
    + RDKIT_DESCRIPTOR_FIELDS
    + STRUCTURAL_ALERT_FIELDS
    + BOILED_EGG_FIELDS
    + ECFP4_REFERENCE_FIELDS
    + CHEMBL_GATE_FIELDS
)


# These definitions will be consumed by pre_docking_filter.py. They centralize
# the property column and the status column required by each canonical gate.
PROPERTY_GATE_DEFINITIONS: Dict[str, Dict[str, str]] = {
    "mw": {
        "column": "rdkit_mol_wt",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "heavy_atom_count": {
        "column": "rdkit_heavy_atom_count",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "stereocenter_count": {
        "column": "rdkit_stereocenter_count",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "clogp": {
        "column": "rdkit_clogp",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "tpsa": {
        "column": "rdkit_tpsa",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "hbd": {
        "column": "rdkit_hbond_donors",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "formal_charge": {
        "column": "rdkit_formal_charge",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "cation_count": {
        "column": "rdkit_cation_count",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "rotatable_bonds": {
        "column": "rdkit_rotatable_bonds",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "consecutive_rotatable_bonds": {
        "column": "rdkit_max_consecutive_rotatable_bonds",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "qed": {
        "column": "rdkit_qed",
        "status_column": "rdkit_descriptor_status",
        "kind": "range",
    },
    "sa_score": {
        "column": "rdkit_sa_score",
        "status_column": "rdkit_sa_score_status",
        "kind": "range",
    },
    "ecfp4_similarity": {
        "column": "ecfp4_unfolded_bit_tanimoto_to_ref",
        "status_column": "ecfp4_ref_status",
        "kind": "range",
    },
    "structural_alerts": {
        "column": "rdkit_structural_alerts_pass",
        "status_column": "rdkit_structural_alerts_status",
        "kind": "true",
    },
    "boiled_egg_yolk": {
        "column": "boiled_egg_in_bbb_yolk",
        "status_column": "boiled_egg_status",
        "kind": "true",
    },
    "chembl_ring_system": {
        "column": "chembl_ring_system_pass",
        "status_column": "chembl_check_status",
        "has_rings_column": "chembl_has_rings",
        "kind": "chembl_ring_system",
    },
    "chembl_lacan": {
        "column": "chembl_lacan_pass",
        "status_column": "chembl_check_status",
        "kind": "true",
    },
    "chembl_ring_lacan": {
        "column": "chembl_combined_gate_pass",
        "status_column": "chembl_check_status",
        "kind": "true",
    },
}


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def bool_str(value: bool) -> str:
    return "true" if bool(value) else "false"


def fmt_float(value: Optional[float], ndigits: int = 6) -> str:
    if value is None:
        return ""
    return f"{float(value):.{int(ndigits)}f}"


def fmt_int(value: Optional[int]) -> str:
    if value is None:
        return ""
    return str(int(value))


def is_compressed_sdf(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".sdfgz") or name.endswith(".sdf.gz") or name.endswith(".sd.gz")


# -----------------------------------------------------------------------------
# SA-score import
# -----------------------------------------------------------------------------


def import_sascorer():
    """
    Import RDKit Contrib SA_Score/sascorer.py when available.

    The active-learning workflow must still run when the scorer is unavailable.
    In that case the SA-specific status is recorded as ``unavailable`` and an
    active SA gate can fail closed in pre_docking_filter.py.
    """
    errors = []

    try:
        from rdkit.Contrib.SA_Score import sascorer

        return sascorer, ""
    except Exception as exc:
        errors.append(f"rdkit.Contrib.SA_Score import failed: {exc}")

    candidate_dirs = []

    rdkit_contrib = clean_str(getattr(RDConfig, "RDContribDir", ""))
    if rdkit_contrib:
        candidate_dirs.append(Path(rdkit_contrib) / "SA_Score")

    for root in [
        os.environ.get("RDBASE", ""),
        os.environ.get("CONDA_PREFIX", ""),
        sys.prefix,
    ]:
        if not root:
            continue

        root_path = Path(root)
        candidate_dirs.extend(
            [
                root_path / "Contrib" / "SA_Score",
                root_path / "share" / "RDKit" / "Contrib" / "SA_Score",
                root_path / "Library" / "share" / "RDKit" / "Contrib" / "SA_Score",
            ]
        )

    seen = set()
    for candidate_dir in candidate_dirs:
        candidate_text = str(candidate_dir)
        if candidate_text in seen:
            continue
        seen.add(candidate_text)

        if not candidate_dir.is_dir():
            continue

        if candidate_text not in sys.path:
            sys.path.append(candidate_text)

        try:
            import sascorer

            return sascorer, ""
        except Exception as exc:
            errors.append(f"plain sascorer import failed from {candidate_dir}: {exc}")

    return None, " | ".join(errors)


_SASCORER, _SASCORER_IMPORT_MESSAGE = import_sascorer()


# -----------------------------------------------------------------------------
# Blank output records
# -----------------------------------------------------------------------------


def blank_rdkit_descriptors(status: str = "", message: str = "") -> Dict[str, str]:
    return {
        "rdkit_descriptor_status": status,
        "rdkit_descriptor_message": message,
        "rdkit_smiles_noh": "",
        "rdkit_mol_wt": "",
        "rdkit_heavy_atom_count": "",
        "rdkit_stereocenter_count": "",
        "rdkit_stereocenter_assigned_count": "",
        "rdkit_stereocenter_unassigned_count": "",
        "rdkit_clogp": "",
        "rdkit_tpsa": "",
        "rdkit_hbond_donors": "",
        "rdkit_formal_charge": "",
        "rdkit_cation_count": "",
        "rdkit_rotatable_bonds": "",
        "rdkit_max_consecutive_rotatable_bonds": "",
        "rdkit_consecutive_rotatable_bonds_include_ring_connections": "true",
        "rdkit_qed": "",
        "rdkit_sa_score": "",
        "rdkit_sa_score_status": "",
        "rdkit_sa_score_message": "",
    }


def blank_structural_alert_values(status: str = "", message: str = "") -> Dict[str, str]:
    return {
        "rdkit_structural_alerts_status": status,
        "rdkit_structural_alerts_message": message,
        "rdkit_structural_alerts_pass": "",
        "rdkit_structural_alerts_any": "",
        "rdkit_structural_alerts_total_hits": "",
        "rdkit_structural_alerts_triggered_catalogs": "",
        "rdkit_structural_alerts_triggered_alerts": "",
        "rdkit_pains_a_alert_count": "",
        "rdkit_pains_a_alerts": "",
        "rdkit_pains_b_alert_count": "",
        "rdkit_pains_b_alerts": "",
        "rdkit_pains_c_alert_count": "",
        "rdkit_pains_c_alerts": "",
        "rdkit_nih_alert_count": "",
        "rdkit_nih_alerts": "",
    }


def blank_boiled_egg_values(status: str = "", message: str = "") -> Dict[str, str]:
    return {
        "boiled_egg_status": status,
        "boiled_egg_message": message,
        "boiled_egg_gia_ellipse_value": "",
        "boiled_egg_bbb_ellipse_value": "",
        "boiled_egg_in_gia_white": "",
        "boiled_egg_in_bbb_yolk": "",
        "boiled_egg_in_shared_white_yolk": "",
    }


def blank_ecfp4_reference_values(
    status: str = "",
    message: str = "",
) -> Dict[str, str]:
    return {
        "ecfp4_ref_status": status,
        "ecfp4_ref_message": message,
        "ecfp4_unfolded_bit_tanimoto_to_ref": "",
        "ecfp4_radius": str(ECFP4_RADIUS),
        "ecfp4_fingerprint_type": ECFP4_FINGERPRINT_TYPE,
        "ecfp4_include_chirality": bool_str(ECFP4_INCLUDE_CHIRALITY),
        "ecfp4_reference_smiles_noh": "",
    }


def blank_chembl_values(
    status: str = "",
    message: str = "",
) -> Dict[str, str]:
    return {
        "chembl_check_status": status,
        "chembl_check_message": message,
        "chembl_valid_smiles": "",
        "chembl_canonical_smiles": "",
        "chembl_has_rings": "",
        "chembl_rdkit_ring_count": "",
        "chembl_ring_system_status": "",
        "chembl_ring_system_pass": "",
        "chembl_lacan_status": "",
        "chembl_lacan_threshold": fmt_float(CHEMBL_LACAN_THRESHOLD, 2),
        "chembl_lacan_mode": CHEMBL_LACAN_MODE,
        "chembl_lacan_result": "",
        "chembl_lacan_pass": "",
        "chembl_combined_gate_pass": "",
        "chembl_combined_gate_status": "",
    }


def blank_variant_2d_properties(
    variant_key: str = "",
    source_name: str = "",
    source_file: str = "",
    status: str = "",
    message: str = "",
) -> Dict[str, str]:
    out = {
        "variant_2d_status": status,
        "variant_2d_message": message,
        "variant_2d_property_level": "ligprep_variant",
        "variant_2d_property_key": clean_str(variant_key),
        "variant_2d_source_name": clean_str(source_name),
        "variant_2d_source_file": clean_str(source_file),
    }
    out.update(blank_rdkit_descriptors())
    out.update(blank_structural_alert_values())
    out.update(blank_boiled_egg_values())
    out.update(blank_ecfp4_reference_values())
    out.update(blank_chembl_values())
    return out


# -----------------------------------------------------------------------------
# Molecule loading and preparation
# -----------------------------------------------------------------------------


def read_first_mol_from_sdf(path: Path) -> Optional[Chem.Mol]:
    """Read the first molecule from an SDF or compressed SDF file."""
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Molecule file not found: {path}")

    if is_compressed_sdf(path):
        with gzip.open(str(path), "rb") as handle:
            supplier = Chem.ForwardSDMolSupplier(
                handle,
                sanitize=False,
                removeHs=False,
            )
            for mol in supplier:
                if mol is not None:
                    return mol
        return None

    supplier = Chem.SDMolSupplier(
        str(path),
        sanitize=False,
        removeHs=False,
        strictParsing=False,
    )
    for mol in supplier:
        if mol is not None:
            return mol

    return None


def prepare_mol_for_2d(
    mol: Optional[Chem.Mol],
) -> Tuple[Optional[Chem.Mol], str, Optional[str]]:
    """
    Prepare a sanitized heavy-atom molecule for variant-level 2D metrics.

    Explicit hydrogens are removed, but formal charges, bond orders,
    stereochemistry, tautomer state, and protonation-state representation from
    the LigPrep variant are retained in the resulting heavy-atom molecule.
    """
    if mol is None:
        return None, "", "no_mol"

    try:
        work_mol = Chem.Mol(mol)
        work_mol.UpdatePropertyCache(strict=False)

        desc_mol = Chem.RemoveHs(work_mol, sanitize=False)
        desc_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(desc_mol)
        Chem.AssignStereochemistry(desc_mol, cleanIt=True, force=True)

        smiles_noh = Chem.MolToSmiles(
            desc_mol,
            canonical=True,
            isomericSmiles=True,
        )

        return desc_mol, smiles_noh, None

    except Exception as exc:
        return None, "", f"prepare_2d_fail: {exc}"


# -----------------------------------------------------------------------------
# Property calculations
# -----------------------------------------------------------------------------


def get_mol(mol):
    """Return a sanitized RDKit molecule from a SMILES string or RDKit Mol."""
    if isinstance(mol, str):
        return Chem.MolFromSmiles(mol)
    if isinstance(mol, Chem.Mol):
        return Chem.Mol(mol)
    return None


def consecutive_rotatable_bonds(
    mol: Chem.Mol,
    include_ring_connections: bool = True,
):
    """
    Group consecutive rotatable bonds, correcting for amides and esters.

    The returned list contains atom-index sets. For each set, the corresponding
    consecutive-bond length is ``len(atom_set) - 1``. When
    ``include_ring_connections`` is true, a rotatable single bond connecting
    two different rings is included as a chain of length one.
    """
    rotatable_chains = []

    rb_patt = Chem.MolFromSmarts("[*!R!D1]-[*!D1]")
    amide_patt = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
    ester_patt = Chem.MolFromSmarts("[OX2][CX3](=[OX1])")

    rb_matches = mol.GetSubstructMatches(rb_patt)
    amide_matches = mol.GetSubstructMatches(amide_patt)
    ester_matches = mol.GetSubstructMatches(ester_patt)

    for ai, aj in rb_matches:
        if any((ai in amide) and (aj in amide) for amide in amide_matches):
            continue
        if any((ai in ester) and (aj in ester) for ester in ester_matches):
            continue

        for chain in rotatable_chains:
            if ai in chain:
                chain.add(aj)
                break
            if aj in chain:
                chain.add(ai)
                break

        if (
            all(ai not in chain for chain in rotatable_chains)
            and all(aj not in chain for chain in rotatable_chains)
        ):
            rotatable_chains.append({ai, aj})

    if include_ring_connections:
        rb_rc_patt = Chem.MolFromSmarts("[R!D1]-[R!D1]")
        rb_rc_matches = mol.GetSubstructMatches(rb_rc_patt)
        ring_info = mol.GetRingInfo()

        for ri, rj in rb_rc_matches:
            if any(
                (ri in ring) and (rj in ring)
                for ring in ring_info.AtomRings()
            ):
                continue
            rotatable_chains.append({ri, rj})

    return rotatable_chains


def max_consecutive_rotatable_bonds(
    mol,
    include_ring_connections: bool = True,
) -> int:
    """Return the maximum number of consecutive rotatable bonds."""
    prepared = get_mol(mol)
    if prepared is None:
        return 0

    chains = consecutive_rotatable_bonds(
        mol=prepared,
        include_ring_connections=include_ring_connections,
    )

    if not chains:
        return 0

    return max(len(chain) - 1 for chain in chains)


def make_unfolded_ecfp4(mol: Chem.Mol):
    """
    Return an unfolded sparse bit-based ECFP4 fingerprint.

    GetSparseFingerprint() returns an RDKit SparseBitVect with a very large bit
    address space. No fpSize is supplied, so the fingerprint is not folded to a
    fixed length such as 2048, 4096, or 16384 bits.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=ECFP4_RADIUS,
        includeChirality=ECFP4_INCLUDE_CHIRALITY,
    )
    return generator.GetSparseFingerprint(mol)


def in_ellipse(
    x: float,
    y: float,
    center_x: float,
    center_y: float,
    radius_x: float,
    radius_y: float,
) -> Tuple[float, bool]:
    value = (
        ((float(x) - float(center_x)) / float(radius_x)) ** 2
        + ((float(y) - float(center_y)) / float(radius_y)) ** 2
    )
    return float(value), bool(value <= 1.0)


def calculate_boiled_egg_values(tpsa: float, clogp: float) -> Dict[str, str]:
    out = blank_boiled_egg_values()

    try:
        gia_value, in_gia = in_ellipse(
            tpsa,
            clogp,
            GIA_TPSA_CENTER,
            GIA_WLOGP_CENTER,
            GIA_TPSA_RADIUS,
            GIA_WLOGP_RADIUS,
        )
        bbb_value, in_bbb = in_ellipse(
            tpsa,
            clogp,
            BBB_TPSA_CENTER,
            BBB_WLOGP_CENTER,
            BBB_TPSA_RADIUS,
            BBB_WLOGP_RADIUS,
        )

        out.update(
            {
                "boiled_egg_status": "ok",
                "boiled_egg_message": "",
                "boiled_egg_gia_ellipse_value": fmt_float(gia_value, ndigits=8),
                "boiled_egg_bbb_ellipse_value": fmt_float(bbb_value, ndigits=8),
                "boiled_egg_in_gia_white": bool_str(in_gia),
                "boiled_egg_in_bbb_yolk": bool_str(in_bbb),
                "boiled_egg_in_shared_white_yolk": bool_str(in_gia and in_bbb),
            }
        )
        return out

    except Exception as exc:
        return blank_boiled_egg_values("fail", f"boiled_egg_fail: {exc}")


def get_thread_structural_alert_catalogs() -> Dict[str, FilterCatalog]:
    """Return one immutable RDKit filter-catalog set per worker thread."""
    catalogs = getattr(_RDKIT_ALERT_THREAD_LOCAL, "catalogs", None)
    if catalogs is not None:
        return catalogs

    catalogs = {}
    for catalog_name in STRUCTURAL_ALERT_CATALOG_NAMES:
        params = FilterCatalogParams()
        params.AddCatalog(
            getattr(FilterCatalogParams.FilterCatalogs, catalog_name)
        )
        catalogs[catalog_name] = FilterCatalog(params)

    _RDKIT_ALERT_THREAD_LOCAL.catalogs = catalogs
    return catalogs


def calculate_structural_alert_values(mol: Chem.Mol) -> Dict[str, str]:
    """Evaluate PAINS_A/B/C and NIH and return one combined pass/fail record.

    The combined ``rdkit_structural_alerts_pass`` value is true only when none
    of the four requested RDKit catalogs reports a match. Individual catalog
    hit counts and alert descriptions are retained for audit/debugging.
    """
    out = blank_structural_alert_values()
    if mol is None:
        return blank_structural_alert_values("fail", "molecule_missing")

    try:
        catalogs = get_thread_structural_alert_catalogs()
        total_hits = 0
        triggered_catalogs = []
        triggered_alerts = []

        field_map = {
            "PAINS_A": ("rdkit_pains_a_alert_count", "rdkit_pains_a_alerts"),
            "PAINS_B": ("rdkit_pains_b_alert_count", "rdkit_pains_b_alerts"),
            "PAINS_C": ("rdkit_pains_c_alert_count", "rdkit_pains_c_alerts"),
            "NIH": ("rdkit_nih_alert_count", "rdkit_nih_alerts"),
        }

        for catalog_name in STRUCTURAL_ALERT_CATALOG_NAMES:
            matches = list(catalogs[catalog_name].GetMatches(mol))
            descriptions = sorted(
                {
                    clean_str(match.GetDescription()) or "unnamed_alert"
                    for match in matches
                }
            )
            count_field, alerts_field = field_map[catalog_name]
            out[count_field] = fmt_int(len(matches))
            out[alerts_field] = ";".join(descriptions)

            if matches:
                triggered_catalogs.append(catalog_name)
                total_hits += len(matches)
                triggered_alerts.extend(
                    f"{catalog_name}:{description}" for description in descriptions
                )

        any_alert = total_hits > 0
        out.update(
            {
                "rdkit_structural_alerts_status": "ok",
                "rdkit_structural_alerts_message": "",
                "rdkit_structural_alerts_pass": bool_str(not any_alert),
                "rdkit_structural_alerts_any": bool_str(any_alert),
                "rdkit_structural_alerts_total_hits": fmt_int(total_hits),
                "rdkit_structural_alerts_triggered_catalogs": ";".join(
                    triggered_catalogs
                ),
                "rdkit_structural_alerts_triggered_alerts": ";".join(
                    triggered_alerts
                ),
            }
        )
        return out

    except Exception as exc:
        return blank_structural_alert_values(
            "fail",
            f"structural_alert_check_fail: {type(exc).__name__}: {exc}",
        )


def load_chembl_checker_class():
    """Import chembl_gen_check lazily so it is needed only when requested."""
    global _CHEMBL_CHECKER_CLASS
    global _CHEMBL_IMPORT_ERROR

    if _CHEMBL_CHECKER_CLASS is not None:
        return _CHEMBL_CHECKER_CLASS

    if _CHEMBL_IMPORT_ERROR:
        raise RuntimeError(_CHEMBL_IMPORT_ERROR)

    try:
        from chembl_gen_check import Checker
    except Exception as exc:
        _CHEMBL_IMPORT_ERROR = (
            "chembl_gen_check is required to calculate the ChEMBL ring/LACAN "
            "properties. Install it in the active environment with "
            "`pip install chembl-gen-check`. Original import error: "
            f"{type(exc).__name__}: {exc}"
        )
        raise RuntimeError(_CHEMBL_IMPORT_ERROR) from exc

    _CHEMBL_CHECKER_CLASS = Checker
    return _CHEMBL_CHECKER_CLASS


def get_thread_chembl_checker():
    """Return one mutable Checker instance per worker thread."""
    checker = getattr(_CHEMBL_THREAD_LOCAL, "checker", None)
    if checker is None:
        checker_class = load_chembl_checker_class()
        checker = checker_class("chembl")
        _CHEMBL_THREAD_LOCAL.checker = checker
    return checker


def derive_chembl_gate_passes(
    *,
    has_rings: bool,
    ring_system_pass: Optional[bool],
    lacan_pass: bool,
) -> Dict[str, bool]:
    """Return the three independent ChEMBL gate outcomes.

    Ring-only gate:
        acyclic molecules pass automatically; ring-containing molecules require
        a positive ring-system precedent result.

    LACAN-only gate:
        depends only on the LACAN threshold-mode result.

    Combined gate:
        requires LACAN and, for ring-containing molecules, ring-system precedent.
    """
    ring_gate_pass = bool((not has_rings) or bool(ring_system_pass))
    lacan_gate_pass = bool(lacan_pass)
    combined_pass = bool(lacan_gate_pass and ring_gate_pass)
    return {
        "chembl_ring_system": ring_gate_pass,
        "chembl_lacan": lacan_gate_pass,
        "chembl_ring_lacan": combined_pass,
    }


def calculate_chembl_values(
    normalized_mol: Chem.Mol,
    normalized_smiles: str,
) -> Dict[str, str]:
    """
    Calculate LACAN and strict ChEMBL ring-system properties.

    ``normalized_mol`` is the same hydrogen-normalized in-memory RDKit
    molecule used for all other pre-docking properties. No second hydrogen
    removal is performed and no normalized molecule file is written.

    Combined rule:
      - every molecule must pass LACAN at t=0.05 in threshold mode;
      - ring-containing molecules must additionally pass check_ring_systems();
      - acyclic molecules do not receive the ring-system requirement.
    """
    out = blank_chembl_values()

    if normalized_mol is None or not clean_str(normalized_smiles):
        out.update(
            {
                "chembl_check_status": "fail",
                "chembl_check_message": "normalized_molecule_or_smiles_missing",
                "chembl_valid_smiles": "false",
                "chembl_combined_gate_pass": "false",
                "chembl_combined_gate_status": "INVALID_SMILES",
            }
        )
        return out

    try:
        canonical_smiles = Chem.MolToSmiles(
            normalized_mol,
            canonical=True,
            isomericSmiles=True,
        )
        ring_count = int(normalized_mol.GetRingInfo().NumRings())
        has_rings = ring_count > 0

        checker = get_thread_chembl_checker()
        checker.load_smiles(canonical_smiles)

        lacan_result = float(
            checker.check_lacan(
                t=CHEMBL_LACAN_THRESHOLD,
                mode=CHEMBL_LACAN_MODE,
            )
        )
        lacan_pass = bool(lacan_result >= 0.5)

        if has_rings:
            ring_system_pass = bool(checker.check_ring_systems())
            ring_system_status = "ok"
            ring_system_text = bool_str(ring_system_pass)
        else:
            ring_system_pass = None
            ring_system_status = "not_applicable_acyclic"
            ring_system_text = ""

        gate_passes = derive_chembl_gate_passes(
            has_rings=has_rings,
            ring_system_pass=ring_system_pass,
            lacan_pass=lacan_pass,
        )
        combined_pass = gate_passes["chembl_ring_lacan"]

        if has_rings:
            if bool(ring_system_pass) and lacan_pass:
                combined_status = "PASS_RING_AND_LACAN"
            elif not bool(ring_system_pass) and not lacan_pass:
                combined_status = "FAIL_RING_AND_LACAN"
            elif not bool(ring_system_pass):
                combined_status = "FAIL_RING_SYSTEM_GATE"
            else:
                combined_status = "FAIL_LACAN_GATE"
        else:
            combined_status = (
                "PASS_ACYCLIC_LACAN"
                if lacan_pass
                else "FAIL_ACYCLIC_LACAN"
            )

        out.update(
            {
                "chembl_check_status": "ok",
                "chembl_check_message": "",
                "chembl_valid_smiles": "true",
                "chembl_canonical_smiles": canonical_smiles,
                "chembl_has_rings": bool_str(has_rings),
                "chembl_rdkit_ring_count": fmt_int(ring_count),
                "chembl_ring_system_status": ring_system_status,
                "chembl_ring_system_pass": ring_system_text,
                "chembl_lacan_status": "ok",
                "chembl_lacan_threshold": fmt_float(CHEMBL_LACAN_THRESHOLD, 2),
                "chembl_lacan_mode": CHEMBL_LACAN_MODE,
                "chembl_lacan_result": fmt_float(lacan_result, 6),
                "chembl_lacan_pass": bool_str(lacan_pass),
                "chembl_combined_gate_pass": bool_str(combined_pass),
                "chembl_combined_gate_status": combined_status,
            }
        )
        return out

    except Exception as exc:
        out.update(
            {
                "chembl_check_status": "fail",
                "chembl_check_message": f"{type(exc).__name__}: {exc}",
                "chembl_valid_smiles": "true",
                "chembl_combined_gate_pass": "false",
                "chembl_combined_gate_status": "CHECK_ERROR",
            }
        )
        return out


def prepare_reference_2d_context(ref_sdf: Path) -> Dict[str, object]:
    ref_sdf = Path(ref_sdf).expanduser().resolve()
    ref_raw = read_first_mol_from_sdf(ref_sdf)
    ref_mol, ref_smiles, error = prepare_mol_for_2d(ref_raw)

    if ref_mol is None:
        raise ValueError(
            f"Cannot prepare reference molecule for ECFP4 from {ref_sdf}: {error}"
        )

    return {
        "mol": ref_mol,
        "smiles_noh": ref_smiles,
        "fingerprint": make_unfolded_ecfp4(ref_mol),
        "source_file": str(ref_sdf),
    }


def calculate_formal_charge_and_cation_count(mol: Chem.Mol) -> Tuple[int, int]:
    """Return signed net formal charge and positively charged atom count.

    The values are read directly from the prepared LigPrep SDF molecular graph.
    No SMILES conversion, neutralization, or parent-level aggregation is used.
    """
    if mol is None:
        raise ValueError("molecule_missing")
    formal_charge = int(Chem.GetFormalCharge(mol))
    cation_count = int(
        sum(1 for atom in mol.GetAtoms() if atom.GetFormalCharge() > 0)
    )
    return formal_charge, cation_count


def calculate_stereocenter_counts(mol: Chem.Mol) -> Tuple[int, int, int]:
    """Count tetrahedral atom stereocenters using RDKit's modern perception.

    The main total includes both assigned and unassigned potential tetrahedral
    stereocenters. This is deliberate for the pre-docking structural-complexity
    gate: an unassigned stereogenic center is still a real stereochemical degree
    of freedom and should not be counted as zero merely because R/S was not
    explicitly specified in the input.

    ``useLegacyImplementation=False`` forces the newer RDKit stereochemistry
    perception. ``includeCIP=False`` avoids unnecessary R/S label calculation;
    assigned centers are returned as Tet_CW/Tet_CCW and unassigned centers as ?.

    Returns:
        total_count, assigned_count, unassigned_count
    """
    if mol is None:
        raise ValueError("molecule_missing")

    centers = Chem.FindMolChiralCenters(
        Chem.Mol(mol),
        force=True,
        includeUnassigned=True,
        includeCIP=False,
        useLegacyImplementation=False,
    )
    total_count = int(len(centers))
    unassigned_count = int(
        sum(1 for _atom_index, assignment in centers if clean_str(assignment) == "?")
    )
    assigned_count = int(total_count - unassigned_count)
    return total_count, assigned_count, unassigned_count


def calculate_variant_2d_properties(
    mol: Optional[Chem.Mol],
    variant_key: str,
    source_name: str,
    source_file: str,
    reference_2d_context: Optional[Mapping[str, object]] = None,
    calculate_chembl: bool = True,
) -> Dict[str, str]:
    """
    Calculate pose-independent properties for one prepared LigPrep variant.

    Values are returned as strings so the result can be merged directly into
    the workflow CSV files without changing the formatting used by the current
    shape_similarity.py implementation.
    """
    out = blank_variant_2d_properties(
        variant_key=variant_key,
        source_name=source_name,
        source_file=source_file,
    )

    desc_mol, smiles_noh, error = prepare_mol_for_2d(mol)

    if desc_mol is None:
        message = error or "prepare_2d_fail"
        out["variant_2d_status"] = "fail"
        out["variant_2d_message"] = message
        out.update(blank_rdkit_descriptors("fail", message))
        out.update(blank_structural_alert_values("fail", message))
        out.update(blank_boiled_egg_values("fail", message))

        ecfp_values = blank_ecfp4_reference_values("fail", message)
        if reference_2d_context is not None:
            ecfp_values["ecfp4_reference_smiles_noh"] = clean_str(
                reference_2d_context.get("smiles_noh", "")
            )
        out.update(ecfp_values)
        out.update(
            blank_chembl_values(
                "fail" if calculate_chembl else "not_calculated",
                message if calculate_chembl else "chembl_not_requested",
            )
        )
        if calculate_chembl:
            out["chembl_valid_smiles"] = "false"
            out["chembl_combined_gate_pass"] = "false"
            out["chembl_combined_gate_status"] = "INVALID_SMILES"
        return out

    try:
        mol_wt = float(Descriptors.MolWt(desc_mol))
        heavy_atom_count = int(desc_mol.GetNumHeavyAtoms())
        (
            stereocenter_count,
            stereocenter_assigned_count,
            stereocenter_unassigned_count,
        ) = calculate_stereocenter_counts(desc_mol)
        clogp = float(Crippen.MolLogP(desc_mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(desc_mol))
        hbd = int(Lipinski.NumHDonors(desc_mol))
        formal_charge, cation_count = calculate_formal_charge_and_cation_count(mol)
        rotatable_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(desc_mol))
        max_consecutive_rotb = int(
            max_consecutive_rotatable_bonds(
                desc_mol,
                include_ring_connections=True,
            )
        )
        qed = float(QED.qed(desc_mol))

        out.update(
            {
                "rdkit_descriptor_status": "ok",
                "rdkit_descriptor_message": "",
                "rdkit_smiles_noh": smiles_noh,
                "rdkit_mol_wt": fmt_float(mol_wt, ndigits=4),
                "rdkit_heavy_atom_count": fmt_int(heavy_atom_count),
                "rdkit_stereocenter_count": fmt_int(stereocenter_count),
                "rdkit_stereocenter_assigned_count": fmt_int(
                    stereocenter_assigned_count
                ),
                "rdkit_stereocenter_unassigned_count": fmt_int(
                    stereocenter_unassigned_count
                ),
                "rdkit_clogp": fmt_float(clogp, ndigits=4),
                "rdkit_tpsa": fmt_float(tpsa, ndigits=4),
                "rdkit_hbond_donors": fmt_int(hbd),
                "rdkit_formal_charge": fmt_int(formal_charge),
                "rdkit_cation_count": fmt_int(cation_count),
                "rdkit_rotatable_bonds": fmt_int(rotatable_bonds),
                "rdkit_max_consecutive_rotatable_bonds": fmt_int(
                    max_consecutive_rotb
                ),
                "rdkit_consecutive_rotatable_bonds_include_ring_connections": "true",
                "rdkit_qed": fmt_float(qed, ndigits=6),
            }
        )
        out.update(calculate_boiled_egg_values(tpsa=tpsa, clogp=clogp))

    except Exception as exc:
        message = f"descriptor_fail: {exc}"
        out.update(blank_rdkit_descriptors("fail", message))
        out["rdkit_smiles_noh"] = smiles_noh
        out.update(blank_boiled_egg_values("fail", message))

    out.update(calculate_structural_alert_values(desc_mol))

    if _SASCORER is None:
        out["rdkit_sa_score"] = ""
        out["rdkit_sa_score_status"] = "unavailable"
        out["rdkit_sa_score_message"] = (
            _SASCORER_IMPORT_MESSAGE or "sascorer_unavailable"
        )
    else:
        try:
            out["rdkit_sa_score"] = fmt_float(
                _SASCORER.calculateScore(desc_mol),
                ndigits=6,
            )
            out["rdkit_sa_score_status"] = "ok"
            out["rdkit_sa_score_message"] = ""
        except Exception as exc:
            out["rdkit_sa_score"] = ""
            out["rdkit_sa_score_status"] = "fail"
            out["rdkit_sa_score_message"] = f"sa_score_fail: {exc}"

    if reference_2d_context is None:
        out.update(
            blank_ecfp4_reference_values(
                "not_calculated",
                "reference_2d_context_not_provided",
            )
        )
    else:
        try:
            probe_fp = make_unfolded_ecfp4(desc_mol)
            ref_fp = reference_2d_context["fingerprint"]
            similarity = float(DataStructs.TanimotoSimilarity(probe_fp, ref_fp))

            out.update(
                {
                    "ecfp4_ref_status": "ok",
                    "ecfp4_ref_message": "",
                    "ecfp4_unfolded_bit_tanimoto_to_ref": fmt_float(
                        similarity,
                        ndigits=8,
                    ),
                    "ecfp4_radius": str(ECFP4_RADIUS),
                    "ecfp4_fingerprint_type": ECFP4_FINGERPRINT_TYPE,
                    "ecfp4_include_chirality": bool_str(ECFP4_INCLUDE_CHIRALITY),
                    "ecfp4_reference_smiles_noh": clean_str(
                        reference_2d_context.get("smiles_noh", "")
                    ),
                }
            )
        except Exception as exc:
            ecfp_values = blank_ecfp4_reference_values(
                "fail",
                f"ecfp4_fail: {exc}",
            )
            ecfp_values["ecfp4_reference_smiles_noh"] = clean_str(
                reference_2d_context.get("smiles_noh", "")
            )
            out.update(ecfp_values)

    if calculate_chembl:
        out.update(
            calculate_chembl_values(
                normalized_mol=desc_mol,
                normalized_smiles=smiles_noh,
            )
        )
    else:
        out.update(
            blank_chembl_values(
                "not_calculated",
                "chembl_not_requested",
            )
        )

    hard_failures = []
    partial_messages = []

    if out.get("rdkit_descriptor_status") != "ok":
        hard_failures.append(
            out.get("rdkit_descriptor_message") or "descriptor_fail"
        )

    if out.get("boiled_egg_status") != "ok":
        hard_failures.append(
            out.get("boiled_egg_message") or "boiled_egg_fail"
        )

    if out.get("rdkit_structural_alerts_status") != "ok":
        hard_failures.append(
            out.get("rdkit_structural_alerts_message")
            or "structural_alert_check_fail"
        )

    ecfp_status = clean_str(out.get("ecfp4_ref_status", "")).lower()
    if reference_2d_context is not None and ecfp_status != "ok":
        hard_failures.append(out.get("ecfp4_ref_message") or "ecfp4_fail")
    elif reference_2d_context is None:
        partial_messages.append("ecfp4_not_calculated")

    sa_status = clean_str(out.get("rdkit_sa_score_status", "")).lower()
    if sa_status != "ok":
        partial_messages.append(
            out.get("rdkit_sa_score_message") or f"sa_score_{sa_status or 'missing'}"
        )

    chembl_status = clean_str(out.get("chembl_check_status", "")).lower()
    if calculate_chembl and chembl_status != "ok":
        partial_messages.append(
            out.get("chembl_check_message")
            or f"chembl_check_{chembl_status or 'missing'}"
        )

    if hard_failures:
        out["variant_2d_status"] = "partial" if smiles_noh else "fail"
        out["variant_2d_message"] = " | ".join(hard_failures + partial_messages)
    elif partial_messages:
        out["variant_2d_status"] = "partial"
        out["variant_2d_message"] = " | ".join(partial_messages)
    else:
        out["variant_2d_status"] = "ok"
        out["variant_2d_message"] = ""

    return out


def calculate_variant_2d_properties_from_sdf(
    variant_sdf: Path,
    ref_sdf: Optional[Path] = None,
    variant_key: str = "",
    source_name: str = "",
    reference_2d_context: Optional[Mapping[str, object]] = None,
    calculate_chembl: bool = True,
) -> Dict[str, str]:
    """Read one LigPrep variant file and calculate its property record."""
    variant_sdf = Path(variant_sdf).expanduser().resolve()

    if reference_2d_context is not None and ref_sdf is not None:
        raise ValueError(
            "Provide either reference_2d_context or ref_sdf, not both."
        )

    if reference_2d_context is None and ref_sdf is not None:
        reference_2d_context = prepare_reference_2d_context(ref_sdf)

    mol = read_first_mol_from_sdf(variant_sdf)
    resolved_key = clean_str(variant_key) or variant_sdf.stem
    resolved_name = clean_str(source_name) or resolved_key

    return calculate_variant_2d_properties(
        mol=mol,
        variant_key=resolved_key,
        source_name=resolved_name,
        source_file=str(variant_sdf),
        reference_2d_context=reference_2d_context,
        calculate_chembl=calculate_chembl,
    )


# -----------------------------------------------------------------------------
# Small standalone test interface
# -----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate pose-independent RDKit descriptors, heavy-atom count, "
            "modern RDKit tetrahedral stereocenter counts, signed formal charge, "
            "cation count, RDKit PAINS_A/B/C + NIH alerts, "
            "BOILED-Egg, SA-score, unfolded ECFP4, and optional "
            "ChEMBL properties for one LigPrep variant."
        )
    )
    parser.add_argument(
        "--variant_sdf",
        type=Path,
        required=True,
        help="Prepared LigPrep variant SDF or compressed SDF.",
    )
    parser.add_argument(
        "--ref_sdf",
        type=Path,
        default=None,
        help=(
            "Reference SDF for unfolded ECFP4 similarity. When omitted, "
            "ECFP4 is marked not_calculated."
        ),
    )
    parser.add_argument(
        "--variant_key",
        default="",
        help="Optional stable variant identifier. Defaults to the file stem.",
    )
    parser.add_argument(
        "--source_name",
        default="",
        help="Optional source name. Defaults to --variant_key or the file stem.",
    )
    chembl_group = parser.add_mutually_exclusive_group()
    chembl_group.add_argument(
        "--calculate_chembl",
        dest="calculate_chembl",
        action="store_true",
        help=(
            "Calculate LACAN at t=0.05 and the strict ChEMBL ring-system "
            "properties. This is the default."
        ),
    )
    chembl_group.add_argument(
        "--no_chembl",
        dest="calculate_chembl",
        action="store_false",
        help="Disable ChEMBL calculations for standalone diagnostics only.",
    )
    parser.set_defaults(calculate_chembl=True)
    parser.add_argument(
        "--output_json",
        type=Path,
        default=None,
        help="Optional JSON output path. The record is always printed.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    record = calculate_variant_2d_properties_from_sdf(
        variant_sdf=args.variant_sdf,
        ref_sdf=args.ref_sdf,
        variant_key=args.variant_key,
        source_name=args.source_name,
        calculate_chembl=args.calculate_chembl,
    )

    text = json.dumps(record, indent=2, sort_keys=False)
    print(text)

    if args.output_json is not None:
        output_json = args.output_json.expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_json.with_name(output_json.name + ".tmp")
        tmp_path.write_text(text + "\n", encoding="utf-8")
        os.replace(tmp_path, output_json)
        print(f"Wrote: {output_json}")


if __name__ == "__main__":
    main()