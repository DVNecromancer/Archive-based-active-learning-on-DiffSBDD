from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd


STAGE_ORDER = [
    "sampling",
    "ligprep",
    "predocking",
    "docking",
    "controlled",
    "shape",
    "selection",
]

STAGE_ALIASES = {
    "auto": "auto",
    "sampling": "sampling",
    "sample": "sampling",
    "generation": "sampling",
    "ligprep": "ligprep",
    "ligand_prep": "ligprep",
    "predocking": "predocking",
    "pre_docking": "predocking",
    "pre_docking_filter": "predocking",
    "predocking_filter": "predocking",
    "property_filter": "predocking",
    "docking": "docking",
    "dock": "docking",
    "controlled": "controlled",
    "controlled_interaction": "controlled",
    "controlled_interactions": "controlled",
    "interaction": "controlled",
    "shape": "shape",
    "shape_similarity": "shape",
    "selection": "selection",
    "score": "selection",
    "scoring": "selection",
    "cleanup": "selection",
}


METRIC_ALIASES = {
    "DS": ("docking_score", "lower", "DS"),
    "DOCKING": ("docking_score", "lower", "DS"),
    "DOCKING_SCORE": ("docking_score", "lower", "DS"),

    "IS": ("interaction_similarity", "higher", "IS"),
    "INTERACTION": ("interaction_similarity", "higher", "IS"),
    "INTERACTION_SIMILARITY": ("interaction_similarity", "higher", "IS"),

    "RIS": ("required_interaction_score", "higher", "RIS"),
    "REQUIRED": ("required_interaction_score", "higher", "RIS"),
    "REQUIRED_SCORE": ("required_interaction_score", "higher", "RIS"),
    "REQUIRED_INTERACTION": ("required_interaction_score", "higher", "RIS"),
    "REQUIRED_INTERACTION_SCORE": ("required_interaction_score", "higher", "RIS"),

    "SS": ("shape_tanimoto_similarity", "higher", "SS"),
    "SHAPE": ("shape_tanimoto_similarity", "higher", "SS"),
    "SHAPE_SIMILARITY": ("shape_tanimoto_similarity", "higher", "SS"),
    "SHAPE_TANIMOTO": ("shape_tanimoto_similarity", "higher", "SS"),
    "SHAPE_TANIMOTO_SIMILARITY": ("shape_tanimoto_similarity", "higher", "SS"),

    "QED": ("rdkit_qed", "higher", "QED"),
    "SA": ("rdkit_sa_score", "lower", "SA"),
    "SA_SCORE": ("rdkit_sa_score", "lower", "SA"),
    "SASCORE": ("rdkit_sa_score", "lower", "SA"),
    "SYNTHETIC_ACCESSIBILITY": ("rdkit_sa_score", "lower", "SA"),
}

RDKIT_DESCRIPTOR_FIELDS = [
    "rdkit_descriptor_status",
    "rdkit_descriptor_message",
    "rdkit_smiles_noh",
    "rdkit_mol_wt",
    "rdkit_clogp",
    "rdkit_tpsa",
    "rdkit_hbond_donors",
    "rdkit_heavy_atom_count",
    "rdkit_stereocenter_count",
    "rdkit_stereocenter_assigned_count",
    "rdkit_stereocenter_unassigned_count",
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

PREDOCKING_FILTER_FIELDS = [
    "predocking_property_status",
    "predocking_property_message",
    "predocking_filter_status",
    "predocking_filter_used",
    "predocking_filter_pass",
    "predocking_filter_failed_reasons",
    "predocking_active_gate_names",
    "eligible_for_docking",
]

POSE_2D_GATE_SOURCE_FIELDS = [
    "pose_2d_status",
    "pose_2d_message",
    "pose_2d_property_level",
    "pose_2d_source_pose_name",
    "pose_2d_source_pose_file",
    "boiled_egg_status",
    "boiled_egg_message",
    "boiled_egg_gia_ellipse_value",
    "boiled_egg_bbb_ellipse_value",
    "boiled_egg_in_gia_white",
    "boiled_egg_in_bbb_yolk",
    "boiled_egg_in_shared_white_yolk",
    "ecfp4_ref_status",
    "ecfp4_ref_message",
    "ecfp4_unfolded_bit_tanimoto_to_ref",
    "ecfp4_radius",
    "ecfp4_fingerprint_type",
    "ecfp4_include_chirality",
    "ecfp4_reference_smiles_noh",
]

CONTROLLED_INTERACTION_FIELDS = [
    "pose_eligible_after_required",
    "controlled_interaction_status",
    "controlled_interaction_evaluated",
    "controlled_interaction_pass",
    "controlled_interaction_mode",
    "controlled_interactions_requested",
    "controlled_interactions_present",
    "controlled_interactions_missing",
    "controlled_interactions_present_count",
    "controlled_interactions_total",
    "controlled_interaction_worker_csv",
    "controlled_interaction_message",
    "pose_eligible_after_controlled",
]

SELECTION_APPEND_FIELDS = [
    "pose_property_filter_used",
    "pose_property_filter_pass",
    "pose_property_filter_failed_reasons",
    "pose_selected_for_variant",
    "variant_best_pose_name",
    "variant_required_pass",
    "variant_controlled_interaction_pass",
    "variant_docking_score_gate_pass",
    "variant_final_docking_score",
    "variant_representative_pose_name",
    "pose_eligible_for_representative_selection",
    "variant_property_filter_pass",
    "variant_property_filter_failed_reasons",
    "variant_final_filter_pass",
    "variant_final_filter_failed_reasons",
    "variant_pose_selection_policy",
    "variant_pose_selection_pool_size",
    "pose_selection_weighted_mean_rank",
    "variant_eligible_for_final_selection",
    "variant_selected_topk",
    "variant_global_rank",
    "variant_selection_weighted_mean_rank",
    "variant_selection_required_filter_used",
    "variant_selection_property_filter_used",
    "variant_selection_fallback_used",
    "selection_status",
]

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
    "pose_rank",
    "pose_name",
    "pose_file",
    "docking_score",
    "docking_status",
    "docking_message",
    "required_interaction_score",
    "required_interactions_pass",
    "required_interactions_present_count",
    "required_interactions_total",
    "required_interactions_missing",
    "interaction_message",
    "saltbridge_ionic_contact_pass",
    "saltbridge_hbond_pass",
    "saltbridge_same_atom_pass",
    "saltbridge_same_group_pass",
    "saltbridge_rule",
    "required_pass_mode",
    "best_ionic_distance",
    "best_hbond_h_acceptor_distance",
    "best_hbond_dha_angle",
    "ionic_hits",
    "hbond_hits",
    "shape_status",
    "shape_tanimoto_similarity",
    "shape_overlay_score",
    "shape_overlay_method",
    "shape_include_hydrogens",
    "shape_pose_file",
    "shape_pose_file_original",
    "shape_pose_replaced_sdfgz",
    "shape_message",
] + RDKIT_DESCRIPTOR_FIELDS + POSE_2D_GATE_SOURCE_FIELDS + STRUCTURAL_ALERT_FIELDS + CHEMBL_GATE_FIELDS + PREDOCKING_FILTER_FIELDS + CONTROLLED_INTERACTION_FIELDS + SELECTION_APPEND_FIELDS


@dataclass
class MetricSpec:
    user_name: str
    column: str
    direction: str
    weight: float
    key: str


@dataclass
class DescriptorRangeFilter:
    key: str
    column: str
    label: str
    min_value: Optional[float]
    max_value: Optional[float]


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


CONTROLLED_INTERACTION_TYPES = [
    "PiPi_FTF", "PiPi_ETF", "HB_geom_Donor", "HB_geom_Acceptor",
    "PiCation", "HalogenBond", "AromaticHBond", "SaltBridge",
]


def normalize_controlled_interaction_type(value: str) -> str:
    key = re.sub(r"[^A-Za-z0-9]+", "_", clean_str(value)).strip("_").upper()
    aliases = {
        "PIPI_FTF": "PiPi_FTF", "PI_PI_FTF": "PiPi_FTF",
        "PIPI_FACE_TO_FACE": "PiPi_FTF", "FACE_TO_FACE": "PiPi_FTF", "FTF": "PiPi_FTF",
        "PIPI_ETF": "PiPi_ETF", "PI_PI_ETF": "PiPi_ETF",
        "PIPI_EDGE_TO_FACE": "PiPi_ETF", "EDGE_TO_FACE": "PiPi_ETF", "ETF": "PiPi_ETF",
        "HB_GEOM_DONOR": "HB_geom_Donor", "HB_DONOR": "HB_geom_Donor", "HBOND_DONOR": "HB_geom_Donor",
        "HB_GEOM_ACCEPTOR": "HB_geom_Acceptor", "HB_ACCEPTOR": "HB_geom_Acceptor", "HBOND_ACCEPTOR": "HB_geom_Acceptor",
        "PICATION": "PiCation", "PI_CATION": "PiCation",
        "HALOGENBOND": "HalogenBond", "HALOGEN_BOND": "HalogenBond",
        "AROMATICHBOND": "AromaticHBond", "AROMATIC_HBOND": "AromaticHBond", "AROMATIC_H_BOND": "AromaticHBond",
        "SALTBRIDGE": "SaltBridge", "SALT_BRIDGE": "SaltBridge",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported controlled interaction type {value!r}. Allowed: "
            + ", ".join(CONTROLLED_INTERACTION_TYPES)
        )
    return aliases[key]


def normalize_controlled_interaction_spec(value: str) -> str:
    text = clean_str(value)
    if "|" not in text:
        raise ValueError(
            f"Bad controlled interaction {value!r}. Expected RES:CHAIN:NUM|TYPE, "
            "for example TRP:A:386|PiPi_ETF."
        )
    residue, interaction = text.rsplit("|", 1)
    residue = residue.strip().upper().replace(" ", "")
    parts = residue.split(":")
    if len(parts) not in {2, 3} or any(not part for part in parts):
        raise ValueError(
            f"Bad controlled interaction residue {residue!r}. Expected RES:CHAIN:NUM "
            "(preferred) or RES:NUM."
        )
    return f"{residue}|{normalize_controlled_interaction_type(interaction)}"


def normalize_controlled_interaction_list(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if not clean_str(value):
            continue
        spec = normalize_controlled_interaction_spec(value)
        if spec not in out:
            out.append(spec)
    return out


def truthy(value) -> bool:
    return clean_str(value).lower() in {"true", "1", "yes", "y", "ok"}


def numeric_column_or_default(df: pd.DataFrame, column: str, default: float) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index)


def safe_int(value, default=None):
    try:
        text = clean_str(value)
        if text == "":
            return default
        return int(float(text))
    except Exception:
        return default


def safe_float(value, default=None):
    try:
        text = clean_str(value)
        if text == "":
            return default
        return float(text)
    except Exception:
        return default


def bool_str(value: bool) -> str:
    return "true" if value else "false"


def fmt_float(value) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.6f}"
    except Exception:
        return ""


def fmt_bound(value) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):g}"
    except Exception:
        return clean_str(value)


def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def normalize_resume_stage(value: str) -> str:
    key = clean_str(value).lower().replace("-", "_").replace(" ", "_")
    if key not in STAGE_ALIASES:
        allowed = ", ".join(sorted(STAGE_ALIASES))
        raise ValueError(f"Unknown resume stage '{value}'. Allowed values: {allowed}")
    return STAGE_ALIASES[key]


def stage_index(stage: str) -> int:
    return STAGE_ORDER.index(stage)


def should_run_stage(start_stage: str, current_stage: str) -> bool:
    return stage_index(current_stage) >= stage_index(start_stage)


def compute_auto_max_batches(
    target_unique: int,
    batch_n: int,
    sampling_batch_multiplier: float,
) -> Tuple[int, int]:
    if target_unique < 1:
        raise ValueError("target_unique must be at least 1.")
    if batch_n < 1:
        raise ValueError("batch_n must be at least 1.")
    if sampling_batch_multiplier < 1.0:
        raise ValueError("--sampling_batch_multiplier must be >= 1.0.")

    planned_batches = math.ceil(target_unique / batch_n)
    hard_stop_batches = math.ceil(planned_batches * sampling_batch_multiplier)

    return planned_batches, hard_stop_batches


def atomic_write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    os.replace(tmp, path)


def read_csv_rows(path: Path) -> List[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_csv_rows_if_exists(path: Path) -> List[dict]:
    if not path.exists():
        return []
    try:
        return read_csv_rows(path)
    except Exception:
        return []


def read_json_if_exists(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def count_sampling_accepted_unique(summary_csv: Path) -> int:
    if not summary_csv.exists():
        return 0

    try:
        rows = read_csv_rows(summary_csv)
    except Exception:
        return 0

    count = 0

    for row in rows:
        accepted = clean_str(row.get("accepted_for_ligprep", ""))
        candidate_status = clean_str(row.get("candidate_status", "")).lower()
        validity = clean_str(row.get("validity", "")).lower()
        parent_smiles = clean_str(row.get("parent_smiles_noh", "")) or clean_str(row.get("smiles_noh", ""))

        if truthy(accepted):
            count += 1
        elif candidate_status == "accepted":
            count += 1
        elif validity in {"true", "1", "yes", "y"} and parent_smiles:
            count += 1

    return count


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_fieldnames(rows: List[dict]) -> List[str]:
    seen = set()
    out = []

    for field in SUMMARY_PRIORITY_FIELDS:
        if field not in seen:
            out.append(field)
            seen.add(field)

    for row in rows:
        for key in row.keys():
            if key not in seen:
                out.append(key)
                seen.add(key)

    return out


def strip_pose_ext(name: str) -> str:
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


def pose_name_from_path(path: str | Path) -> str:
    return strip_pose_ext(Path(path).name)


def resolve_path(path_text: str, base_dir: Path) -> Path:
    p = Path(clean_str(path_text))

    if p.is_absolute():
        return p

    if p.exists():
        return p.resolve()

    candidate = base_dir / p
    if candidate.exists():
        return candidate.resolve()

    candidate = base_dir / p.name
    return candidate.resolve()


def selected_pose_path_from_row(row: dict, shared_files_dir: Path) -> Tuple[Path, str]:
    for column in ["shape_pose_file", "pose_file"]:
        value = clean_str(row.get(column, ""))
        if not value:
            continue
        path = resolve_path(value, shared_files_dir)
        if path.exists():
            return path, column

    fallback = clean_str(row.get("pose_file", "")) or clean_str(row.get("shape_pose_file", ""))
    return resolve_path(fallback, shared_files_dir), "missing"


def path_exists_from_row(row: dict, columns: Sequence[str], base_dir: Path) -> bool:
    for column in columns:
        value = clean_str(row.get(column, ""))
        if not value:
            continue
        try:
            if resolve_path(value, base_dir).is_file():
                return True
        except Exception:
            pass
    return False


def count_ligprep_ready_variants(summary_csv: Path, files_dir: Path) -> int:
    rows = read_csv_rows_if_exists(summary_csv)
    variants = set()

    for row in rows:
        variant_name = clean_str(row.get("variant_name", ""))
        if not variant_name:
            prepared_name = clean_str(row.get("prepared_name", ""))
            if re.match(r"^\d+-\d+$", prepared_name):
                variant_name = prepared_name

        if not variant_name:
            continue

        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status and ligprep_status not in {"ok", "skipped_existing"}:
            continue

        has_file = path_exists_from_row(
            row,
            ["variant_file", "prepared_file", "prepared_variant_file"],
            files_dir,
        )

        if not has_file:
            candidates = [
                files_dir / f"{variant_name}_prepared.sdf",
                files_dir / f"{variant_name}_prepared.sdfgz",
                files_dir / f"{variant_name}_prepared.sdf.gz",
            ]
            has_file = any(p.is_file() for p in candidates)

        if has_file:
            variants.add(variant_name)

    return len(variants)


def count_predocking_filter_variants(
    summary_csv: Path,
    files_dir: Path,
) -> Tuple[int, int, int]:
    """Return processed, passing, and failing LigPrep-variant counts."""
    rows = read_csv_rows_if_exists(summary_csv)
    by_variant: Dict[str, dict] = {}

    for row in rows:
        variant_name = clean_str(row.get("variant_name", ""))
        if not variant_name:
            prepared_name = clean_str(row.get("prepared_name", ""))
            if re.match(r"^\d+-\d+$", prepared_name):
                variant_name = prepared_name
        if not variant_name:
            continue

        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status and ligprep_status not in {"ok", "skipped_existing"}:
            continue

        has_file = path_exists_from_row(
            row,
            ["variant_file", "prepared_file", "prepared_variant_file"],
            files_dir,
        )
        if not has_file:
            candidates = [
                files_dir / f"{variant_name}_prepared.sdf",
                files_dir / f"{variant_name}_prepared.sdfgz",
                files_dir / f"{variant_name}_prepared.sdf.gz",
            ]
            has_file = any(path.is_file() for path in candidates)
        if not has_file:
            continue

        current = by_variant.get(variant_name)
        if current is None or clean_str(row.get("predocking_filter_status", "")):
            by_variant[variant_name] = row

    processed = 0
    passed = 0
    failed = 0

    for row in by_variant.values():
        status = clean_str(row.get("predocking_filter_status", "")).lower()
        eligibility = clean_str(row.get("eligible_for_docking", ""))
        if status != "complete" or eligibility == "":
            continue
        processed += 1
        if truthy(eligibility):
            passed += 1
        else:
            failed += 1

    return processed, passed, failed


def count_pose_rows_with_existing_files(summary_csv: Path, files_dir: Path) -> Tuple[int, int]:
    rows = read_csv_rows_if_exists(summary_csv)
    n_rows = 0
    variants = set()

    for row in rows:
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))

        if not pose_name or not pose_file:
            continue

        try:
            if resolve_path(pose_file, files_dir).is_file():
                n_rows += 1
                variant_name = clean_str(row.get("variant_name", ""))
                if variant_name:
                    variants.add(variant_name)
        except Exception:
            continue

    return n_rows, len(variants)


def count_docking_status_variants(docking_dir: Path) -> int:
    rows = read_csv_rows_if_exists(docking_dir / "variant_status.csv")
    variants = {
        clean_str(row.get("variant_name", ""))
        for row in rows
        if clean_str(row.get("variant_name", ""))
    }
    return len(variants)


def count_controlled_interaction_processed_rows(summary_csv: Path) -> Tuple[int, int, int]:
    """Return processed, successful-evaluation, and required-fail-skipped pose counts."""
    rows = read_csv_rows_if_exists(summary_csv)
    processed = 0
    successful = 0
    skipped_required_fail = 0
    for row in rows:
        if not clean_str(row.get("pose_name", "")):
            continue
        status = clean_str(row.get("controlled_interaction_status", "")).lower()
        if status:
            processed += 1
        if status in {"ok", "success", "skipped_existing"}:
            successful += 1
        if status == "not_evaluated_required_fail":
            skipped_required_fail += 1
    return processed, successful, skipped_required_fail


def controlled_interaction_summary_matches(args, controlled_dir: Path) -> bool:
    """Require resume configuration to match exact controlled definitions and mode."""
    if not getattr(args, "controlled_interaction", []):
        return True
    data = read_json_if_exists(controlled_dir / "controlled_interaction_summary.json")
    if not data:
        return False
    stored = data.get("controlled_interactions", [])
    if not isinstance(stored, list):
        return False
    requested = normalize_controlled_interaction_list(args.controlled_interaction)
    stored_norm = normalize_controlled_interaction_list([str(x) for x in stored])
    if stored_norm != requested:
        return False
    return clean_str(data.get("controlled_interaction_mode", "all")).lower() == clean_str(
        getattr(args, "controlled_interaction_mode", "all")
    ).lower()


def count_required_interaction_processed_rows(summary_csv: Path) -> int:
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0

    for row in rows:
        if clean_str(row.get("pose_name", "")) == "":
            continue
        if clean_str(row.get("pose_file", "")) == "":
            continue
        if clean_str(row.get("required_interactions_pass", "")) != "":
            count += 1
            continue
        if clean_str(row.get("required_interaction_score", "")) != "":
            count += 1
            continue
        if clean_str(row.get("interaction_message", "")) != "":
            count += 1
            continue

    return count


def count_predocking_complete_property_rows(summary_csv: Path) -> Tuple[int, int]:
    """Count LigPrep variants with attempted general and ChEMBL calculations.

    A calculation is complete when its status was actually written. A failed
    calculation still counts as attempted and remains available to fail an
    active gate closed. Blank or ``not_calculated`` values are incomplete.
    """
    rows = read_csv_rows_if_exists(summary_csv)
    general_complete = 0
    chembl_complete = 0

    for row in rows:
        if not (
            clean_str(row.get("variant_name", ""))
            or clean_str(row.get("prepared_name", ""))
        ):
            continue

        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status not in {"", "ok", "skipped_existing"}:
            continue

        descriptor_status = clean_str(
            row.get("rdkit_descriptor_status", "")
        ).lower()
        if descriptor_status not in {"", "not_calculated"}:
            general_complete += 1

        chembl_status = clean_str(row.get("chembl_check_status", "")).lower()
        combined_status = clean_str(
            row.get("chembl_combined_gate_status", "")
        ).lower()
        if (
            chembl_status not in {"", "not_calculated"}
            and combined_status not in {"", "not_calculated"}
        ):
            chembl_complete += 1

    return general_complete, chembl_complete


def descriptor_fail_closed(row: Mapping[str, object]) -> bool:
    """Return true when descriptor calculation was attempted but failed.

    A small number of malformed LigPrep variant SDFs can fail RDKit descriptor
    extraction. Those variants are already failed closed by the active
    pre-docking gates because their descriptor status is ``fail``. They should
    not make the whole AL round crash. In contrast, missing/not_calculated
    status still means the property stage did not run correctly.
    """
    status = clean_str(row.get("rdkit_descriptor_status", "")).lower()
    return status in {"fail", "error"}


def count_predocking_charge_property_rows(summary_csv: Path) -> int:
    """Count usable LigPrep variants with charge/cation values or fail-closed descriptors."""
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0
    for row in rows:
        if not (
            clean_str(row.get("variant_name", ""))
            or clean_str(row.get("prepared_name", ""))
        ):
            continue
        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status not in {"", "ok", "skipped_existing"}:
            continue
        has_values = (
            clean_str(row.get("rdkit_formal_charge", "")) != ""
            and clean_str(row.get("rdkit_cation_count", "")) != ""
        )
        if has_values or descriptor_fail_closed(row):
            count += 1
    return count


def count_predocking_heavy_atom_property_rows(summary_csv: Path) -> int:
    """Count usable LigPrep variants with heavy-atom count or fail-closed descriptors."""
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0
    for row in rows:
        if not (
            clean_str(row.get("variant_name", ""))
            or clean_str(row.get("prepared_name", ""))
        ):
            continue
        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status not in {"", "ok", "skipped_existing"}:
            continue
        if clean_str(row.get("rdkit_heavy_atom_count", "")) != "" or descriptor_fail_closed(row):
            count += 1
    return count


def count_predocking_stereocenter_property_rows(summary_csv: Path) -> int:
    """Count usable variants with modern-RDKit stereocenter counts or fail-closed descriptors."""
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0
    for row in rows:
        if not (
            clean_str(row.get("variant_name", ""))
            or clean_str(row.get("prepared_name", ""))
        ):
            continue
        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status not in {"", "ok", "skipped_existing"}:
            continue
        has_values = (
            clean_str(row.get("rdkit_stereocenter_count", "")) != ""
            and clean_str(row.get("rdkit_stereocenter_assigned_count", "")) != ""
            and clean_str(row.get("rdkit_stereocenter_unassigned_count", "")) != ""
        )
        if has_values or descriptor_fail_closed(row):
            count += 1
    return count


def count_predocking_structural_alert_property_rows(summary_csv: Path) -> int:
    """Count usable variants for which PAINS_A/B/C + NIH were evaluated."""
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0
    for row in rows:
        if not (
            clean_str(row.get("variant_name", ""))
            or clean_str(row.get("prepared_name", ""))
        ):
            continue
        ligprep_status = clean_str(row.get("ligprep_status", "")).lower()
        if ligprep_status not in {"", "ok", "skipped_existing"}:
            continue
        status = clean_str(row.get("rdkit_structural_alerts_status", "")).lower()
        if status not in {"", "not_calculated"}:
            count += 1
    return count


def validate_all_predocking_properties_calculated(
    summary_csv: Path,
    expected_variant_count: int,
) -> None:
    general_count, chembl_count = count_predocking_complete_property_rows(
        summary_csv
    )
    charge_count = count_predocking_charge_property_rows(summary_csv)
    heavy_atom_count = count_predocking_heavy_atom_property_rows(summary_csv)
    stereocenter_count = count_predocking_stereocenter_property_rows(summary_csv)
    structural_alert_count = count_predocking_structural_alert_property_rows(summary_csv)
    if general_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not calculate the general RDKit "
            f"property record for every LigPrep variant: {general_count}/"
            f"{expected_variant_count}."
        )
    if charge_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not calculate signed formal "
            "charge and cation count for every LigPrep variant: "
            f"{charge_count}/{expected_variant_count}. Ensure the updated "
            "variant_properties.py is installed under its normal runtime name."
        )
    if heavy_atom_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not calculate heavy atom count "
            f"for every LigPrep variant: {heavy_atom_count}/{expected_variant_count}. "
            "Ensure the updated variant_properties.py is installed under its "
            "normal runtime name."
        )
    if stereocenter_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not calculate modern-RDKit "
            "stereocenter counts for every LigPrep variant: "
            f"{stereocenter_count}/{expected_variant_count}. Ensure the updated "
            "variant_properties.py is installed under its normal runtime name."
        )
    if structural_alert_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not evaluate RDKit PAINS_A, "
            "PAINS_B, PAINS_C, and NIH structural alerts for every LigPrep "
            f"variant: {structural_alert_count}/{expected_variant_count}. "
            "Ensure the updated variant_properties.py and pre_docking_filter.py "
            "are installed under their normal runtime names."
        )
    if chembl_count < expected_variant_count:
        raise RuntimeError(
            "The pre-docking property stage did not calculate the ChEMBL "
            "ring-system, LACAN, and combined results for every LigPrep variant: "
            f"{chembl_count}/{expected_variant_count}. Ensure "
            "pre_docking_filter.py always calls the ChEMBL calculation, regardless "
            "of which ChEMBL gates are active."
        )


def count_shape_ready_rows(summary_csv: Path) -> int:
    rows = read_csv_rows_if_exists(summary_csv)
    count = 0

    for row in rows:
        if clean_str(row.get("shape_tanimoto_similarity", "")) != "":
            count += 1
        elif clean_str(row.get("shape_status", "")).lower() in {"ok", "success", "skipped_existing"}:
            count += 1

    return count


def count_selected_rows(selected_csv: Path) -> int:
    rows = read_csv_rows_if_exists(selected_csv)
    return len(rows)


def build_resume_scan(args) -> dict:
    round_dir = args.round_dir.resolve()
    summary_csv = round_dir / "master_evaluation.csv"
    files_dir = round_dir / "files"
    sampling_dir = round_dir / "01_sampling"
    predocking_dir = round_dir / "02b_pre_docking_filter"
    docking_dir = round_dir / "03_docking"
    controlled_dir = round_dir / "04_controlled_interaction"
    selection_dir = round_dir / "06_selection"
    selected_csv = round_dir / "selected" / "selected_best_poses.csv"
    candidates_sdf = sampling_dir / "candidates.sdf"

    accepted_unique = count_sampling_accepted_unique(summary_csv)
    sampling_complete = candidates_sdf.is_file() and candidates_sdf.stat().st_size > 0 and accepted_unique > 0

    ligprep_variant_count = count_ligprep_ready_variants(summary_csv, files_dir)
    predocking_processed_count, predocking_pass_count, predocking_fail_count = count_predocking_filter_variants(summary_csv, files_dir)
    predocking_summary = read_json_if_exists(predocking_dir / "predocking_filter_summary.json")
    predocking_general_property_count, predocking_chembl_property_count = count_predocking_complete_property_rows(summary_csv)
    predocking_charge_property_count = count_predocking_charge_property_rows(summary_csv)
    predocking_heavy_atom_property_count = count_predocking_heavy_atom_property_rows(summary_csv)
    predocking_stereocenter_property_count = count_predocking_stereocenter_property_rows(summary_csv)
    predocking_structural_alert_property_count = count_predocking_structural_alert_property_rows(summary_csv)
    expected_predocking_gates = resolve_gate_execution_state(args)["active_predocking_gate_names"]
    actual_predocking_gates = predocking_summary.get("active_gate_names", [])
    if not isinstance(actual_predocking_gates, list):
        actual_predocking_gates = []
    predocking_gate_config_matches = list(actual_predocking_gates) == list(expected_predocking_gates)
    predocking_complete = (
        ligprep_variant_count > 0
        and predocking_processed_count >= ligprep_variant_count
        and predocking_general_property_count >= ligprep_variant_count
        and predocking_charge_property_count >= ligprep_variant_count
        and predocking_heavy_atom_property_count >= ligprep_variant_count
        and predocking_stereocenter_property_count >= ligprep_variant_count
        and predocking_structural_alert_property_count >= ligprep_variant_count
        and predocking_chembl_property_count >= ligprep_variant_count
        and predocking_gate_config_matches
    )

    pose_row_count, pose_variant_count = count_pose_rows_with_existing_files(summary_csv, files_dir)
    docking_status_variant_count = count_docking_status_variants(docking_dir)
    docking_summary = read_json_if_exists(docking_dir / "docking_summary.json")
    docking_summary_status = clean_str(docking_summary.get("status", "")).lower()
    if predocking_complete:
        if predocking_pass_count == 0:
            docking_complete = docking_summary_status in {"ok", "ok_no_eligible_variants"}
        else:
            docking_complete = docking_status_variant_count >= predocking_pass_count or pose_variant_count >= predocking_pass_count
    else:
        docking_complete = False

    no_pose_rows_after_completed_docking = bool(docking_complete and pose_row_count == 0)
    required_interaction_processed_rows = count_required_interaction_processed_rows(summary_csv)
    required_filter_enabled = clean_str(getattr(args, "required_mode", "explicit")).lower() == "explicit"
    required_interaction_complete = (
        not required_filter_enabled
        or no_pose_rows_after_completed_docking
        or (pose_row_count > 0 and required_interaction_processed_rows >= pose_row_count)
    )

    controlled_configured = bool(getattr(args, "controlled_interaction", []))
    controlled_processed_rows, controlled_successful_rows, controlled_required_skipped_rows = count_controlled_interaction_processed_rows(summary_csv)
    controlled_config_matches = controlled_interaction_summary_matches(args, controlled_dir) if controlled_configured else True
    controlled_complete = (
        not controlled_configured
        or no_pose_rows_after_completed_docking
        or (
            docking_complete
            and required_interaction_complete
            and pose_row_count > 0
            and controlled_processed_rows >= pose_row_count
            and controlled_config_matches
        )
    )

    skip_shape = bool(getattr(args, "no_shape_similarity", False))
    shape_ready_rows = count_shape_ready_rows(summary_csv)
    if skip_shape:
        shape_complete = bool(docking_complete and required_interaction_complete and controlled_complete)
    else:
        shape_complete = (
            no_pose_rows_after_completed_docking
            or (pose_row_count > 0 and shape_ready_rows >= pose_row_count)
        )

    selected_rows = count_selected_rows(selected_csv)
    selection_summary = read_json_if_exists(selection_dir / "selection_summary.json")
    selection_complete = bool(selected_rows > 0 or clean_str(selection_summary.get("status", "")).lower() == "ok")

    return {
        "summary_csv": str(summary_csv),
        "files_dir": str(files_dir),
        "candidates_sdf": str(candidates_sdf),
        "accepted_unique": accepted_unique,
        "sampling_complete": sampling_complete,
        "ligprep_variant_count": ligprep_variant_count,
        "ligprep_complete": ligprep_variant_count > 0,
        "predocking_processed_count": predocking_processed_count,
        "predocking_general_property_count": predocking_general_property_count,
        "predocking_charge_property_count": predocking_charge_property_count,
        "predocking_heavy_atom_property_count": predocking_heavy_atom_property_count,
        "predocking_stereocenter_property_count": predocking_stereocenter_property_count,
        "predocking_structural_alert_property_count": predocking_structural_alert_property_count,
        "predocking_chembl_property_count": predocking_chembl_property_count,
        "predocking_pass_count": predocking_pass_count,
        "predocking_fail_count": predocking_fail_count,
        "predocking_expected_gate_names": expected_predocking_gates,
        "predocking_actual_gate_names": actual_predocking_gates,
        "predocking_gate_config_matches": predocking_gate_config_matches,
        "predocking_complete": predocking_complete,
        "pose_row_count": pose_row_count,
        "pose_variant_count": pose_variant_count,
        "docking_status_variant_count": docking_status_variant_count,
        "docking_summary_status": docking_summary_status,
        "docking_complete": docking_complete,
        "no_pose_rows_after_completed_docking": no_pose_rows_after_completed_docking,
        "required_interaction_processed_rows": required_interaction_processed_rows,
        "required_interaction_complete": required_interaction_complete,
        "controlled_interaction_configured": controlled_configured,
        "controlled_interaction_processed_rows": controlled_processed_rows,
        "controlled_interaction_successful_rows": controlled_successful_rows,
        "controlled_interaction_required_fail_skipped_rows": controlled_required_skipped_rows,
        "controlled_interaction_config_matches": controlled_config_matches,
        "controlled_interaction_complete": controlled_complete,
        "shape_ready_rows": shape_ready_rows,
        "shape_complete": shape_complete,
        "shape_skipped": skip_shape,
        "selected_rows": selected_rows,
        "selection_complete": selection_complete,
    }


def infer_resume_stage(args) -> Tuple[str, dict]:
    requested = normalize_resume_stage(args.resume_from)
    scan = build_resume_scan(args)
    if requested != "auto":
        return requested, scan

    print()
    print("=" * 90)
    print("[RESUME AUTO SCAN]")
    print("=" * 90)
    print(f"sampling complete:   {scan['sampling_complete']} | accepted_unique={scan['accepted_unique']}")
    print(f"LigPrep complete:    {scan['ligprep_complete']} | variants={scan['ligprep_variant_count']}")
    print(
        "pre-docking complete: "
        f"{scan['predocking_complete']} | processed={scan['predocking_processed_count']} | "
        f"general={scan['predocking_general_property_count']} | charge={scan['predocking_charge_property_count']} | "
        f"heavy_atoms={scan['predocking_heavy_atom_property_count']} | stereocenters={scan['predocking_stereocenter_property_count']} | "
        f"alerts={scan['predocking_structural_alert_property_count']} | "
        f"chembl={scan['predocking_chembl_property_count']} | pass={scan['predocking_pass_count']} | fail={scan['predocking_fail_count']} | "
        f"gate_config_match={scan['predocking_gate_config_matches']}"
    )
    print(
        "docking complete:    "
        f"{scan['docking_complete']} | pose_rows={scan['pose_row_count']} | pose_variants={scan['pose_variant_count']} | "
        f"required_complete={scan['required_interaction_complete']}"
    )
    if scan["controlled_interaction_configured"]:
        print(
            "controlled complete: "
            f"{scan['controlled_interaction_complete']} | processed={scan['controlled_interaction_processed_rows']} | "
            f"ok={scan['controlled_interaction_successful_rows']} | "
            f"required_fail_skipped={scan['controlled_interaction_required_fail_skipped_rows']} | "
            f"config_match={scan['controlled_interaction_config_matches']}"
        )
    else:
        print("controlled complete: not configured / skipped")
    if scan.get("shape_skipped", False):
        print(f"shape complete:      skipped | pose_rows={scan['pose_row_count']}")
    else:
        print(f"shape complete:      {scan['shape_complete']} | rows={scan['shape_ready_rows']} | pose_rows={scan['pose_row_count']}")
    print(f"selection complete:  {scan['selection_complete']} | rows={scan['selected_rows']}")

    if not scan["sampling_complete"]:
        return "sampling", scan
    if not scan["ligprep_complete"]:
        return "ligprep", scan
    if not scan["predocking_complete"]:
        return "predocking", scan
    if not scan["docking_complete"] or not scan["required_interaction_complete"]:
        return "docking", scan
    if scan["controlled_interaction_configured"] and not scan["controlled_interaction_complete"]:
        return "controlled", scan
    if not scan["shape_complete"]:
        return "shape", scan
    return "selection", scan


def validate_resume_prerequisites(start_stage: str, scan: dict) -> None:
    if start_stage == "sampling":
        return
    if start_stage == "ligprep":
        if not scan["sampling_complete"]:
            raise RuntimeError("Cannot resume from LigPrep because sampling output is incomplete.")
        return
    if start_stage == "predocking":
        if scan["ligprep_variant_count"] < 1:
            raise RuntimeError("Cannot resume from pre-docking because no LigPrep-ready variants were found.")
        return
    if stage_index(start_stage) >= stage_index("docking") and not scan.get("predocking_complete", False):
        raise RuntimeError(f"Cannot resume from {start_stage} because pre-docking filtering is incomplete.")
    if stage_index(start_stage) >= stage_index("controlled"):
        if not scan.get("docking_complete", False):
            raise RuntimeError(f"Cannot resume from {start_stage} because docking is incomplete.")
        if not scan.get("required_interaction_complete", False):
            raise RuntimeError(f"Cannot resume from {start_stage} because required-interaction results are incomplete.")
        if scan["pose_row_count"] < 1 and not scan.get("no_pose_rows_after_completed_docking", False):
            raise RuntimeError(f"Cannot resume from {start_stage} because no pose rows with existing files were found.")
    if stage_index(start_stage) >= stage_index("shape"):
        if scan.get("controlled_interaction_configured", False) and not scan.get("controlled_interaction_complete", False):
            raise RuntimeError(f"Cannot resume from {start_stage} because controlled-interaction analysis is incomplete.")
    if stage_index(start_stage) >= stage_index("selection"):
        if not scan.get("shape_skipped", False) and not scan.get("shape_complete", False):
            raise RuntimeError("Cannot resume from selection because shape-similarity results are incomplete.")


def run_command(
    step_name: str,
    cmd: List[str],
    command_log: List[dict],
    cwd: Optional[Path] = None,
) -> None:
    print()
    print("=" * 90)
    print(f"[STEP] {step_name}")
    print("=" * 90)
    print(" ".join(cmd))
    print()

    start = time.time()

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
    )

    elapsed = time.time() - start

    command_log.append(
        {
            "step": step_name,
            "command": cmd,
            "returncode": proc.returncode,
            "elapsed_seconds": elapsed,
        }
    )

    print()
    print(f"[STEP DONE] {step_name} | rc={proc.returncode} | elapsed={fmt_time(elapsed)}")

    if proc.returncode != 0:
        raise RuntimeError(f"Step failed: {step_name}. Return code: {proc.returncode}")


def run_sampling_command(
    step_name: str,
    cmd: List[str],
    command_log: List[dict],
    summary_csv: Path,
    candidates_sdf: Path,
    target_unique: int,
    allow_partial_sampling: bool,
    partial_min_unique: int,
    cwd: Optional[Path] = None,
) -> None:
    print()
    print("=" * 90)
    print(f"[STEP] {step_name}")
    print("=" * 90)
    print(" ".join(cmd))
    print()

    start = time.time()

    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
    )

    elapsed = time.time() - start
    accepted_unique = count_sampling_accepted_unique(summary_csv)
    candidates_ok = candidates_sdf.exists() and candidates_sdf.stat().st_size > 0

    log_row = {
        "step": step_name,
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_seconds": elapsed,
        "target_unique": target_unique,
        "accepted_unique_after_sampling": accepted_unique,
        "allow_partial_sampling": allow_partial_sampling,
        "partial_min_unique": partial_min_unique,
        "candidates_sdf_exists": candidates_ok,
        "partial_sampling_used": False,
    }

    command_log.append(log_row)

    print()
    print(f"[STEP DONE] {step_name} | rc={proc.returncode} | elapsed={fmt_time(elapsed)}")
    print(f"Sampling accepted unique molecules: {accepted_unique} / {target_unique}")

    if proc.returncode == 0:
        return

    if allow_partial_sampling and candidates_ok and accepted_unique >= partial_min_unique:
        log_row["partial_sampling_used"] = True
        print()
        print("[PARTIAL SAMPLING ACCEPTED]")
        print(
            f"sampling.py returned rc={proc.returncode}, but "
            f"{accepted_unique} accepted unique molecules were collected. "
            f"Continuing because --allow_partial_sampling is enabled."
        )
        return

    raise RuntimeError(
        f"Step failed: {step_name}. Return code: {proc.returncode}. "
        f"Accepted unique molecules: {accepted_unique}. "
        f"Partial sampling allowed: {allow_partial_sampling}."
    )


def add_if(cmd: List[str], flag: str, value) -> None:
    if value is None:
        return
    if isinstance(value, str) and value == "":
        return
    cmd.extend([flag, str(value)])


def add_bool(cmd: List[str], flag: str, value: bool) -> None:
    if value:
        cmd.append(flag)


def extract_argparse_long_flags(script_path: Path) -> set[str]:
    """Statically collect long options declared by argparse add_argument calls."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if arg.value.startswith("--"):
                    flags.add(arg.value.split("=", 1)[0])
    return flags


def validate_forwarded_cli_flags(
    caller_label: str,
    callee_script: Path,
    command: Sequence[str],
) -> None:
    """Fail before an expensive stage when caller/callee CLIs disagree."""
    accepted = extract_argparse_long_flags(callee_script)
    forwarded = {
        str(token).split("=", 1)[0]
        for token in command[2:]
        if str(token).startswith("--")
    }
    unsupported = sorted(forwarded - accepted)
    if unsupported:
        raise RuntimeError(
            f"CLI compatibility failure for {caller_label}. "
            f"{callee_script.name} does not accept: {', '.join(unsupported)}"
        )


def parse_metric_specs(text: str) -> List[MetricSpec]:
    specs: List[MetricSpec] = []

    for raw_item in text.split(","):
        item = raw_item.strip()
        if not item:
            continue

        if "=" in item:
            name, weight_text = item.split("=", 1)
        elif ":" in item:
            name, weight_text = item.split(":", 1)
        else:
            name, weight_text = item, "1.0"

        name = name.strip()
        weight_text = weight_text.strip()

        if not name:
            raise ValueError(f"Empty metric name in: {text}")

        try:
            weight = float(weight_text)
        except Exception:
            raise ValueError(f"Bad metric weight for '{name}': {weight_text}")

        if weight <= 0:
            raise ValueError(f"Metric weight must be positive for '{name}'.")

        alias_key = name.upper().replace("-", "_").replace(" ", "_")

        if alias_key in METRIC_ALIASES:
            column, direction, key = METRIC_ALIASES[alias_key]
        else:
            column = name
            direction = "higher"
            key = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "metric"

        specs.append(
            MetricSpec(
                user_name=name,
                column=column,
                direction=direction,
                weight=weight,
                key=key,
            )
        )

    if not specs:
        raise ValueError("At least one metric must be provided.")

    return specs


def validate_metrics_available(df: pd.DataFrame, specs: List[MetricSpec], context: str) -> None:
    missing = sorted({m.column for m in specs if m.column not in df.columns})
    if missing:
        raise ValueError(
            f"The following {context} metric columns are missing from the summary CSV: "
            + ", ".join(missing)
        )


def build_descriptor_filters(args) -> List[DescriptorRangeFilter]:
    """Build every configured pose-independent numeric pre-docking gate."""
    specs = [
        ("mw", "rdkit_mol_wt", "MW", args.mw_min, args.mw_max),
        ("clogp", "rdkit_clogp", "clogP", args.clogp_min, args.clogp_max),
        ("tpsa", "rdkit_tpsa", "TPSA", args.tpsa_min, args.tpsa_max),
        ("hbd", "rdkit_hbond_donors", "HBD", args.hbd_min, args.hbd_max),
        (
            "heavy_atom_count",
            "rdkit_heavy_atom_count",
            "Heavy atom count",
            args.heavy_atom_count_min,
            args.heavy_atom_count_max,
        ),
        (
            "stereocenter_count",
            "rdkit_stereocenter_count",
            "Stereocenter count (assigned + unassigned)",
            args.stereocenter_count_min,
            args.stereocenter_count_max,
        ),
        (
            "formal_charge",
            "rdkit_formal_charge",
            "Formal charge",
            args.formal_charge_min,
            args.formal_charge_max,
        ),
        (
            "cation_count",
            "rdkit_cation_count",
            "Cation count",
            args.cation_count_min,
            args.cation_count_max,
        ),
        (
            "rotatable_bonds",
            "rdkit_rotatable_bonds",
            "Rotatable bonds",
            args.rotatable_bonds_min,
            args.rotatable_bonds_max,
        ),
        (
            "consecutive_rotatable_bonds",
            "rdkit_max_consecutive_rotatable_bonds",
            "Maximum consecutive rotatable bonds",
            args.consecutive_rotatable_bonds_min,
            args.consecutive_rotatable_bonds_max,
        ),
        ("qed", "rdkit_qed", "QED", args.qed_min, args.qed_max),
        (
            "sa_score",
            "rdkit_sa_score",
            "SA score",
            args.sa_score_min,
            args.sa_score_max,
        ),
        (
            "ecfp4_similarity",
            "ecfp4_unfolded_bit_tanimoto_to_ref",
            "ECFP4 similarity to reference",
            args.ecfp4_similarity_min,
            args.ecfp4_similarity_max,
        ),
    ]

    filters: List[DescriptorRangeFilter] = []
    for key, column, label, min_value, max_value in specs:
        if min_value is None and max_value is None:
            continue
        filters.append(
            DescriptorRangeFilter(
                key=key,
                column=column,
                label=label,
                min_value=min_value,
                max_value=max_value,
            )
        )
    return filters


def descriptor_filters_to_json(filters: List[DescriptorRangeFilter]) -> List[dict]:
    return [
        {
            "key": f.key,
            "column": f.column,
            "label": f.label,
            "min": f.min_value,
            "max": f.max_value,
        }
        for f in filters
    ]



GATE_ORDER_ALIASES = {
    "mw": "mw",
    "mol_wt": "mw",
    "molecular_weight": "mw",
    "rdkit_mol_wt": "mw",

    "clogp": "clogp",
    "c_logp": "clogp",
    "rdkit_clogp": "clogp",

    "tpsa": "tpsa",
    "rdkit_tpsa": "tpsa",

    "hbd": "hbd",
    "hbond_donors": "hbd",
    "rdkit_hbond_donors": "hbd",

    "heavy_atom_count": "heavy_atom_count",
    "heavy_atoms": "heavy_atom_count",
    "hac": "heavy_atom_count",
    "num_heavy_atoms": "heavy_atom_count",
    "rdkit_heavy_atom_count": "heavy_atom_count",

    "stereocenter_count": "stereocenter_count",
    "stereocentre_count": "stereocenter_count",
    "stereocenters": "stereocenter_count",
    "stereocentres": "stereocenter_count",
    "stereo_center_count": "stereocenter_count",
    "stereo_centre_count": "stereocenter_count",
    "rdkit_stereocenter_count": "stereocenter_count",

    "formal_charge": "formal_charge",
    "net_formal_charge": "formal_charge",
    "charge": "formal_charge",
    "rdkit_formal_charge": "formal_charge",

    "cation_count": "cation_count",
    "cationic_atom_count": "cation_count",
    "positive_atom_count": "cation_count",
    "rdkit_cation_count": "cation_count",

    "rotatable_bonds": "rotatable_bonds",
    "rotatable_bond": "rotatable_bonds",
    "rotb": "rotatable_bonds",
    "rb": "rotatable_bonds",
    "num_rotatable_bonds": "rotatable_bonds",
    "rdkit_rotatable_bonds": "rotatable_bonds",

    "consecutive_rotatable_bonds": "consecutive_rotatable_bonds",
    "max_consecutive_rotatable_bonds": "consecutive_rotatable_bonds",
    "consecutive_rotb": "consecutive_rotatable_bonds",
    "max_rotatable_chain": "consecutive_rotatable_bonds",
    "rdkit_max_consecutive_rotatable_bonds": "consecutive_rotatable_bonds",

    "qed": "qed",
    "rdkit_qed": "qed",

    "sa": "sa_score",
    "sascore": "sa_score",
    "sa_score": "sa_score",
    "rdkit_sa_score": "sa_score",
    "synthetic_accessibility": "sa_score",

    "ecfp4": "ecfp4_similarity",
    "ecfp4_similarity": "ecfp4_similarity",
    "ecfp4_ref_similarity": "ecfp4_similarity",
    "ecfp4_unfolded_bit_tanimoto_to_ref": "ecfp4_similarity",

    "boiled_egg_yolk": "boiled_egg_yolk",
    "boiled_egg_bbb_yolk": "boiled_egg_yolk",
    "bbb_yolk": "boiled_egg_yolk",
    "yolk": "boiled_egg_yolk",

    "structural_alerts": "structural_alerts",
    "structural_alert": "structural_alerts",
    "rdkit_structural_alerts": "structural_alerts",
    "pains_nih": "structural_alerts",
    "pains_nih_alerts": "structural_alerts",
    "no_structural_alerts": "structural_alerts",

    # Ring-system-only aliases. Do not map these to the combined gate.
    "chembl_ring_system": "chembl_ring_system",
    "chembl_ring": "chembl_ring_system",
    "chembl_rings": "chembl_ring_system",
    "chembl_ring_check": "chembl_ring_system",
    "ring_system": "chembl_ring_system",
    "ring_system_check": "chembl_ring_system",

    # LACAN-only aliases.
    "chembl_lacan": "chembl_lacan",
    "lacan": "chembl_lacan",
    "lacan_check": "chembl_lacan",

    # Combined gate retained for compatibility and future schedules.
    "chembl": "chembl_ring_lacan",
    "chembl_ring_lacan": "chembl_ring_lacan",
    "chembl_structural_precedent": "chembl_ring_lacan",
    "ring_lacan": "chembl_ring_lacan",

    "controlled_interaction": "controlled_interaction",
    "controlled_interactions": "controlled_interaction",
    "controlled": "controlled_interaction",
    "interaction_control": "controlled_interaction",
    "ci": "controlled_interaction",

    "docking": "docking_score",
    "dock": "docking_score",
    "docking_score": "docking_score",
    "ds": "docking_score",
}

PREDOCKING_BOOLEAN_GATES = {
    "boiled_egg_yolk",
    "structural_alerts",
    "chembl_ring_system",
    "chembl_lacan",
    "chembl_ring_lacan",
}
POSTDOCKING_GATE_NAMES = {"controlled_interaction", "docking_score"}



def normalize_gate_order_name(raw_name: str) -> str:
    key = clean_str(raw_name).lower().replace("-", "_").replace(" ", "_")
    if key in GATE_ORDER_ALIASES:
        return GATE_ORDER_ALIASES[key]
    allowed = ", ".join(sorted(set(GATE_ORDER_ALIASES.values())))
    raise ValueError(
        f"Unknown gate name '{raw_name}' in --gate_order. Allowed gate names are: {allowed}"
    )


def parse_gate_order_schedule(text: str) -> List[dict]:
    """
    Parse a comma-separated list like:
        docking_score_1,HBD_1,boiled_egg_yolk_1,sa_score_2,ecfp4_3

    The suffix is the batch number. Multiple gates may share the same batch.
    Lower-numbered batches are applied first.
    """
    text = clean_str(text)
    if not text:
        return []

    batches: Dict[int, List[str]] = {}
    seen: set[str] = set()

    for raw_item in text.split(","):
        item = clean_str(raw_item)
        if not item:
            continue

        match = re.match(r"^(?P<gate>.+)_(?P<batch>[1-9]\d*)$", item, flags=re.IGNORECASE)
        if not match:
            raise ValueError(
                f"Bad gate order item '{item}'. Expected format like gate_name_1, "
                "for example docking_score_1 or boiled_egg_yolk_2."
            )

        gate_name = normalize_gate_order_name(match.group("gate"))
        batch_number = int(match.group("batch"))

        if gate_name in seen:
            raise ValueError(
                f"Gate '{gate_name}' appears more than once in --gate_order."
            )
        seen.add(gate_name)

        batches.setdefault(batch_number, []).append(gate_name)

    if not batches:
        raise ValueError("--gate_order was provided, but no valid gate items were parsed.")

    return [
        {"batch": batch_number, "gates": batches[batch_number]}
        for batch_number in sorted(batches)
    ]


def parse_gate_order_target_count(
    mode: str,
    value: float,
    total_variants: int,
) -> int:
    mode = clean_str(mode).lower()

    if mode == "count":
        return max(1, int(math.ceil(float(value))))

    if mode == "percent":
        if total_variants < 1:
            return 1
        return max(1, int(math.ceil(float(total_variants) * float(value) / 100.0)))

    raise ValueError(f"Unknown gate-order target mode: {mode!r}")


def gate_order_enabled_names_from_schedule(schedule: List[dict]) -> List[str]:
    names: List[str] = []
    for item in schedule:
        for gate_name in item["gates"]:
            if gate_name not in names:
                names.append(gate_name)
    return names


def build_active_gate_state(
    gate_names: Sequence[str],
    args,
    descriptor_filters: List[DescriptorRangeFilter],
) -> Tuple[
    List[DescriptorRangeFilter],
    Optional[float],
    bool,
    bool,
    bool,
    bool,
    bool,
    bool,
]:
    """Resolve one cumulative gate set into independent gate controls.

    Required interaction is intentionally absent: it is mandatory and external
    to the dynamic gate curriculum. controlled_interaction is post-docking and
    requires at least one configured exact residue|interaction definition.
    """
    descriptor_map = {f.key: f for f in descriptor_filters}
    active_descriptor_filters: List[DescriptorRangeFilter] = []
    active_docking_score_min: Optional[float] = None
    active_controlled_interaction = False
    active_boiled_egg_yolk = False
    active_structural_alerts = False
    active_chembl_ring_system = False
    active_chembl_lacan = False
    active_chembl_ring_lacan = False
    missing: List[str] = []

    configured_controlled = bool(getattr(args, "controlled_interaction", []))

    for gate_name in gate_names:
        if gate_name in descriptor_map:
            active_descriptor_filters.append(descriptor_map[gate_name])
            continue
        if gate_name == "controlled_interaction":
            if not configured_controlled:
                missing.append(gate_name)
            else:
                active_controlled_interaction = True
            continue
        if gate_name == "docking_score":
            if args.docking_score_min is None:
                missing.append(gate_name)
            else:
                active_docking_score_min = float(args.docking_score_min)
            continue
        if gate_name == "boiled_egg_yolk":
            active_boiled_egg_yolk = True
            continue
        if gate_name == "structural_alerts":
            active_structural_alerts = True
            continue
        if gate_name == "chembl_ring_system":
            active_chembl_ring_system = True
            continue
        if gate_name == "chembl_lacan":
            active_chembl_lacan = True
            continue
        if gate_name == "chembl_ring_lacan":
            active_chembl_ring_lacan = True
            continue
        missing.append(gate_name)

    if missing:
        available = sorted(
            list(descriptor_map.keys())
            + (["controlled_interaction"] if configured_controlled else [])
            + (["docking_score"] if args.docking_score_min is not None else [])
            + [
                "boiled_egg_yolk",
                "structural_alerts",
                "chembl_ring_system",
                "chembl_lacan",
                "chembl_ring_lacan",
            ]
        )
        raise ValueError(
            "Gate order references gates that are not configured or are unknown: "
            + ", ".join(sorted(set(missing)))
            + ". Available gates for this run: "
            + ", ".join(available)
        )

    return (
        active_descriptor_filters,
        active_docking_score_min,
        active_controlled_interaction,
        active_boiled_egg_yolk,
        active_structural_alerts,
        active_chembl_ring_system,
        active_chembl_lacan,
        active_chembl_ring_lacan,
    )


def resolve_gate_execution_state(args) -> dict:
    """Resolve dynamic/static gates once for execution and selection."""
    descriptor_filters_all = build_descriptor_filters(args)
    gate_order_schedule = getattr(args, "gate_order_batches", [])
    dynamic = bool(gate_order_schedule)
    configured_controlled = bool(getattr(args, "controlled_interaction", []))

    if dynamic:
        active_batch = int(args.active_gate_batch)
        active_names = gate_names_through_batch(gate_order_schedule, active_batch)
        if not active_names:
            raise RuntimeError(
                f"No gates are active for --active_gate_batch={active_batch}."
            )
        scheduled_names = gate_order_enabled_names_from_schedule(gate_order_schedule)
        # Validate all scheduled definitions up front, including future batches.
        build_active_gate_state(scheduled_names, args, descriptor_filters_all)
        (
            active_descriptor_filters,
            docking_score_min,
            controlled_active,
            require_yolk,
            require_structural_alerts,
            require_chembl_ring_system,
            require_chembl_lacan,
            require_chembl_ring_lacan,
        ) = build_active_gate_state(active_names, args, descriptor_filters_all)

        scheduled_set = set(scheduled_names)
        unused_enabled_names: List[str] = []
        static_boolean_values = {
            "boiled_egg_yolk": bool(args.require_boiled_egg_yolk),
            "structural_alerts": bool(args.require_no_structural_alerts),
            "chembl_ring_system": bool(args.require_chembl_ring_system),
            "chembl_lacan": bool(args.require_chembl_lacan),
            "chembl_ring_lacan": bool(args.require_chembl_ring_lacan),
        }
        if configured_controlled and "controlled_interaction" not in scheduled_set:
            unused_enabled_names.append("controlled_interaction")
        if args.docking_score_min is not None and "docking_score" not in scheduled_set:
            unused_enabled_names.append("docking_score")
        for gate_name, enabled in static_boolean_values.items():
            if enabled and gate_name not in scheduled_set:
                unused_enabled_names.append(gate_name)
        for descriptor_filter in descriptor_filters_all:
            if descriptor_filter.key not in scheduled_set:
                unused_enabled_names.append(descriptor_filter.key)
    else:
        active_batch = None
        scheduled_names = []
        active_descriptor_filters = descriptor_filters_all
        docking_score_min = args.docking_score_min
        controlled_active = configured_controlled
        require_yolk = bool(args.require_boiled_egg_yolk)
        require_structural_alerts = bool(args.require_no_structural_alerts)
        require_chembl_ring_system = bool(args.require_chembl_ring_system)
        require_chembl_lacan = bool(args.require_chembl_lacan)
        require_chembl_ring_lacan = bool(args.require_chembl_ring_lacan)
        active_names = [f.key for f in active_descriptor_filters]
        if require_yolk:
            active_names.append("boiled_egg_yolk")
        if require_structural_alerts:
            active_names.append("structural_alerts")
        if require_chembl_ring_system:
            active_names.append("chembl_ring_system")
        if require_chembl_lacan:
            active_names.append("chembl_lacan")
        if require_chembl_ring_lacan:
            active_names.append("chembl_ring_lacan")
        if controlled_active:
            active_names.append("controlled_interaction")
        if docking_score_min is not None:
            active_names.append("docking_score")
        unused_enabled_names = []

    seen = set()
    unused_enabled_names = [
        name for name in unused_enabled_names
        if not (name in seen or seen.add(name))
    ]

    predocking_names = [
        name for name in active_names if name not in POSTDOCKING_GATE_NAMES
    ]
    postdocking_names = [
        name for name in active_names if name in POSTDOCKING_GATE_NAMES
    ]

    return {
        "dynamic": dynamic,
        "schedule": gate_order_schedule,
        "active_batch": active_batch,
        "active_names": active_names,
        "scheduled_names": scheduled_names,
        "active_descriptor_filters": active_descriptor_filters,
        "active_predocking_gate_names": predocking_names,
        "active_postdocking_gate_names": postdocking_names,
        "active_controlled_interaction": bool(controlled_active),
        "active_docking_score_min": docking_score_min,
        "active_require_boiled_egg_yolk": require_yolk,
        "active_require_no_structural_alerts": require_structural_alerts,
        "active_require_chembl_ring_system": require_chembl_ring_system,
        "active_require_chembl_lacan": require_chembl_lacan,
        "active_require_chembl_ring_lacan": require_chembl_ring_lacan,
        "unused_enabled_names": unused_enabled_names,
    }


def gate_names_through_batch(schedule: List[dict], active_batch: int) -> List[str]:
    names: List[str] = []
    for item in schedule:
        if int(item["batch"]) > int(active_batch):
            break
        for gate_name in item["gates"]:
            if gate_name not in names:
                names.append(gate_name)
    return names


def gate_names_in_batch(schedule: List[dict], batch: int) -> List[str]:
    for item in schedule:
        if int(item["batch"]) == int(batch):
            return list(item["gates"])
    return []


def next_gate_batch(schedule: List[dict], active_batch: int) -> Optional[int]:
    for item in schedule:
        batch = int(item["batch"])
        if batch > int(active_batch):
            return batch
    return None


def expand_gate_schedule_summary(
    schedule: List[dict],
    active_batch: int,
    active_names: List[str],
    selected_variant_count: int,
    eligible_variant_count: int,
    target_mode: str,
    target_value: float,
    target_count: int,
    total_variants: int,
    unused_enabled_names: List[str],
    pose_gate_info: dict,
) -> dict:
    next_batch = next_gate_batch(schedule, active_batch)
    threshold_reached = int(selected_variant_count) >= int(target_count)
    has_next_batch = next_batch is not None

    current_stage_report = {
        "batch": int(active_batch),
        "new_gates_added": gate_names_in_batch(schedule, active_batch),
        "active_gate_names": list(active_names),
        "target_mode": target_mode,
        "target_value": target_value,
        "target_count": int(target_count),
        "pose_gate_info": pose_gate_info,
        "eligible_variant_count": int(eligible_variant_count),
        "selected_variant_count": int(selected_variant_count),
        "threshold_reached": bool(threshold_reached),
    }

    return {
        "enabled": bool(schedule),
        "scope": "between_rounds",
        "transition_timing": "next_round_after_successful_round_completion",
        "selection_count_used_for_transition": "selected_variant_count",
        "comparison_rule": "selected_variant_count >= target_count",
        "maximum_batch_advances_per_round": 1,
        "target_mode": target_mode,
        "target_value": target_value,
        "target_count": int(target_count),
        "total_variants_reference": int(total_variants),
        "requested_gate_order": [
            f"{name}_{item['batch']}" for item in schedule for name in item["gates"]
        ],
        "gate_batches": schedule,
        "active_gate_batch": int(active_batch),
        "active_gate_names": list(active_names),
        "new_gates_in_active_batch": gate_names_in_batch(schedule, active_batch),
        "eligible_variant_count": int(eligible_variant_count),
        "selected_variant_count": int(selected_variant_count),
        "threshold_reached": bool(threshold_reached),
        "has_next_gate_batch": bool(has_next_batch),
        "next_gate_batch": int(next_batch) if next_batch is not None else None,
        "next_gate_names": gate_names_in_batch(schedule, next_batch) if next_batch is not None else [],
        "advance_recommended_for_next_round": bool(threshold_reached and has_next_batch),
        "unused_enabled_gate_names": unused_enabled_names,
        # Compatibility fields retained for older notebooks.
        "gate_activation_order": list(active_names),
        "stage_reports": [current_stage_report],
    }



def validate_pose_gate_columns_available(
    df: pd.DataFrame,
    filters: List[DescriptorRangeFilter],
    docking_score_min: Optional[float],
    require_boiled_egg_yolk: bool,
) -> None:
    """Validate post-docking pose-gate columns.

    Pose-independent descriptor and structure gates are applied before docking,
    so normal execution passes an empty descriptor-filter list here. The
    descriptor/yolk arguments are retained for compatibility with old score-only
    data, while the updated pipeline uses only the docking-score gate here.
    """
    required_columns = {f.column for f in filters}
    if docking_score_min is not None:
        required_columns.add("docking_score")
    if require_boiled_egg_yolk:
        required_columns.add("boiled_egg_in_bbb_yolk")

    missing = sorted(column for column in required_columns if column not in df.columns)
    if missing:
        raise ValueError(
            "Post-docking pose hard gates were requested, but these columns are "
            "missing from master_evaluation.csv: "
            + ", ".join(missing)
        )


def apply_descriptor_filters(
    df: pd.DataFrame,
    filters: List[DescriptorRangeFilter],
    docking_score_min: Optional[float],
    require_boiled_egg_yolk: bool,
) -> Tuple[pd.DataFrame, dict]:
    """
    Apply every optional non-required-interaction hard gate at pose level.

    Naming is retained for backward compatibility with the existing output
    columns. In addition to normal min/max descriptor ranges, this function
    supports:

      * docking score gate: docking_score <= --docking_score_min
      * BOILED-Egg yolk gate: boiled_egg_in_bbb_yolk must be true
      * unfolded bit-based ECFP4 range through the normal range-filter path

    Required interactions are intentionally handled separately and combined
    first in choose_best_pose_per_variant(). A pose is eligible only when the
    same pose passes required interactions and every enabled gate here.
    """
    out = df.copy()
    filter_used = bool(filters) or docking_score_min is not None or require_boiled_egg_yolk

    gate_definitions: List[dict] = descriptor_filters_to_json(filters)

    if docking_score_min is not None:
        gate_definitions.append(
            {
                "key": "docking_score",
                "column": "docking_score",
                "label": "Docking score",
                "argument": "--docking_score_min",
                "threshold": docking_score_min,
                "pass_rule": "value <= threshold",
                "lower_is_better": True,
            }
        )

    if require_boiled_egg_yolk:
        gate_definitions.append(
            {
                "key": "boiled_egg_yolk",
                "column": "boiled_egg_in_bbb_yolk",
                "label": "BOILED-Egg BBB yolk",
                "argument": "--require_boiled_egg_yolk",
                "pass_rule": "truthy value required",
            }
        )

    if not filter_used:
        out["pose_property_filter_used"] = "false"
        out["pose_property_filter_pass"] = "true"
        out["pose_property_filter_failed_reasons"] = ""

        return out, {
            "enabled": False,
            "filters": [],
            "numeric_range_filters": [],
            "docking_score_gate": {
                "enabled": False,
                "threshold": None,
                "pass_rule": "docking_score <= docking_score_min",
            },
            "boiled_egg_yolk_gate": {
                "enabled": False,
                "column": "boiled_egg_in_bbb_yolk",
            },
            "pose_total": int(len(out)),
            "pose_pass_count": int(len(out)),
            "pose_fail_count": 0,
            "failure_reason_counts": {},
        }

    passes: List[str] = []
    reasons_all: List[str] = []
    failure_reason_counts: Dict[str, int] = {}

    for _, row in out.iterrows():
        reasons: List[str] = []

        for f in filters:
            value = safe_float(row.get(f.column, ""), None)

            if value is None:
                reasons.append(f"{f.key}_missing")
                continue

            if f.min_value is not None and value < f.min_value:
                reasons.append(f"{f.key}_below_min_{fmt_bound(f.min_value)}")

            if f.max_value is not None and value > f.max_value:
                reasons.append(f"{f.key}_above_max_{fmt_bound(f.max_value)}")

        if docking_score_min is not None:
            docking_score = safe_float(row.get("docking_score", ""), None)

            if docking_score is None:
                reasons.append("docking_score_missing")
            elif docking_score > docking_score_min:
                reasons.append(
                    f"docking_score_worse_than_min_{fmt_bound(docking_score_min)}"
                )

        if require_boiled_egg_yolk:
            yolk_value = clean_str(row.get("boiled_egg_in_bbb_yolk", ""))

            if yolk_value == "":
                reasons.append("boiled_egg_yolk_missing")
            elif not truthy(yolk_value):
                reasons.append("boiled_egg_not_in_yolk")

        passed = len(reasons) == 0
        passes.append(bool_str(passed))
        reasons_all.append(";".join(reasons))

        for reason in reasons:
            failure_reason_counts[reason] = failure_reason_counts.get(reason, 0) + 1

    out["pose_property_filter_used"] = "true"
    out["pose_property_filter_pass"] = passes
    out["pose_property_filter_failed_reasons"] = reasons_all

    n_pass = sum(1 for value in passes if truthy(value))

    return out, {
        "enabled": True,
        "filters": gate_definitions,
        "numeric_range_filters": descriptor_filters_to_json(filters),
        "docking_score_gate": {
            "enabled": docking_score_min is not None,
            "column": "docking_score",
            "argument": "--docking_score_min",
            "threshold": docking_score_min,
            "pass_rule": "docking_score <= docking_score_min",
            "lower_is_better": True,
        },
        "boiled_egg_yolk_gate": {
            "enabled": bool(require_boiled_egg_yolk),
            "column": "boiled_egg_in_bbb_yolk",
            "pass_rule": "truthy value required",
        },
        "pose_total": int(len(out)),
        "pose_pass_count": int(n_pass),
        "pose_fail_count": int(len(out) - n_pass),
        "failure_reason_counts": dict(
            sorted(failure_reason_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
    }


def summarize_filter_reasons(group: pd.DataFrame, max_reasons: int = 8) -> str:
    counts: Dict[str, int] = {}

    if "pose_property_filter_failed_reasons" not in group.columns:
        return ""

    for text in group["pose_property_filter_failed_reasons"].astype(str).tolist():
        for reason in text.split(";"):
            reason = clean_str(reason)
            if not reason:
                continue
            counts[reason] = counts.get(reason, 0) + 1

    if not counts:
        return ""

    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ";".join(f"{reason}:{count}" for reason, count in items[:max_reasons])


def build_variant_final_failed_reasons(
    variant_required_pass: bool,
    variant_property_filter_pass: bool,
    variant_final_filter_pass: bool,
    property_filter_enabled: bool,
    group: pd.DataFrame,
) -> str:
    if variant_final_filter_pass:
        return ""

    reasons: List[str] = []

    if not variant_required_pass:
        # Required interaction is the first hard gate. When no pose passes it,
        # later gates are not used to determine variant eligibility.
        reasons.append("required_interactions_fail")
        return ";".join(reasons)

    if property_filter_enabled and not variant_property_filter_pass:
        gate_reasons = summarize_filter_reasons(group)
        if gate_reasons:
            reasons.append(f"pose_gate_fail:{gate_reasons}")
        else:
            reasons.append("pose_gate_fail")

    return ";".join(reasons)


def rank_dataframe(df: pd.DataFrame, metrics: List[MetricSpec], prefix: str) -> pd.DataFrame:
    ranked = df.copy()
    total_weight = sum(m.weight for m in metrics)
    weighted = pd.Series(0.0, index=ranked.index)

    for m in metrics:
        values = pd.to_numeric(ranked[m.column], errors="coerce")
        ascending = m.direction == "lower"

        if values.notna().sum() == 0:
            ranks = pd.Series(float(len(ranked) + 1), index=ranked.index)
        else:
            ranks = values.rank(
                ascending=ascending,
                method="average",
                na_option="bottom",
            )
            ranks = ranks.fillna(float(len(ranked) + 1))

        rank_col = f"{prefix}_metric_rank_{m.key}"
        ranked[rank_col] = ranks
        weighted += ranks * m.weight

    ranked[f"{prefix}_weighted_mean_rank"] = weighted / total_weight
    return ranked


def sort_by_score(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    out = df.copy()

    out["_tie_docking_score"] = numeric_column_or_default(out, "docking_score", float("inf"))
    out["_tie_pose_rank"] = numeric_column_or_default(out, "pose_rank", float("inf"))

    out = out.sort_values(
        [score_col, "_tie_docking_score", "_tie_pose_rank", "pose_name"],
        ascending=[True, True, True, True],
    )

    return out.drop(columns=["_tie_docking_score", "_tie_pose_rank"], errors="ignore")


def load_pose_summary_df(summary_csv: Path) -> pd.DataFrame:
    rows = read_csv_rows(summary_csv)
    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(f"Summary CSV is empty: {summary_csv}")

    required = ["variant_name", "pose_name", "pose_file"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Summary CSV is not pose-level or is missing columns: " + ", ".join(missing)
        )

    df = df[df["variant_name"].astype(str).str.strip() != ""].copy()
    df = df[df["pose_name"].astype(str).str.strip() != ""].copy()

    if df.empty:
        raise ValueError("No pose rows were found in the summary CSV.")

    return df


def annotate_pose_funnel(
    df: pd.DataFrame,
    required_filter_enabled: bool,
    controlled_filter_enabled: bool,
) -> pd.DataFrame:
    """Annotate the exact pose funnel used before representative-pose selection."""
    out = df.copy()
    if required_filter_enabled:
        if "required_interactions_pass" not in out.columns:
            raise RuntimeError("required_interactions_pass is missing from pose rows.")
        required_mask = out["required_interactions_pass"].apply(truthy)
    else:
        required_mask = pd.Series(True, index=out.index)

    if controlled_filter_enabled:
        needed = {"controlled_interaction_status", "controlled_interaction_pass"}
        missing = sorted(needed - set(out.columns))
        if missing:
            raise RuntimeError(
                "controlled_interaction is active, but these pose columns are missing: "
                + ", ".join(missing)
                + ". Run controlled_interaction.py before selection."
            )
        evaluated = out["controlled_interaction_evaluated"].apply(truthy) if "controlled_interaction_evaluated" in out.columns else pd.Series(False, index=out.index)
        controlled_raw = out["controlled_interaction_pass"].apply(truthy)
        controlled_mask = required_mask & evaluated & controlled_raw
    else:
        controlled_mask = required_mask.copy()

    out["pose_eligible_after_required"] = required_mask.map(bool_str)
    # This field describes the active funnel, not merely whether a calculated
    # controlled interaction happened to be present while its gate was inactive.
    out["pose_eligible_after_controlled"] = controlled_mask.map(bool_str)
    out["pose_eligible_for_representative_selection"] = controlled_mask.map(bool_str)

    # Backward-compatible pose-filter columns now refer only to the optional
    # controlled-interaction pose filter. Docking score is variant-level below.
    out["pose_property_filter_used"] = bool_str(controlled_filter_enabled)
    if controlled_filter_enabled:
        out["pose_property_filter_pass"] = controlled_mask.map(bool_str)
        out["pose_property_filter_failed_reasons"] = [
            "" if ok else (
                "required_interactions_fail" if not req else "controlled_interaction_fail"
            )
            for ok, req in zip(controlled_mask.tolist(), required_mask.tolist())
        ]
    else:
        out["pose_property_filter_pass"] = "true"
        out["pose_property_filter_failed_reasons"] = ""
    return out


def _sort_pose_by_docking_score(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_final_ds_sort"] = numeric_column_or_default(out, "docking_score", float("inf"))
    out["_pose_rank_sort"] = numeric_column_or_default(out, "pose_rank", float("inf"))
    out = out.sort_values(
        ["_final_ds_sort", "_pose_rank_sort", "pose_name"],
        ascending=[True, True, True],
    )
    return out.drop(columns=["_final_ds_sort", "_pose_rank_sort"], errors="ignore")


def choose_best_pose_per_variant(
    df: pd.DataFrame,
    pose_metrics: List[MetricSpec],
    failed_variant_pose_policy: str,
    property_filter_enabled: bool,
    required_filter_enabled: bool,
    controlled_filter_enabled: bool = False,
    docking_score_min: Optional[float] = None,
) -> pd.DataFrame:
    """Choose one representative pose using the approved fixed funnel.

    The pose_metrics and failed_variant_pose_policy arguments are retained for
    CLI/backward compatibility but DO NOT choose the representative pose.

    Fixed semantic order:
        required interaction -> controlled interaction (if active)
        -> lowest docking score among survivors -> docking-score gate on that
           representative score only.
    """
    del pose_metrics, failed_variant_pose_policy
    best_rows: List[pd.Series] = []

    for variant_name, group in df.groupby("variant_name", dropna=False):
        if clean_str(variant_name) == "":
            continue
        group = group.copy()

        if required_filter_enabled:
            required_mask = group["required_interactions_pass"].apply(truthy)
        else:
            required_mask = pd.Series(True, index=group.index)
        variant_required_pass = bool(required_mask.any())

        if controlled_filter_enabled:
            controlled_mask = group["pose_eligible_for_representative_selection"].apply(truthy)
            variant_controlled_pass = bool(controlled_mask.any())
        else:
            controlled_mask = required_mask.copy()
            variant_controlled_pass = variant_required_pass

        survivor_mask = required_mask & controlled_mask
        survivor_pool = group[survivor_mask].copy()

        representative_exists = not survivor_pool.empty
        representative_score: Optional[float] = None
        representative_name = ""

        if representative_exists:
            candidate = _sort_pose_by_docking_score(survivor_pool)
            best = candidate.iloc[0].copy()
            representative_name = clean_str(best.get("pose_name", ""))
            representative_score = safe_float(best.get("docking_score", ""), None)
            policy = (
                "required_then_controlled_then_best_docking_score"
                if controlled_filter_enabled
                else "required_then_best_docking_score"
            )
        else:
            # Diagnostic row only. It is deliberately not called representative.
            diagnostic_pool = group[required_mask].copy() if variant_required_pass else group.copy()
            candidate = _sort_pose_by_docking_score(diagnostic_pool)
            best = candidate.iloc[0].copy()
            policy = (
                "dead_after_controlled_interaction_diagnostic_best_docking_score"
                if variant_required_pass and controlled_filter_enabled
                else "dead_after_required_interaction_diagnostic_best_docking_score"
            )

        if docking_score_min is None:
            docking_gate_pass = representative_exists
        else:
            docking_gate_pass = bool(
                representative_exists
                and representative_score is not None
                and representative_score <= float(docking_score_min)
            )

        optional_postdock_pass = True
        if controlled_filter_enabled:
            optional_postdock_pass = optional_postdock_pass and variant_controlled_pass
        if docking_score_min is not None:
            optional_postdock_pass = optional_postdock_pass and docking_gate_pass

        final_pass = bool(variant_required_pass and optional_postdock_pass and representative_exists)

        reasons: List[str] = []
        if not variant_required_pass:
            reasons.append("required_interactions_fail")
        elif controlled_filter_enabled and not variant_controlled_pass:
            reasons.append("controlled_interaction_fail")
        elif docking_score_min is not None and not docking_gate_pass:
            if representative_score is None:
                reasons.append("representative_docking_score_missing")
            else:
                reasons.append(f"docking_score_worse_than_min_{fmt_bound(docking_score_min)}")

        best["variant_required_pass"] = bool_str(variant_required_pass)
        best["variant_controlled_interaction_pass"] = bool_str(
            variant_controlled_pass if controlled_filter_enabled else True
        )
        best["variant_docking_score_gate_pass"] = bool_str(
            docking_gate_pass if docking_score_min is not None else True
        )
        best["variant_final_docking_score"] = (
            fmt_float(representative_score) if representative_exists and representative_score is not None else ""
        )
        best["variant_representative_pose_name"] = representative_name
        best["variant_best_pose_name"] = representative_name
        best["variant_property_filter_pass"] = bool_str(optional_postdock_pass)
        best["variant_property_filter_failed_reasons"] = ";".join(
            reason for reason in reasons if reason != "required_interactions_fail"
        )
        best["variant_final_filter_pass"] = bool_str(final_pass)
        best["variant_final_filter_failed_reasons"] = ";".join(reasons)
        best["variant_pose_selection_policy"] = policy
        best["variant_pose_selection_pool_size"] = str(len(survivor_pool))
        best["pose_selection_weighted_mean_rank"] = ""
        best_rows.append(best)

    if not best_rows:
        return pd.DataFrame()
    out = pd.DataFrame(best_rows)
    out["_parent_sort"] = numeric_column_or_default(out, "parent_index", 10**12)
    out["_variant_sort"] = numeric_column_or_default(out, "variant_index", 10**12)
    out = out.sort_values(
        ["_parent_sort", "_variant_sort", "variant_name"],
        ascending=[True, True, True],
    ).drop(columns=["_parent_sort", "_variant_sort"], errors="ignore")
    return out.reset_index(drop=True)


def annotate_no_eligible_variants(
    best_df: pd.DataFrame,
    required_filter_used: bool,
    property_filter_used: bool,
) -> pd.DataFrame:
    annotated_rows: List[dict] = []

    for _, row in best_df.iterrows():
        row_dict = row.to_dict()
        row_dict["variant_eligible_for_final_selection"] = "false"
        row_dict["variant_selected_topk"] = "false"
        row_dict["variant_selection_required_filter_used"] = bool_str(required_filter_used)
        row_dict["variant_selection_property_filter_used"] = bool_str(property_filter_used)
        row_dict["variant_selection_fallback_used"] = "false"
        row_dict["variant_global_rank"] = ""
        row_dict["variant_selection_weighted_mean_rank"] = ""
        annotated_rows.append(row_dict)

    return pd.DataFrame(annotated_rows)


def rank_and_select_variants(
    best_df: pd.DataFrame,
    variant_metrics: List[MetricSpec],
    allow_zero_selection: bool,
    required_filter_used: bool,
    property_filter_used: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    if best_df.empty:
        return best_df, best_df, {
            "required_filter_used": required_filter_used,
            "property_filter_used": property_filter_used,
            "fallback_used": False,
            "eligible_variant_count": 0,
            "selected_variant_count": 0,
        }

    if required_filter_used or property_filter_used:
        if "variant_final_filter_pass" not in best_df.columns:
            raise RuntimeError("variant_final_filter_pass is missing before final selection.")
        final_mask = best_df["variant_final_filter_pass"].apply(truthy)
        eligible = best_df[final_mask].copy()
    else:
        eligible = best_df.copy()

    n_eligible = len(eligible)

    if n_eligible == 0:
        annotated = annotate_no_eligible_variants(
            best_df=best_df,
            required_filter_used=required_filter_used,
            property_filter_used=property_filter_used,
        )
        selected = annotated.head(0).copy()

        if not allow_zero_selection:
            raise RuntimeError(
                "No eligible variants remain after hard selection filters. "
                "Eligible variants must pass required interactions and every enabled hard gate. "
                "Use --allow_zero_selection to allow an empty selected_best_poses.csv."
            )

        info = {
            "required_filter_used": required_filter_used,
            "property_filter_used": property_filter_used,
            "fallback_used": False,
            "eligible_variant_count": 0,
            "selected_variant_count": 0,
        }

        return annotated, selected, info

    ranked = rank_dataframe(eligible, variant_metrics, "variant_selection")
    ranked = sort_by_score(ranked, "variant_selection_weighted_mean_rank").reset_index(drop=True)
    ranked["variant_global_rank"] = [str(i) for i in range(1, len(ranked) + 1)]

    # Archive-training mode has no traditional top-percent pruning.
    # Every final-filter-pass eligible variant is selected for the per-round
    # selected_best_poses.csv and is available for archive_update.py.
    selected = ranked.copy()

    selected_names = set(selected["variant_name"].astype(str).tolist())
    rank_lookup = {
        clean_str(row["variant_name"]): row.to_dict()
        for _, row in ranked.iterrows()
    }

    annotated_rows: List[dict] = []

    for _, row in best_df.iterrows():
        row_dict = row.to_dict()
        variant_name = clean_str(row_dict.get("variant_name", ""))
        rank_row = rank_lookup.get(variant_name)

        row_dict["variant_eligible_for_final_selection"] = bool_str(rank_row is not None)
        row_dict["variant_selected_topk"] = bool_str(variant_name in selected_names)
        row_dict["variant_selection_required_filter_used"] = bool_str(required_filter_used)
        row_dict["variant_selection_property_filter_used"] = bool_str(property_filter_used)
        row_dict["variant_selection_fallback_used"] = "false"

        if rank_row is not None:
            row_dict["variant_global_rank"] = clean_str(rank_row.get("variant_global_rank", ""))
            row_dict["variant_selection_weighted_mean_rank"] = fmt_float(
                rank_row.get("variant_selection_weighted_mean_rank", None)
            )

            for key, value in rank_row.items():
                if str(key).startswith("variant_selection_metric_rank_"):
                    row_dict[key] = fmt_float(value)
        else:
            row_dict["variant_global_rank"] = ""
            row_dict["variant_selection_weighted_mean_rank"] = ""

        annotated_rows.append(row_dict)

    annotated = pd.DataFrame(annotated_rows)

    selected = selected.copy()
    selected["variant_selected_topk"] = "true"
    selected["variant_eligible_for_final_selection"] = "true"
    selected["variant_selection_required_filter_used"] = bool_str(required_filter_used)
    selected["variant_selection_property_filter_used"] = bool_str(property_filter_used)
    selected["variant_selection_fallback_used"] = "false"

    info = {
        "required_filter_used": required_filter_used,
        "property_filter_used": property_filter_used,
        "fallback_used": False,
        "eligible_variant_count": n_eligible,
        "selected_variant_count": len(selected),
    }

    return annotated, selected, info


def make_pose_filter_lookup(df: pd.DataFrame) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}

    for _, row in df.iterrows():
        row_dict = row.to_dict()
        pose_name = clean_str(row_dict.get("pose_name", ""))
        pose_file = clean_str(row_dict.get("pose_file", ""))

        if pose_name:
            lookup[pose_name] = row_dict

        if pose_file:
            lookup[pose_file] = row_dict
            lookup[Path(pose_file).name] = row_dict
            lookup[pose_name_from_path(pose_file)] = row_dict
            try:
                lookup[str(Path(pose_file).resolve())] = row_dict
            except Exception:
                pass

    return lookup


def update_master_summary_with_selection(
    summary_csv: Path,
    out_dir: Path,
    all_best_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    selection_info: dict,
    pose_filter_df: Optional[pd.DataFrame] = None,
) -> Tuple[int, Path]:
    backup = out_dir / "master_evaluation_before_selection.csv"
    shutil.copy2(summary_csv, backup)
    rows = read_csv_rows(summary_csv)
    best_lookup = {
        clean_str(row["variant_name"]): row for _, row in all_best_df.iterrows()
    }
    selected_names = set(selected_df["variant_name"].astype(str).tolist()) if not selected_df.empty else set()

    pose_filter_lookup: Dict[str, dict] = {}
    if pose_filter_df is not None and not pose_filter_df.empty:
        pose_filter_lookup = make_pose_filter_lookup(pose_filter_df)

    new_rows: List[dict] = []
    for row in rows:
        out = dict(row)
        variant_name = clean_str(row.get("variant_name", ""))
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))

        pose_filter_row = None
        if pose_name and pose_name in pose_filter_lookup:
            pose_filter_row = pose_filter_lookup[pose_name]
        elif pose_file:
            pose_filter_row = pose_filter_lookup.get(pose_file) or pose_filter_lookup.get(Path(pose_file).name) or pose_filter_lookup.get(pose_name_from_path(pose_file))
            if pose_filter_row is None:
                try:
                    pose_filter_row = pose_filter_lookup.get(str(Path(pose_file).resolve()))
                except Exception:
                    pass
        if pose_filter_row is not None:
            for field in [
                "pose_property_filter_used",
                "pose_property_filter_pass",
                "pose_property_filter_failed_reasons",
                "pose_eligible_after_required",
                "pose_eligible_after_controlled",
                "pose_eligible_for_representative_selection",
            ]:
                out[field] = clean_str(pose_filter_row.get(field, ""))

        best = best_lookup.get(variant_name)
        if best is not None:
            representative_pose = clean_str(best.get("variant_representative_pose_name", ""))
            out["pose_selected_for_variant"] = bool_str(bool(representative_pose) and pose_name == representative_pose)
            for field in [
                "variant_best_pose_name",
                "variant_representative_pose_name",
                "variant_required_pass",
                "variant_controlled_interaction_pass",
                "variant_docking_score_gate_pass",
                "variant_final_docking_score",
                "variant_property_filter_pass",
                "variant_property_filter_failed_reasons",
                "variant_final_filter_pass",
                "variant_final_filter_failed_reasons",
                "variant_pose_selection_policy",
                "variant_pose_selection_pool_size",
                "pose_selection_weighted_mean_rank",
                "variant_eligible_for_final_selection",
                "variant_global_rank",
                "variant_selection_weighted_mean_rank",
            ]:
                out[field] = clean_str(best.get(field, ""))
            out["variant_selected_topk"] = bool_str(variant_name in selected_names)
            out["variant_selection_required_filter_used"] = bool_str(bool(selection_info.get("required_filter_used", False)))
            out["variant_selection_property_filter_used"] = bool_str(bool(selection_info.get("property_filter_used", False)))
            out["variant_selection_fallback_used"] = bool_str(bool(selection_info.get("fallback_used", False)))

            if variant_name in selected_names and representative_pose and pose_name == representative_pose:
                out["selection_status"] = "selected_representative_pose"
            elif variant_name in selected_names:
                out["selection_status"] = "selected_variant_nonrepresentative_pose"
            elif out.get("variant_eligible_for_final_selection", "") != "true":
                if out.get("variant_required_pass", "") != "true":
                    out["selection_status"] = "not_eligible_required_interactions"
                elif out.get("variant_controlled_interaction_pass", "") != "true":
                    out["selection_status"] = "not_eligible_controlled_interaction"
                elif out.get("variant_docking_score_gate_pass", "") != "true":
                    out["selection_status"] = "not_eligible_docking_score"
                else:
                    out["selection_status"] = "not_eligible_postdocking_filter"
            elif representative_pose and pose_name == representative_pose:
                out["selection_status"] = "representative_pose_not_selected_topk"
            else:
                out["selection_status"] = "nonrepresentative_pose_not_selected"
        new_rows.append(out)

    atomic_write_csv(summary_csv, new_rows, build_fieldnames(new_rows))
    return len(new_rows), backup


def selected_file_manifest(
    selected_df: pd.DataFrame,
    shared_files_dir: Path,
    selected_dir: Path,
    copy_selected_files: bool,
) -> List[dict]:
    selected_dir.mkdir(parents=True, exist_ok=True)

    selected_files_dir = selected_dir / "files"
    if copy_selected_files:
        selected_files_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[dict] = []

    selected_rows = selected_df.to_dict(orient="records")

    for idx, row in enumerate(selected_rows, start=1):
        pose_name = clean_str(row.get("pose_name", f"selected_{idx:06d}"))
        variant_name = clean_str(row.get("variant_name", ""))

        source_pose, source_pose_column = selected_pose_path_from_row(row, shared_files_dir)

        dense_text = clean_str(row.get("dense_ifp_csv", ""))
        source_dense = resolve_path(dense_text, shared_files_dir) if dense_text else None

        copied_pose = ""
        copied_dense = ""

        pose_exists = source_pose.exists()
        dense_exists = bool(source_dense and source_dense.exists())

        pose_copy_status = "not_requested"
        dense_copy_status = "not_requested"

        if copy_selected_files:
            if pose_exists:
                dst_pose = selected_files_dir / source_pose.name
                shutil.copy2(source_pose, dst_pose)
                copied_pose = str(dst_pose)
                pose_copy_status = "copied"
            else:
                pose_copy_status = "missing"

            if source_dense is not None and dense_exists:
                dst_dense = selected_files_dir / source_dense.name
                shutil.copy2(source_dense, dst_dense)
                copied_dense = str(dst_dense)
                dense_copy_status = "copied"
            elif source_dense is not None:
                dense_copy_status = "missing"
            else:
                dense_copy_status = "not_provided"

        manifest.append(
            {
                "selected_rank": str(idx),
                "variant_name": variant_name,
                "pose_name": pose_name,
                "selected_pose_file": str(source_pose),
                "selected_pose_source_column": source_pose_column,
                "pose_exists": bool_str(pose_exists),
                "dense_ifp_csv": str(source_dense) if source_dense else "",
                "dense_ifp_exists": bool_str(dense_exists),
                "copied_pose_file": copied_pose,
                "pose_copy_status": pose_copy_status,
                "copied_dense_ifp_csv": copied_dense,
                "dense_copy_status": dense_copy_status,
            }
        )

    manifest_csv = selected_dir / "selected_files_manifest.csv"
    atomic_write_csv(
        manifest_csv,
        manifest,
        [
            "selected_rank",
            "variant_name",
            "pose_name",
            "selected_pose_file",
            "selected_pose_source_column",
            "pose_exists",
            "dense_ifp_csv",
            "dense_ifp_exists",
            "copied_pose_file",
            "pose_copy_status",
            "copied_dense_ifp_csv",
            "dense_copy_status",
        ],
    )

    return manifest


def should_cleanup_file(path: Path) -> Tuple[bool, str]:
    name = path.name

    if name.endswith("_prepared.sdf"):
        return True, "prepared_variant_sdf"

    if re.match(r"^\d+-\d+_pose_\d+\.sdfgz$", name):
        return True, "pose_sdfgz"

    if re.match(r"^\d+-\d+_pose_\d+\.sdf\.gz$", name):
        return True, "pose_sdf_gz"

    if re.match(r"^\d+-\d+_pose_\d+\.sdf$", name):
        return True, "pose_sdf"

    if re.match(r"^\d+-\d+_pose_\d+_ifp_dense\.csv$", name):
        return True, "dense_ifp_csv"

    if re.match(r"^\d+-\d+_pose_\d+_ifp\.csv$", name):
        return True, "sparse_ifp_csv"

    if re.match(r"^\d+-\d+_pose_\d+_diag\.csv$", name):
        return True, "ifp_diag_csv"

    return False, ""


def cleanup_shared_files(
    shared_files_dir: Path,
    selected_df: pd.DataFrame,
    cleanup_manifest_csv: Path,
    dry_run: bool,
) -> List[dict]:
    keep_paths = set()

    for _, row in selected_df.iterrows():
        pose_path, _source_col = selected_pose_path_from_row(row.to_dict(), shared_files_dir)
        if pose_path.exists():
            keep_paths.add(str(pose_path.resolve()))

        dense_text = clean_str(row.get("dense_ifp_csv", ""))
        if dense_text:
            dense_path = resolve_path(dense_text, shared_files_dir)
            if dense_path.exists():
                keep_paths.add(str(dense_path.resolve()))

    actions: List[dict] = []

    for path in sorted(shared_files_dir.iterdir()):
        if path.is_dir():
            if path.name in {".ifp_tmp", ".shape_tmp"}:
                action = "delete_dir" if not dry_run else "would_delete_dir"
                actions.append(
                    {
                        "path": str(path),
                        "action": action,
                        "reason": "temporary_directory",
                    }
                )
                if not dry_run:
                    shutil.rmtree(path, ignore_errors=True)
            continue

        if not path.is_file():
            continue

        cleanup, reason = should_cleanup_file(path)
        if not cleanup:
            continue

        resolved = str(path.resolve())

        if resolved in keep_paths:
            actions.append(
                {
                    "path": str(path),
                    "action": "keep",
                    "reason": "selected_best_pose_or_dense_ifp",
                }
            )
            continue

        action = "delete" if not dry_run else "would_delete"

        actions.append(
            {
                "path": str(path),
                "action": action,
                "reason": reason,
            }
        )

        if not dry_run:
            try:
                path.unlink()
            except Exception as e:
                actions[-1]["action"] = "delete_failed"
                actions[-1]["reason"] = f"{reason}; {e}"

    atomic_write_csv(
        cleanup_manifest_csv,
        actions,
        ["path", "action", "reason"],
    )

    return actions


def write_dataframe_csv(path: Path, df: pd.DataFrame) -> None:
    rows = df.fillna("").to_dict(orient="records")
    fieldnames = list(df.columns)
    atomic_write_csv(path, rows, fieldnames)


GATE_PASS_LOG_FIELDS = [
    "parent_index",
    "parent_name",
    "parent_smiles_noh",
    "molecule_index",
    "molecule_name",
    "variant_index",
    "variant_name",
    "prepared_name",
    "variant_file",
    "gate_order_index",
    "gate_batch",
    "gate_stage",
    "gate_name",
    "gate_column",
    "gate_status_column",
    "gate_status",
    "gate_value",
    "gate_min",
    "gate_max",
    "gate_required_value",
    "gate_evaluated",
    "gate_pass",
    "cumulative_pass",
    "pose_count",
    "passing_pose_count",
    "failed_reason",
]

GATE_PASS_SUMMARY_FIELDS = [
    "gate_order_index",
    "gate_batch",
    "gate_stage",
    "gate_name",
    "gate_min",
    "gate_max",
    "gate_required_value",
    "variant_count",
    "evaluated_count",
    "gate_pass_count",
    "gate_fail_count",
    "not_evaluated_count",
    "cumulative_pass_count",
    "cumulative_fail_count",
]


def gate_batch_lookup(gate_state: Mapping[str, object]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    schedule = gate_state.get("schedule", [])
    if isinstance(schedule, list):
        for item in schedule:
            if not isinstance(item, Mapping):
                continue
            batch = clean_str(item.get("batch", ""))
            gates = item.get("gates", [])
            if isinstance(gates, list):
                for gate in gates:
                    lookup[clean_str(gate)] = batch
    return lookup


def gate_log_metadata(row: Mapping[str, object]) -> dict:
    return {
        "parent_index": clean_str(row.get("parent_index", "")),
        "parent_name": clean_str(row.get("parent_name", "")),
        "parent_smiles_noh": clean_str(row.get("parent_smiles_noh", "")),
        "molecule_index": clean_str(row.get("molecule_index", "")),
        "molecule_name": clean_str(row.get("molecule_name", "")),
        "variant_index": clean_str(row.get("variant_index", "")),
        "variant_name": clean_str(row.get("variant_name", "")),
        "prepared_name": clean_str(row.get("prepared_name", "")),
        "variant_file": clean_str(row.get("variant_file", "")),
    }


def summarize_selection_gate_log(gate_rows: Sequence[Mapping[str, object]]) -> List[dict]:
    ordered_names: List[str] = []
    grouped: Dict[str, List[Mapping[str, object]]] = {}
    for row in gate_rows:
        name = clean_str(row.get("gate_name", ""))
        if not name:
            continue
        if name not in grouped:
            grouped[name] = []
            ordered_names.append(name)
        grouped[name].append(row)

    output: List[dict] = []
    for name in ordered_names:
        rows_for_gate = grouped[name]
        first = rows_for_gate[0]
        evaluated = [row for row in rows_for_gate if truthy(row.get("gate_evaluated", ""))]
        output.append({
            "gate_order_index": clean_str(first.get("gate_order_index", "")),
            "gate_batch": clean_str(first.get("gate_batch", "")),
            "gate_stage": clean_str(first.get("gate_stage", "")),
            "gate_name": name,
            "gate_min": clean_str(first.get("gate_min", "")),
            "gate_max": clean_str(first.get("gate_max", "")),
            "gate_required_value": clean_str(first.get("gate_required_value", "")),
            "variant_count": str(len(rows_for_gate)),
            "evaluated_count": str(len(evaluated)),
            "gate_pass_count": str(sum(1 for row in evaluated if truthy(row.get("gate_pass", "")))),
            "gate_fail_count": str(sum(1 for row in evaluated if not truthy(row.get("gate_pass", "")))),
            "not_evaluated_count": str(len(rows_for_gate) - len(evaluated)),
            "cumulative_pass_count": str(sum(1 for row in rows_for_gate if truthy(row.get("cumulative_pass", "")))),
            "cumulative_fail_count": str(sum(1 for row in rows_for_gate if not truthy(row.get("cumulative_pass", "")))),
        })
    return output


def write_consolidated_gate_logs(
    *,
    args,
    gate_state: Mapping[str, object],
    summary_csv: Path,
    selection_dir: Path,
    selected_df: pd.DataFrame,
) -> dict:
    """Write the actual semantic gate funnel in execution order.

    Post-docking order is fixed regardless of gate batch numbering:
        mandatory required interaction
        -> controlled interaction if active
        -> representative pose chosen by lowest docking score
        -> docking-score gate if active
        -> top-percent selection
    """
    master_rows = read_csv_rows(summary_csv)
    variant_meta: Dict[str, dict] = {}
    pose_rows_by_variant: Dict[str, List[dict]] = {}
    variant_order: List[str] = []
    for row in master_rows:
        variant_name = clean_str(row.get("variant_name", ""))
        if not variant_name:
            continue
        if variant_name not in variant_meta:
            variant_meta[variant_name] = dict(row)
            variant_order.append(variant_name)
        if clean_str(row.get("pose_name", "")):
            pose_rows_by_variant.setdefault(variant_name, []).append(dict(row))

    batch_by_gate = gate_batch_lookup(gate_state)
    active_predocking = list(gate_state.get("active_predocking_gate_names", []) or [])
    predocking_log_path = summary_csv.parent / "02b_pre_docking_filter" / "predocking_gate_pass_log.csv"
    predocking_rows = read_csv_rows_if_exists(predocking_log_path)
    consolidated: List[dict] = []
    cumulative_by_variant: Dict[str, bool] = {}

    for raw in predocking_rows:
        variant_name = clean_str(raw.get("variant_name", ""))
        gate_name = clean_str(raw.get("gate_name", ""))
        if not variant_name or gate_name not in active_predocking:
            continue
        row = {field: clean_str(raw.get(field, "")) for field in GATE_PASS_LOG_FIELDS}
        row["gate_batch"] = batch_by_gate.get(gate_name, "")
        row["pose_count"] = ""
        row["passing_pose_count"] = ""
        consolidated.append(row)
        cumulative_by_variant[variant_name] = truthy(row.get("cumulative_pass", ""))

    for variant_name in variant_order:
        if variant_name not in cumulative_by_variant:
            cumulative_by_variant[variant_name] = (
                truthy(variant_meta[variant_name].get("predocking_filter_pass", ""))
                if active_predocking else True
            )

    selected_names = set()
    selected_rank: Dict[str, str] = {}
    if not selected_df.empty and "variant_name" in selected_df.columns:
        for _, row in selected_df.iterrows():
            name = clean_str(row.get("variant_name", ""))
            if name:
                selected_names.add(name)
                selected_rank[name] = clean_str(row.get("variant_global_rank", ""))

    next_index = len(active_predocking) + 1
    required_enabled = clean_str(args.required_mode).lower() == "explicit"
    controlled_enabled = bool(gate_state.get("active_controlled_interaction", False))
    docking_threshold = gate_state.get("active_docking_score_min", None)

    if required_enabled:
        for variant_name in variant_order:
            meta = variant_meta[variant_name]
            previous = bool(cumulative_by_variant.get(variant_name, True))
            pose_rows = pose_rows_by_variant.get(variant_name, [])
            evaluated = previous
            pass_count = 0
            gate_pass: Optional[bool] = None
            status = "not_reached_predocking_failed"
            failed_reason = "predocking_gate_failed"
            if evaluated:
                values = [r for r in pose_rows if clean_str(r.get("required_interactions_pass", "")) != ""]
                pass_count = sum(1 for r in values if truthy(r.get("required_interactions_pass", "")))
                if not pose_rows:
                    gate_pass = False; status = "no_pose"; failed_reason = "no_docked_pose"
                elif not values:
                    gate_pass = False; status = "missing"; failed_reason = "required_interactions_result_missing"
                else:
                    gate_pass = pass_count > 0
                    status = "ok" if gate_pass else "fail"
                    failed_reason = "" if gate_pass else "required_interactions_fail"
            cumulative = previous and bool(gate_pass)
            cumulative_by_variant[variant_name] = cumulative
            consolidated.append({
                **gate_log_metadata(meta),
                "gate_order_index": str(next_index),
                "gate_batch": "mandatory",
                "gate_stage": "postdocking",
                "gate_name": "required_interaction",
                "gate_column": "required_interactions_pass",
                "gate_status_column": "docking_status",
                "gate_status": status,
                "gate_value": f"{pass_count}/{len(pose_rows)}" if evaluated else "",
                "gate_min": "", "gate_max": "", "gate_required_value": "true",
                "gate_evaluated": bool_str(evaluated),
                "gate_pass": bool_str(bool(gate_pass)) if evaluated and gate_pass is not None else "",
                "cumulative_pass": bool_str(cumulative),
                "pose_count": str(len(pose_rows)),
                "passing_pose_count": str(pass_count),
                "failed_reason": failed_reason,
            })
        next_index += 1

    if controlled_enabled:
        requested = normalize_controlled_interaction_list(getattr(args, "controlled_interaction", []))
        mode = clean_str(getattr(args, "controlled_interaction_mode", "all")).lower()
        for variant_name in variant_order:
            meta = variant_meta[variant_name]
            previous = bool(cumulative_by_variant.get(variant_name, True))
            pose_rows = pose_rows_by_variant.get(variant_name, [])
            evaluated_gate = previous
            pass_count = 0
            gate_pass: Optional[bool] = None
            status = "not_reached_required_failed"
            failed_reason = "required_interactions_fail"
            required_pose_rows = [r for r in pose_rows if truthy(r.get("required_interactions_pass", ""))]
            if evaluated_gate:
                evaluated_rows = [r for r in required_pose_rows if truthy(r.get("controlled_interaction_evaluated", ""))]
                pass_count = sum(1 for r in evaluated_rows if truthy(r.get("controlled_interaction_pass", "")))
                if not required_pose_rows:
                    gate_pass = False; status = "no_required_passing_pose"; failed_reason = "required_interactions_fail"
                elif len(evaluated_rows) < len(required_pose_rows):
                    gate_pass = False; status = "missing"; failed_reason = "controlled_interaction_result_missing"
                else:
                    gate_pass = pass_count > 0
                    status = "ok" if gate_pass else "fail"
                    failed_reason = "" if gate_pass else "controlled_interaction_fail"
            cumulative = previous and bool(gate_pass)
            cumulative_by_variant[variant_name] = cumulative
            consolidated.append({
                **gate_log_metadata(meta),
                "gate_order_index": str(next_index),
                "gate_batch": batch_by_gate.get("controlled_interaction", ""),
                "gate_stage": "postdocking",
                "gate_name": "controlled_interaction",
                "gate_column": "controlled_interaction_pass",
                "gate_status_column": "controlled_interaction_status",
                "gate_status": status,
                "gate_value": f"{pass_count}/{len(required_pose_rows)}" if evaluated_gate else "",
                "gate_min": "", "gate_max": "",
                "gate_required_value": f"{mode}:{';'.join(requested)}",
                "gate_evaluated": bool_str(evaluated_gate),
                "gate_pass": bool_str(bool(gate_pass)) if evaluated_gate and gate_pass is not None else "",
                "cumulative_pass": bool_str(cumulative),
                "pose_count": str(len(required_pose_rows)),
                "passing_pose_count": str(pass_count),
                "failed_reason": failed_reason,
            })
        next_index += 1

    if docking_threshold is not None:
        threshold = float(docking_threshold)
        for variant_name in variant_order:
            meta = variant_meta[variant_name]
            previous = bool(cumulative_by_variant.get(variant_name, True))
            pose_rows = pose_rows_by_variant.get(variant_name, [])
            evaluated = previous
            gate_pass: Optional[bool] = None
            score: Optional[float] = None
            status = "not_reached_previous_gate_failed"
            failed_reason = "previous_gate_failed"
            if evaluated:
                for row in pose_rows:
                    if clean_str(row.get("variant_final_docking_score", "")) != "":
                        score = safe_float(row.get("variant_final_docking_score", ""), None)
                        break
                if score is None:
                    gate_pass = False; status = "missing"; failed_reason = "representative_docking_score_missing"
                else:
                    gate_pass = score <= threshold
                    status = "ok" if gate_pass else "fail"
                    failed_reason = "" if gate_pass else f"docking_score_worse_than_min_{threshold:.15g}"
            cumulative = previous and bool(gate_pass)
            cumulative_by_variant[variant_name] = cumulative
            consolidated.append({
                **gate_log_metadata(meta),
                "gate_order_index": str(next_index),
                "gate_batch": batch_by_gate.get("docking_score", ""),
                "gate_stage": "postdocking_variant",
                "gate_name": "docking_score",
                "gate_column": "variant_final_docking_score",
                "gate_status_column": "selection_status",
                "gate_status": status,
                "gate_value": fmt_float(score) if score is not None else "",
                "gate_min": "", "gate_max": f"{threshold:.15g}", "gate_required_value": "",
                "gate_evaluated": bool_str(evaluated),
                "gate_pass": bool_str(bool(gate_pass)) if evaluated and gate_pass is not None else "",
                "cumulative_pass": bool_str(cumulative),
                "pose_count": "1" if score is not None else "0",
                "passing_pose_count": "1" if bool(gate_pass) else "0",
                "failed_reason": failed_reason,
            })
        next_index += 1

    for variant_name in variant_order:
        meta = variant_meta[variant_name]
        previous = bool(cumulative_by_variant.get(variant_name, True))
        evaluated = previous
        selected = variant_name in selected_names
        cumulative = previous and selected
        consolidated.append({
            **gate_log_metadata(meta),
            "gate_order_index": str(next_index),
            "gate_batch": "selection",
            "gate_stage": "selection",
            "gate_name": "final_selection",
            "gate_column": "variant_selected_topk",
            "gate_status_column": "selection_status",
            "gate_status": "selected" if selected else ("not_selected" if evaluated else "not_reached_previous_gate_failed"),
            "gate_value": selected_rank.get(variant_name, ""),
            "gate_min": "", "gate_max": "", "gate_required_value": "true",
            "gate_evaluated": bool_str(evaluated),
            "gate_pass": bool_str(selected) if evaluated else "",
            "cumulative_pass": bool_str(cumulative),
            "pose_count": str(len(pose_rows_by_variant.get(variant_name, []))),
            "passing_pose_count": "1" if selected else "0",
            "failed_reason": "" if selected else ("final_filter_not_selected" if evaluated else "previous_gate_failed"),
        })

    gate_log_csv = selection_dir / "gate_pass_log.csv"
    gate_summary_csv = selection_dir / "gate_pass_summary.csv"
    atomic_write_csv(gate_log_csv, consolidated, GATE_PASS_LOG_FIELDS)
    summary_rows = summarize_selection_gate_log(consolidated)
    atomic_write_csv(gate_summary_csv, summary_rows, GATE_PASS_SUMMARY_FIELDS)
    return {
        "gate_pass_log_csv": str(gate_log_csv),
        "gate_pass_summary_csv": str(gate_summary_csv),
        "gate_pass_log_rows": len(consolidated),
        "gate_pass_summary_rows": len(summary_rows),
        "predocking_gate_log_source": str(predocking_log_path),
        "postdocking_semantic_order": [
            "required_interaction",
            *(["controlled_interaction"] if controlled_enabled else []),
            "representative_pose_by_best_docking_score",
            *(["docking_score"] if docking_threshold is not None else []),
            "final_selection",
        ],
    }


def export_empty_selection_without_poses(
    args,
    command_log: List[dict],
    gate_state: dict,
    reason: str,
) -> dict:
    """Write a valid zero-selection result when docking produced no poses."""
    round_dir = args.round_dir.resolve()
    summary_csv = round_dir / "master_evaluation.csv"
    selection_dir = round_dir / "06_selection"
    selected_dir = round_dir / "selected"
    selection_dir.mkdir(parents=True, exist_ok=True)
    selected_dir.mkdir(parents=True, exist_ok=True)

    rows = read_csv_rows(summary_csv)
    backup = selection_dir / "master_evaluation_before_selection.csv"
    shutil.copy2(summary_csv, backup)

    annotated_rows: List[dict] = []
    for row in rows:
        out = dict(row)
        out["pose_selected_for_variant"] = "false"
        out["variant_eligible_for_final_selection"] = "false"
        out["variant_selected_topk"] = "false"
        out["variant_selection_required_filter_used"] = bool_str(
            args.required_mode == "explicit"
        )
        out["variant_selection_property_filter_used"] = bool_str(
            bool(gate_state.get("active_controlled_interaction", False))
            or gate_state["active_docking_score_min"] is not None
        )
        out["variant_selection_fallback_used"] = "false"
        out["variant_global_rank"] = ""
        out["variant_selection_weighted_mean_rank"] = ""

        if not truthy(out.get("eligible_for_docking", "")):
            out["selection_status"] = "not_eligible_predocking_filter"
        elif clean_str(out.get("docking_status", "")).lower() in {
            "fail",
            "failed",
            "error",
            "timeout",
        }:
            out["selection_status"] = "no_pose_docking_failed"
        else:
            out["selection_status"] = "no_docked_pose"
        annotated_rows.append(out)

    atomic_write_csv(summary_csv, annotated_rows, build_fieldnames(annotated_rows))

    empty_columns = build_fieldnames(annotated_rows)
    empty_df = pd.DataFrame(columns=empty_columns)
    all_best_csv = selection_dir / "all_variant_best_poses.csv"
    selected_best_csv = selected_dir / "selected_best_poses.csv"
    write_dataframe_csv(all_best_csv, empty_df)
    write_dataframe_csv(selected_best_csv, empty_df)
    manifest = selected_file_manifest(
        selected_df=empty_df,
        shared_files_dir=round_dir / "files",
        selected_dir=selected_dir,
        copy_selected_files=False,
    )

    gate_log_info = write_consolidated_gate_logs(
        args=args,
        gate_state=gate_state,
        summary_csv=summary_csv,
        selection_dir=selection_dir,
        selected_df=empty_df,
    )

    full_summary_copy = round_dir / "master_evaluation_full_scored.csv"
    shutil.copy2(summary_csv, full_summary_copy)

    predocking_summary = read_json_if_exists(
        round_dir / "02b_pre_docking_filter" / "predocking_filter_summary.json"
    )
    predocking_counts = predocking_summary.get("counts", {})
    total_variant_reference = safe_int(
        predocking_counts.get("ligprep_usable_variants", 0),
        0,
    )

    gate_order_schedule = gate_state["schedule"]
    if gate_order_schedule:
        target_count = parse_gate_order_target_count(
            mode=args.gate_order_target_mode,
            value=args.gate_order_target_value,
            total_variants=total_variant_reference,
        )
        dynamic_gate_info = expand_gate_schedule_summary(
            schedule=gate_order_schedule,
            active_batch=int(gate_state["active_batch"]),
            active_names=gate_state["active_names"],
            selected_variant_count=0,
            eligible_variant_count=0,
            target_mode=args.gate_order_target_mode,
            target_value=args.gate_order_target_value,
            target_count=target_count,
            total_variants=total_variant_reference,
            unused_enabled_names=gate_state["unused_enabled_names"],
            pose_gate_info={
                "enabled": bool(gate_state.get("active_controlled_interaction", False)) or gate_state["active_docking_score_min"] is not None,
                "pose_total": 0,
                "pose_pass_count": 0,
                "pose_fail_count": 0,
                "failure_reason_counts": {},
            },
        )
        dynamic_gate_info["active_predocking_gate_names"] = gate_state[
            "active_predocking_gate_names"
        ]
        dynamic_gate_info["active_postdocking_gate_names"] = gate_state[
            "active_postdocking_gate_names"
        ]
        dynamic_gate_info["predocking_filter_summary"] = predocking_summary
    else:
        dynamic_gate_info = {
            "enabled": False,
            "active_gate_names": gate_state["active_names"],
            "active_predocking_gate_names": gate_state[
                "active_predocking_gate_names"
            ],
            "active_postdocking_gate_names": gate_state[
                "active_postdocking_gate_names"
            ],
            "eligible_variant_count": 0,
            "selected_variant_count": 0,
            "advance_recommended_for_next_round": False,
        }

    selection_summary = {
        "status": "ok",
        "empty_selection": True,
        "empty_selection_reason": reason,
        "summary_csv": str(summary_csv),
        "summary_rows_written": len(annotated_rows),
        "selection_backup_before_selection": str(backup),
        "master_evaluation_full_scored": str(full_summary_copy),
        "selection_policy": "all_final_filter_pass_variants_for_archive_training",
        "allow_zero_selection": args.allow_zero_selection,
        "required_filter_enabled": args.required_mode == "explicit",
        "property_filter_enabled": (
            bool(gate_state.get("active_controlled_interaction", False))
            or gate_state["active_docking_score_min"] is not None
        ),
        "active_controlled_interaction": bool(gate_state.get("active_controlled_interaction", False)),
        "predocking_filter_enabled": bool(
            gate_state["active_predocking_gate_names"]
        ),
        "active_predocking_gate_names": gate_state[
            "active_predocking_gate_names"
        ],
        "active_postdocking_gate_names": gate_state[
            "active_postdocking_gate_names"
        ],
        "predocking_filter_summary": predocking_summary,
        "ligprep_variant_count": safe_int(
            predocking_counts.get("ligprep_usable_variants", 0), 0
        ),
        "predocking_pass_variant_count": safe_int(
            predocking_counts.get("predocking_pass_variants", 0), 0
        ),
        "predocking_fail_variant_count": safe_int(
            predocking_counts.get("predocking_fail_variants", 0), 0
        ),
        "total_variant_count": 0,
        "eligible_variant_count": 0,
        "selected_variant_count": 0,
        "all_variant_best_poses_csv": str(all_best_csv),
        "selected_best_poses_csv": str(selected_best_csv),
        "selected_files_manifest": str(selected_dir / "selected_files_manifest.csv"),
        "selected_file_manifest_rows": len(manifest),
        **gate_log_info,
        "copy_selected_files": False,
        "cleanup_nonselected": False,
        "cleanup_skipped_because_empty_selection": bool(args.cleanup_nonselected),
        "dynamic_gate_info": dynamic_gate_info,
    }
    summary_json = selection_dir / "selection_summary.json"
    atomic_write_json(summary_json, selection_summary)

    command_log.append(
        {
            "step": "score_select_export_cleanup",
            "returncode": 0,
            "selected_variant_count": 0,
            "eligible_variant_count": 0,
            "empty_selection": True,
            "empty_selection_reason": reason,
            **gate_log_info,
            "dynamic_gate_info": dynamic_gate_info,
        }
    )

    print("No docked poses were available; wrote an allowed empty selection.")
    print(f"Reason:                     {reason}")
    print(f"Selected best poses:        {selected_best_csv}")
    print(f"Gate pass log:              {gate_log_info['gate_pass_log_csv']}")
    print(f"Gate pass summary:          {gate_log_info['gate_pass_summary_csv']}")
    print(f"Selection summary JSON:     {summary_json}")
    return selection_summary


def score_select_and_export(args, command_log: List[dict]) -> dict:
    round_dir = args.round_dir.resolve()
    shared_files_dir = round_dir / "files"
    selected_dir = round_dir / "selected"
    summary_csv = round_dir / "master_evaluation.csv"
    selection_dir = round_dir / "06_selection"
    selection_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("=" * 90)
    print("[STEP] scoring and top-percent selection")
    print("=" * 90)

    pose_metrics = parse_metric_specs(args.pose_metrics)
    variant_metrics = parse_metric_specs(args.variant_metrics)
    gate_state = resolve_gate_execution_state(args)
    descriptor_filters_all = build_descriptor_filters(args)
    required_filter_enabled = args.required_mode == "explicit"

    raw_rows = read_csv_rows(summary_csv)
    raw_df = pd.DataFrame(raw_rows)
    pose_mask = (
        raw_df.get("variant_name", pd.Series(dtype=str)).astype(str).str.strip().ne("")
        & raw_df.get("pose_name", pd.Series(dtype=str)).astype(str).str.strip().ne("")
    ) if not raw_df.empty else pd.Series(dtype=bool)
    if raw_df.empty or not bool(pose_mask.any()):
        reason = (
            "No docked pose rows are available. The pre-docking filter may have "
            "rejected every LigPrep variant, or every submitted variant may have "
            "failed docking."
        )
        if not args.allow_zero_selection:
            raise RuntimeError(
                reason + " Use --allow_zero_selection to record a valid empty round."
            )
        return export_empty_selection_without_poses(
            args=args,
            command_log=command_log,
            gate_state=gate_state,
            reason=reason,
        )

    df = load_pose_summary_df(summary_csv)

    active_predocking_gate_names = gate_state["active_predocking_gate_names"]
    if active_predocking_gate_names:
        required_predocking_columns = {
            "predocking_filter_pass",
            "eligible_for_docking",
        }
        missing_predocking = sorted(
            column for column in required_predocking_columns if column not in df.columns
        )
        if missing_predocking:
            raise RuntimeError(
                "Active pre-docking gates were requested, but the docked pose rows "
                "do not contain: " + ", ".join(missing_predocking)
                + ". Run pre_docking_filter.py before docking."
            )
        unexpected = df[
            ~df["eligible_for_docking"].apply(truthy)
            | ~df["predocking_filter_pass"].apply(truthy)
        ]
        if not unexpected.empty:
            raise RuntimeError(
                "Docked pose rows include variants that failed the pre-docking filter. "
                "Use the updated docking.py, which submits only eligible_for_docking=true."
            )

    if "required_interactions_pass" not in df.columns:
        if args.required_mode == "explicit":
            raise RuntimeError(
                "required_interactions_pass is missing from master_evaluation.csv. "
                "Enable the docking.py required-interaction checker so every pose has "
                "required-interaction pass/fail before controlled interaction and selection."
            )
        df["required_interactions_pass"] = "false"

    gate_order_schedule = gate_state["schedule"]
    dynamic_gate_mode_enabled = gate_state["dynamic"]
    active_gate_batch = gate_state["active_batch"]
    active_gate_names = gate_state["active_names"]
    unused_enabled_names = gate_state["unused_enabled_names"]
    controlled_filter_enabled = bool(gate_state.get("active_controlled_interaction", False))
    docking_score_min = gate_state["active_docking_score_min"]
    property_filter_enabled = bool(controlled_filter_enabled or docking_score_min is not None)

    if controlled_filter_enabled:
        missing_controlled = sorted(
            {"controlled_interaction_status", "controlled_interaction_evaluated", "controlled_interaction_pass"}
            - set(df.columns)
        )
        if missing_controlled:
            raise RuntimeError(
                "controlled_interaction is active, but controlled-interaction analysis "
                "is missing from master_evaluation.csv: " + ", ".join(missing_controlled)
            )

    # Interaction validity defines the pose pool. Docking score does NOT filter
    # individual poses here; it first chooses the representative and is then
    # evaluated as a variant-level gate.
    df = annotate_pose_funnel(
        df=df,
        required_filter_enabled=required_filter_enabled,
        controlled_filter_enabled=controlled_filter_enabled,
    )

    validate_metrics_available(df, variant_metrics, "variant-selection")

    best_df = choose_best_pose_per_variant(
        df=df,
        pose_metrics=pose_metrics,
        failed_variant_pose_policy=args.failed_variant_pose_policy,
        property_filter_enabled=property_filter_enabled,
        required_filter_enabled=required_filter_enabled,
        controlled_filter_enabled=controlled_filter_enabled,
        docking_score_min=docking_score_min,
    )
    if best_df.empty:
        raise RuntimeError("No variant rows could be summarized after pose-funnel evaluation.")

    all_best_df, selected_df, selection_info = rank_and_select_variants(
        best_df=best_df,
        variant_metrics=variant_metrics,
        allow_zero_selection=args.allow_zero_selection,
        required_filter_used=required_filter_enabled,
        property_filter_used=property_filter_enabled,
    )

    required_pose_pass = int(df["pose_eligible_after_required"].apply(truthy).sum())
    controlled_pose_pass = int(df["pose_eligible_for_representative_selection"].apply(truthy).sum())
    representative_count = int(
        all_best_df.get("variant_representative_pose_name", pd.Series(dtype=str))
        .astype(str).str.strip().ne("").sum()
    )
    docking_gate_pass_count = int(
        all_best_df.get("variant_docking_score_gate_pass", pd.Series(dtype=str))
        .apply(truthy).sum()
    ) if docking_score_min is not None else representative_count
    pose_gate_info = {
        "enabled": property_filter_enabled,
        "semantic_order": [
            "required_interaction",
            *(["controlled_interaction"] if controlled_filter_enabled else []),
            "representative_pose_by_best_docking_score",
            *(["docking_score_gate_on_representative"] if docking_score_min is not None else []),
        ],
        "pose_total": int(len(df)),
        "required_interaction_pose_pass_count": required_pose_pass,
        "controlled_interaction_active": controlled_filter_enabled,
        "controlled_interaction_pose_pass_count": controlled_pose_pass,
        "representative_variant_count": representative_count,
        "docking_score_gate_active": docking_score_min is not None,
        "docking_score_threshold": docking_score_min,
        "docking_score_gate_variant_pass_count": docking_gate_pass_count,
        "eligible_variant_count": int(selection_info["eligible_variant_count"]),
        "pose_pass_count": controlled_pose_pass,
        "pose_fail_count": int(len(df) - controlled_pose_pass),
        "failure_reason_counts": {},
    }

    if dynamic_gate_mode_enabled:
        predocking_summary = read_json_if_exists(
            round_dir / "02b_pre_docking_filter" / "predocking_filter_summary.json"
        )
        predocking_counts = predocking_summary.get("counts", {})
        total_variant_reference = safe_int(
            predocking_counts.get("ligprep_usable_variants", 0),
            0,
        )
        if total_variant_reference < 1:
            total_variant_reference = int(
                raw_df.loc[
                    raw_df["variant_name"].astype(str).str.strip() != ""
                ].drop_duplicates("variant_name", keep="first").shape[0]
            )
        gate_order_target_count = parse_gate_order_target_count(
            mode=args.gate_order_target_mode,
            value=args.gate_order_target_value,
            total_variants=total_variant_reference,
        )
        gate_order_summary = expand_gate_schedule_summary(
            schedule=gate_order_schedule,
            active_batch=active_gate_batch,
            active_names=active_gate_names,
            selected_variant_count=int(selection_info["selected_variant_count"]),
            eligible_variant_count=int(selection_info["eligible_variant_count"]),
            target_mode=args.gate_order_target_mode,
            target_value=args.gate_order_target_value,
            target_count=gate_order_target_count,
            total_variants=total_variant_reference,
            unused_enabled_names=unused_enabled_names,
            pose_gate_info=pose_gate_info,
        )
        gate_order_summary["active_predocking_gate_names"] = gate_state[
            "active_predocking_gate_names"
        ]
        gate_order_summary["active_postdocking_gate_names"] = gate_state[
            "active_postdocking_gate_names"
        ]
        gate_order_summary["predocking_filter_summary"] = predocking_summary
    else:
        gate_order_summary = {
            "enabled": False,
            "scope": "static_within_each_round",
            "transition_timing": "none",
            "selection_count_used_for_transition": "",
            "comparison_rule": "",
            "maximum_batch_advances_per_round": 0,
            "target_mode": "",
            "target_value": None,
            "target_count": None,
            "total_variants_reference": int(len(best_df)),
            "requested_gate_order": [],
            "gate_batches": [],
            "active_gate_batch": None,
            "active_gate_names": list(active_gate_names),
            "active_predocking_gate_names": gate_state[
                "active_predocking_gate_names"
            ],
            "active_postdocking_gate_names": gate_state[
                "active_postdocking_gate_names"
            ],
            "new_gates_in_active_batch": [],
            "eligible_variant_count": int(selection_info["eligible_variant_count"]),
            "selected_variant_count": int(selection_info["selected_variant_count"]),
            "threshold_reached": False,
            "has_next_gate_batch": False,
            "next_gate_batch": None,
            "next_gate_names": [],
            "advance_recommended_for_next_round": False,
            "unused_enabled_gate_names": [],
            "gate_activation_order": [],
            "stage_reports": [],
        }

    selected_dir.mkdir(parents=True, exist_ok=True)

    all_best_csv = selection_dir / "all_variant_best_poses.csv"
    selected_best_csv = selected_dir / "selected_best_poses.csv"

    write_dataframe_csv(all_best_csv, all_best_df)
    write_dataframe_csv(selected_best_csv, selected_df)

    summary_rows_written, selection_backup = update_master_summary_with_selection(
        summary_csv=summary_csv,
        out_dir=selection_dir,
        all_best_df=all_best_df,
        selected_df=selected_df,
        selection_info=selection_info,
        pose_filter_df=df,
    )

    gate_log_info = write_consolidated_gate_logs(
        args=args,
        gate_state=gate_state,
        summary_csv=summary_csv,
        selection_dir=selection_dir,
        selected_df=selected_df,
    )

    full_summary_copy = round_dir / "master_evaluation_full_scored.csv"
    shutil.copy2(summary_csv, full_summary_copy)

    manifest = selected_file_manifest(
        selected_df=selected_df,
        shared_files_dir=shared_files_dir,
        selected_dir=selected_dir,
        copy_selected_files=args.copy_selected_files,
    )

    cleanup_manifest_csv = selection_dir / "cleanup_manifest.csv"
    cleanup_actions = []

    if args.cleanup_nonselected:
        full_before_cleanup = round_dir / "master_evaluation_full_before_cleanup.csv"
        shutil.copy2(summary_csv, full_before_cleanup)

        cleanup_actions = cleanup_shared_files(
            shared_files_dir=shared_files_dir,
            selected_df=selected_df,
            cleanup_manifest_csv=cleanup_manifest_csv,
            dry_run=args.dry_run_cleanup,
        )
    else:
        full_before_cleanup = ""

    predocking_summary = read_json_if_exists(
        round_dir / "02b_pre_docking_filter" / "predocking_filter_summary.json"
    )
    predocking_counts = predocking_summary.get("counts", {})

    selection_summary = {
        "status": "ok",
        "summary_csv": str(summary_csv),
        "summary_rows_written": summary_rows_written,
        "selection_backup_before_selection": str(selection_backup),
        "master_evaluation_full_scored": str(full_summary_copy),
        "master_evaluation_full_before_cleanup": str(full_before_cleanup),
        "pose_metrics": [
            {
                "user_name": m.user_name,
                "column": m.column,
                "direction": m.direction,
                "weight": m.weight,
                "key": m.key,
            }
            for m in pose_metrics
        ],
        "variant_metrics": [
            {
                "user_name": m.user_name,
                "column": m.column,
                "direction": m.direction,
                "weight": m.weight,
                "key": m.key,
            }
            for m in variant_metrics
        ],
        "failed_variant_pose_policy": args.failed_variant_pose_policy,
        "selection_policy": "all_final_filter_pass_variants_for_archive_training",
        "allow_zero_selection": args.allow_zero_selection,
        "required_filter_enabled": required_filter_enabled,
        "property_filter_enabled": property_filter_enabled,
        "predocking_filter_enabled": bool(
            gate_state["active_predocking_gate_names"]
        ),
        "active_predocking_gate_names": gate_state[
            "active_predocking_gate_names"
        ],
        "active_postdocking_gate_names": gate_state[
            "active_postdocking_gate_names"
        ],
        "predocking_filter_summary": predocking_summary,
        "ligprep_variant_count": safe_int(
            predocking_counts.get("ligprep_usable_variants", 0), 0
        ),
        "predocking_pass_variant_count": safe_int(
            predocking_counts.get("predocking_pass_variants", 0), 0
        ),
        "predocking_fail_variant_count": safe_int(
            predocking_counts.get("predocking_fail_variants", 0), 0
        ),
        "pose_gate_info": pose_gate_info,
        # Retained as a compatibility alias for older analysis notebooks.
        "descriptor_filter_info": pose_gate_info,
        "docking_score_min": args.docking_score_min,
        "ecfp4_similarity_min": args.ecfp4_similarity_min,
        "ecfp4_similarity_max": args.ecfp4_similarity_max,
        "require_boiled_egg_yolk": bool(args.require_boiled_egg_yolk),
        "require_no_structural_alerts": bool(args.require_no_structural_alerts),
        "active_docking_score_min": docking_score_min,
        "active_descriptor_filters": descriptor_filters_to_json(gate_state["active_descriptor_filters"]),
        "active_require_boiled_egg_yolk": bool(gate_state["active_require_boiled_egg_yolk"]),
        "controlled_interactions": list(args.controlled_interaction),
        "controlled_interaction_mode": args.controlled_interaction_mode,
        "active_controlled_interaction": controlled_filter_enabled,
        "representative_pose_policy": "lowest_docking_score_after_required_and_active_controlled_interaction",
        "docking_score_gate_scope": "variant_representative_pose_only",
        "active_require_no_structural_alerts": bool(
            gate_state["active_require_no_structural_alerts"]
        ),
        "active_require_chembl_ring_system": bool(
            gate_state["active_require_chembl_ring_system"]
        ),
        "active_require_chembl_lacan": bool(
            gate_state["active_require_chembl_lacan"]
        ),
        "active_require_chembl_ring_lacan": bool(
            gate_state["active_require_chembl_ring_lacan"]
        ),
        "total_variant_count": int(len(all_best_df)),
        "eligible_variant_count": int(selection_info["eligible_variant_count"]),
        "selected_variant_count": int(selection_info["selected_variant_count"]),
        "variant_required_filter_used": bool(selection_info["required_filter_used"]),
        "variant_property_filter_used": bool(selection_info["property_filter_used"]),
        "variant_selection_fallback_used": bool(selection_info["fallback_used"]),
        "all_variant_best_poses_csv": str(all_best_csv),
        "selected_best_poses_csv": str(selected_best_csv),
        "selected_files_manifest": str(selected_dir / "selected_files_manifest.csv"),
        "selected_file_manifest_rows": len(manifest),
        **gate_log_info,
        "copy_selected_files": args.copy_selected_files,
        "cleanup_nonselected": args.cleanup_nonselected,
        "dry_run_cleanup": args.dry_run_cleanup,
        "cleanup_manifest_csv": str(cleanup_manifest_csv) if args.cleanup_nonselected else "",
        "cleanup_actions_count": len(cleanup_actions),
        "cleanup_keeps_selected_sdf_over_sdfgz_when_shape_pose_file_exists": True,
        "dynamic_gate_info": gate_order_summary,
    }

    selection_summary_json = selection_dir / "selection_summary.json"
    atomic_write_json(selection_summary_json, selection_summary)

    print(f"All variant best poses:       {all_best_csv}")
    print(f"Selected best poses:          {selected_best_csv}")
    print(f"Selected file manifest:       {selected_dir / 'selected_files_manifest.csv'}")
    print(f"Gate pass log:                {gate_log_info['gate_pass_log_csv']}")
    print(f"Gate pass summary:            {gate_log_info['gate_pass_summary_csv']}")
    print(f"Updated master summary:       {summary_csv}")
    print(f"Full scored summary copy:     {full_summary_copy}")
    print(f"Selection summary JSON:       {selection_summary_json}")
    print(f"Post-docking hard gates:      {property_filter_enabled}")
    print("Active pre-docking gates:     " + (", ".join(gate_state["active_predocking_gate_names"]) or "(none)"))
    if gate_order_schedule:
        print("Gate order schedule:")
        for stage in gate_order_schedule:
            marker = " [ACTIVE THROUGH HERE]" if int(stage["batch"]) == int(active_gate_batch) else ""
            print(f"  batch {stage['batch']}: {', '.join(stage['gates'])}{marker}")
        print(f"Active gate batch:           {active_gate_batch}")
        print("Active cumulative gates:     " + ", ".join(active_gate_names))
        print(
            f"Gate-order target:           {args.gate_order_target_mode}="
            f"{fmt_bound(args.gate_order_target_value)} "
            f"(resolved count {gate_order_summary['target_count']})"
        )
        print(
            "Threshold reached this round: "
            f"{gate_order_summary['threshold_reached']} "
            f"({gate_order_summary['selected_variant_count']} >= "
            f"{gate_order_summary['target_count']})"
        )
        if gate_order_summary["advance_recommended_for_next_round"]:
            print(
                "Next-round gate advance:     batch "
                f"{gate_order_summary['next_gate_batch']} -> "
                + ", ".join(gate_order_summary["next_gate_names"])
            )
        elif not gate_order_summary["has_next_gate_batch"]:
            print("Next-round gate advance:     final batch already active")
        else:
            print("Next-round gate advance:     remain on current batch")
        if gate_order_summary["unused_enabled_gate_names"]:
            print(
                "Unused enabled gates:        "
                + ", ".join(gate_order_summary["unused_enabled_gate_names"])
            )
    if property_filter_enabled:
        print(
            "Post-docking pose funnel:     "
            f"{pose_gate_info['controlled_interaction_pose_pass_count']} / {pose_gate_info['pose_total']} poses reach representative selection"
        )
        if controlled_filter_enabled:
            print("Active controlled gate:      " + "; ".join(args.controlled_interaction))
        if docking_score_min is not None:
            print(
                "Active docking score gate:   "
                f"docking_score <= {fmt_bound(docking_score_min)}"
            )
    print(f"Eligible variants:            {selection_info['eligible_variant_count']}")
    print(f"Selected variants:            {selection_info['selected_variant_count']}")

    if args.cleanup_nonselected:
        print(f"Cleanup manifest:             {cleanup_manifest_csv}")
        print(f"Cleaned files folder:         {shared_files_dir}")

    command_log.append(
        {
            "step": "score_select_export_cleanup",
            "returncode": 0,
            "selected_variant_count": int(selection_info["selected_variant_count"]),
            "eligible_variant_count": int(selection_info["eligible_variant_count"]),
            "property_filter_enabled": bool(property_filter_enabled),
            **gate_log_info,
            "pose_gate_info": pose_gate_info,
            "dynamic_gate_info": gate_order_summary,
        }
    )

    return selection_summary

def build_tool_paths(tools_dir: Path) -> Dict[str, Path]:
    return {
        "sampling": tools_dir / "sampling.py",
        "parallel_sampling": tools_dir / "parallel_sampling.py",
        "ligprep": tools_dir / "ligprep.py",
        "variant_properties": tools_dir / "variant_properties.py",
        "predocking": tools_dir / "pre_docking_filter.py",
        "docking": tools_dir / "docking.py",
        "controlled": tools_dir / "controlled_interaction.py",
        "controlled_worker": tools_dir / "controlled_interaction_worker.py",
        "shape": tools_dir / "shape_similarity.py",
    }


def validate_tool_paths(
    tool_paths: Dict[str, Path],
    skip_controlled: bool,
    skip_shape: bool,
    skip_parallel_sampling: bool = True,
) -> None:
    for name, path in tool_paths.items():
        if name == "parallel_sampling" and skip_parallel_sampling:
            continue
        if name in {"controlled", "controlled_worker"} and skip_controlled:
            continue
        if name == "shape" and skip_shape:
            continue
        if name == "variant_properties":
            # Imported by pre_docking_filter.py; still require it explicitly.
            pass
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} tool: {path}")


def print_skip(stage_label: str, start_stage: str) -> None:
    print()
    print("=" * 90)
    print(f"[SKIP] {stage_label}")
    print("=" * 90)
    print(f"Skipping because resolved resume stage is: {start_stage}")


def run_five_tools(args, command_log: List[dict]) -> None:
    """Run sampling, LigPrep, filtering, docking, optional controlled interaction, and optional shape."""
    round_dir = args.round_dir.resolve()
    tools_dir = args.tools_dir.resolve()
    tool_paths = build_tool_paths(tools_dir)
    validate_tool_paths(
        tool_paths,
        skip_controlled=not bool(args.controlled_interaction),
        skip_shape=bool(args.no_shape_similarity),
        skip_parallel_sampling=not bool(args.parallel_sampling),
    )

    summary_csv = round_dir / "master_evaluation.csv"
    files_dir = round_dir / "files"

    sampling_dir = round_dir / "01_sampling"
    ligprep_dir = round_dir / "02_ligprep"
    predocking_dir = round_dir / "02b_pre_docking_filter"
    docking_dir = round_dir / "03_docking"
    controlled_dir = round_dir / "04_controlled_interaction"
    shape_dir = round_dir / "05_shape"

    candidates_sdf = sampling_dir / "candidates.sdf"
    start_stage = normalize_resume_stage(
        getattr(args, "resolved_resume_from", "sampling")
    )
    gate_state = resolve_gate_execution_state(args)

    print()
    print("=" * 90)
    print("[ROUND EXECUTION PLAN]")
    print("=" * 90)
    print(f"Resume mode:              {args.resume}")
    print(f"Requested resume_from:    {args.resume_from}")
    print(f"Resolved start stage:     {start_stage}")
    print(
        "Controlled interaction:   "
        + ("configured/calculated" if args.controlled_interaction else "not configured")
    )
    print(
        "Shape similarity:         "
        + ("skipped" if args.no_shape_similarity else "enabled")
    )
    print(
        "Active pre-docking gates: "
        + (", ".join(gate_state["active_predocking_gate_names"]) or "(none)")
    )
    print(
        "Active post-docking gates: "
        + (", ".join(gate_state["active_postdocking_gate_names"]) or "(none)")
    )

    command_log.append(
        {
            "step": "resume_plan",
            "resume": bool(args.resume),
            "requested_resume_from": args.resume_from,
            "resolved_resume_from": start_stage,
            "controlled_interactions": list(args.controlled_interaction),
            "controlled_interaction_mode": args.controlled_interaction_mode,
            "no_shape_similarity": bool(args.no_shape_similarity),
            "active_predocking_gate_names": gate_state[
                "active_predocking_gate_names"
            ],
            "active_postdocking_gate_names": gate_state[
                "active_postdocking_gate_names"
            ],
        }
    )

    if should_run_stage(start_stage, "sampling"):
        if args.parallel_sampling:
            cmd = [
                sys.executable,
                str(tool_paths["parallel_sampling"]),
                "--sampling_script", str(tool_paths["sampling"]),
                "--gpus", str(args.sampling_gpus),
                "--repo_dir", str(args.repo_dir),
                "--checkpoint", str(args.checkpoint),
                "--pdbfile", str(args.pdbfile),
                "--outdir", str(sampling_dir),
                "--summary_csv", str(summary_csv),
                "--target_unique", str(args.target_unique),
                "--batch_n", str(args.batch_n),
                "--max_batches", str(args.max_batches),
                "--num_cpu_threads", str(args.num_cpu_threads),
                "--initial_oversample_factor", str(args.parallel_initial_oversample_factor),
                "--fill_oversample_factor", str(args.parallel_fill_oversample_factor),
                "--max_fill_rounds", str(args.parallel_max_fill_rounds),
            ]
            add_if(cmd, "--per_gpu_target", args.parallel_per_gpu_target)
            add_if(cmd, "--initial_targets", args.parallel_initial_targets)
            add_if(cmd, "--fill_gpu", args.parallel_fill_gpu)
            add_if(cmd, "--min_fill_target", args.parallel_min_fill_target)
        else:
            cmd = [
                sys.executable,
                str(tool_paths["sampling"]),
                "--repo_dir", str(args.repo_dir),
                "--checkpoint", str(args.checkpoint),
                "--pdbfile", str(args.pdbfile),
                "--outdir", str(sampling_dir),
                "--summary_csv", str(summary_csv),
                "--target_unique", str(args.target_unique),
                "--batch_n", str(args.batch_n),
                "--max_batches", str(args.max_batches),
                "--num_cpu_threads", str(args.num_cpu_threads),
                "--ecfp4_nbits", str(args.ecfp4_nbits),
            ]

        if args.ref_ligand:
            cmd.extend(["--ref_ligand", str(args.ref_ligand)])
        else:
            cmd.append("--resi_list")
            cmd.extend([str(x) for x in args.resi_list])

        add_if(cmd, "--num_nodes_lig", args.num_nodes_lig)
        add_if(cmd, "--resamplings", args.resamplings)
        add_if(cmd, "--jump_length", args.jump_length)
        add_if(cmd, "--timesteps", args.timesteps)
        add_if(cmd, "--seed", args.seed)
        add_if(cmd, "--ecfp4_ref_sdf", args.ecfp4_ref_sdf)
        if args.parallel_sampling:
            add_if(cmd, "--ecfp4_nbits", args.ecfp4_nbits)
        add_bool(cmd, "--sanitize_generation", args.sanitize_generation)
        add_bool(cmd, "--relax_generation", args.relax_generation)
        add_bool(cmd, "--all_frags", args.all_frags)
        add_bool(cmd, "--no_ecfp4_similarity", args.no_ecfp4_similarity)
        add_bool(cmd, "--keep_raw_batches", args.keep_raw_batches)
        add_bool(cmd, "--overwrite", args.overwrite_round_outputs)

        validate_forwarded_cli_flags(
            caller_label=(
                "AL_scoring.py -> parallel_sampling.py"
                if args.parallel_sampling
                else "AL_scoring.py -> sampling.py"
            ),
            callee_script=(
                tool_paths["parallel_sampling"]
                if args.parallel_sampling
                else tool_paths["sampling"]
            ),
            command=cmd,
        )
        run_sampling_command(
            step_name=("1/6 parallel sampling" if args.parallel_sampling else "1/6 sampling"),
            cmd=cmd,
            command_log=command_log,
            summary_csv=summary_csv,
            candidates_sdf=candidates_sdf,
            target_unique=args.target_unique,
            allow_partial_sampling=args.allow_partial_sampling,
            partial_min_unique=args.partial_min_unique,
        )
    else:
        print_skip("1/6 sampling", start_stage)

    if should_run_stage(start_stage, "ligprep"):
        cmd = [
            sys.executable,
            str(tool_paths["ligprep"]),
            "--input_sdf", str(candidates_sdf),
            "--summary_csv", str(summary_csv),
            "--out_dir", str(ligprep_dir),
            "--shared_files_dir", str(files_dir),
            "--n_workers", str(args.workers),
            "--num_cpu_threads", str(args.num_cpu_threads),
            "--pH", str(args.ligprep_pH),
            "--pHt", str(args.ligprep_pHt),
            "--bff", str(args.ligprep_bff),
            "--max_stereo", str(args.ligprep_max_stereo),
            "--chunksize", str(args.ligprep_chunksize),
        ]
        cmd.append("--no_queue" if args.ligprep_no_queue else "--queue")
        add_if(cmd, "--timeout", args.ligprep_timeout)
        add_if(cmd, "--max_retries", args.ligprep_max_retries)
        add_if(cmd, "--backoff_s", args.ligprep_backoff_s)
        add_if(cmd, "--extra_ligprep_args", args.extra_ligprep_args)
        add_bool(
            cmd,
            "--keep_failed_parents_in_summary",
            args.keep_failed_parents_in_summary,
        )
        add_bool(cmd, "--keep_temp_inputs", args.keep_ligprep_temp_inputs)
        add_bool(cmd, "--keep_raw_prepared", args.keep_ligprep_raw_prepared)
        validate_forwarded_cli_flags(
            caller_label="AL_scoring.py -> ligprep.py",
            callee_script=tool_paths["ligprep"],
            command=cmd,
        )
        run_command("2/6 LigPrep", cmd, command_log)
    else:
        print_skip("2/6 LigPrep", start_stage)

    if should_run_stage(start_stage, "predocking"):
        predocking_ref_sdf = (
            args.ecfp4_ref_sdf
            if args.ecfp4_ref_sdf is not None
            else (
                args.shape_ref_sdf
                if args.shape_ref_sdf is not None
                else args.reference_pose
            )
        )
        cmd = [
            sys.executable,
            str(tool_paths["predocking"]),
            "--summary_csv", str(summary_csv),
            "--out_dir", str(predocking_dir),
            "--ref_sdf", str(predocking_ref_sdf),
            "--n_workers", str(args.workers),
        ]

        active_predocking_names = gate_state["active_predocking_gate_names"]
        if active_predocking_names:
            cmd.extend(["--active_gates", ",".join(active_predocking_names)])

        argument_map = {
            "mw": ("--mw_min", args.mw_min, "--mw_max", args.mw_max),
            "clogp": (
                "--clogp_min", args.clogp_min,
                "--clogp_max", args.clogp_max,
            ),
            "tpsa": ("--tpsa_min", args.tpsa_min, "--tpsa_max", args.tpsa_max),
            "hbd": ("--hbd_min", args.hbd_min, "--hbd_max", args.hbd_max),
            "heavy_atom_count": (
                "--heavy_atom_count_min", args.heavy_atom_count_min,
                "--heavy_atom_count_max", args.heavy_atom_count_max,
            ),
            "stereocenter_count": (
                "--stereocenter_count_min", args.stereocenter_count_min,
                "--stereocenter_count_max", args.stereocenter_count_max,
            ),
            "formal_charge": (
                "--formal_charge_min", args.formal_charge_min,
                "--formal_charge_max", args.formal_charge_max,
            ),
            "cation_count": (
                "--cation_count_min", args.cation_count_min,
                "--cation_count_max", args.cation_count_max,
            ),
            "rotatable_bonds": (
                "--rotatable_bonds_min", args.rotatable_bonds_min,
                "--rotatable_bonds_max", args.rotatable_bonds_max,
            ),
            "consecutive_rotatable_bonds": (
                "--consecutive_rotatable_bonds_min",
                args.consecutive_rotatable_bonds_min,
                "--consecutive_rotatable_bonds_max",
                args.consecutive_rotatable_bonds_max,
            ),
            "qed": ("--qed_min", args.qed_min, "--qed_max", args.qed_max),
            "sa_score": (
                "--sa_score_min", args.sa_score_min,
                "--sa_score_max", args.sa_score_max,
            ),
            "ecfp4_similarity": (
                "--ecfp4_similarity_min", args.ecfp4_similarity_min,
                "--ecfp4_similarity_max", args.ecfp4_similarity_max,
            ),
        }
        for gate_name in active_predocking_names:
            values = argument_map.get(gate_name)
            if values is None:
                continue
            min_flag, min_value, max_flag, max_value = values
            add_if(cmd, min_flag, min_value)
            add_if(cmd, max_flag, max_value)

        validate_forwarded_cli_flags(
            caller_label="AL_scoring.py -> pre_docking_filter.py",
            callee_script=tool_paths["predocking"],
            command=cmd,
        )
        run_command("3/6 pre-docking properties and filter", cmd, command_log)
        validate_all_predocking_properties_calculated(
            summary_csv=summary_csv,
            expected_variant_count=count_ligprep_ready_variants(
                summary_csv,
                files_dir,
            ),
        )
    else:
        print_skip("3/6 pre-docking properties and filter", start_stage)

    if should_run_stage(start_stage, "docking"):
        cmd = [
            sys.executable,
            str(tool_paths["docking"]),
            "--shared_files_dir", str(files_dir),
            "--summary_csv", str(summary_csv),
            "--grid_zip", str(args.grid_zip),
            "--out_dir", str(docking_dir),
            "--target_prefix", args.target_prefix,
            "--max_poses", str(args.max_poses),
            "--n_workers", str(args.workers),
            "--num_cpu_threads", str(args.num_cpu_threads),
            "--dock_timeout", str(args.dock_timeout),
            "--progress_write_every", str(args.docking_progress_write_every),
        ]
        add_if(cmd, "--precision", args.glide_precision)
        add_if(cmd, "--lig_vscale", args.glide_lig_vscale)
        add_if(cmd, "--lig_ccut", args.glide_lig_ccut)
        add_if(cmd, "--postdock_npose", args.glide_postdock_npose)
        add_if(cmd, "--glide_constraint_label", args.glide_constraint_label)
        add_if(cmd, "--glide_docking_mode", args.glide_docking_mode)
        for item in args.glide_keyword:
            cmd.extend(["--glide_keyword", item])
        if args.resume:
            cmd.append("--resume")
        add_bool(cmd, "--rerun_failed", args.rerun_failed_docking)
        add_bool(cmd, "--skip_existing", args.skip_existing_docking)
        add_bool(cmd, "--keep_combined", args.keep_glide_combined)
        add_bool(cmd, "--keep_glide_jobs", args.keep_glide_jobs)
        add_bool(cmd, "--delete_failed_glide_jobs", args.delete_failed_glide_jobs)
        if args.keep_failed_variants_in_summary or args.resume:
            cmd.append("--keep_failed_variants_in_summary")

        if args.check_required_saltbridge:
            cmd.append("--check_required_saltbridge")
            cmd.extend(["--required_receptor_pdb", str(args.required_receptor_pdb)])
            cmd.extend(["--required_resnum", str(args.required_resnum)])
            cmd.extend(["--required_resname", str(args.required_resname)])
            add_if(cmd, "--required_chain", args.required_chain)
            add_if(cmd, "--required_icode", args.required_icode)
            if args.required_target_atom_names:
                cmd.append("--required_target_atom_names")
                cmd.extend([str(x) for x in args.required_target_atom_names])
            add_if(cmd, "--required_interaction_name", args.required_interaction_name)
            add_if(cmd, "--required_contact_dist_max", args.required_contact_dist_max)
            add_if(
                cmd,
                "--required_hbond_h_acceptor_dist_max",
                args.required_hbond_h_acceptor_dist_max,
            )
            add_if(
                cmd,
                "--required_hbond_donor_acceptor_dist_max",
                args.required_hbond_donor_acceptor_dist_max,
            )
            add_if(cmd, "--required_hbond_angle_min", args.required_hbond_angle_min)
            add_if(cmd, "--required_pass_mode", args.required_pass_mode)
            add_bool(cmd, "--required_infer_protonated_n", args.required_infer_protonated_n)
            add_if(
                cmd,
                "--compat_interaction_similarity",
                args.required_compat_interaction_similarity,
            )
        validate_forwarded_cli_flags(
            caller_label="AL_scoring.py -> docking.py",
            callee_script=tool_paths["docking"],
            command=cmd,
        )
        run_command("4/6 docking", cmd, command_log)
    else:
        print_skip("4/6 docking", start_stage)

    pose_row_count, _ = count_pose_rows_with_existing_files(summary_csv, files_dir)
    no_pose_rows = pose_row_count == 0

    if (
        args.controlled_interaction
        and should_run_stage(start_stage, "controlled")
        and not no_pose_rows
    ):
        cmd = [
            sys.executable,
            str(tool_paths["controlled"]),
            "--shared_files_dir", str(files_dir),
            "--summary_csv", str(summary_csv),
            "--out_dir", str(controlled_dir),
            "--receptor_pdb", str(args.receptor_pdb),
            "--worker", str(tool_paths["controlled_worker"]),
            "--controlled_interaction_mode", args.controlled_interaction_mode,
            "--workers", str(args.workers),
            "--num_cpu_threads", str(args.num_cpu_threads),
            "--pose_timeout", str(args.controlled_interaction_pose_timeout),
            "--progress_write_every", str(args.controlled_interaction_progress_write_every),
            "--max_pending_futures", str(args.controlled_interaction_max_pending_futures),
        ]
        for spec in args.controlled_interaction:
            cmd.extend(["--controlled_interaction", spec])
        add_if(cmd, "--schrodinger_run", args.schrodinger_run)
        add_bool(cmd, "--keep_temp_on_error", args.keep_controlled_interaction_temp_on_error)
        for attr, flag in [
            ("controlled_hb_max_dist", "--hb_max_dist"),
            ("controlled_hb_min_donor_angle", "--hb_min_donor_angle"),
            ("controlled_hb_min_acceptor_angle", "--hb_min_acceptor_angle"),
            ("controlled_hb_max_acceptor_angle", "--hb_max_acceptor_angle"),
            ("controlled_pipi_ftf_max_dist", "--pipi_ftf_max_dist"),
            ("controlled_pipi_ftf_max_angle", "--pipi_ftf_max_angle"),
            ("controlled_pipi_etf_max_dist", "--pipi_etf_max_dist"),
            ("controlled_pipi_etf_min_angle", "--pipi_etf_min_angle"),
            ("controlled_picat_max_dist", "--picat_max_dist"),
            ("controlled_picat_max_angle", "--picat_max_angle"),
            ("controlled_saltbridge_cutoff", "--saltbridge_cutoff"),
        ]:
            add_if(cmd, flag, getattr(args, attr))
        validate_forwarded_cli_flags(
            caller_label="AL_scoring.py -> controlled_interaction.py",
            callee_script=tool_paths["controlled"],
            command=cmd,
        )
        run_command("5/6 controlled interaction", cmd, command_log)
    else:
        print()
        print("=" * 90)
        print("[SKIP] 5/6 controlled interaction")
        print("=" * 90)
        if no_pose_rows:
            print("Skipping because docking produced no pose rows.")
        elif not args.controlled_interaction:
            print("Skipping because no --controlled_interaction was configured.")
        else:
            print(f"Skipping because resume starts from {start_stage}.")

    if (
        not args.no_shape_similarity
        and should_run_stage(start_stage, "shape")
        and not no_pose_rows
    ):
        shape_ref_sdf = args.shape_ref_sdf if args.shape_ref_sdf else args.reference_pose
        cmd = [
            sys.executable,
            str(tool_paths["shape"]),
            "--shared_files_dir", str(files_dir),
            "--summary_csv", str(summary_csv),
            "--ref_sdf", str(shape_ref_sdf),
            "--out_dir", str(shape_dir),
            "--n_workers", str(args.workers),
            "--num_cpu_threads", str(args.num_cpu_threads),
            "--chunksize", str(args.shape_chunksize),
        ]
        add_bool(cmd, "--include_hydrogens", args.shape_include_hydrogens)
        add_bool(
            cmd,
            "--replace_sdfgz_with_sdf",
            args.shape_replace_sdfgz_with_sdf,
        )
        add_bool(cmd, "--overwrite_sdf", args.shape_overwrite_sdf)
        validate_forwarded_cli_flags(
            caller_label="AL_scoring.py -> shape_similarity.py",
            callee_script=tool_paths["shape"],
            command=cmd,
        )
        run_command("6/6 shape similarity", cmd, command_log)
    else:
        print()
        print("=" * 90)
        print("[SKIP] 6/6 shape similarity")
        print("=" * 90)
        if no_pose_rows:
            print("Skipping because docking produced no pose rows.")
        elif args.no_shape_similarity:
            print("Skipping because --no_shape_similarity is enabled.")
        else:
            print(f"Skipping because resume starts from {start_stage}.")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one active-learning round with pre-docking filtering, then score and select top variants."
        )
    )

    parser.add_argument("--round_dir", required=True, type=Path)
    parser.add_argument(
        "--tools_dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help=(
            "Folder containing sampling.py, ligprep.py, variant_properties.py, "
            "pre_docking_filter.py, docking.py, controlled_interaction.py, "
            "controlled_interaction_worker.py, and shape_similarity.py. Controlled "
            "interaction tools are required only when --controlled_interaction is configured."
        ),
    )

    parser.add_argument("--repo_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pdbfile", required=True, type=Path)

    pocket_group = parser.add_mutually_exclusive_group(required=True)
    pocket_group.add_argument("--ref_ligand", type=str, default=None)
    pocket_group.add_argument("--resi_list", nargs="+", default=None)

    parser.add_argument("--grid_zip", required=True, type=Path)
    parser.add_argument("--reference_pose", required=True, type=Path)
    parser.add_argument("--receptor_pdb", required=True, type=Path)
    parser.add_argument("--shape_ref_sdf", type=Path, default=None)
    parser.add_argument(
        "--controlled_interaction",
        action="append",
        default=[],
        help=(
            "Exact controlled interaction RES:CHAIN:NUM|TYPE, for example "
            "TRP:A:386|PiPi_ETF. Repeatable. Calculated after required interaction."
        ),
    )
    parser.add_argument(
        "--controlled_interaction_mode",
        choices=["all", "any"],
        default="all",
        help="For multiple controlled interactions, require all or any. Default: all.",
    )
    parser.add_argument(
        "--schrodinger_run",
        type=Path,
        default=None,
        help="Optional explicit path to $SCHRODINGER/run for controlled-interaction workers.",
    )

    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--num_cpu_threads", type=int, default=1)

    parser.add_argument("--target_unique", type=int, default=1000)
    parser.add_argument(
        "--batch_n",
        type=int,
        default=50,
        help="Number of raw DiffSBDD samples generated per sampling batch.",
    )
    parser.add_argument(
        "--max_batches",
        type=int,
        default=None,
        help=(
            "Hard maximum number of sampling batches. If omitted, it is calculated "
            "from target_unique, batch_n, and sampling_batch_multiplier."
        ),
    )
    parser.add_argument(
        "--sampling_batch_multiplier",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--allow_partial_sampling",
        action="store_true",
    )
    parser.add_argument(
        "--partial_min_unique",
        type=int,
        default=1,
    )
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--sanitize_generation", action="store_true")
    parser.add_argument("--relax_generation", action="store_true")
    parser.add_argument("--all_frags", action="store_true")
    parser.add_argument("--num_nodes_lig", type=int, default=None)
    parser.add_argument("--resamplings", type=int, default=10)
    parser.add_argument("--jump_length", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--ecfp4_ref_sdf", type=Path, default=None)
    parser.add_argument("--ecfp4_nbits", type=int, default=16384)
    parser.add_argument("--no_ecfp4_similarity", action="store_true")
    parser.add_argument("--keep_raw_batches", action="store_true")

    parser.add_argument(
        "--parallel_sampling",
        action="store_true",
        help="Use parallel_sampling.py to run independent sampling workers on multiple GPUs, then merge/de-duplicate globally.",
    )
    parser.add_argument("--sampling_gpus", default="0,1", help="Comma-separated GPU ids for --parallel_sampling, e.g. 0,1.")
    parser.add_argument("--parallel_initial_oversample_factor", type=float, default=1.20)
    parser.add_argument("--parallel_fill_oversample_factor", type=float, default=1.25)
    parser.add_argument("--parallel_max_fill_rounds", type=int, default=5)
    parser.add_argument("--parallel_min_fill_target", type=int, default=None)
    parser.add_argument("--parallel_per_gpu_target", type=int, default=None)
    parser.add_argument("--parallel_initial_targets", default=None)
    parser.add_argument("--parallel_fill_gpu", default=None)

    parser.add_argument("--ligprep_pH", type=float, default=7.0)
    parser.add_argument("--ligprep_pHt", type=float, default=1.0)
    parser.add_argument("--ligprep_bff", type=int, default=16)
    parser.add_argument("--ligprep_max_stereo", type=int, default=8)
    parser.add_argument("--ligprep_no_queue", action="store_true")
    parser.add_argument("--ligprep_timeout", type=float, default=120.0)
    parser.add_argument("--ligprep_max_retries", type=int, default=0)
    parser.add_argument("--ligprep_backoff_s", type=float, default=30.0)
    parser.add_argument("--ligprep_chunksize", type=int, default=1)
    parser.add_argument("--extra_ligprep_args", default="")
    parser.add_argument("--keep_failed_parents_in_summary", action="store_true")
    parser.add_argument("--keep_ligprep_temp_inputs", action="store_true")
    parser.add_argument("--keep_ligprep_raw_prepared", action="store_true")

    parser.add_argument("--target_prefix", default="6CM4")
    parser.add_argument("--max_poses", type=int, default=5)
    parser.add_argument(
        "--dock_timeout",
        type=int,
        default=3600,
        help="Per-variant Glide timeout in seconds. Use 0 to disable. Default: 3600.",
    )
    parser.add_argument("--glide_precision", choices=["HTVS", "SP", "XP"], default=None)
    parser.add_argument("--glide_lig_vscale", type=float, default=None)
    parser.add_argument("--glide_lig_ccut", type=float, default=None)
    parser.add_argument("--glide_postdock_npose", type=int, default=None)
    parser.add_argument("--glide_docking_mode", choices=["constrained", "unconstrained"],
                        default=None,
                        help="constrained (default) requires the receptor constraint in the grid; unconstrained docks freely and works with any grid.")
    parser.add_argument("--glide_constraint_label", default=None, help='Glide USE_CONS receptor-constraint label, in Schrodinger\'s CHAIN:RESNAME:RESNUM:ATOM(type):index form. Must match a constraint present in the Glide grid. Defaults to the DRD2 6CM4 setting "A:ASP:114:OD2(hbond):1" used in the paper.')
    parser.add_argument("--glide_keyword", action="append", default=[])
    parser.add_argument("--skip_existing_docking", action="store_true")
    parser.add_argument("--rerun_failed_docking", action="store_true")
    parser.add_argument("--docking_progress_write_every", type=int, default=25)
    parser.add_argument("--keep_glide_combined", action="store_true")
    parser.add_argument("--keep_glide_jobs", action="store_true")
    parser.add_argument("--delete_failed_glide_jobs", action="store_true")
    parser.add_argument("--keep_failed_variants_in_summary", action="store_true")

    parser.add_argument(
        "--check_required_saltbridge",
        action="store_true",
        help=(
            "Ask docking.py to annotate each split pose with the targeted required "
            "ASP salt-bridge/H-bond rule. This is enabled automatically whenever "
            "--required_mode explicit is used."
        ),
    )
    parser.add_argument("--required_receptor_pdb", type=Path, default=None)
    parser.add_argument("--required_resnum", type=int, default=114)
    parser.add_argument("--required_resname", default="ASP")
    parser.add_argument("--required_chain", default=None)
    parser.add_argument("--required_icode", default=None)
    parser.add_argument("--required_target_atom_names", nargs="+", default=["OD1", "OD2"])
    parser.add_argument("--required_interaction_name", default="ASP114_hbond_supported_saltbridge")
    parser.add_argument("--required_contact_dist_max", type=float, default=4.0)
    parser.add_argument("--required_hbond_h_acceptor_dist_max", type=float, default=2.5)
    parser.add_argument("--required_hbond_donor_acceptor_dist_max", type=float, default=3.5)
    parser.add_argument("--required_hbond_angle_min", type=float, default=120.0)
    parser.add_argument(
        "--required_pass_mode",
        choices=["same_atom", "same_group", "ionic_and_hbond", "ionic_and_hbond_any", "ionic_only"],
        default="same_group",
    )
    parser.add_argument("--required_infer_protonated_n", action="store_true")
    parser.add_argument(
        "--required_compat_interaction_similarity",
        choices=["required_score", "none"],
        default="none",
    )

    parser.add_argument(
        "--required_mode",
        choices=["explicit", "none"],
        default="explicit",
        help=(
            "explicit = mandatory custom ASP required-interaction filter from docking.py. "
            "none disables it. Controlled interaction requires explicit mode."
        ),
    )

    parser.add_argument("--keep_controlled_interaction_temp_on_error", action="store_true")
    parser.add_argument("--controlled_interaction_pose_timeout", type=float, default=600.0)
    parser.add_argument("--controlled_interaction_progress_write_every", type=int, default=1000)
    parser.add_argument("--controlled_interaction_max_pending_futures", type=int, default=0)

    # Optional overrides for Schrodinger geometric interaction defaults.
    parser.add_argument("--controlled_hb_max_dist", type=float, default=None)
    parser.add_argument("--controlled_hb_min_donor_angle", type=float, default=None)
    parser.add_argument("--controlled_hb_min_acceptor_angle", type=float, default=None)
    parser.add_argument("--controlled_hb_max_acceptor_angle", type=float, default=None)
    parser.add_argument("--controlled_pipi_ftf_max_dist", type=float, default=None)
    parser.add_argument("--controlled_pipi_ftf_max_angle", type=float, default=None)
    parser.add_argument("--controlled_pipi_etf_max_dist", type=float, default=None)
    parser.add_argument("--controlled_pipi_etf_min_angle", type=float, default=None)
    parser.add_argument("--controlled_picat_max_dist", type=float, default=None)
    parser.add_argument("--controlled_picat_max_angle", type=float, default=None)
    parser.add_argument("--controlled_saltbridge_cutoff", type=float, default=None)

    parser.add_argument(
        "--no_shape_similarity",
        "--skip_shape_similarity",
        action="store_true",
        help=(
            "Skip shape_similarity.py. Shape values are not calculated, and SS "
            "must not be present in --pose_metrics or --variant_metrics."
        ),
    )
    parser.add_argument("--shape_include_hydrogens", action="store_true")
    parser.add_argument("--shape_replace_sdfgz_with_sdf", action="store_true")
    parser.add_argument("--shape_overwrite_sdf", action="store_true")
    parser.add_argument("--shape_chunksize", type=int, default=10)

    parser.add_argument(
        "--pose_metrics",
        default=None,
        help=(
            "Weighted metrics for final variant ranking. Representative pose selection "
            "is fixed to lowest docking score after required/controlled interactions."
        ),
    )
    parser.add_argument(
        "--variant_metrics",
        default=None,
        help=(
            "Weighted metrics for ranking eligible variants after all hard gates. "
            "Default: DS:1,SS:1 when shape is enabled; otherwise DS:1."
        ),
    )
    parser.add_argument(
        "--failed_variant_pose_policy",
        choices=["docking_score", "weighted_metrics"],
        default=None,
        help=(
            "How to choose a representative pose for variants with no required-interaction-passing pose. "
            "Retained for compatibility only; representative pose selection is always best docking score after interaction filtering."
        ),
    )

    parser.add_argument("--allow_zero_selection", action="store_true")

    parser.add_argument(
        "--gate_order",
        default="",
        help=(
            "Optional explicit hard-gate activation order. Example: "
            "hbd_1,boiled_egg_yolk_1,chembl_ring_system_1,formal_charge_1,"
            "cation_count_1,rotatable_bonds_1,consecutive_rotatable_bonds_1,"
            "controlled_interaction_2,docking_score_3. "
            "Ring-only, LACAN-only, and combined ChEMBL gates remain distinct. "
            "Gates with the same suffix are applied together as a batch, in ascending batch order."
        ),
    )
    parser.add_argument(
        "--active_gate_batch",
        type=int,
        default=None,
        help=(
            "Gate batch to apply in this AL round. All batches up to and including "
            "this batch are active. In multi-round use, active_learning_loop.py owns "
            "this state and may advance it by at most one batch after a completed round. "
            "If omitted with --gate_order, the first batch is used."
        ),
    )
    parser.add_argument(
        "--gate_order_target_mode",
        choices=["count", "percent"],
        default="count",
        help=(
            "How to interpret --gate_order_target_value. Use 'count' for an "
            "absolute selected-variant threshold, or 'percent' for a percentage of "
            "the total variant pool."
        ),
    )
    parser.add_argument(
        "--gate_order_target_value",
        type=float,
        default=5000.0,
        help=(
            "Target selected-variant threshold for dynamic gate activation. "
            "When --gate_order_target_mode=count this is an absolute number "
            "(default 5000). When mode=percent it is a percentage."
        ),
    )

    parser.add_argument("--mw_min", "--rdkit_mw_min", type=float, default=None)
    parser.add_argument("--mw_max", "--rdkit_mw_max", type=float, default=None)
    parser.add_argument("--clogp_min", "--rdkit_clogp_min", type=float, default=None)
    parser.add_argument("--clogp_max", "--rdkit_clogp_max", type=float, default=None)
    parser.add_argument("--tpsa_min", "--rdkit_tpsa_min", type=float, default=None)
    parser.add_argument("--tpsa_max", "--rdkit_tpsa_max", type=float, default=None)
    parser.add_argument("--hbd_min", "--rdkit_hbd_min", "--hbond_donors_min", type=float, default=None)
    parser.add_argument("--hbd_max", "--rdkit_hbd_max", "--hbond_donors_max", type=float, default=None)
    parser.add_argument(
        "--heavy_atom_count_min", "--heavy_atoms_min", "--hac_min",
        "--rdkit_heavy_atom_count_min", type=float, default=None,
    )
    parser.add_argument(
        "--heavy_atom_count_max", "--heavy_atoms_max", "--hac_max",
        "--rdkit_heavy_atom_count_max", type=float, default=None,
    )
    parser.add_argument(
        "--stereocenter_count_min", "--stereocentre_count_min",
        "--stereo_center_count_min", "--stereo_centre_count_min",
        "--rdkit_stereocenter_count_min", type=float, default=None,
    )
    parser.add_argument(
        "--stereocenter_count_max", "--stereocentre_count_max",
        "--stereo_center_count_max", "--stereo_centre_count_max",
        "--rdkit_stereocenter_count_max", type=float, default=None,
    )
    parser.add_argument(
        "--formal_charge_min", "--charge_min", "--rdkit_formal_charge_min",
        type=float, default=None,
    )
    parser.add_argument(
        "--formal_charge_max", "--charge_max", "--rdkit_formal_charge_max",
        type=float, default=None,
    )
    parser.add_argument(
        "--cation_count_min", "--cationic_atom_count_min", "--rdkit_cation_count_min",
        type=float, default=None,
    )
    parser.add_argument(
        "--cation_count_max", "--cationic_atom_count_max", "--rdkit_cation_count_max",
        type=float, default=None,
    )
    parser.add_argument(
        "--rotatable_bonds_min",
        "--rotb_min",
        "--rdkit_rotatable_bonds_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--rotatable_bonds_max",
        "--rotb_max",
        "--rdkit_rotatable_bonds_max",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_min",
        "--max_consecutive_rotatable_bonds_min",
        "--consecutive_rotb_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_max",
        "--max_consecutive_rotatable_bonds_max",
        "--consecutive_rotb_max",
        type=float,
        default=None,
    )
    parser.add_argument("--qed_min", "--rdkit_qed_min", type=float, default=None)
    parser.add_argument("--qed_max", "--rdkit_qed_max", type=float, default=None)
    parser.add_argument("--sa_score_min", "--sa_min", "--rdkit_sa_score_min", type=float, default=None)
    parser.add_argument("--sa_score_max", "--sa_max", "--rdkit_sa_score_max", type=float, default=None)

    parser.add_argument(
        "--docking_score_min",
        "--ds_min",
        type=float,
        default=None,
        help=(
            "Optional pose-level docking-score hard gate. Despite the argument name, "
            "lower/more-negative docking scores are better, so a pose passes when "
            "docking_score <= docking_score_min. Example: --docking_score_min -8.0 "
            "accepts -8.0, -9.0, and -10.0, but rejects -7.5."
        ),
    )
    parser.add_argument(
        "--ecfp4_similarity_min",
        "--ecfp4_min",
        "--ecfp4_ref_similarity_min",
        type=float,
        default=None,
        help=(
            "Optional minimum unfolded bit-based ECFP4 Tanimoto similarity to the "
            "reference SDF. The pose passes when similarity >= this value."
        ),
    )
    parser.add_argument(
        "--ecfp4_similarity_max",
        "--ecfp4_max",
        "--ecfp4_ref_similarity_max",
        type=float,
        default=None,
        help=(
            "Optional maximum unfolded bit-based ECFP4 Tanimoto similarity to the "
            "reference SDF. The pose passes when similarity <= this value."
        ),
    )
    parser.add_argument(
        "--require_boiled_egg_yolk",
        action="store_true",
        help=(
            "Static-mode pre-docking gate requiring "
            "boiled_egg_in_bbb_yolk=true for each LigPrep variant."
        ),
    )
    parser.add_argument(
        "--require_no_structural_alerts",
        "--require_structural_alerts_pass",
        action="store_true",
        help=(
            "Static pre-docking gate requiring zero hits across RDKit "
            "PAINS_A, PAINS_B, PAINS_C, and NIH structural-alert catalogs."
        ),
    )
    parser.add_argument(
        "--require_chembl_ring_system",
        "--require_chembl_ring_check",
        action="store_true",
        help=(
            "Static ring-only ChEMBL gate. Acyclic variants pass automatically; "
            "ring-containing variants require chembl_ring_system_pass=true. "
            "LACAN does not affect this gate."
        ),
    )
    parser.add_argument(
        "--require_chembl_lacan",
        action="store_true",
        help=(
            "Static LACAN-only gate using checker.check_lacan(t=0.05, "
            "mode='threshold'). Ring-system precedent does not affect this gate."
        ),
    )
    parser.add_argument(
        "--require_chembl_ring_lacan",
        action="store_true",
        help=(
            "Static combined ChEMBL gate: LACAN must pass, and ring-containing "
            "variants must also pass the ring-system check."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )
    parser.add_argument(
        "--resume_from",
        "--resume-from",
        "--start_stage",
        "--start-stage",
        dest="resume_from",
        default="auto",
    )
    parser.add_argument(
        "--score_only",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite_round",
        action="store_true",
    )
    parser.add_argument(
        "--overwrite_round_outputs",
        action="store_true",
    )

    parser.add_argument(
        "--cleanup_nonselected",
        action="store_true",
    )
    parser.add_argument(
        "--dry_run_cleanup",
        action="store_true",
    )
    parser.add_argument(
        "--copy_selected_files",
        action="store_true",
    )

    return parser.parse_args(argv)


def validate_range_pair(min_value, max_value, label: str) -> None:
    if min_value is not None and max_value is not None and min_value > max_value:
        raise ValueError(f"{label} min cannot be greater than max: {min_value} > {max_value}")


def validate_args(args) -> None:
    args.resume_from = normalize_resume_stage(args.resume_from)
    if args.no_shape_similarity and args.resume_from == "shape":
        args.resume_from = "selection"

    args.controlled_interaction = normalize_controlled_interaction_list(
        getattr(args, "controlled_interaction", [])
    )
    args.controlled_interaction_mode = clean_str(args.controlled_interaction_mode).lower()

    # Representative pose selection is fixed by the approved funnel. pose_metrics
    # is retained only for backward-compatible config/audit output.
    if args.pose_metrics is None:
        args.pose_metrics = "DS:1"
    if args.variant_metrics is None:
        args.variant_metrics = "DS:1" if args.no_shape_similarity else "DS:1,SS:1"
    if args.failed_variant_pose_policy is None:
        args.failed_variant_pose_policy = "docking_score"

    configured_metrics = parse_metric_specs(args.pose_metrics) + parse_metric_specs(args.variant_metrics)
    if any(metric.column == "interaction_similarity" for metric in configured_metrics):
        raise ValueError(
            "IS/interaction_similarity is no longer part of this workflow. "
            "Use controlled_interaction as a hard post-docking gate instead."
        )
    if args.no_shape_similarity and any(metric.column == "shape_tanimoto_similarity" for metric in configured_metrics):
        raise ValueError("SS/shape_similarity cannot be used when --no_shape_similarity is enabled.")

    if args.required_mode == "explicit":
        args.check_required_saltbridge = True
    if args.controlled_interaction and args.required_mode != "explicit":
        raise ValueError(
            "--controlled_interaction requires --required_mode explicit because controlled "
            "interactions are evaluated only after the mandatory required-interaction funnel."
        )
    if args.required_pass_mode == "ionic_and_hbond":
        args.required_pass_mode = "ionic_and_hbond_any"
    if args.check_required_saltbridge and args.required_receptor_pdb is None:
        args.required_receptor_pdb = args.receptor_pdb

    if args.workers < 1: raise ValueError("--workers must be at least 1.")
    if args.num_cpu_threads < 1: raise ValueError("--num_cpu_threads must be at least 1.")
    if args.target_unique < 1: raise ValueError("--target_unique must be at least 1.")
    if args.batch_n < 1: raise ValueError("--batch_n must be at least 1.")
    if args.max_poses < 1: raise ValueError("--max_poses must be at least 1.")
    if args.dock_timeout < 0: raise ValueError("--dock_timeout must be >= 0.")
    if args.docking_progress_write_every < 1: raise ValueError("--docking_progress_write_every must be at least 1.")
    if args.controlled_interaction_pose_timeout < 0: raise ValueError("--controlled_interaction_pose_timeout must be >= 0.")
    if args.controlled_interaction_progress_write_every < 0: raise ValueError("--controlled_interaction_progress_write_every must be >= 0.")
    if args.controlled_interaction_max_pending_futures < 0: raise ValueError("--controlled_interaction_max_pending_futures must be >= 0.")
    if args.sampling_batch_multiplier < 1.0: raise ValueError("--sampling_batch_multiplier must be >= 1.0.")
    if args.partial_min_unique < 1: raise ValueError("--partial_min_unique must be at least 1.")
    if args.parallel_sampling:
        if not clean_str(args.sampling_gpus):
            raise ValueError("--parallel_sampling requires --sampling_gpus, e.g. 0,1")
        if args.parallel_initial_oversample_factor <= 0:
            raise ValueError("--parallel_initial_oversample_factor must be > 0")
        if args.parallel_fill_oversample_factor <= 0:
            raise ValueError("--parallel_fill_oversample_factor must be > 0")
        if args.parallel_max_fill_rounds < 0:
            raise ValueError("--parallel_max_fill_rounds must be >= 0")
        if args.parallel_min_fill_target is not None and args.parallel_min_fill_target <= 0:
            raise ValueError("--parallel_min_fill_target must be > 0")
        if args.parallel_per_gpu_target is not None and args.parallel_per_gpu_target <= 0:
            raise ValueError("--parallel_per_gpu_target must be > 0")

    args.gate_order = clean_str(args.gate_order)
    if args.gate_order:
        args.gate_order_batches = parse_gate_order_schedule(args.gate_order)
        valid_batches = [int(item["batch"]) for item in args.gate_order_batches]
        if args.active_gate_batch is None:
            args.active_gate_batch = valid_batches[0]
        if int(args.active_gate_batch) not in valid_batches:
            raise ValueError(
                f"--active_gate_batch={args.active_gate_batch} is not present in --gate_order. "
                f"Available batches: {valid_batches}"
            )
        args.active_gate_batch = int(args.active_gate_batch)
    else:
        args.gate_order_batches = []
        if args.active_gate_batch is not None:
            raise ValueError("--active_gate_batch requires --gate_order.")

    args.gate_order_target_mode = clean_str(args.gate_order_target_mode).lower()
    if args.gate_order_target_mode not in {"count", "percent"}:
        raise ValueError("--gate_order_target_mode must be 'count' or 'percent'.")
    if args.gate_order_target_mode == "count":
        if args.gate_order_target_value <= 0:
            raise ValueError("--gate_order_target_value must be > 0 when mode is 'count'.")
    elif not (0 < args.gate_order_target_value <= 100):
        raise ValueError("--gate_order_target_value must be between 0 and 100 when mode is 'percent'.")

    for lo, hi, label in [
        (args.mw_min, args.mw_max, "MW"),
        (args.clogp_min, args.clogp_max, "clogP"),
        (args.tpsa_min, args.tpsa_max, "TPSA"),
        (args.hbd_min, args.hbd_max, "HBD"),
        (args.heavy_atom_count_min, args.heavy_atom_count_max, "heavy atom count"),
        (args.stereocenter_count_min, args.stereocenter_count_max, "stereocenter count"),
        (args.formal_charge_min, args.formal_charge_max, "formal charge"),
        (args.cation_count_min, args.cation_count_max, "cation count"),
        (args.rotatable_bonds_min, args.rotatable_bonds_max, "rotatable bonds"),
        (args.consecutive_rotatable_bonds_min, args.consecutive_rotatable_bonds_max, "consecutive rotatable bonds"),
        (args.qed_min, args.qed_max, "QED"),
        (args.sa_score_min, args.sa_score_max, "SA score"),
        (args.ecfp4_similarity_min, args.ecfp4_similarity_max, "ECFP4 similarity"),
    ]:
        validate_range_pair(lo, hi, label)

    for value, name in [
        (args.ecfp4_similarity_min, "--ecfp4_similarity_min"),
        (args.ecfp4_similarity_max, "--ecfp4_similarity_max"),
    ]:
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1: {value}")
    for value, name in [
        (args.heavy_atom_count_min, "--heavy_atom_count_min"),
        (args.heavy_atom_count_max, "--heavy_atom_count_max"),
        (args.stereocenter_count_min, "--stereocenter_count_min"),
        (args.stereocenter_count_max, "--stereocenter_count_max"),
        (args.cation_count_min, "--cation_count_min"),
        (args.cation_count_max, "--cation_count_max"),
        (args.rotatable_bonds_min, "--rotatable_bonds_min"),
        (args.rotatable_bonds_max, "--rotatable_bonds_max"),
        (args.consecutive_rotatable_bonds_min, "--consecutive_rotatable_bonds_min"),
        (args.consecutive_rotatable_bonds_max, "--consecutive_rotatable_bonds_max"),
    ]:
        if value is not None and value < 0:
            raise ValueError(f"{name} must be >= 0: {value}")
    if args.docking_score_min is not None and not math.isfinite(args.docking_score_min):
        raise ValueError("--docking_score_min must be a finite number.")

    if args.gate_order_batches:
        scheduled_gate_names = gate_order_enabled_names_from_schedule(args.gate_order_batches)
        if "ecfp4_similarity" in scheduled_gate_names and args.no_ecfp4_similarity:
            raise ValueError("--gate_order includes ecfp4_similarity, but --no_ecfp4_similarity disables its calculation.")
        build_active_gate_state(scheduled_gate_names, args, build_descriptor_filters(args))

    planned_batches, auto_max_batches = compute_auto_max_batches(
        target_unique=args.target_unique,
        batch_n=args.batch_n,
        sampling_batch_multiplier=args.sampling_batch_multiplier,
    )
    args.planned_sampling_batches = planned_batches
    if args.max_batches is None:
        args.max_batches = auto_max_batches
        args.max_batches_auto_calculated = True
    else:
        if args.max_batches < 1:
            raise ValueError("--max_batches must be at least 1.")
        args.max_batches_auto_calculated = False
    if args.max_batches < planned_batches and (not args.resume or args.resume_from == "sampling"):
        raise ValueError(
            f"--max_batches={args.max_batches} is smaller than theoretical minimum "
            f"ceil(target_unique / batch_n)={planned_batches}."
        )

    required_paths = [
        args.repo_dir, args.checkpoint, args.pdbfile, args.grid_zip,
        args.reference_pose, args.receptor_pdb,
    ]
    if args.check_required_saltbridge:
        required_paths.append(args.required_receptor_pdb)
    if args.schrodinger_run is not None:
        required_paths.append(args.schrodinger_run)
    for path in required_paths:
        if path is None or not Path(path).exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    if not args.no_shape_similarity and args.shape_ref_sdf is not None and not args.shape_ref_sdf.exists():
        raise FileNotFoundError(f"--shape_ref_sdf not found: {args.shape_ref_sdf}")
    if args.ecfp4_ref_sdf is not None and not args.ecfp4_ref_sdf.exists():
        raise FileNotFoundError(f"--ecfp4_ref_sdf not found: {args.ecfp4_ref_sdf}")

    if args.required_mode == "explicit" and not args.check_required_saltbridge:
        raise ValueError("--required_mode explicit requires the docking.py required-interaction check.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    validate_args(args)

    args.round_dir = args.round_dir.expanduser().resolve()
    args.tools_dir = args.tools_dir.expanduser().resolve()
    args.repo_dir = args.repo_dir.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.pdbfile = args.pdbfile.expanduser().resolve()
    args.grid_zip = args.grid_zip.expanduser().resolve()
    args.reference_pose = args.reference_pose.expanduser().resolve()
    args.receptor_pdb = args.receptor_pdb.expanduser().resolve()
    if args.schrodinger_run is not None:
        args.schrodinger_run = args.schrodinger_run.expanduser().resolve()
    if args.required_receptor_pdb is not None:
        args.required_receptor_pdb = args.required_receptor_pdb.expanduser().resolve()

    if args.shape_ref_sdf is not None:
        args.shape_ref_sdf = args.shape_ref_sdf.expanduser().resolve()
    if args.ecfp4_ref_sdf is not None:
        args.ecfp4_ref_sdf = args.ecfp4_ref_sdf.expanduser().resolve()

    if args.round_dir.exists() and args.overwrite_round and not args.score_only and not args.resume:
        shutil.rmtree(args.round_dir)

    args.round_dir.mkdir(parents=True, exist_ok=True)
    (args.round_dir / "files").mkdir(parents=True, exist_ok=True)

    resume_scan = {}

    if args.score_only:
        args.resolved_resume_from = "selection"
    elif args.resume:
        args.resolved_resume_from, resume_scan = infer_resume_stage(args)
        validate_resume_prerequisites(args.resolved_resume_from, resume_scan)
    else:
        args.resolved_resume_from = "sampling"

    command_log: List[dict] = []
    start = time.time()

    config_json = args.round_dir / "active_learning_round_config.json"
    atomic_write_json(
        config_json,
        {
            "argv": sys.argv,
            "round_dir": str(args.round_dir),
            "tools_dir": str(args.tools_dir),
            "checkpoint": str(args.checkpoint),
            "target_unique": args.target_unique,
            "batch_n": args.batch_n,
            "planned_sampling_batches": args.planned_sampling_batches,
            "max_batches": args.max_batches,
            "max_batches_auto_calculated": args.max_batches_auto_calculated,
            "sampling_batch_multiplier": args.sampling_batch_multiplier,
            "parallel_sampling": bool(args.parallel_sampling),
            "sampling_gpus": args.sampling_gpus,
            "parallel_initial_oversample_factor": args.parallel_initial_oversample_factor,
            "parallel_fill_oversample_factor": args.parallel_fill_oversample_factor,
            "parallel_max_fill_rounds": args.parallel_max_fill_rounds,
            "parallel_per_gpu_target": args.parallel_per_gpu_target,
            "parallel_initial_targets": args.parallel_initial_targets,
            "parallel_fill_gpu": args.parallel_fill_gpu,
            "allow_partial_sampling": args.allow_partial_sampling,
            "partial_min_unique": args.partial_min_unique,
            "resume": args.resume,
            "resume_from": args.resume_from,
            "resolved_resume_from": args.resolved_resume_from,
            "resume_scan": resume_scan,
            "score_only": args.score_only,
            "selection_policy": "all_final_filter_pass_variants_for_archive_training",
            "pose_metrics": args.pose_metrics,
            "variant_metrics": args.variant_metrics,
            "gate_order": args.gate_order,
            "gate_order_batches": getattr(args, "gate_order_batches", []),
            "active_gate_batch": args.active_gate_batch,
            "active_gate_names": (
                gate_names_through_batch(args.gate_order_batches, args.active_gate_batch)
                if args.gate_order_batches else []
            ),
            "gate_order_target_mode": args.gate_order_target_mode,
            "gate_order_target_value": args.gate_order_target_value,
            "workers": args.workers,
            "num_cpu_threads": args.num_cpu_threads,
            "dock_timeout": args.dock_timeout,
            "docking_progress_write_every": args.docking_progress_write_every,
            "rerun_failed_docking": args.rerun_failed_docking,
            "controlled_interactions": list(args.controlled_interaction),
            "controlled_interaction_mode": args.controlled_interaction_mode,
            "controlled_interaction_pose_timeout": args.controlled_interaction_pose_timeout,
            "controlled_interaction_progress_write_every": args.controlled_interaction_progress_write_every,
            "controlled_interaction_max_pending_futures": args.controlled_interaction_max_pending_futures,
            "schrodinger_run": str(args.schrodinger_run) if args.schrodinger_run else "environment:$SCHRODINGER/run",
            "no_shape_similarity": args.no_shape_similarity,
            "predocking_properties_always_calculated": True,
            "predocking_chembl_always_calculated": True,
            "check_required_saltbridge": args.check_required_saltbridge,
            "required_receptor_pdb": str(args.required_receptor_pdb) if args.required_receptor_pdb else "",
            "required_resname": args.required_resname,
            "required_resnum": args.required_resnum,
            "required_chain": args.required_chain or "",
            "required_pass_mode": args.required_pass_mode,
            "required_contact_dist_max": args.required_contact_dist_max,
            "required_hbond_h_acceptor_dist_max": args.required_hbond_h_acceptor_dist_max,
            "required_hbond_donor_acceptor_dist_max": args.required_hbond_donor_acceptor_dist_max,
            "required_hbond_angle_min": args.required_hbond_angle_min,
            "required_mode": args.required_mode,
            "cleanup_nonselected": args.cleanup_nonselected,
            "dry_run_cleanup": args.dry_run_cleanup,
            "copy_selected_files": args.copy_selected_files,
            "shape_replace_sdfgz_with_sdf": args.shape_replace_sdfgz_with_sdf,
            "descriptor_filters_requested": descriptor_filters_to_json(build_descriptor_filters(args)),
            "gate_execution_state": {
                key: value
                for key, value in resolve_gate_execution_state(args).items()
                if key != "active_descriptor_filters"
            },
            "mw_min": args.mw_min,
            "mw_max": args.mw_max,
            "clogp_min": args.clogp_min,
            "clogp_max": args.clogp_max,
            "tpsa_min": args.tpsa_min,
            "tpsa_max": args.tpsa_max,
            "hbd_min": args.hbd_min,
            "hbd_max": args.hbd_max,
            "heavy_atom_count_min": args.heavy_atom_count_min,
            "heavy_atom_count_max": args.heavy_atom_count_max,
            "stereocenter_count_min": args.stereocenter_count_min,
            "stereocenter_count_max": args.stereocenter_count_max,
            "formal_charge_min": args.formal_charge_min,
            "formal_charge_max": args.formal_charge_max,
            "cation_count_min": args.cation_count_min,
            "cation_count_max": args.cation_count_max,
            "rotatable_bonds_min": args.rotatable_bonds_min,
            "rotatable_bonds_max": args.rotatable_bonds_max,
            "consecutive_rotatable_bonds_min": args.consecutive_rotatable_bonds_min,
            "consecutive_rotatable_bonds_max": args.consecutive_rotatable_bonds_max,
            "qed_min": args.qed_min,
            "qed_max": args.qed_max,
            "sa_score_min": args.sa_score_min,
            "sa_score_max": args.sa_score_max,
            "require_boiled_egg_yolk": bool(args.require_boiled_egg_yolk),
            "require_no_structural_alerts": bool(args.require_no_structural_alerts),
            "require_chembl_ring_system": bool(args.require_chembl_ring_system),
            "require_chembl_lacan": bool(args.require_chembl_lacan),
            "require_chembl_ring_lacan": bool(args.require_chembl_ring_lacan),
            "writes_merged_selected_sdf": False,
        },
    )

    try:
        if not args.score_only:
            run_five_tools(args, command_log)

        selection_summary = score_select_and_export(args, command_log)

        elapsed = time.time() - start

        final_summary = {
            "status": "ok",
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
            "round_dir": str(args.round_dir),
            "resume": args.resume,
            "resume_from": args.resume_from,
            "resolved_resume_from": args.resolved_resume_from,
            "master_summary_csv": str(args.round_dir / "master_evaluation.csv"),
            "selection_summary": selection_summary,
            "command_log": command_log,
        }

        atomic_write_json(args.round_dir / "active_learning_round_summary.json", final_summary)
        atomic_write_json(args.round_dir / "active_learning_round_command_log.json", {"commands": command_log})

        print()
        print("=" * 90)
        print("ACTIVE-LEARNING ROUND FINISHED")
        print("=" * 90)
        print(f"Round folder:              {args.round_dir}")
        print(f"Master summary:            {args.round_dir / 'master_evaluation.csv'}")
        print(f"Selected CSV:              {args.round_dir / 'selected' / 'selected_best_poses.csv'}")
        print(f"Selected file manifest:    {args.round_dir / 'selected' / 'selected_files_manifest.csv'}")
        print(f"Files folder:              {args.round_dir / 'files'}")
        print(f"Resolved resume stage:     {args.resolved_resume_from}")
        print(f"Elapsed:                   {fmt_time(elapsed)}")

        return 0

    except Exception as e:
        elapsed = time.time() - start

        error_summary = {
            "status": "failed",
            "error": str(e),
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
            "round_dir": str(args.round_dir),
            "resume": args.resume,
            "resume_from": args.resume_from,
            "resolved_resume_from": getattr(args, "resolved_resume_from", ""),
            "command_log": command_log,
        }

        atomic_write_json(args.round_dir / "active_learning_round_failed.json", error_summary)
        atomic_write_json(args.round_dir / "active_learning_round_command_log.json", {"commands": command_log})

        print()
        print("=" * 90)
        print("ACTIVE-LEARNING ROUND FAILED")
        print("=" * 90)
        print(str(e), file=sys.stderr)
        print(f"Failure summary: {args.round_dir / 'active_learning_round_failed.json'}", file=sys.stderr)

        return 1


if __name__ == "__main__":
    sys.exit(main())