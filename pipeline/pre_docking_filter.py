"""Calculate all LigPrep-variant 2D properties and apply active pre-docking gates.

Runtime imports intentionally use the production module name ``variant_properties``.
Downloaded filename suffixes are not used by the pipeline itself.

Every usable LigPrep variant receives the complete property record, including
RDKit descriptors, heavy-atom count, signed formal charge, cation count,
RDKit PAINS_A/B/C + NIH structural-alert results, BOILED-Egg, SA score,
unfolded sparse bit-based ECFP4, and all ChEMBL ring/LACAN results.
``--active_gates`` controls rejection only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from variant_properties import (
    PROPERTY_GATE_DEFINITIONS,
    VARIANT_2D_FIELDS,
    blank_variant_2d_properties,
    calculate_variant_2d_properties_from_sdf,
    prepare_reference_2d_context,
)

SCRIPT_VERSION = "2.4.0"
DEFAULT_OUT_DIR = "02b_pre_docking_filter"
LIGPREP_OK = {"", "ok", "skipped_existing"}

GATE_ALIASES = {
    "mw": "mw",
    "mol_wt": "mw",
    "molecular_weight": "mw",
    "rdkit_mol_wt": "mw",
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
    "clogp": "clogp",
    "c_logp": "clogp",
    "logp": "clogp",
    "rdkit_clogp": "clogp",
    "tpsa": "tpsa",
    "rdkit_tpsa": "tpsa",
    "hbd": "hbd",
    "hbond_donors": "hbd",
    "rdkit_hbond_donors": "hbd",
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
    # Ring-only aliases must remain ring-only.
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
    # Combined gate retained for compatibility/future schedules.
    "chembl": "chembl_ring_lacan",
    "chembl_ring_lacan": "chembl_ring_lacan",
    "chembl_structural_precedent": "chembl_ring_lacan",
    "ring_lacan": "chembl_ring_lacan",
}

POST_DOCKING_GATES = {
    "docking", "dock", "docking_score", "ds",
    "required_interaction", "required_interactions",
    "interaction_similarity", "shape", "shape_similarity",
}

NUMERIC_GATES = [
    "mw", "heavy_atom_count", "stereocenter_count", "clogp", "tpsa", "hbd", "formal_charge", "cation_count",
    "rotatable_bonds",
    "consecutive_rotatable_bonds", "qed", "sa_score",
    "ecfp4_similarity",
]
BOOLEAN_GATES = [
    "structural_alerts", "boiled_egg_yolk", "chembl_ring_system", "chembl_lacan",
    "chembl_ring_lacan",
]
GATE_ORDER = NUMERIC_GATES + BOOLEAN_GATES

FILTER_FIELDS = [
    "predocking_property_status",
    "predocking_property_message",
    "predocking_filter_status",
    "predocking_filter_used",
    "predocking_filter_pass",
    "predocking_filter_failed_reasons",
    "predocking_active_gate_names",
    "eligible_for_docking",
]

PREDOCKING_GATE_LOG_FIELDS = [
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
    "failed_reason",
]

GATE_PASS_SUMMARY_FIELDS = [
    "gate_order_index",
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

ID_FIELDS = [
    "parent_index", "parent_name", "parent_smiles_noh", "gen_unique_id",
    "molecule_index", "molecule_name", "variant_index", "variant_name",
    "prepared_name", "ligprep_variant_label", "variant_file",
    "ligprep_status",
]


def clean(value) -> str:
    return "" if value is None else str(value).strip()


def truthy(value) -> bool:
    return clean(value).lower() in {"1", "true", "t", "yes", "y", "pass", "passed", "ok"}


def bool_text(value: bool) -> str:
    return "true" if bool(value) else "false"


def finite_float(value) -> Optional[float]:
    text = clean(value)
    if not text:
        return None
    try:
        number = float(text)
    except Exception:
        return None
    return number if math.isfinite(number) else None


def bound_text(value: Optional[float]) -> str:
    return "" if value is None else f"{float(value):g}"


def read_csv(path: Path) -> Tuple[List[dict], List[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    if not fields:
        raise ValueError(f"CSV has no header: {path}")
    return rows, fields


def merged_fields(
    original: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    preferred: Sequence[str],
) -> List[str]:
    output: List[str] = []
    seen = set()
    for field in list(original) + list(preferred):
        if field and field not in seen:
            output.append(field)
            seen.add(field)
    for row in rows:
        for field in row:
            if field not in seen:
                output.append(field)
                seen.add(field)
    return output


def write_csv_atomic(path: Path, rows: Sequence[Mapping[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    os.replace(temp, path)


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def normalize_gate(raw: str) -> str:
    key = clean(raw).lower().replace("-", "_").replace(" ", "_")
    if key in POST_DOCKING_GATES:
        raise ValueError(f"Gate {raw!r} requires docking and cannot run before docking.")
    if key not in GATE_ALIASES:
        raise ValueError(
            f"Unknown pre-docking gate {raw!r}. Allowed canonical names: "
            + ", ".join(GATE_ORDER)
        )
    return GATE_ALIASES[key]


def parse_active_gates(text: str) -> List[str]:
    output: List[str] = []
    for token in re.split(r"[,;\s]+", clean(text)):
        if not token:
            continue
        gate = normalize_gate(token)
        if gate not in output:
            output.append(gate)
    return output


def validate_range(minimum: Optional[float], maximum: Optional[float], name: str) -> None:
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(f"{name}: minimum {minimum} is greater than maximum {maximum}")


def make_gate_specs(args: argparse.Namespace) -> Dict[str, dict]:
    thresholds = {
        "mw": (args.mw_min, args.mw_max),
        "heavy_atom_count": (args.heavy_atom_count_min, args.heavy_atom_count_max),
        "stereocenter_count": (args.stereocenter_count_min, args.stereocenter_count_max),
        "clogp": (args.clogp_min, args.clogp_max),
        "tpsa": (args.tpsa_min, args.tpsa_max),
        "hbd": (args.hbd_min, args.hbd_max),
        "formal_charge": (args.formal_charge_min, args.formal_charge_max),
        "cation_count": (args.cation_count_min, args.cation_count_max),
        "rotatable_bonds": (args.rotatable_bonds_min, args.rotatable_bonds_max),
        "consecutive_rotatable_bonds": (
            args.consecutive_rotatable_bonds_min,
            args.consecutive_rotatable_bonds_max,
        ),
        "qed": (args.qed_min, args.qed_max),
        "sa_score": (args.sa_score_min, args.sa_score_max),
        "ecfp4_similarity": (args.ecfp4_similarity_min, args.ecfp4_similarity_max),
    }
    specs: Dict[str, dict] = {}
    for name, (minimum, maximum) in thresholds.items():
        validate_range(minimum, maximum, name)
        definition = PROPERTY_GATE_DEFINITIONS[name]
        specs[name] = {
            "name": name,
            "column": definition["column"],
            "status_column": definition["status_column"],
            "minimum": minimum,
            "maximum": maximum,
            "kind": "range",
        }
    for name in BOOLEAN_GATES:
        definition = PROPERTY_GATE_DEFINITIONS[name]
        specs[name] = {
            "name": name,
            "column": definition["column"],
            "status_column": definition["status_column"],
            "kind": definition["kind"],
            "has_rings_column": definition.get("has_rings_column", ""),
        }
    return specs


def infer_active_gates(args: argparse.Namespace, specs: Mapping[str, Mapping[str, object]]) -> List[str]:
    output = [
        name for name in NUMERIC_GATES
        if specs[name]["minimum"] is not None or specs[name]["maximum"] is not None
    ]
    static_flags = [
        ("structural_alerts", args.require_no_structural_alerts),
        ("boiled_egg_yolk", args.require_boiled_egg_yolk),
        ("chembl_ring_system", args.require_chembl_ring_system),
        ("chembl_lacan", args.require_chembl_lacan),
        ("chembl_ring_lacan", args.require_chembl_ring_lacan),
    ]
    output.extend(name for name, enabled in static_flags if enabled)
    return output


def validate_active_gates(
    active: Sequence[str],
    specs: Mapping[str, Mapping[str, object]],
    ref_sdf: Optional[Path],
) -> None:
    for name in active:
        if name in NUMERIC_GATES:
            if specs[name]["minimum"] is None and specs[name]["maximum"] is None:
                raise ValueError(f"Gate {name!r} is active, but no minimum or maximum was supplied.")
    if "ecfp4_similarity" in active and ref_sdf is None:
        raise ValueError("--ref_sdf is required for the active ecfp4_similarity gate.")


def row_is_ligprep_variant(row: Mapping[str, object]) -> Tuple[bool, str]:
    status = clean(row.get("ligprep_status")).lower()
    if status not in LIGPREP_OK:
        return False, f"ligprep_status_{status or 'missing'}"
    if not (clean(row.get("variant_name")) or clean(row.get("prepared_name"))):
        return False, "variant_name_missing"
    return True, ""


def resolve_variant_file(row: Mapping[str, object], summary_csv: Path) -> Optional[Path]:
    for column in ("variant_file", "prepared_file", "prepared_variant_file"):
        raw = clean(row.get(column))
        if not raw:
            continue
        path = Path(raw).expanduser()
        candidates = [path] if path.is_absolute() else [summary_csv.parent / path, Path.cwd() / path, path]
        resolved = [candidate.resolve() for candidate in candidates]
        for candidate in resolved:
            if candidate.is_file():
                return candidate
        return resolved[0]
    return None


def variant_identity(row: Mapping[str, object], index: int) -> Tuple[str, str]:
    key = (
        clean(row.get("variant_name"))
        or clean(row.get("prepared_name"))
        or clean(row.get("ligprep_variant_label"))
        or f"row_{index + 1}"
    )
    return key, clean(row.get("prepared_name")) or key


def calculate_one(
    index: int,
    row: Mapping[str, object],
    variant_file: Path,
    reference_context: Optional[Mapping[str, object]],
) -> Tuple[int, Dict[str, str]]:
    key, source_name = variant_identity(row, index)
    try:
        result = calculate_variant_2d_properties_from_sdf(
            variant_sdf=variant_file,
            variant_key=key,
            source_name=source_name,
            reference_2d_context=reference_context,
            calculate_chembl=True,
        )
    except Exception as exc:
        message = f"property_calculation_exception: {type(exc).__name__}: {exc}"
        result = blank_variant_2d_properties(
            variant_key=key,
            source_name=source_name,
            source_file=str(variant_file),
            status="fail",
            message=message,
        )
    return index, result


def calculate_properties(
    rows: List[dict],
    summary_csv: Path,
    ref_sdf: Optional[Path],
    workers: int,
) -> Dict[int, Dict[str, str]]:
    reference_context = prepare_reference_2d_context(ref_sdf) if ref_sdf else None
    results: Dict[int, Dict[str, str]] = {}
    tasks: List[Tuple[int, dict, Path]] = []

    for index, row in enumerate(rows):
        usable, reason = row_is_ligprep_variant(row)
        key, source_name = variant_identity(row, index)
        if not usable:
            results[index] = blank_variant_2d_properties(
                variant_key=key,
                source_name=source_name,
                source_file=clean(row.get("variant_file")),
                status="not_calculated",
                message=reason,
            )
            continue
        variant_file = resolve_variant_file(row, summary_csv)
        if variant_file is None or not variant_file.is_file():
            results[index] = blank_variant_2d_properties(
                variant_key=key,
                source_name=source_name,
                source_file=str(variant_file) if variant_file else "",
                status="fail",
                message="variant_file_missing",
            )
            continue
        row["variant_file"] = str(variant_file)
        tasks.append((index, row, variant_file))

    if workers == 1:
        for number, task in enumerate(tasks, 1):
            index, result = calculate_one(*task, reference_context)
            results[index] = result
            if number == 1 or number % 250 == 0 or number == len(tasks):
                print(f"Property calculation: {number}/{len(tasks)}", flush=True)
        return results

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(calculate_one, *task, reference_context): task[0] for task in tasks}
        for number, future in enumerate(as_completed(futures), 1):
            index = futures[future]
            try:
                result_index, result = future.result()
            except Exception as exc:
                row = rows[index]
                key, source_name = variant_identity(row, index)
                message = f"property_worker_exception: {type(exc).__name__}: {exc}"
                result_index = index
                result = blank_variant_2d_properties(
                    variant_key=key,
                    source_name=source_name,
                    source_file=clean(row.get("variant_file")),
                    status="fail",
                    message=message,
                )
            results[result_index] = result
            if number == 1 or number % 250 == 0 or number == len(tasks):
                print(f"Property calculation: {number}/{len(tasks)}", flush=True)
    return results


def evaluate_numeric_gate(row: Mapping[str, object], spec: Mapping[str, object]) -> List[str]:
    name = str(spec["name"])
    status = clean(row.get(str(spec["status_column"]))).lower()
    if status != "ok":
        return [f"{name}_status_{status or 'missing'}"]
    value = finite_float(row.get(str(spec["column"])))
    if value is None:
        return [f"{name}_missing"]
    reasons: List[str] = []
    minimum = spec["minimum"]
    maximum = spec["maximum"]
    if minimum is not None and value < float(minimum):
        reasons.append(f"{name}_below_min_{bound_text(float(minimum))}")
    if maximum is not None and value > float(maximum):
        reasons.append(f"{name}_above_max_{bound_text(float(maximum))}")
    return reasons


def evaluate_boolean_gate(row: Mapping[str, object], spec: Mapping[str, object]) -> List[str]:
    name = str(spec["name"])
    status = clean(row.get(str(spec["status_column"]))).lower()
    if status != "ok":
        return [f"{name}_status_{status or 'missing'}"]

    if spec["kind"] == "chembl_ring_system":
        has_rings_text = clean(row.get(str(spec["has_rings_column"])))
        if not has_rings_text:
            return ["chembl_ring_system_has_rings_missing"]
        if not truthy(has_rings_text):
            return []  # Required acyclic auto-pass policy.

    value = clean(row.get(str(spec["column"])))
    if not value:
        return [f"{name}_missing"]
    return [] if truthy(value) else [f"{name}_fail"]


def gate_value_for_log(row: Mapping[str, object], spec: Mapping[str, object]) -> str:
    name = str(spec["name"])
    if name == "chembl_ring_system":
        has_rings = clean(row.get(str(spec.get("has_rings_column", ""))))
        if has_rings and not truthy(has_rings):
            return "acyclic_auto_pass"
    return clean(row.get(str(spec["column"])))


def annotate_gate_result(
    row: dict,
    name: str,
    spec: Mapping[str, object],
    *,
    evaluated: bool,
    gate_pass: Optional[bool],
    cumulative_pass: bool,
    reasons: Sequence[str],
    status_override: str = "",
) -> None:
    prefix = f"predocking_gate_{name}"
    status = status_override or clean(row.get(str(spec["status_column"])))
    row[f"{prefix}_evaluated"] = bool_text(evaluated)
    row[f"{prefix}_pass"] = bool_text(bool(gate_pass)) if evaluated and gate_pass is not None else ""
    row[f"{prefix}_cumulative_pass"] = bool_text(cumulative_pass)
    row[f"{prefix}_value"] = gate_value_for_log(row, spec) if evaluated else ""
    row[f"{prefix}_minimum"] = bound_text(spec.get("minimum")) if name in NUMERIC_GATES else ""
    row[f"{prefix}_maximum"] = bound_text(spec.get("maximum")) if name in NUMERIC_GATES else ""
    row[f"{prefix}_required_value"] = "true" if name in BOOLEAN_GATES else ""
    row[f"{prefix}_status"] = status
    row[f"{prefix}_failed_reasons"] = ";".join(clean(reason) for reason in reasons if clean(reason))


def apply_filters(
    rows: List[dict],
    property_records: Mapping[int, Mapping[str, object]],
    active: Sequence[str],
    specs: Mapping[str, Mapping[str, object]],
    summary_csv: Path,
) -> None:
    active_text = ",".join(active)
    for index, row in enumerate(rows):
        row.update(property_records.get(index, {}))
        row["predocking_property_status"] = clean(row.get("variant_2d_status")) or "fail"
        row["predocking_property_message"] = clean(row.get("variant_2d_message"))
        row["predocking_filter_used"] = bool_text(bool(active))
        row["predocking_active_gate_names"] = active_text

        usable, reason = row_is_ligprep_variant(row)
        if not usable:
            row["predocking_filter_status"] = "not_eligible_ligprep"
            row["predocking_filter_pass"] = "false"
            row["predocking_filter_failed_reasons"] = reason
            row["eligible_for_docking"] = "false"
            for name in active:
                annotate_gate_result(
                    row,
                    name,
                    specs[name],
                    evaluated=False,
                    gate_pass=None,
                    cumulative_pass=False,
                    reasons=[reason],
                    status_override="not_evaluated_ligprep_ineligible",
                )
            continue

        variant_file = resolve_variant_file(row, summary_csv)
        if variant_file is None or not variant_file.is_file():
            row["predocking_filter_status"] = "complete"
            row["predocking_filter_pass"] = "false"
            row["predocking_filter_failed_reasons"] = "variant_file_missing"
            row["eligible_for_docking"] = "false"
            for name in active:
                annotate_gate_result(
                    row,
                    name,
                    specs[name],
                    evaluated=False,
                    gate_pass=None,
                    cumulative_pass=False,
                    reasons=["variant_file_missing"],
                    status_override="not_evaluated_variant_file_missing",
                )
            continue

        all_reasons: List[str] = []
        cumulative_pass = True
        for name in active:
            spec = specs[name]
            if name in NUMERIC_GATES:
                gate_reasons = evaluate_numeric_gate(row, spec)
            else:
                gate_reasons = evaluate_boolean_gate(row, spec)
            gate_pass = not gate_reasons
            cumulative_pass = cumulative_pass and gate_pass
            annotate_gate_result(
                row,
                name,
                spec,
                evaluated=True,
                gate_pass=gate_pass,
                cumulative_pass=cumulative_pass,
                reasons=gate_reasons,
            )
            all_reasons.extend(gate_reasons)

        row["predocking_filter_status"] = "complete"
        row["predocking_filter_pass"] = bool_text(cumulative_pass)
        row["predocking_filter_failed_reasons"] = ";".join(all_reasons)
        row["eligible_for_docking"] = bool_text(cumulative_pass)


def build_predocking_gate_log(
    rows: Sequence[Mapping[str, object]],
    active: Sequence[str],
    specs: Mapping[str, Mapping[str, object]],
) -> List[dict]:
    output: List[dict] = []
    seen_variants = set()
    for row in rows:
        usable, _reason = row_is_ligprep_variant(row)
        if not usable:
            continue
        variant_name = clean(row.get("variant_name")) or clean(row.get("prepared_name"))
        if not variant_name or variant_name in seen_variants:
            continue
        seen_variants.add(variant_name)
        for gate_index, name in enumerate(active, start=1):
            spec = specs[name]
            prefix = f"predocking_gate_{name}"
            output.append({
                "parent_index": clean(row.get("parent_index")),
                "parent_name": clean(row.get("parent_name")),
                "parent_smiles_noh": clean(row.get("parent_smiles_noh")),
                "molecule_index": clean(row.get("molecule_index")),
                "molecule_name": clean(row.get("molecule_name")),
                "variant_index": clean(row.get("variant_index")),
                "variant_name": variant_name,
                "prepared_name": clean(row.get("prepared_name")),
                "variant_file": clean(row.get("variant_file")),
                "gate_order_index": str(gate_index),
                "gate_stage": "predocking",
                "gate_name": name,
                "gate_column": clean(spec.get("column")),
                "gate_status_column": clean(spec.get("status_column")),
                "gate_status": clean(row.get(f"{prefix}_status")),
                "gate_value": clean(row.get(f"{prefix}_value")),
                "gate_min": clean(row.get(f"{prefix}_minimum")),
                "gate_max": clean(row.get(f"{prefix}_maximum")),
                "gate_required_value": clean(row.get(f"{prefix}_required_value")),
                "gate_evaluated": clean(row.get(f"{prefix}_evaluated")),
                "gate_pass": clean(row.get(f"{prefix}_pass")),
                "cumulative_pass": clean(row.get(f"{prefix}_cumulative_pass")),
                "failed_reason": clean(row.get(f"{prefix}_failed_reasons")),
            })
    return output


def summarize_gate_log(gate_rows: Sequence[Mapping[str, object]]) -> List[dict]:
    output: List[dict] = []
    ordered_names: List[str] = []
    by_name: Dict[str, List[Mapping[str, object]]] = {}
    for row in gate_rows:
        name = clean(row.get("gate_name"))
        if name not in by_name:
            by_name[name] = []
            ordered_names.append(name)
        by_name[name].append(row)
    for name in ordered_names:
        rows_for_gate = by_name[name]
        first = rows_for_gate[0]
        evaluated = [row for row in rows_for_gate if truthy(row.get("gate_evaluated"))]
        output.append({
            "gate_order_index": clean(first.get("gate_order_index")),
            "gate_stage": clean(first.get("gate_stage")),
            "gate_name": name,
            "gate_min": clean(first.get("gate_min")),
            "gate_max": clean(first.get("gate_max")),
            "gate_required_value": clean(first.get("gate_required_value")),
            "variant_count": str(len(rows_for_gate)),
            "evaluated_count": str(len(evaluated)),
            "gate_pass_count": str(sum(1 for row in evaluated if truthy(row.get("gate_pass")))),
            "gate_fail_count": str(sum(1 for row in evaluated if not truthy(row.get("gate_pass")))),
            "not_evaluated_count": str(len(rows_for_gate) - len(evaluated)),
            "cumulative_pass_count": str(sum(1 for row in rows_for_gate if truthy(row.get("cumulative_pass")))),
            "cumulative_fail_count": str(sum(1 for row in rows_for_gate if not truthy(row.get("cumulative_pass")))),
        })
    return output


def failure_counts(rows: Sequence[Mapping[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        for reason in clean(row.get("predocking_filter_failed_reasons")).split(";"):
            reason = clean(reason)
            if reason:
                counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def gate_report(active: Sequence[str], specs: Mapping[str, Mapping[str, object]]) -> List[dict]:
    output: List[dict] = []
    for name in active:
        spec = specs[name]
        report = {
            "name": name,
            "column": spec["column"],
            "status_column": spec["status_column"],
            "kind": spec["kind"],
        }
        if name in NUMERIC_GATES:
            report.update({
                "minimum": spec["minimum"],
                "maximum": spec["maximum"],
                "pass_rule": "inclusive range",
            })
        elif name == "chembl_ring_system":
            report.update({
                "has_rings_column": spec["has_rings_column"],
                "pass_rule": "acyclic passes; ring-containing requires chembl_ring_system_pass=true",
            })
        else:
            report["pass_rule"] = "truthy value required"
        output.append(report)
    return output


def run(args: argparse.Namespace) -> dict:
    summary_csv = args.summary_csv.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir else summary_csv.parent / DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_sdf = args.ref_sdf.expanduser().resolve() if args.ref_sdf else None
    if ref_sdf and not ref_sdf.is_file():
        raise FileNotFoundError(f"Reference SDF not found: {ref_sdf}")

    specs = make_gate_specs(args)
    active = parse_active_gates(args.active_gates) if clean(args.active_gates) else infer_active_gates(args, specs)
    validate_active_gates(active, specs, ref_sdf)

    rows, original_fields = read_csv(summary_csv)
    if not rows:
        raise ValueError(f"Master summary has no rows: {summary_csv}")

    backup = out_dir / "summary_before_predocking_filter.csv"
    if not backup.exists() or args.overwrite_backup:
        shutil.copy2(summary_csv, backup)

    properties = calculate_properties(
        rows=rows,
        summary_csv=summary_csv,
        ref_sdf=ref_sdf,
        workers=args.n_workers,
    )
    apply_filters(rows, properties, active, specs, summary_csv)

    fields = merged_fields(original_fields, rows, list(VARIANT_2D_FIELDS) + FILTER_FIELDS)
    write_csv_atomic(summary_csv, rows, fields)

    audit_fields = merged_fields(ID_FIELDS, rows, list(VARIANT_2D_FIELDS) + FILTER_FIELDS)
    usable_rows = [row for row in rows if row_is_ligprep_variant(row)[0]]
    write_csv_atomic(out_dir / "variant_properties.csv", usable_rows, audit_fields)

    passed = [row for row in usable_rows if truthy(row.get("eligible_for_docking"))]
    failed = [row for row in usable_rows if not truthy(row.get("eligible_for_docking"))]
    write_csv_atomic(out_dir / "predocking_pass_variants.csv", passed, fields)
    write_csv_atomic(out_dir / "predocking_fail_variants.csv", failed, fields)

    gate_log_rows = build_predocking_gate_log(usable_rows, active, specs)
    gate_summary_rows = summarize_gate_log(gate_log_rows)
    gate_log_csv = out_dir / "predocking_gate_pass_log.csv"
    gate_summary_csv = out_dir / "predocking_gate_pass_summary.csv"
    write_csv_atomic(gate_log_csv, gate_log_rows, PREDOCKING_GATE_LOG_FIELDS)
    write_csv_atomic(gate_summary_csv, gate_summary_rows, GATE_PASS_SUMMARY_FIELDS)

    property_status_counts: Dict[str, int] = {}
    chembl_status_counts: Dict[str, int] = {}
    charge_property_complete_count = 0
    heavy_atom_property_complete_count = 0
    stereocenter_property_complete_count = 0
    structural_alert_property_complete_count = 0
    for row in usable_rows:
        pstatus = clean(row.get("predocking_property_status")) or "missing"
        property_status_counts[pstatus] = property_status_counts.get(pstatus, 0) + 1
        cstatus = clean(row.get("chembl_check_status")) or "missing"
        chembl_status_counts[cstatus] = chembl_status_counts.get(cstatus, 0) + 1
        if (
            clean(row.get("rdkit_formal_charge")) != ""
            and clean(row.get("rdkit_cation_count")) != ""
        ):
            charge_property_complete_count += 1
        if clean(row.get("rdkit_heavy_atom_count")) != "":
            heavy_atom_property_complete_count += 1
        if (
            clean(row.get("rdkit_stereocenter_count")) != ""
            and clean(row.get("rdkit_stereocenter_assigned_count")) != ""
            and clean(row.get("rdkit_stereocenter_unassigned_count")) != ""
        ):
            stereocenter_property_complete_count += 1
        structural_status = clean(row.get("rdkit_structural_alerts_status")).lower()
        if structural_status not in {"", "not_calculated"}:
            structural_alert_property_complete_count += 1

    summary = {
        "status": "ok",
        "script": "pre_docking_filter.py",
        "script_version": SCRIPT_VERSION,
        "summary_csv": str(summary_csv),
        "summary_backup": str(backup),
        "out_dir": str(out_dir),
        "reference_sdf": str(ref_sdf) if ref_sdf else "",
        "all_pose_independent_properties_requested_for_every_variant": True,
        "formal_charge_and_cation_count_calculated_for_every_variant": (
            charge_property_complete_count == len(usable_rows)
        ),
        "heavy_atom_count_calculated_for_every_variant": (
            heavy_atom_property_complete_count == len(usable_rows)
        ),
        "stereocenter_counts_calculated_for_every_variant": (
            stereocenter_property_complete_count == len(usable_rows)
        ),
        "stereocenter_count_definition": (
            "modern RDKit FindMolChiralCenters(useLegacyImplementation=False); "
            "tetrahedral atom centers; assigned + unassigned"
        ),
        "structural_alerts_calculated_for_every_variant": (
            structural_alert_property_complete_count == len(usable_rows)
        ),
        "structural_alert_catalogs": ["PAINS_A", "PAINS_B", "PAINS_C", "NIH"],
        "structural_alert_gate_pass_rule": "no hits in any of the four catalogs",
        "chembl_calculated_for_every_variant": True,
        "filter_used": bool(active),
        "active_gate_names": list(active),
        "active_gate_definitions": gate_report(active, specs),
        "counts": {
            "master_rows": len(rows),
            "ligprep_usable_variants": len(usable_rows),
            "charge_property_complete_count": charge_property_complete_count,
            "heavy_atom_property_complete_count": heavy_atom_property_complete_count,
            "stereocenter_property_complete_count": stereocenter_property_complete_count,
            "structural_alert_property_complete_count": structural_alert_property_complete_count,
            "property_status_counts": property_status_counts,
            "chembl_status_counts": chembl_status_counts,
            "predocking_pass_variants": len(passed),
            "predocking_fail_variants": len(failed),
            "eligible_for_docking": len(passed),
            "predocking_gate_log_rows": len(gate_log_rows),
        },
        "failure_reason_counts": failure_counts(usable_rows),
        "gate_pass_summary": gate_summary_rows,
        "outputs": {
            "variant_properties_csv": str(out_dir / "variant_properties.csv"),
            "predocking_pass_csv": str(out_dir / "predocking_pass_variants.csv"),
            "predocking_fail_csv": str(out_dir / "predocking_fail_variants.csv"),
            "predocking_gate_pass_log_csv": str(gate_log_csv),
            "predocking_gate_pass_summary_csv": str(gate_summary_csv),
            "summary_json": str(out_dir / "predocking_filter_summary.json"),
        },
    }
    write_json_atomic(out_dir / "predocking_filter_summary.json", summary)

    print("=" * 88)
    print("PRE-DOCKING FILTER COMPLETE")
    print("=" * 88)
    print(f"Master summary:           {summary_csv}")
    print(f"Output directory:         {out_dir}")
    print(f"Active gates:             {','.join(active) or '(none)'}")
    print(f"Eligible for docking:     {len(passed)}")
    print(f"Rejected before docking:  {len(failed)}")
    print(f"Gate pass log:            {gate_log_csv}")
    print(f"Gate pass summary:        {gate_summary_csv}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate every LigPrep-variant property and apply active pre-docking gates."
    )
    parser.add_argument("--summary_csv", "--master_csv", dest="summary_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--ref_sdf", type=Path, default=None)
    parser.add_argument("--active_gates", default="")

    parser.add_argument("--mw_min", "--rdkit_mw_min", type=float, default=None)
    parser.add_argument("--mw_max", "--rdkit_mw_max", type=float, default=None)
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
    parser.add_argument("--clogp_min", "--rdkit_clogp_min", type=float, default=None)
    parser.add_argument("--clogp_max", "--rdkit_clogp_max", type=float, default=None)
    parser.add_argument("--tpsa_min", "--rdkit_tpsa_min", type=float, default=None)
    parser.add_argument("--tpsa_max", "--rdkit_tpsa_max", type=float, default=None)
    parser.add_argument("--hbd_min", "--rdkit_hbd_min", "--hbond_donors_min", type=float, default=None)
    parser.add_argument("--hbd_max", "--rdkit_hbd_max", "--hbond_donors_max", type=float, default=None)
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
        "--rotatable_bonds_min", "--rotatable_bond_min", "--rotb_min",
        "--rdkit_rotatable_bonds_min", type=float, default=None,
    )
    parser.add_argument(
        "--rotatable_bonds_max", "--rotatable_bond_max", "--rotb_max",
        "--rdkit_rotatable_bonds_max", type=float, default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_min", "--max_consecutive_rotatable_bonds_min",
        "--consecutive_rotb_min", type=float, default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_max", "--max_consecutive_rotatable_bonds_max",
        "--consecutive_rotb_max", type=float, default=None,
    )
    parser.add_argument("--qed_min", "--rdkit_qed_min", type=float, default=None)
    parser.add_argument("--qed_max", "--rdkit_qed_max", type=float, default=None)
    parser.add_argument("--sa_score_min", "--sa_min", "--rdkit_sa_score_min", type=float, default=None)
    parser.add_argument("--sa_score_max", "--sa_max", "--rdkit_sa_score_max", type=float, default=None)
    parser.add_argument(
        "--ecfp4_similarity_min", "--ecfp4_min", "--ecfp4_ref_similarity_min",
        type=float, default=None,
    )
    parser.add_argument(
        "--ecfp4_similarity_max", "--ecfp4_max", "--ecfp4_ref_similarity_max",
        type=float, default=None,
    )

    parser.add_argument(
        "--require_no_structural_alerts",
        "--require_structural_alerts_pass",
        action="store_true",
        help=(
            "Static boolean gate: pass only when RDKit PAINS_A, PAINS_B, "
            "PAINS_C, and NIH all report zero structural-alert hits."
        ),
    )
    parser.add_argument("--require_boiled_egg_yolk", action="store_true")
    parser.add_argument(
        "--require_chembl_ring_system", "--require_chembl_ring_check",
        action="store_true",
    )
    parser.add_argument("--require_chembl_lacan", action="store_true")
    parser.add_argument("--require_chembl_ring_lacan", action="store_true")

    parser.add_argument("--n_workers", type=int, default=1)
    parser.add_argument("--overwrite_backup", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.n_workers < 1:
        raise ValueError("--n_workers must be at least 1.")
    for name, value in [
        ("--heavy_atom_count_min", args.heavy_atom_count_min),
        ("--heavy_atom_count_max", args.heavy_atom_count_max),
        ("--stereocenter_count_min", args.stereocenter_count_min),
        ("--stereocenter_count_max", args.stereocenter_count_max),
        ("--cation_count_min", args.cation_count_min),
        ("--cation_count_max", args.cation_count_max),
    ]:
        if value is not None and value < 0:
            raise ValueError(f"{name} must be >= 0: {value}")
    run(args)


if __name__ == "__main__":
    main()