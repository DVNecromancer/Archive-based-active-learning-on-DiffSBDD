"""
Upper-level active-learning loop controller for DiffSBDD.

This script only orchestrates the lower-level tools:

1. AL_scoring.py
   Sampling -> LigPrep -> pre-docking properties/filter -> docking
   -> optional controlled interaction -> optional shape -> selection

   All pose-independent properties are calculated for every LigPrep variant.
   Active pre-docking gates control rejection only. Docking scores are always
   retained for successful poses; controlled-interaction analysis and shape remain optional.

2. process_training_data.py
   selected_best_poses.csv + selected SDF poses -> DiffSBDD train/validation NPZ files

3. fine_tuning.py / fine_tunning.py / finetune_al_round.py
   previous checkpoint/config + current training data -> next checkpoint/config

The loop automatically carries checkpoint/config state forward between rounds.

Resume design:
- This script handles round-level resume.
- AL_scoring.py handles within-round stage resume.
- docking.py handles docking-level resume and skips finished variants.
- docking.py always owns the custom required-interaction pass/fail annotation when required_mode=explicit.
- controlled_interaction.py evaluates only required-passing poses when configured.

Selection-gate design:
- variant_properties.py calculates all pose-independent LigPrep-variant properties.
- pre_docking_filter.py applies only the active pre-docking hard gates.
- shape_similarity.py writes pose-level 3D shape fields only when enabled.
- Required interaction remains active independently in every round when configured.
- With --gate_order, this outer loop owns a persistent between-round curriculum.
  One cumulative gate batch is active per round. When selected_variant_count reaches
  the configured target, at most one new batch becomes active in the next round.
- Without --gate_order, all explicitly enabled hard gates remain static every round.

Training-split design:
- trainer.fit uses train.npz and val.npz only. test.npz is optional.
- The default real-run split is random 90% train / 10% validation / 0% test.

Training-pocket design:
- process_training_data.py receives the same --ref_ligand or --resi_list used for
  generation and constructs one fixed receptor pocket for all training examples.
- With --ref_ligand, the pocket is defined once using --training_dist_cutoff.

Loss-logging design:
- fine_tuning.py writes epoch-level losses to
  round_XXX/08_finetune/training_loss_history.csv.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


AL_STAGE_ALIASES = {
    "auto": "auto",
    "1": "sampling",
    "sampling": "sampling",
    "sample": "sampling",
    "generation": "sampling",
    "generate": "sampling",
    "2": "ligprep",
    "ligprep": "ligprep",
    "ligand_prep": "ligprep",
    "ligandprep": "ligprep",
    "3": "predocking",
    "predocking": "predocking",
    "pre_docking": "predocking",
    "pre_docking_filter": "predocking",
    "predocking_filter": "predocking",
    "property_filter": "predocking",
    "4": "docking",
    "docking": "docking",
    "dock": "docking",
    "5": "controlled",
    "controlled": "controlled",
    "controlled_interaction": "controlled",
    "controlled_interactions": "controlled",
    "interaction": "controlled",
    "6": "shape",
    "shape": "shape",
    "shape_similarity": "shape",
    "7": "selection",
    "selection": "selection",
    "score": "selection",
    "scoring": "selection",
    "cleanup": "selection",
}

OUTER_STAGE_ALIASES = {
    "8": "process_training",
    "process_training": "process_training",
    "process_training_data": "process_training",
    "training_data": "process_training",
    "make_training_data": "process_training",
    "dataset": "process_training",
    "9": "fine_tuning",
    "fine_tuning": "fine_tuning",
    "fine_tunning": "fine_tuning",
    "finetune": "fine_tuning",
    "finetuning": "fine_tuning",
    "training": "fine_tuning",
}

ROUND_RE = re.compile(r"^round_(\d+)$")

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

    # Separate ChEMBL gates.
    #
    # Ring-system gate:
    #   - acyclic variants pass automatically
    #   - ring-containing variants require chembl_ring_system_pass=true
    #
    # LACAN gate:
    #   - requires chembl_lacan_pass=true
    #
    # Combined gate:
    #   - retained for backward-compatible/future runs
    "chembl_ring_system": "chembl_ring_system",
    "chembl_ring": "chembl_ring_system",
    "chembl_rings": "chembl_ring_system",
    "chembl_ring_check": "chembl_ring_system",
    "ring_system": "chembl_ring_system",
    "ring_system_check": "chembl_ring_system",

    "chembl_lacan": "chembl_lacan",
    "lacan": "chembl_lacan",
    "lacan_check": "chembl_lacan",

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


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_round_funnel_counts(round_dir: Path) -> dict:
    """Collect the main pre- and post-docking funnel counts for reporting."""
    selection_path = round_dir / "06_selection" / "selection_summary.json"
    docking_path = round_dir / "03_docking" / "docking_summary.json"

    selection = read_json(selection_path) if selection_path.is_file() else {}
    docking = read_json(docking_path) if docking_path.is_file() else {}
    docking_counts = docking.get("counts", docking)

    def as_int(value) -> int:
        try:
            return int(value)
        except Exception:
            return 0

    return {
        "ligprep_variant_count": as_int(
            selection.get(
                "ligprep_variant_count",
                docking_counts.get("ligprep_variant_count", 0),
            )
        ),
        "predocking_pass_variant_count": as_int(
            selection.get(
                "predocking_pass_variant_count",
                docking_counts.get("predocking_pass_variant_count", 0),
            )
        ),
        "predocking_fail_variant_count": as_int(
            selection.get(
                "predocking_fail_variant_count",
                docking_counts.get("predocking_fail_variant_count", 0),
            )
        ),
        "docking_submitted_variant_count": as_int(
            docking_counts.get("docking_submitted_variant_count", 0)
        ),
        "docking_success_variant_count": as_int(
            docking_counts.get("docking_success_variant_count", 0)
        ),
        "docking_failed_variant_count": as_int(
            docking_counts.get("docking_failed_variant_count", 0)
        ),
        "postdocking_eligible_variant_count": as_int(
            selection.get("eligible_variant_count", 0)
        ),
        "selected_variant_count": as_int(
            selection.get("selected_variant_count", 0)
        ),
    }


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file or does not exist: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} is not a directory or does not exist: {path}")


def add_if(cmd: List[str], flag: str, value) -> None:
    if value is None:
        return
    if isinstance(value, str) and value == "":
        return
    cmd.extend([flag, str(value)])


def add_bool(cmd: List[str], flag: str, value: bool) -> None:
    if value:
        cmd.append(flag)


def archive_training_enabled(args: argparse.Namespace) -> bool:
    return clean_str(getattr(args, "archive_training_mode", "cumulative_filter_pass")) != "disabled"


def archive_dir_path(args: argparse.Namespace) -> Path:
    return args.run_dir / "archive"


def archive_csv_path(args: argparse.Namespace) -> Path:
    return archive_dir_path(args) / "archive_selected_best_poses.csv"


def archive_state_json_path(args: argparse.Namespace) -> Path:
    return archive_dir_path(args) / "archive_state.json"


def archive_files_dir_path(args: argparse.Namespace) -> Path:
    return archive_dir_path(args) / "files"


def validate_range_pair(min_value, max_value, label: str) -> None:
    if min_value is not None and max_value is not None and min_value > max_value:
        raise ValueError(f"{label} min cannot be greater than max: {min_value} > {max_value}")


def normalize_gate_order_name(raw_name: str) -> str:
    key = clean_str(raw_name).lower().replace("-", "_").replace(" ", "_")
    if key in GATE_ORDER_ALIASES:
        return GATE_ORDER_ALIASES[key]
    allowed = ", ".join(sorted(set(GATE_ORDER_ALIASES.values())))
    raise ValueError(
        f"Unknown gate name '{raw_name}' in --gate_order. Allowed gate names are: {allowed}"
    )


def parse_gate_order_schedule(text: str) -> List[dict]:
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
                f"Bad gate order item '{item}'. Expected gate_name_1, for example "
                "HBD_1,boiled_egg_yolk_1,docking_score_2."
            )

        gate_name = normalize_gate_order_name(match.group("gate"))
        batch_number = int(match.group("batch"))
        if gate_name in seen:
            raise ValueError(f"Gate '{gate_name}' appears more than once in --gate_order.")
        seen.add(gate_name)
        batches.setdefault(batch_number, []).append(gate_name)

    if not batches:
        raise ValueError("--gate_order was provided, but no valid gate items were parsed.")

    return [
        {"batch": batch_number, "gates": batches[batch_number]}
        for batch_number in sorted(batches)
    ]


def gate_names_through_batch(schedule: List[dict], active_batch: int) -> List[str]:
    names: List[str] = []
    for item in schedule:
        if int(item["batch"]) > int(active_batch):
            break
        for gate_name in item["gates"]:
            if gate_name not in names:
                names.append(gate_name)
    return names


def gate_names_in_batch(schedule: List[dict], batch: Optional[int]) -> List[str]:
    if batch is None:
        return []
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


def dynamic_gate_config(args: argparse.Namespace, active_batch: Optional[int]) -> dict:
    if not args.gate_order_batches:
        return {
            "enabled": False,
            "gate_order": "",
            "gate_batches": [],
            "active_gate_batch": None,
            "active_gate_names": [],
            "target_mode": "",
            "target_value": None,
        }
    return {
        "enabled": True,
        "scope": "between_rounds",
        "gate_order": args.gate_order,
        "gate_batches": args.gate_order_batches,
        "active_gate_batch": int(active_batch),
        "active_gate_names": gate_names_through_batch(args.gate_order_batches, int(active_batch)),
        "target_mode": args.gate_order_target_mode,
        "target_value": args.gate_order_target_value,
        "maximum_batch_advances_per_round": 1,
        "transition_rule": "selected_variant_count >= target_count",
        "transition_timing": "next_round_after_successful_round_completion",
    }


def read_round_dynamic_gate_result(
    args: argparse.Namespace,
    round_dir: Path,
    expected_active_batch: Optional[int],
) -> dict:
    selection_summary_json = round_dir / "06_selection" / "selection_summary.json"
    require_file(selection_summary_json, "AL_scoring selection_summary.json")
    selection_summary = read_json(selection_summary_json)
    info = selection_summary.get("dynamic_gate_info", {})

    if not args.gate_order_batches:
        return {
            "enabled": False,
            "active_gate_batch": None,
            "active_gate_names": [],
            "selected_variant_count": int(selection_summary.get("selected_variant_count", 0)),
            "eligible_variant_count": int(selection_summary.get("eligible_variant_count", 0)),
            "threshold_reached": False,
            "next_gate_batch": None,
            "next_gate_names": [],
            "advance_recommended_for_next_round": False,
        }

    if not info.get("enabled", False):
        raise RuntimeError(
            f"Dynamic gate schedule is enabled in the outer loop, but {selection_summary_json} "
            "does not contain enabled dynamic_gate_info."
        )

    recorded_schedule = info.get("gate_batches", [])
    if recorded_schedule and recorded_schedule != args.gate_order_batches:
        raise RuntimeError(
            f"Dynamic gate schedule mismatch in {selection_summary_json}. "
            f"Recorded schedule: {recorded_schedule}; current schedule: {args.gate_order_batches}."
        )

    used_batch = int(info.get("active_gate_batch"))
    if expected_active_batch is not None and used_batch != int(expected_active_batch):
        raise RuntimeError(
            f"Round gate-state mismatch: outer loop expected batch {expected_active_batch}, "
            f"but AL_scoring reported batch {used_batch} in {selection_summary_json}."
        )

    selected_count = int(info.get("selected_variant_count", selection_summary.get("selected_variant_count", 0)))
    target_count = int(info.get("target_count"))
    threshold_reached = selected_count >= target_count
    computed_next = next_gate_batch(args.gate_order_batches, used_batch)
    advance = bool(threshold_reached and computed_next is not None)

    return {
        "enabled": True,
        "scope": "between_rounds",
        "active_gate_batch": used_batch,
        "active_gate_names": gate_names_through_batch(args.gate_order_batches, used_batch),
        "new_gates_in_active_batch": gate_names_in_batch(args.gate_order_batches, used_batch),
        "selected_variant_count": selected_count,
        "eligible_variant_count": int(info.get("eligible_variant_count", selection_summary.get("eligible_variant_count", 0))),
        "target_mode": info.get("target_mode", args.gate_order_target_mode),
        "target_value": info.get("target_value", args.gate_order_target_value),
        "target_count": target_count,
        "threshold_reached": threshold_reached,
        "next_gate_batch": computed_next,
        "next_gate_names": gate_names_in_batch(args.gate_order_batches, computed_next),
        "advance_recommended_for_next_round": advance,
        "active_gate_batch_for_next_round": computed_next if advance else used_batch,
        "maximum_batch_advances_per_round": 1,
    }


def active_batch_after_completed_round(
    schedule: List[dict],
    active_batch: int,
    selected_variant_count: int,
    target_count: int,
) -> int:
    """Pure helper used by the loop and targeted tests."""
    if int(selected_variant_count) < int(target_count):
        return int(active_batch)
    following = next_gate_batch(schedule, int(active_batch))
    return int(following) if following is not None else int(active_batch)


def _read_recorded_active_batch(round_dir: Path) -> Optional[int]:
    candidates = [
        round_dir / "06_selection" / "selection_summary.json",
        round_dir / "active_learning_loop_round_input.json",
        round_dir / "active_learning_loop_round_summary.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = read_json(path)
        except Exception:
            continue
        blocks = [
            data.get("dynamic_gate_info", {}),
            data.get("dynamic_gate_state", {}),
            data.get("dynamic_gate_result", {}),
        ]
        for block in blocks:
            if isinstance(block, dict) and block.get("active_gate_batch") is not None:
                return int(block["active_gate_batch"])
    return None


def resolve_active_gate_batch_for_start(
    args: argparse.Namespace,
    first_round_to_run: int,
) -> Optional[int]:
    if not args.gate_order_batches:
        return None

    first_batch = int(args.gate_order_batches[0]["batch"])

    # When resuming inside an already-started round, preserve the exact gate
    # stage recorded for that round. It must not be advanced a second time.
    if args.resume:
        resumed_round_dir = args.run_dir / f"round_{first_round_to_run:03d}"
        recorded = _read_recorded_active_batch(resumed_round_dir)
        if recorded is not None:
            return recorded

    active_batch = first_batch
    for round_idx in range(args.start_round_index, first_round_to_run):
        round_dir = args.run_dir / f"round_{round_idx:03d}"
        round_summary_json = round_dir / "active_learning_loop_round_summary.json"
        selection_summary_json = round_dir / "06_selection" / "selection_summary.json"

        if not round_summary_json.is_file():
            raise RuntimeError(
                f"Cannot reconstruct dynamic gate state for round {first_round_to_run}: "
                f"prior round {round_idx} has no successful round summary at {round_summary_json}. "
                f"Resume the incomplete prior round instead of starting a later round."
            )

        try:
            round_summary = read_json(round_summary_json)
            if round_summary.get("status") != "ok":
                raise RuntimeError(
                    f"prior round summary status is {round_summary.get('status')!r}, not 'ok'"
                )

            result = round_summary.get("dynamic_gate_result", {})
            if result.get("enabled", False):
                recorded_schedule = round_summary.get("dynamic_gate_state", {}).get("gate_batches", [])
                if recorded_schedule and recorded_schedule != args.gate_order_batches:
                    raise RuntimeError(
                        f"recorded schedule {recorded_schedule} does not match current "
                        f"schedule {args.gate_order_batches}"
                    )
                used_batch = int(result.get("active_gate_batch", active_batch))
                selected_count = int(result.get("selected_variant_count", 0))
                target_count = int(result.get("target_count"))
            else:
                if not selection_summary_json.is_file():
                    raise RuntimeError(
                        f"missing both dynamic_gate_result and {selection_summary_json}"
                    )
                selection_data = read_json(selection_summary_json)
                info = selection_data.get("dynamic_gate_info", {})
                if not info.get("enabled", False):
                    raise RuntimeError("prior round has no enabled dynamic gate information")
                recorded_schedule = info.get("gate_batches", [])
                if recorded_schedule and recorded_schedule != args.gate_order_batches:
                    raise RuntimeError(
                        f"recorded schedule {recorded_schedule} does not match current "
                        f"schedule {args.gate_order_batches}"
                    )
                used_batch = int(info.get("active_gate_batch", active_batch))
                selected_count = int(
                    info.get("selected_variant_count", selection_data.get("selected_variant_count", 0))
                )
                target_count = int(info.get("target_count"))

            active_batch = active_batch_after_completed_round(
                args.gate_order_batches,
                used_batch,
                selected_count,
                target_count,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not reconstruct dynamic gate state from completed round {round_idx}: {exc}"
            ) from exc

    return active_batch


def descriptor_filter_config(args: argparse.Namespace) -> List[dict]:
    """Return every configured numeric pre-docking range."""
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
        ("sa_score", "rdkit_sa_score", "SA score", args.sa_score_min, args.sa_score_max),
        (
            "ecfp4_similarity",
            "ecfp4_unfolded_bit_tanimoto_to_ref",
            "Unfolded bit-based ECFP4 similarity to reference",
            args.ecfp4_similarity_min,
            args.ecfp4_similarity_max,
        ),
    ]

    out: List[dict] = []
    for key, column, label, min_value, max_value in specs:
        if min_value is None and max_value is None:
            continue
        out.append(
            {
                "key": key,
                "column": column,
                "label": label,
                "min": min_value,
                "max": max_value,
                "stage": "predocking",
            }
        )
    return out


def selection_gate_config(args: argparse.Namespace) -> List[dict]:
    """Return all requested hard gates with their execution stage."""
    gates = list(descriptor_filter_config(args))

    if args.require_boiled_egg_yolk:
        gates.append(
            {
                "key": "boiled_egg_yolk",
                "column": "boiled_egg_in_bbb_yolk",
                "label": "BOILED-Egg BBB yolk",
                "required_value": True,
                "stage": "predocking",
            }
        )

    if args.require_no_structural_alerts:
        gates.append(
            {
                "key": "structural_alerts",
                "column": "rdkit_structural_alerts_pass",
                "label": "RDKit PAINS_A/B/C + NIH structural-alert gate",
                "required_value": True,
                "pass_rule": "zero hits across PAINS_A, PAINS_B, PAINS_C, and NIH",
                "stage": "predocking",
            }
        )

    if args.require_chembl_ring_system:
        gates.append(
            {
                "key": "chembl_ring_system",
                "column": "chembl_ring_system_pass",
                "label": "ChEMBL ring-system gate",
                "required_value": True,
                "acyclic_policy": "pass",
                "stage": "predocking",
            }
        )

    if args.require_chembl_lacan:
        gates.append(
            {
                "key": "chembl_lacan",
                "column": "chembl_lacan_pass",
                "label": "ChEMBL LACAN gate",
                "required_value": True,
                "lacan_threshold": 0.05,
                "stage": "predocking",
            }
        )

    if args.require_chembl_ring_lacan:
        gates.append(
            {
                "key": "chembl_ring_lacan",
                "column": "chembl_combined_gate_pass",
                "label": "Combined ChEMBL ring-system and LACAN gate",
                "required_value": True,
                "lacan_threshold": 0.05,
                "acyclic_ring_policy": "pass",
                "stage": "predocking",
            }
        )

    if args.controlled_interaction:
        gates.append(
            {
                "key": "controlled_interaction",
                "column": "controlled_interaction_pass",
                "label": "Controlled receptor interaction",
                "required_value": True,
                "definitions": list(args.controlled_interaction),
                "mode": args.controlled_interaction_mode,
                "stage": "postdocking",
                "execution_order": "after required interaction, before representative-pose selection",
            }
        )

    if args.docking_score_min is not None:
        gates.append(
            {
                "key": "docking_score",
                "column": "variant_final_docking_score",
                "label": "Representative-pose docking score",
                "rule": "value <= threshold",
                "threshold": args.docking_score_min,
                "stage": "postdocking",
            }
        )

    return gates


def normalize_stage_key(value: str) -> str:
    return clean_str(value).lower().replace("-", "_").replace(" ", "_")


def resolve_resume_target(value: str) -> Tuple[str, str]:
    """
    Returns:
        loop_stage, al_resume_from

    loop_stage:
        al_scoring
        process_training
        fine_tuning

    al_resume_from:
        auto, sampling, ligprep, predocking, docking, controlled, shape, selection
    """
    key = normalize_stage_key(value)

    if key in AL_STAGE_ALIASES:
        return "al_scoring", AL_STAGE_ALIASES[key]

    if key in OUTER_STAGE_ALIASES:
        return OUTER_STAGE_ALIASES[key], "selection"

    allowed = sorted(set(AL_STAGE_ALIASES) | set(OUTER_STAGE_ALIASES))
    raise ValueError(
        f"Unknown --resume_from value: {value}. Allowed values include: "
        + ", ".join(allowed)
    )


def parse_round_index_from_dir(round_dir: Path) -> int:
    m = ROUND_RE.match(round_dir.name)
    if not m:
        raise ValueError(
            f"Cannot infer round index from folder name: {round_dir}. "
            "Expected a folder name like round_004."
        )
    return int(m.group(1))


def run_command(
    step_name: str,
    cmd: List[str],
    command_log: List[dict],
    cwd: Optional[Path] = None,
) -> None:
    print()
    print("=" * 100)
    print(f"[STEP] {step_name}")
    print("=" * 100)
    print(" ".join(str(x) for x in cmd))
    print()

    start = time.time()

    proc = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd else None,
    )

    elapsed = time.time() - start

    command_log.append(
        {
            "step": step_name,
            "command": [str(x) for x in cmd],
            "returncode": proc.returncode,
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
        }
    )

    print()
    print(f"[STEP DONE] {step_name} | rc={proc.returncode} | elapsed={fmt_time(elapsed)}")

    if proc.returncode != 0:
        raise RuntimeError(f"Step failed: {step_name}. Return code: {proc.returncode}")


def find_script(
    explicit: Optional[Path],
    tools_dir: Path,
    candidate_names: Sequence[str],
    label: str,
) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        require_file(path, label)
        return path

    for name in candidate_names:
        path = tools_dir / name
        if path.is_file():
            return path.resolve()

    raise FileNotFoundError(
        f"Could not find {label}. Tried:\n"
        + "\n".join(str(tools_dir / name) for name in candidate_names)
    )


def extract_argparse_long_flags(script_path: Path) -> set[str]:
    """Statically collect long options declared by add_argument calls."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_add_argument = (
            isinstance(func, ast.Attribute) and func.attr == "add_argument"
        )
        if not is_add_argument:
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
    """Fail before an expensive stage when caller and callee CLIs disagree."""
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


def validate_initial_paths(args: argparse.Namespace) -> None:
    require_dir(args.repo_dir, "--repo_dir")
    require_file(args.initial_checkpoint, "--initial_checkpoint")
    require_file(args.initial_config, "--initial_config")
    require_dir(args.tools_dir, "--tools_dir")

    require_file(args.pdbfile, "--pdbfile")
    require_file(args.grid_zip, "--grid_zip")
    require_file(args.reference_pose, "--reference_pose")
    require_file(args.receptor_pdb, "--receptor_pdb")

    if args.check_required_saltbridge and args.required_receptor_pdb is not None:
        require_file(args.required_receptor_pdb, "--required_receptor_pdb")

    if args.ref_ligand is not None:
        require_file(args.ref_ligand, "--ref_ligand")

    if args.shape_ref_sdf is not None:
        require_file(args.shape_ref_sdf, "--shape_ref_sdf")

    if args.ecfp4_ref_sdf is not None:
        require_file(args.ecfp4_ref_sdf, "--ecfp4_ref_sdf")

    if args.training_receptor_pdb is not None:
        require_file(args.training_receptor_pdb, "--training_receptor_pdb")

    if args.resume_round_dir is not None:
        require_dir(args.resume_round_dir, "--resume_round_dir")

    if args.resume_checkpoint is not None:
        require_file(args.resume_checkpoint, "--resume_checkpoint")

    if args.resume_config is not None:
        require_file(args.resume_config, "--resume_config")
    if args.schrodinger_run is not None:
        require_file(args.schrodinger_run, "--schrodinger_run")

    if args.finetune_size_distribution_policy == "from_path":
        if args.finetune_size_distribution_path is None:
            raise ValueError(
                "--finetune_size_distribution_policy from_path requires "
                "--finetune_size_distribution_path"
            )
        require_file(args.finetune_size_distribution_path, "--finetune_size_distribution_path")


def build_al_scoring_cmd(
    args: argparse.Namespace,
    round_dir: Path,
    checkpoint: Path,
    scripts: Dict[str, Path],
    active_gate_batch: Optional[int],
    resume_this_round: bool = False,
    al_resume_from: str = "auto",
) -> List[str]:
    cmd = [
        str(args.python_executable),
        str(scripts["al_scoring"]),
        "--round_dir",
        str(round_dir),
        "--tools_dir",
        str(args.tools_dir),
        "--repo_dir",
        str(args.repo_dir),
        "--checkpoint",
        str(checkpoint),
        "--pdbfile",
        str(args.pdbfile),
        "--grid_zip",
        str(args.grid_zip),
        "--reference_pose",
        str(args.reference_pose),
        "--receptor_pdb",
        str(args.receptor_pdb),
        "--target_unique",
        str(args.target_unique),
        "--batch_n",
        str(args.batch_n),
        "--workers",
        str(args.workers),
        "--num_cpu_threads",
        str(args.num_cpu_threads),
        "--max_poses",
        str(args.max_poses),
        "--pose_metrics",
        str(args.pose_metrics),
        "--variant_metrics",
        str(args.variant_metrics),
        "--required_mode",
        str(args.required_mode),
    ]

    if args.no_shape_similarity:
        cmd.append("--no_shape_similarity")

    if resume_this_round:
        if args.no_shape_similarity and al_resume_from == "shape":
            al_resume_from = "selection"
        cmd.extend(["--resume", "--resume_from", str(al_resume_from)])

    if args.ref_ligand is not None:
        cmd.extend(["--ref_ligand", str(args.ref_ligand)])
    else:
        cmd.append("--resi_list")
        cmd.extend([str(x) for x in args.resi_list])

    add_if(cmd, "--shape_ref_sdf", args.shape_ref_sdf)

    add_if(cmd, "--max_batches", args.max_batches)
    add_if(cmd, "--sampling_batch_multiplier", args.sampling_batch_multiplier)
    add_bool(cmd, "--allow_partial_sampling", args.allow_partial_sampling)
    add_if(cmd, "--partial_min_unique", args.partial_min_unique)

    add_if(cmd, "--seed", args.seed)
    add_bool(cmd, "--sanitize_generation", args.sanitize_generation)
    add_bool(cmd, "--relax_generation", args.relax_generation)
    add_bool(cmd, "--all_frags", args.all_frags)
    add_if(cmd, "--num_nodes_lig", args.num_nodes_lig)
    add_if(cmd, "--resamplings", args.resamplings)
    add_if(cmd, "--jump_length", args.jump_length)
    add_if(cmd, "--timesteps", args.timesteps)
    add_if(cmd, "--ecfp4_ref_sdf", args.ecfp4_ref_sdf)
    add_if(cmd, "--ecfp4_nbits", args.ecfp4_nbits)
    add_bool(cmd, "--no_ecfp4_similarity", args.no_ecfp4_similarity)
    add_bool(cmd, "--keep_raw_batches", args.keep_raw_batches)
    add_bool(cmd, "--parallel_sampling", args.parallel_sampling)
    add_if(cmd, "--sampling_gpus", args.sampling_gpus)
    add_if(cmd, "--parallel_initial_oversample_factor", args.parallel_initial_oversample_factor)
    add_if(cmd, "--parallel_fill_oversample_factor", args.parallel_fill_oversample_factor)
    add_if(cmd, "--parallel_max_fill_rounds", args.parallel_max_fill_rounds)
    add_if(cmd, "--parallel_min_fill_target", args.parallel_min_fill_target)
    add_if(cmd, "--parallel_per_gpu_target", args.parallel_per_gpu_target)
    add_if(cmd, "--parallel_initial_targets", args.parallel_initial_targets)
    add_if(cmd, "--parallel_fill_gpu", args.parallel_fill_gpu)

    add_if(cmd, "--ligprep_pH", args.ligprep_pH)
    add_if(cmd, "--ligprep_pHt", args.ligprep_pHt)
    add_if(cmd, "--ligprep_bff", args.ligprep_bff)
    add_if(cmd, "--ligprep_max_stereo", args.ligprep_max_stereo)
    add_bool(cmd, "--ligprep_no_queue", args.ligprep_no_queue)
    add_if(cmd, "--ligprep_timeout", args.ligprep_timeout)
    add_if(cmd, "--ligprep_max_retries", args.ligprep_max_retries)
    add_if(cmd, "--ligprep_backoff_s", args.ligprep_backoff_s)
    add_if(cmd, "--ligprep_chunksize", args.ligprep_chunksize)
    add_if(cmd, "--extra_ligprep_args", args.extra_ligprep_args)
    add_bool(cmd, "--keep_failed_parents_in_summary", args.keep_failed_parents_in_summary)
    add_bool(cmd, "--keep_ligprep_temp_inputs", args.keep_ligprep_temp_inputs)
    add_bool(cmd, "--keep_ligprep_raw_prepared", args.keep_ligprep_raw_prepared)

    add_if(cmd, "--target_prefix", args.target_prefix)
    add_if(cmd, "--dock_timeout", args.dock_timeout)
    add_if(cmd, "--docking_progress_write_every", args.docking_progress_write_every)
    add_if(cmd, "--glide_precision", args.glide_precision)
    add_if(cmd, "--glide_lig_vscale", args.glide_lig_vscale)
    add_if(cmd, "--glide_lig_ccut", args.glide_lig_ccut)
    add_if(cmd, "--glide_postdock_npose", args.glide_postdock_npose)
    add_if(cmd, "--glide_constraint_label", args.glide_constraint_label)
    add_if(cmd, "--glide_docking_mode", args.glide_docking_mode)

    for item in args.glide_keyword:
        cmd.extend(["--glide_keyword", str(item)])

    add_bool(cmd, "--skip_existing_docking", args.skip_existing_docking)
    add_bool(cmd, "--rerun_failed_docking", args.rerun_failed_docking)
    add_bool(cmd, "--keep_glide_combined", args.keep_glide_combined)
    add_bool(cmd, "--keep_glide_jobs", args.keep_glide_jobs)
    add_bool(cmd, "--delete_failed_glide_jobs", args.delete_failed_glide_jobs)
    add_bool(cmd, "--keep_failed_variants_in_summary", args.keep_failed_variants_in_summary)

    if args.check_required_saltbridge:
        cmd.append("--check_required_saltbridge")
        add_if(cmd, "--required_receptor_pdb", args.required_receptor_pdb)
        add_if(cmd, "--required_resnum", args.required_resnum)
        add_if(cmd, "--required_resname", args.required_resname)
        add_if(cmd, "--required_chain", args.required_chain)
        add_if(cmd, "--required_icode", args.required_icode)
        if args.required_target_atom_names:
            cmd.append("--required_target_atom_names")
            cmd.extend([str(x) for x in args.required_target_atom_names])
        add_if(cmd, "--required_interaction_name", args.required_interaction_name)
        add_if(cmd, "--required_contact_dist_max", args.required_contact_dist_max)
        add_if(cmd, "--required_hbond_h_acceptor_dist_max", args.required_hbond_h_acceptor_dist_max)
        add_if(cmd, "--required_hbond_donor_acceptor_dist_max", args.required_hbond_donor_acceptor_dist_max)
        add_if(cmd, "--required_hbond_angle_min", args.required_hbond_angle_min)
        add_if(cmd, "--required_pass_mode", args.required_pass_mode)
        add_bool(cmd, "--required_infer_protonated_n", args.required_infer_protonated_n)
        add_if(cmd, "--required_compat_interaction_similarity", args.required_compat_interaction_similarity)

    for spec in args.controlled_interaction:
        cmd.extend(["--controlled_interaction", str(spec)])
    add_if(cmd, "--controlled_interaction_mode", args.controlled_interaction_mode)
    add_if(cmd, "--schrodinger_run", args.schrodinger_run)
    add_bool(cmd, "--keep_controlled_interaction_temp_on_error", args.keep_controlled_interaction_temp_on_error)
    add_if(cmd, "--controlled_interaction_pose_timeout", args.controlled_interaction_pose_timeout)
    add_if(cmd, "--controlled_interaction_progress_write_every", args.controlled_interaction_progress_write_every)
    add_if(cmd, "--controlled_interaction_max_pending_futures", args.controlled_interaction_max_pending_futures)
    add_if(cmd, "--controlled_hb_max_dist", args.controlled_hb_max_dist)
    add_if(cmd, "--controlled_hb_min_donor_angle", args.controlled_hb_min_donor_angle)
    add_if(cmd, "--controlled_hb_min_acceptor_angle", args.controlled_hb_min_acceptor_angle)
    add_if(cmd, "--controlled_hb_max_acceptor_angle", args.controlled_hb_max_acceptor_angle)
    add_if(cmd, "--controlled_pipi_ftf_max_dist", args.controlled_pipi_ftf_max_dist)
    add_if(cmd, "--controlled_pipi_ftf_max_angle", args.controlled_pipi_ftf_max_angle)
    add_if(cmd, "--controlled_pipi_etf_max_dist", args.controlled_pipi_etf_max_dist)
    add_if(cmd, "--controlled_pipi_etf_min_angle", args.controlled_pipi_etf_min_angle)
    add_if(cmd, "--controlled_picat_max_dist", args.controlled_picat_max_dist)
    add_if(cmd, "--controlled_picat_max_angle", args.controlled_picat_max_angle)
    add_if(cmd, "--controlled_saltbridge_cutoff", args.controlled_saltbridge_cutoff)

    add_bool(cmd, "--shape_include_hydrogens", args.shape_include_hydrogens)
    add_bool(cmd, "--shape_replace_sdfgz_with_sdf", args.shape_replace_sdfgz_with_sdf)
    add_bool(cmd, "--shape_overwrite_sdf", args.shape_overwrite_sdf)
    add_if(cmd, "--shape_chunksize", args.shape_chunksize)

    if args.gate_order_batches:
        cmd.extend(["--gate_order", str(args.gate_order)])
        cmd.extend(["--active_gate_batch", str(active_gate_batch)])
        cmd.extend(["--gate_order_target_mode", str(args.gate_order_target_mode)])
        cmd.extend(["--gate_order_target_value", str(args.gate_order_target_value)])

    # Optional pre-docking hard-gate definitions. All underlying properties are
    # calculated regardless; only configured and active gates reject variants.
    add_if(cmd, "--mw_min", args.mw_min)
    add_if(cmd, "--mw_max", args.mw_max)
    add_if(cmd, "--clogp_min", args.clogp_min)
    add_if(cmd, "--clogp_max", args.clogp_max)
    add_if(cmd, "--tpsa_min", args.tpsa_min)
    add_if(cmd, "--tpsa_max", args.tpsa_max)
    add_if(cmd, "--hbd_min", args.hbd_min)
    add_if(cmd, "--hbd_max", args.hbd_max)
    add_if(cmd, "--heavy_atom_count_min", args.heavy_atom_count_min)
    add_if(cmd, "--heavy_atom_count_max", args.heavy_atom_count_max)
    add_if(cmd, "--stereocenter_count_min", args.stereocenter_count_min)
    add_if(cmd, "--stereocenter_count_max", args.stereocenter_count_max)
    add_if(cmd, "--formal_charge_min", args.formal_charge_min)
    add_if(cmd, "--formal_charge_max", args.formal_charge_max)
    add_if(cmd, "--cation_count_min", args.cation_count_min)
    add_if(cmd, "--cation_count_max", args.cation_count_max)
    add_if(cmd, "--rotatable_bonds_min", args.rotatable_bonds_min)
    add_if(cmd, "--rotatable_bonds_max", args.rotatable_bonds_max)
    add_if(
        cmd,
        "--consecutive_rotatable_bonds_min",
        args.consecutive_rotatable_bonds_min,
    )
    add_if(
        cmd,
        "--consecutive_rotatable_bonds_max",
        args.consecutive_rotatable_bonds_max,
    )
    add_if(cmd, "--qed_min", args.qed_min)
    add_if(cmd, "--qed_max", args.qed_max)
    add_if(cmd, "--sa_score_min", args.sa_score_min)
    add_if(cmd, "--sa_score_max", args.sa_score_max)

    # Additional hard gates. ECFP4 and BOILED-Egg are pre-docking; docking score
    # is post-docking. Required interaction is enforced independently.
    add_if(cmd, "--docking_score_min", args.docking_score_min)
    add_if(cmd, "--ecfp4_similarity_min", args.ecfp4_similarity_min)
    add_if(cmd, "--ecfp4_similarity_max", args.ecfp4_similarity_max)
    add_bool(cmd, "--require_boiled_egg_yolk", args.require_boiled_egg_yolk)
    add_bool(
        cmd,
        "--require_no_structural_alerts",
        args.require_no_structural_alerts,
    )
    add_bool(
        cmd,
        "--require_chembl_ring_system",
        args.require_chembl_ring_system,
    )
    add_bool(
        cmd,
        "--require_chembl_lacan",
        args.require_chembl_lacan,
    )
    add_bool(
        cmd,
        "--require_chembl_ring_lacan",
        args.require_chembl_ring_lacan,
    )

    add_if(cmd, "--failed_variant_pose_policy", args.failed_variant_pose_policy)
    add_bool(cmd, "--allow_zero_selection", args.allow_zero_selection)
    add_bool(cmd, "--overwrite_round_outputs", args.overwrite_round_outputs)
    # In archive-training mode, archive_update.py must copy every fully passing
    # current-round pose before selected-only cleanup can remove anything.
    if not archive_training_enabled(args):
        add_bool(cmd, "--cleanup_nonselected", args.cleanup_nonselected)
    add_bool(cmd, "--dry_run_cleanup", args.dry_run_cleanup)
    add_bool(cmd, "--copy_selected_files", args.copy_selected_files)

    return cmd


def build_process_training_cmd(
    args: argparse.Namespace,
    round_dir: Path,
    round_idx: int,
    scripts: Dict[str, Path],
) -> List[str]:
    if archive_training_enabled(args):
        selected_csv = archive_csv_path(args)
    else:
        selected_csv = round_dir / "selected" / "selected_best_poses.csv"

    outdir = round_dir / "07_training_data"

    receptor_for_training = args.training_receptor_pdb
    if receptor_for_training is None:
        receptor_for_training = args.receptor_pdb

    training_seed = int(args.training_random_seed)
    if args.training_split_seed_per_round:
        training_seed += int(round_idx)

    cmd = [
        str(args.python_executable),
        str(scripts["process_training"]),
        "--round_dir",
        str(round_dir),
        "--selected_csv",
        str(selected_csv),
        "--receptor_pdb",
        str(receptor_for_training),
        "--repo_dir",
        str(args.repo_dir),
        "--outdir",
        str(outdir),
        "--dataset_name",
        str(args.training_dataset_name),
        "--dist_cutoff",
        str(args.training_dist_cutoff),
        "--split_policy",
        str(args.training_split_policy),
        "--random_seed",
        str(training_seed),
    ]

    # process_training_data.py requires the same fixed-pocket definition used
    # for generation. Forward exactly one of --ref_ligand or --resi_list.
    if args.ref_ligand is not None:
        cmd.extend(["--ref_ligand", str(args.ref_ligand)])
    else:
        cmd.append("--resi_list")
        cmd.extend([str(item) for item in args.resi_list])

    add_if(cmd, "--train_fraction", args.training_train_fraction)
    add_if(cmd, "--val_fraction", args.training_val_fraction)
    add_if(cmd, "--test_fraction", args.training_test_fraction)
    add_if(cmd, "--smooth_sigma", args.training_smooth_sigma)
    add_bool(cmd, "--strict", args.training_strict)

    return cmd

def build_fine_tuning_cmd(
    args: argparse.Namespace,
    round_dir: Path,
    previous_checkpoint: Path,
    previous_config: Path,
    round_idx: int,
    scripts: Dict[str, Path],
) -> List[str]:
    datadir = round_dir / "07_training_data"

    run_name = args.finetune_run_name
    if not run_name:
        run_name = f"AL_round_{round_idx:03d}_finetune"

    cmd = [
        str(args.python_executable),
        str(scripts["fine_tuning"]),
        "--repo_dir",
        str(args.repo_dir),
        "--previous_config",
        str(previous_config),
        "--previous_checkpoint",
        str(previous_checkpoint),
        "--datadir",
        str(datadir),
        "--round_dir",
        str(round_dir),
        "--run_name",
        str(run_name),
        "--lr",
        str(args.finetune_lr),
        "--n_epochs",
        str(args.finetune_n_epochs),
        "--batch_size",
        str(args.finetune_batch_size),
        "--gpus",
        str(args.finetune_gpus),
        "--wandb_mode",
        str(args.wandb_mode),
        "--size_distribution_policy",
        str(args.finetune_size_distribution_policy),
    ]

    if archive_training_enabled(args):
        cmd.extend(["--selected_csv", str(archive_csv_path(args))])
    else:
        cmd.extend(["--selected_csv", str(round_dir / "selected" / "selected_best_poses.csv")])

    add_if(cmd, "--size_distribution_path", args.finetune_size_distribution_path)
    add_bool(cmd, "--disable_periodic_sampling_eval", args.disable_periodic_sampling_eval)
    add_bool(cmd, "--dry_run", args.finetune_dry_run)

    return cmd


def build_archive_update_cmd(
    args: argparse.Namespace,
    round_dir: Path,
    scripts: Dict[str, Path],
) -> List[str]:
    current_csv = round_dir / "06_selection" / "all_variant_best_poses.csv"
    snapshot_dir = round_dir / "06b_archive"

    cmd = [
        str(args.python_executable),
        str(scripts["archive_update"]),
        "--round_dir", str(round_dir),
        "--current_csv", str(current_csv),
        "--archive_csv_out", str(archive_csv_path(args)),
        "--archive_state_json_out", str(archive_state_json_path(args)),
        "--archive_files_dir", str(archive_files_dir_path(args)),
        "--snapshot_dir", str(snapshot_dir),
        "--dedup_key_columns", str(args.archive_dedup_key_columns),
        "--keep_duplicate", str(args.archive_keep_duplicate),
        "--sampling_target_unique", str(args.target_unique),
        "--archive_max_size_ratio", str(args.archive_max_size_ratio),
    ]
    add_if(cmd, "--archive_max_size", args.archive_max_size)
    add_if(cmd, "--min_archive_size_for_training", args.min_archive_size_for_training)
    add_bool(cmd, "--no_copy_pose_files", args.archive_no_copy_pose_files)
    add_bool(cmd, "--write_debug_csv", args.archive_write_debug_csv)
    add_bool(cmd, "--fail_on_empty_current_round", args.archive_fail_on_empty_current_round)
    add_bool(cmd, "--allow_empty_archive", args.allow_empty_archive_training)
    return cmd


def validate_after_archive_update(args: argparse.Namespace) -> None:
    require_file(archive_csv_path(args), "archive_selected_best_poses.csv")
    require_file(archive_state_json_path(args), "archive_state.json")
    if not args.archive_no_copy_pose_files:
        require_dir(archive_files_dir_path(args), "archive/files")


def validate_after_al_scoring(round_dir: Path) -> None:
    require_file(round_dir / "master_evaluation.csv", "AL_scoring master_evaluation.csv")
    require_file(
        round_dir / "selected" / "selected_best_poses.csv",
        "AL_scoring selected_best_poses.csv",
    )
    require_file(
        round_dir / "06_selection" / "selection_summary.json",
        "AL_scoring selection_summary.json",
    )


def validate_after_process_training(round_dir: Path) -> None:
    datadir = round_dir / "07_training_data"
    require_file(datadir / "train.npz", "training data train.npz")
    require_file(datadir / "val.npz", "training data val.npz")
    require_file(datadir / "train_smiles.npy", "training data train_smiles.npy")
    require_file(datadir / "size_distribution.npy", "training data size_distribution.npy")
    require_file(datadir / "training_data_manifest.csv", "training_data_manifest.csv")
    require_file(datadir / "training_data_summary.json", "training_data_summary.json")
    require_file(datadir / "fixed_pocket_definition.json", "fixed_pocket_definition.json")


def validate_after_fine_tuning(round_dir: Path, finetune_dry_run: bool) -> None:
    finetune_dir = round_dir / "08_finetune"
    require_file(finetune_dir / "next_round_inputs.json", "fine-tuning next_round_inputs.json")
    require_file(finetune_dir / "finetune_config_resolved.yml", "fine-tuning resolved config")

    if not finetune_dry_run:
        require_file(
            finetune_dir / "training_loss_history.csv",
            "fine-tuning epoch-level training_loss_history.csv",
        )


def get_next_round_paths(round_dir: Path, finetune_dry_run: bool) -> Dict[str, Path]:
    finetune_dir = round_dir / "08_finetune"
    next_inputs_json = finetune_dir / "next_round_inputs.json"

    require_file(next_inputs_json, "fine-tuning next_round_inputs.json")
    next_inputs = read_json(next_inputs_json)

    checkpoint_text = (
        clean_str(next_inputs.get("checkpoint_for_next_sampling", ""))
        or clean_str(next_inputs.get("checkpoint_for_next_finetuning", ""))
        or str(finetune_dir / "checkpoints" / "last.ckpt")
    )

    config_text = (
        clean_str(next_inputs.get("config_for_next_finetuning", ""))
        or str(finetune_dir / "finetune_config_resolved.yml")
    )

    checkpoint = Path(checkpoint_text).expanduser().resolve()
    config = Path(config_text).expanduser().resolve()

    require_file(config, "fine-tuning config_for_next_finetuning")

    if not finetune_dry_run:
        require_file(checkpoint, "fine-tuning checkpoint_for_next_sampling")

    return {
        "checkpoint": checkpoint,
        "config": config,
        "next_round_inputs_json": next_inputs_json,
    }


def try_get_previous_round_paths_from_round_dir(
    prev_round_dir: Path,
    finetune_dry_run: bool,
) -> Optional[Dict[str, Path]]:
    try:
        return get_next_round_paths(prev_round_dir, finetune_dry_run=finetune_dry_run)
    except Exception:
        return None


def try_get_previous_round_paths_from_loop_json(
    run_dir: Path,
    prev_round_idx: int,
    finetune_dry_run: bool,
) -> Optional[Dict[str, Path]]:
    candidate_jsons = [
        run_dir / "active_learning_loop_state.json",
        run_dir / "active_learning_loop_failed.json",
        run_dir / "active_learning_loop_summary.json",
    ]

    for json_path in candidate_jsons:
        if not json_path.is_file():
            continue

        try:
            data = read_json(json_path)
        except Exception:
            continue

        completed = data.get("completed_rounds", [])
        if not isinstance(completed, list):
            continue

        for row in completed:
            try:
                row_idx = int(row.get("round_index", -1))
            except Exception:
                continue

            if row_idx != prev_round_idx:
                continue

            checkpoint_text = clean_str(row.get("output_checkpoint", ""))
            config_text = clean_str(row.get("output_config", ""))

            if not checkpoint_text or not config_text:
                continue

            checkpoint = Path(checkpoint_text).expanduser().resolve()
            config = Path(config_text).expanduser().resolve()

            try:
                require_file(config, f"previous round {prev_round_idx} output config")
                if not finetune_dry_run:
                    require_file(checkpoint, f"previous round {prev_round_idx} output checkpoint")
            except Exception:
                continue

            return {
                "checkpoint": checkpoint,
                "config": config,
                "next_round_inputs_json": json_path,
            }

    return None


def resolve_start_checkpoint_config(
    args: argparse.Namespace,
    start_round_idx: int,
) -> Tuple[Path, Path]:
    """
    Resolve the checkpoint/config to use at the first round executed in this run.

    Normal run:
        use initial checkpoint/config.

    Resume round 1:
        use initial checkpoint/config unless explicit resume checkpoint/config are provided.

    Resume round N > 1:
        prefer explicit --resume_checkpoint and --resume_config.
        otherwise read round_(N-1)/08_finetune/next_round_inputs.json.
        otherwise read loop state JSON.
    """
    if args.resume_checkpoint is not None or args.resume_config is not None:
        if args.resume_checkpoint is None or args.resume_config is None:
            raise ValueError(
                "--resume_checkpoint and --resume_config must be provided together."
            )
        return args.resume_checkpoint, args.resume_config

    if start_round_idx <= args.start_round_index:
        return args.initial_checkpoint, args.initial_config

    prev_round_idx = start_round_idx - 1
    prev_round_dir = args.run_dir / f"round_{prev_round_idx:03d}"

    paths = try_get_previous_round_paths_from_round_dir(
        prev_round_dir=prev_round_dir,
        finetune_dry_run=args.finetune_dry_run,
    )
    if paths is not None:
        return paths["checkpoint"], paths["config"]

    paths = try_get_previous_round_paths_from_loop_json(
        run_dir=args.run_dir,
        prev_round_idx=prev_round_idx,
        finetune_dry_run=args.finetune_dry_run,
    )
    if paths is not None:
        return paths["checkpoint"], paths["config"]

    raise FileNotFoundError(
        f"Could not resolve checkpoint/config for resuming round {start_round_idx}. "
        f"Expected previous round output at {prev_round_dir / '08_finetune' / 'next_round_inputs.json'}, "
        "or provide --resume_checkpoint and --resume_config explicitly."
    )


def load_completed_rounds_before(
    args: argparse.Namespace,
    start_round_idx: int,
) -> List[dict]:
    completed: List[dict] = []

    for round_idx in range(args.start_round_index, start_round_idx):
        round_dir = args.run_dir / f"round_{round_idx:03d}"
        round_summary_json = round_dir / "active_learning_loop_round_summary.json"

        if round_summary_json.is_file():
            try:
                data = read_json(round_summary_json)
                completed.append(
                    {
                        "round_index": round_idx,
                        "round_dir": str(round_dir),
                        "input_checkpoint": clean_str(data.get("input_checkpoint", "")),
                        "input_config": clean_str(data.get("input_config", "")),
                        "output_checkpoint": clean_str(data.get("checkpoint_for_next_round", "")),
                        "output_config": clean_str(data.get("config_for_next_round", "")),
                        "next_round_inputs_json": clean_str(data.get("next_round_inputs_json", "")),
                        "dynamic_gate_result": data.get("dynamic_gate_result", {}),
                        "loaded_from_existing_summary": True,
                    }
                )
                continue
            except Exception:
                pass

        next_inputs_json = round_dir / "08_finetune" / "next_round_inputs.json"
        if next_inputs_json.is_file():
            try:
                next_inputs = read_json(next_inputs_json)
                checkpoint_text = (
                    clean_str(next_inputs.get("checkpoint_for_next_sampling", ""))
                    or clean_str(next_inputs.get("checkpoint_for_next_finetuning", ""))
                )
                config_text = clean_str(next_inputs.get("config_for_next_finetuning", ""))
                completed.append(
                    {
                        "round_index": round_idx,
                        "round_dir": str(round_dir),
                        "input_checkpoint": "",
                        "input_config": "",
                        "output_checkpoint": checkpoint_text,
                        "output_config": config_text,
                        "next_round_inputs_json": str(next_inputs_json),
                        "loaded_from_existing_next_round_inputs": True,
                    }
                )
            except Exception:
                pass

    return completed


def write_loop_state(
    run_dir: Path,
    completed_rounds: List[dict],
    current_checkpoint: Path,
    current_config: Path,
    status: str,
    dynamic_gate_state: dict,
) -> None:
    atomic_write_json(
        run_dir / "active_learning_loop_state.json",
        {
            "status": status,
            "completed_rounds": completed_rounds,
            "current_checkpoint": str(current_checkpoint),
            "current_config": str(current_config),
            "dynamic_gate_state": dynamic_gate_state,
        },
    )


def print_skip(step_name: str, reason: str) -> None:
    print()
    print("=" * 100)
    print(f"[SKIP] {step_name}")
    print("=" * 100)
    print(reason)


def run_one_round(
    args: argparse.Namespace,
    round_idx: int,
    current_checkpoint: Path,
    current_config: Path,
    scripts: Dict[str, Path],
    command_log: List[dict],
    active_gate_batch: Optional[int],
    resume_this_round: bool = False,
    resume_loop_stage: str = "al_scoring",
    al_resume_from: str = "auto",
) -> Dict[str, object]:
    round_name = f"round_{round_idx:03d}"
    round_dir = args.run_dir / round_name

    print()
    print("#" * 100)
    print(f"ACTIVE-LEARNING ROUND {round_idx:03d}")
    print("#" * 100)
    print(f"Round directory:     {round_dir}")
    print(f"Sampling checkpoint: {current_checkpoint}")
    print(f"Fine-tune config:    {current_config}")
    if args.gate_order_batches:
        print(f"Active gate batch:   {active_gate_batch}")
        print(
            "Active gates:        "
            + ", ".join(gate_names_through_batch(args.gate_order_batches, int(active_gate_batch)))
        )
    print(f"Resume this round:   {resume_this_round}")
    if resume_this_round:
        print(f"Resume loop stage:   {resume_loop_stage}")
        print(f"AL resume stage:     {al_resume_from}")

    if round_dir.exists() and args.overwrite_rounds and not resume_this_round:
        shutil.rmtree(round_dir)

    if round_dir.exists() and args.overwrite_rounds and resume_this_round:
        print()
        print("[RESUME SAFETY]")
        print("--overwrite_rounds was provided, but this is the resumed round.")
        print(f"Keeping existing folder: {round_dir}")

    round_dir.mkdir(parents=True, exist_ok=True)

    round_start = time.time()

    atomic_write_json(
        round_dir / "active_learning_loop_round_input.json",
        {
            "round_index": round_idx,
            "round_name": round_name,
            "round_dir": str(round_dir),
            "input_checkpoint": str(current_checkpoint),
            "input_config": str(current_config),
            "resume_this_round": resume_this_round,
            "resume_loop_stage": resume_loop_stage if resume_this_round else "",
            "al_resume_from": al_resume_from if resume_this_round else "",
            "controlled_interactions": list(args.controlled_interaction),
            "controlled_interaction_mode": args.controlled_interaction_mode,
            "no_shape_similarity": bool(args.no_shape_similarity),
            "predocking_properties_always_calculated": True,
            "descriptor_filters_requested": descriptor_filter_config(args),
            "selection_gates_requested": selection_gate_config(args),
            "dynamic_gate_state": dynamic_gate_config(args, active_gate_batch),
            "training_split": {
                "policy": args.training_split_policy,
                "train_fraction": args.training_train_fraction,
                "val_fraction": args.training_val_fraction,
                "test_fraction": args.training_test_fraction,
                "test_split_required": False,
            },
            "fixed_training_pocket": {
                "source_type": "reference_ligand" if args.ref_ligand is not None else "residue_list",
                "source": str(args.ref_ligand) if args.ref_ligand is not None else list(args.resi_list),
                "dist_cutoff": args.training_dist_cutoff if args.ref_ligand is not None else None,
            },
        },
    )

    run_al = True
    run_process_training = True
    run_fine_tuning = True

    if resume_this_round and resume_loop_stage == "process_training":
        run_al = False

    if resume_this_round and resume_loop_stage == "fine_tuning":
        run_al = False
        run_process_training = False

    if run_al:
        al_cmd = build_al_scoring_cmd(
            args=args,
            round_dir=round_dir,
            checkpoint=current_checkpoint,
            scripts=scripts,
            active_gate_batch=active_gate_batch,
            resume_this_round=resume_this_round,
            al_resume_from=al_resume_from,
        )
        validate_forwarded_cli_flags(
            caller_label="active_learning_loop.py -> AL_scoring.py",
            callee_script=scripts["al_scoring"],
            command=al_cmd,
        )
        run_command(
            step_name=f"round {round_idx:03d} | AL_scoring",
            cmd=al_cmd,
            command_log=command_log,
        )
        validate_after_al_scoring(round_dir)
    else:
        print_skip(
            step_name=f"round {round_idx:03d} | AL_scoring",
            reason=f"Skipping because resume_loop_stage is {resume_loop_stage}.",
        )
        validate_after_al_scoring(round_dir)

    dynamic_gate_result = read_round_dynamic_gate_result(
        args=args,
        round_dir=round_dir,
        expected_active_batch=active_gate_batch,
    )

    if dynamic_gate_result.get("enabled", False):
        print()
        print("[DYNAMIC GATE RESULT]")
        print(
            f"Round {round_idx:03d}: selected "
            f"{dynamic_gate_result['selected_variant_count']} / target "
            f"{dynamic_gate_result['target_count']} using batch "
            f"{dynamic_gate_result['active_gate_batch']}"
        )
        if dynamic_gate_result["advance_recommended_for_next_round"]:
            print(
                "After this round completes successfully, next round will activate batch "
                f"{dynamic_gate_result['active_gate_batch_for_next_round']}: "
                + ", ".join(dynamic_gate_result["next_gate_names"])
            )
        else:
            print("Next round will remain on the current gate batch.")

    if archive_training_enabled(args):
        if run_al:
            archive_cmd = build_archive_update_cmd(
                args=args,
                round_dir=round_dir,
                scripts=scripts,
            )
            validate_forwarded_cli_flags(
                caller_label="active_learning_loop.py -> archive_update.py",
                callee_script=scripts["archive_update"],
                command=archive_cmd,
            )
            run_command(
                step_name=f"round {round_idx:03d} | archive_update",
                cmd=archive_cmd,
                command_log=command_log,
            )
        else:
            print_skip(
                step_name=f"round {round_idx:03d} | archive_update",
                reason=f"Skipping because resume_loop_stage is {resume_loop_stage}. Existing archive will be used.",
            )
        validate_after_archive_update(args)

    if run_process_training:
        process_cmd = build_process_training_cmd(
            args=args,
            round_dir=round_dir,
            round_idx=round_idx,
            scripts=scripts,
        )
        validate_forwarded_cli_flags(
            caller_label="active_learning_loop.py -> process_training_data.py",
            callee_script=scripts["process_training"],
            command=process_cmd,
        )
        run_command(
            step_name=f"round {round_idx:03d} | process_training_data",
            cmd=process_cmd,
            command_log=command_log,
        )
        validate_after_process_training(round_dir)
    else:
        print_skip(
            step_name=f"round {round_idx:03d} | process_training_data",
            reason=f"Skipping because resume_loop_stage is {resume_loop_stage}.",
        )
        validate_after_process_training(round_dir)

    if run_fine_tuning:
        fine_cmd = build_fine_tuning_cmd(
            args=args,
            round_dir=round_dir,
            previous_checkpoint=current_checkpoint,
            previous_config=current_config,
            round_idx=round_idx,
            scripts=scripts,
        )
        validate_forwarded_cli_flags(
            caller_label="active_learning_loop.py -> fine_tuning.py",
            callee_script=scripts["fine_tuning"],
            command=fine_cmd,
        )
        run_command(
            step_name=f"round {round_idx:03d} | fine_tuning",
            cmd=fine_cmd,
            command_log=command_log,
        )
        validate_after_fine_tuning(
            round_dir=round_dir,
            finetune_dry_run=args.finetune_dry_run,
        )

    next_paths = get_next_round_paths(
        round_dir=round_dir,
        finetune_dry_run=args.finetune_dry_run,
    )

    elapsed = time.time() - round_start
    funnel_counts = read_round_funnel_counts(round_dir)

    print()
    print("[ROUND FUNNEL]")
    print(
        "LigPrep variants -> pre-docking pass -> docking submitted -> "
        "docking success -> post-docking eligible -> selected: "
        f"{funnel_counts['ligprep_variant_count']} -> "
        f"{funnel_counts['predocking_pass_variant_count']} -> "
        f"{funnel_counts['docking_submitted_variant_count']} -> "
        f"{funnel_counts['docking_success_variant_count']} -> "
        f"{funnel_counts['postdocking_eligible_variant_count']} -> "
        f"{funnel_counts['selected_variant_count']}"
    )

    round_summary = {
        "status": "ok",
        "round_index": round_idx,
        "round_name": round_name,
        "round_dir": str(round_dir),
        "input_checkpoint": str(current_checkpoint),
        "input_config": str(current_config),
        "resume_this_round": resume_this_round,
        "resume_loop_stage": resume_loop_stage if resume_this_round else "",
        "al_resume_from": al_resume_from if resume_this_round else "",
        "controlled_interactions": list(args.controlled_interaction),
        "controlled_interaction_mode": args.controlled_interaction_mode,
        "no_shape_similarity": bool(args.no_shape_similarity),
        "predocking_properties_always_calculated": True,
        "descriptor_filters_requested": descriptor_filter_config(args),
        "selection_gates_requested": selection_gate_config(args),
        "dynamic_gate_state": dynamic_gate_config(args, active_gate_batch),
        "dynamic_gate_result": dynamic_gate_result,
        "funnel_counts": funnel_counts,
        "fixed_training_pocket": {
            "source_type": "reference_ligand" if args.ref_ligand is not None else "residue_list",
            "source": str(args.ref_ligand) if args.ref_ligand is not None else list(args.resi_list),
            "dist_cutoff": args.training_dist_cutoff if args.ref_ligand is not None else None,
        },
        "selected_csv": str(round_dir / "selected" / "selected_best_poses.csv"),
        "archive_training_enabled": bool(archive_training_enabled(args)),
        "archive_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else "",
        "training_selected_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else str(round_dir / "selected" / "selected_best_poses.csv"),
        "training_data_dir": str(round_dir / "07_training_data"),
        "finetune_dir": str(round_dir / "08_finetune"),
        "training_loss_history_csv": str(round_dir / "08_finetune" / "training_loss_history.csv"),
        "checkpoint_for_next_round": str(next_paths["checkpoint"]),
        "config_for_next_round": str(next_paths["config"]),
        "next_round_inputs_json": str(next_paths["next_round_inputs_json"]),
        "elapsed_seconds": elapsed,
        "elapsed": fmt_time(elapsed),
    }

    atomic_write_json(round_dir / "active_learning_loop_round_summary.json", round_summary)

    result: Dict[str, object] = dict(next_paths)
    result["dynamic_gate_result"] = dynamic_gate_result
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-round DiffSBDD active learning."
    )

    parser.add_argument("--run_dir", required=True, type=Path)
    parser.add_argument("--num_rounds", required=True, type=int)
    parser.add_argument("--start_round_index", type=int, default=1)
    parser.add_argument("--initial_checkpoint", required=True, type=Path)
    parser.add_argument("--initial_config", required=True, type=Path)
    parser.add_argument("--tools_dir", required=True, type=Path)
    parser.add_argument("--repo_dir", required=True, type=Path)
    parser.add_argument("--python_executable", default=sys.executable)

    parser.add_argument("--al_scoring_script", type=Path, default=None)
    parser.add_argument("--archive_update_script", type=Path, default=None)
    parser.add_argument("--process_training_script", type=Path, default=None)
    parser.add_argument("--fine_tuning_script", type=Path, default=None)

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_round", type=int, default=None)
    parser.add_argument("--resume_round_dir", type=Path, default=None)
    parser.add_argument("--resume_from", default="auto")
    parser.add_argument("--resume_checkpoint", type=Path, default=None)
    parser.add_argument("--resume_config", type=Path, default=None)

    parser.add_argument("--overwrite_run", action="store_true")
    parser.add_argument("--overwrite_rounds", action="store_true")

    parser.add_argument("--pdbfile", required=True, type=Path)

    pocket_group = parser.add_mutually_exclusive_group(required=True)
    pocket_group.add_argument("--ref_ligand", type=Path, default=None)
    pocket_group.add_argument("--resi_list", nargs="+", default=None)

    parser.add_argument("--grid_zip", required=True, type=Path)
    parser.add_argument("--reference_pose", required=True, type=Path)
    parser.add_argument("--receptor_pdb", required=True, type=Path)
    parser.add_argument("--shape_ref_sdf", type=Path, default=None)
    parser.add_argument(
        "--controlled_interaction", action="append", default=[],
        help="Exact RES:CHAIN:NUM|TYPE controlled interaction, e.g. TRP:A:386|PiPi_ETF. Repeatable."
    )
    parser.add_argument("--controlled_interaction_mode", choices=["all", "any"], default="all")
    parser.add_argument("--schrodinger_run", type=Path, default=None)
    parser.add_argument(
        "--no_shape_similarity",
        "--skip_shape_similarity",
        action="store_true",
        help=(
            "Skip shape_similarity.py. SS must not be present in --pose_metrics or "
            "--variant_metrics when this option is enabled."
        ),
    )

    parser.add_argument("--target_unique", type=int, default=1000)
    parser.add_argument("--batch_n", type=int, default=50)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--sampling_batch_multiplier", type=float, default=2.0)
    parser.add_argument("--allow_partial_sampling", action="store_true")
    parser.add_argument("--partial_min_unique", type=int, default=1)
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
        help="Use parallel_sampling.py for multi-GPU initial sampling inside each AL round.",
    )
    parser.add_argument("--sampling_gpus", default="0,1", help="Comma-separated GPU ids for --parallel_sampling, e.g. 0,1.")
    parser.add_argument("--parallel_initial_oversample_factor", type=float, default=1.20)
    parser.add_argument("--parallel_fill_oversample_factor", type=float, default=1.25)
    parser.add_argument("--parallel_max_fill_rounds", type=int, default=5)
    parser.add_argument("--parallel_min_fill_target", type=int, default=None)
    parser.add_argument("--parallel_per_gpu_target", type=int, default=None)
    parser.add_argument("--parallel_initial_targets", default=None)
    parser.add_argument("--parallel_fill_gpu", default=None)

    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--num_cpu_threads", type=int, default=1)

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
    parser.add_argument("--dock_timeout", type=int, default=3600)
    parser.add_argument("--docking_progress_write_every", type=int, default=25)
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
    parser.add_argument("--keep_glide_combined", action="store_true")
    parser.add_argument("--keep_glide_jobs", action="store_true")
    parser.add_argument("--delete_failed_glide_jobs", action="store_true")
    parser.add_argument("--keep_failed_variants_in_summary", action="store_true")

    parser.add_argument(
        "--check_required_saltbridge",
        action="store_true",
        help=(
            "Ask docking.py to check the targeted ASP salt-bridge/H-bond rule. "
            "This is enabled automatically whenever --required_mode explicit is used."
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

    parser.add_argument("--required_mode", choices=["explicit", "none"], default="explicit")
    parser.add_argument("--keep_controlled_interaction_temp_on_error", action="store_true")
    parser.add_argument("--controlled_interaction_pose_timeout", type=float, default=600.0)
    parser.add_argument("--controlled_interaction_progress_write_every", type=int, default=1000)
    parser.add_argument("--controlled_interaction_max_pending_futures", type=int, default=0)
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

    parser.add_argument("--shape_include_hydrogens", action="store_true")
    parser.add_argument("--shape_replace_sdfgz_with_sdf", action="store_true")
    parser.add_argument("--shape_overwrite_sdf", action="store_true")
    parser.add_argument("--shape_chunksize", type=int, default=10)

    parser.add_argument(
        "--pose_metrics",
        default=None,
        help=(
            "Retained for compatibility/audit. Representative pose selection is fixed "
            "to best docking score after required and active controlled interactions."
        ),
    )
    parser.add_argument(
        "--variant_metrics",
        default=None,
        help=(
            "Weighted variant metrics after representative-pose selection. "
            "Default: DS:1,SS:1 when shape similarity is enabled; otherwise DS:1. "
            "Interaction similarity is not part of this workflow."
        ),
    )
    parser.add_argument(
        "--failed_variant_pose_policy",
        choices=["docking_score", "weighted_metrics"],
        default=None,
        help=(
            "How to choose a representative pose for variants with no required-interaction-passing pose. "
            "Retained for compatibility only; representative pose selection is fixed by docking score."
        ),
    )
    parser.add_argument("--allow_zero_selection", action="store_true")

    parser.add_argument(
        "--gate_order",
        default="",
        help=(
            "Optional between-round gate curriculum. Example: "
            "HBD_1,boiled_egg_yolk_1,chembl_ring_system_1,formal_charge_1,"
            "cation_count_1,docking_score_2,rotatable_bonds_3,"
            "consecutive_rotatable_bonds_3,sa_score_4,ecfp4_similarity_5. "
            "Gates sharing a suffix activate together; suffixes are processed in ascending order."
        ),
    )
    parser.add_argument(
        "--gate_order_target_mode",
        choices=["count", "percent"],
        default="count",
        help="Interpret the gate transition target as an absolute count or pool percentage.",
    )
    parser.add_argument(
        "--gate_order_target_value",
        type=float,
        default=5000.0,
        help=(
            "Selected-variant threshold required to activate the next gate batch in the next round. "
            "The transition uses selected_variant_count >= target_count."
        ),
    )

    # Optional RDKit descriptor hard filters.
    # If neither min nor max is provided for a descriptor, that descriptor is ignored.
    parser.add_argument("--mw_min", "--rdkit_mw_min", type=float, default=None)
    parser.add_argument("--mw_max", "--rdkit_mw_max", type=float, default=None)

    parser.add_argument("--clogp_min", "--rdkit_clogp_min", type=float, default=None)
    parser.add_argument("--clogp_max", "--rdkit_clogp_max", type=float, default=None)

    parser.add_argument("--tpsa_min", "--rdkit_tpsa_min", type=float, default=None)
    parser.add_argument("--tpsa_max", "--rdkit_tpsa_max", type=float, default=None)

    parser.add_argument(
        "--hbd_min",
        "--rdkit_hbd_min",
        "--hbond_donors_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--hbd_max",
        "--rdkit_hbd_max",
        "--hbond_donors_max",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--heavy_atom_count_min",
        "--heavy_atoms_min",
        "--hac_min",
        "--rdkit_heavy_atom_count_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--heavy_atom_count_max",
        "--heavy_atoms_max",
        "--hac_max",
        "--rdkit_heavy_atom_count_max",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--stereocenter_count_min",
        "--stereocentre_count_min",
        "--stereo_center_count_min",
        "--stereo_centre_count_min",
        "--rdkit_stereocenter_count_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--stereocenter_count_max",
        "--stereocentre_count_max",
        "--stereo_center_count_max",
        "--stereo_centre_count_max",
        "--rdkit_stereocenter_count_max",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--formal_charge_min",
        "--charge_min",
        "--rdkit_formal_charge_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--formal_charge_max",
        "--charge_max",
        "--rdkit_formal_charge_max",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--cation_count_min",
        "--cationic_atom_count_min",
        "--rdkit_cation_count_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--cation_count_max",
        "--cationic_atom_count_max",
        "--rdkit_cation_count_max",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--rotatable_bonds_min",
        "--rotatable_bond_min",
        "--rotb_min",
        "--rdkit_rotatable_bonds_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--rotatable_bonds_max",
        "--rotatable_bond_max",
        "--rotb_max",
        "--rdkit_rotatable_bonds_max",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_min",
        "--max_consecutive_rotatable_bonds_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_max",
        "--max_consecutive_rotatable_bonds_max",
        type=float,
        default=None,
    )

    parser.add_argument("--qed_min", "--rdkit_qed_min", type=float, default=None)
    parser.add_argument("--qed_max", "--rdkit_qed_max", type=float, default=None)

    parser.add_argument(
        "--sa_score_min",
        "--sa_min",
        "--rdkit_sa_score_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--sa_score_max",
        "--sa_max",
        "--rdkit_sa_score_max",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--docking_score_min",
        "--ds_min",
        type=float,
        default=None,
        help=(
            "Optional pose-level docking-score hard gate. Lower/more-negative scores "
            "are better; a pose passes when docking_score <= docking_score_min. "
            "Example: -8.0 accepts -8.0, -9.0, and -10.0."
        ),
    )
    parser.add_argument(
        "--ecfp4_similarity_min",
        "--ecfp4_min",
        "--ecfp4_ref_similarity_min",
        type=float,
        default=None,
        help=(
            "Optional minimum pre-docking unfolded bit-based ECFP4 Tanimoto "
            "similarity to the reference SDF."
        ),
    )
    parser.add_argument(
        "--ecfp4_similarity_max",
        "--ecfp4_max",
        "--ecfp4_ref_similarity_max",
        type=float,
        default=None,
        help=(
            "Optional maximum pre-docking unfolded bit-based ECFP4 Tanimoto "
            "similarity to the reference SDF."
        ),
    )
    parser.add_argument(
        "--require_boiled_egg_yolk",
        action="store_true",
        help=(
            "Static pre-docking gate requiring boiled_egg_in_bbb_yolk=true for "
            "each LigPrep variant."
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
            "Static ring-only ChEMBL pre-docking gate. Acyclic variants pass "
            "automatically. Ring-containing variants require every ring system "
            "to be accepted by ChEMBL. LACAN is still calculated and saved but "
            "does not affect this gate."
        ),
    )
    parser.add_argument(
        "--require_chembl_lacan",
        action="store_true",
        help=(
            "Static LACAN-only ChEMBL pre-docking gate using t=0.05. "
            "The ring-system result is still calculated and saved but does not "
            "affect this gate."
        ),
    )
    parser.add_argument(
        "--require_chembl_ring_lacan",
        action="store_true",
        help=(
            "Static combined ChEMBL pre-docking gate retained for optional future "
            "or backward-compatible runs: LACAN t=0.05 for every variant, plus "
            "strict ChEMBL ring-system precedent for ring-containing variants. "
            "Acyclic variants automatically pass the ring portion."
        ),
    )

    parser.add_argument("--overwrite_round_outputs", action="store_true")
    parser.add_argument("--cleanup_nonselected", action="store_true")
    parser.add_argument("--dry_run_cleanup", action="store_true")
    parser.add_argument("--copy_selected_files", action="store_true")

    parser.add_argument(
        "--archive_training_mode",
        choices=["disabled", "cumulative_filter_pass"],
        default="cumulative_filter_pass",
        help=(
            "cumulative_filter_pass updates run_dir/archive with all current-round "
            "variants whose representative pose passed every active filter, then "
            "trains on the whole archive. Use disabled to train only on the current round."
        ),
    )
    parser.add_argument(
        "--archive_dedup_key_columns",
        default="auto",
        help=(
            "Archive duplicate key. Use 'auto' for parent_smiles_noh plus "
            "ligprep_variant_label/variant_index fallback, or provide comma-separated CSV columns."
        ),
    )
    parser.add_argument(
        "--archive_keep_duplicate",
        choices=["best_docking_score", "first_seen", "last_seen"],
        default="best_docking_score",
        help="Which duplicate survives after merging previous archive and current passing rows.",
    )
    parser.add_argument(
        "--archive_max_size_ratio",
        type=float,
        default=0.5,
        help=(
            "Maximum archive size as a fraction of --target_unique. "
            "Default 0.5 means target_unique=20000 gives max archive size 10000. "
            "Use 0 to disable ratio-based archive pruning."
        ),
    )
    parser.add_argument(
        "--archive_max_size",
        type=int,
        default=None,
        help=(
            "Optional absolute maximum archive size. If provided, this overrides "
            "--archive_max_size_ratio for archive_update.py."
        ),
    )
    parser.add_argument("--archive_no_copy_pose_files", action="store_true")
    parser.add_argument("--archive_write_debug_csv", action="store_true")
    parser.add_argument("--archive_fail_on_empty_current_round", action="store_true")
    parser.add_argument("--allow_empty_archive_training", action="store_true")
    parser.add_argument(
        "--min_archive_size_for_training",
        type=int,
        default=2,
        help="Require at least this many archive rows before process_training_data.py. Default: 2 for random train/val split.",
    )
    parser.add_argument(
        "--training_split_seed_per_round",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use training_random_seed + round_index for archive random split. Default: true.",
    )

    parser.add_argument("--training_receptor_pdb", type=Path, default=None)
    parser.add_argument("--training_dataset_name", default="crossdock_full")
    parser.add_argument("--training_dist_cutoff", type=float, default=8.0)
    parser.add_argument(
        "--training_split_policy",
        choices=["duplicate_all", "smoke_test_duplicate_all", "random", "train_only"],
        default="random",
        help=(
            "Training-data split policy. The normal fit-only default is random "
            "with 90%% train, 10%% validation, and no test split."
        ),
    )
    parser.add_argument("--training_train_fraction", type=float, default=0.9)
    parser.add_argument("--training_val_fraction", type=float, default=0.1)
    parser.add_argument("--training_test_fraction", type=float, default=0.0)
    parser.add_argument("--training_random_seed", type=int, default=42)
    parser.add_argument("--training_smooth_sigma", type=float, default=1.0)
    parser.add_argument("--training_strict", action="store_true")

    parser.add_argument("--finetune_run_name", default="")
    parser.add_argument("--finetune_lr", type=float, default=1.0e-5)
    parser.add_argument("--finetune_n_epochs", type=int, default=2)
    parser.add_argument("--finetune_batch_size", type=int, default=1)
    parser.add_argument("--finetune_gpus", type=int, default=1)
    parser.add_argument("--wandb_mode", default="disabled")
    parser.add_argument(
        "--finetune_size_distribution_policy",
        choices=["preserve_prior", "active_learning", "from_path"],
        default="preserve_prior",
    )
    parser.add_argument("--finetune_size_distribution_path", type=Path, default=None)
    parser.add_argument("--disable_periodic_sampling_eval", action="store_true")
    parser.add_argument("--finetune_dry_run", action="store_true")

    return parser.parse_args(argv)


def normalize_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.run_dir = args.run_dir.expanduser().resolve()
    args.initial_checkpoint = args.initial_checkpoint.expanduser().resolve()
    args.initial_config = args.initial_config.expanduser().resolve()
    args.tools_dir = args.tools_dir.expanduser().resolve()
    args.repo_dir = args.repo_dir.expanduser().resolve()

    args.pdbfile = args.pdbfile.expanduser().resolve()
    args.grid_zip = args.grid_zip.expanduser().resolve()
    args.reference_pose = args.reference_pose.expanduser().resolve()
    args.receptor_pdb = args.receptor_pdb.expanduser().resolve()

    if args.schrodinger_run is not None:
        args.schrodinger_run = args.schrodinger_run.expanduser().resolve()
    if args.required_receptor_pdb is not None:
        args.required_receptor_pdb = args.required_receptor_pdb.expanduser().resolve()

    if args.ref_ligand is not None:
        args.ref_ligand = args.ref_ligand.expanduser().resolve()
    if args.shape_ref_sdf is not None:
        args.shape_ref_sdf = args.shape_ref_sdf.expanduser().resolve()
    if args.ecfp4_ref_sdf is not None:
        args.ecfp4_ref_sdf = args.ecfp4_ref_sdf.expanduser().resolve()
    if args.training_receptor_pdb is not None:
        args.training_receptor_pdb = args.training_receptor_pdb.expanduser().resolve()
    if args.finetune_size_distribution_path is not None:
        args.finetune_size_distribution_path = args.finetune_size_distribution_path.expanduser().resolve()

    if args.al_scoring_script is not None:
        args.al_scoring_script = args.al_scoring_script.expanduser().resolve()
    if args.archive_update_script is not None:
        args.archive_update_script = args.archive_update_script.expanduser().resolve()
    if args.process_training_script is not None:
        args.process_training_script = args.process_training_script.expanduser().resolve()
    if args.fine_tuning_script is not None:
        args.fine_tuning_script = args.fine_tuning_script.expanduser().resolve()

    if args.resume_round_dir is not None:
        args.resume_round_dir = args.resume_round_dir.expanduser().resolve()
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = args.resume_checkpoint.expanduser().resolve()
    if args.resume_config is not None:
        args.resume_config = args.resume_config.expanduser().resolve()

    return args


def finalize_resume_args(args: argparse.Namespace) -> None:
    if args.resume_round is not None or args.resume_round_dir is not None:
        args.resume = True

    if args.resume_round_dir is not None:
        inferred_round = parse_round_index_from_dir(args.resume_round_dir)

        if args.resume_round is not None and args.resume_round != inferred_round:
            raise ValueError(
                f"--resume_round={args.resume_round} conflicts with "
                f"--resume_round_dir={args.resume_round_dir}, which implies round {inferred_round}."
            )

        args.resume_round = inferred_round

        if args.run_dir != args.resume_round_dir.parent:
            print()
            print("[RESUME ROUND DIR]")
            print(f"--resume_round_dir points to: {args.resume_round_dir}")
            print(f"Using its parent as run_dir: {args.resume_round_dir.parent}")
            args.run_dir = args.resume_round_dir.parent

    if args.resume and args.resume_round is None:
        args.resume_round = args.start_round_index

    args.resume_loop_stage, args.al_resume_from = resolve_resume_target(args.resume_from)

    if args.resume:
        if args.overwrite_run:
            raise ValueError("--overwrite_run is not allowed with --resume.")

        final_round_idx = args.start_round_index + args.num_rounds - 1

        if args.resume_round < args.start_round_index:
            raise ValueError(
                f"--resume_round={args.resume_round} is smaller than "
                f"--start_round_index={args.start_round_index}."
            )

        if args.resume_round > final_round_idx:
            raise ValueError(
                f"--resume_round={args.resume_round} is beyond the planned final round "
                f"{final_round_idx}. With --start_round_index={args.start_round_index} "
                f"and --num_rounds={args.num_rounds}, the planned range is "
                f"{args.start_round_index}..{final_round_idx}."
            )


def metric_names_from_spec(spec: str) -> set[str]:
    names: set[str] = set()
    for raw_item in clean_str(spec).split(","):
        item = clean_str(raw_item)
        if not item:
            continue
        raw_name = item.split(":", 1)[0]
        names.add(normalize_stage_key(raw_name).upper())
    return names


def validate_runtime_args(args: argparse.Namespace) -> None:
    if args.no_shape_similarity and args.al_resume_from == "shape":
        args.al_resume_from = "selection"

    if args.pose_metrics is None:
        args.pose_metrics = "DS:1"
    if args.variant_metrics is None:
        args.variant_metrics = "DS:1" if args.no_shape_similarity else "DS:1,SS:1"
    if args.failed_variant_pose_policy is None:
        args.failed_variant_pose_policy = "docking_score"

    configured_metric_names = metric_names_from_spec(args.pose_metrics) | metric_names_from_spec(args.variant_metrics)
    if configured_metric_names.intersection({"IS", "INTERACTION", "INTERACTION_SIMILARITY"}):
        raise ValueError(
            "IS/interaction_similarity is no longer part of this workflow. "
            "Use --controlled_interaction as a hard post-docking gate instead."
        )
    if args.no_shape_similarity and configured_metric_names.intersection(
        {"SS", "SHAPE", "SHAPE_SIMILARITY", "SHAPE_TANIMOTO_SIMILARITY"}
    ):
        raise ValueError(
            "SS/shape_similarity cannot be used in --pose_metrics or --variant_metrics "
            "when --no_shape_similarity is enabled."
        )

    if args.required_mode == "explicit":
        args.check_required_saltbridge = True
    if args.controlled_interaction and args.required_mode != "explicit":
        raise ValueError(
            "--controlled_interaction requires --required_mode explicit because it is "
            "evaluated only after mandatory required-interaction filtering."
        )

    if args.check_required_saltbridge and args.required_receptor_pdb is None:
        args.required_receptor_pdb = args.receptor_pdb

    if args.num_rounds < 1:
        raise ValueError("--num_rounds must be at least 1.")
    if args.start_round_index < 1:
        raise ValueError("--start_round_index must be at least 1.")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1.")
    if args.num_cpu_threads < 1:
        raise ValueError("--num_cpu_threads must be at least 1.")
    if args.target_unique < 1:
        raise ValueError("--target_unique must be at least 1.")
    if args.batch_n < 1:
        raise ValueError("--batch_n must be at least 1.")
    if args.max_batches is not None and args.max_batches < 1:
        raise ValueError("--max_batches must be at least 1 if provided.")
    if args.sampling_batch_multiplier < 1.0:
        raise ValueError("--sampling_batch_multiplier must be >= 1.0.")
    if args.partial_min_unique < 1:
        raise ValueError("--partial_min_unique must be at least 1.")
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
    if args.min_archive_size_for_training < 0:
        raise ValueError("--min_archive_size_for_training must be >= 0")
    if args.max_poses < 1:
        raise ValueError("--max_poses must be at least 1.")
    if args.dock_timeout < 0:
        raise ValueError("--dock_timeout must be >= 0.")
    if args.docking_progress_write_every < 1:
        raise ValueError("--docking_progress_write_every must be at least 1.")
    if args.controlled_interaction_pose_timeout < 0:
        raise ValueError("--controlled_interaction_pose_timeout must be >= 0.")
    if args.controlled_interaction_progress_write_every < 0:
        raise ValueError("--controlled_interaction_progress_write_every must be >= 0.")
    if args.controlled_interaction_max_pending_futures < 0:
        raise ValueError("--controlled_interaction_max_pending_futures must be >= 0.")
    if args.archive_max_size_ratio < 0:
        raise ValueError("--archive_max_size_ratio must be >= 0")
    if args.archive_max_size is not None and args.archive_max_size < 1:
        raise ValueError("--archive_max_size must be >= 1 when provided")

    for name, value in [
        ("--training_train_fraction", args.training_train_fraction),
        ("--training_val_fraction", args.training_val_fraction),
        ("--training_test_fraction", args.training_test_fraction),
    ]:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1 inclusive: {value}")
    training_fraction_total = (
        args.training_train_fraction
        + args.training_val_fraction
        + args.training_test_fraction
    )
    if abs(training_fraction_total - 1.0) > 1e-6:
        raise ValueError(
            "--training_train_fraction + --training_val_fraction + "
            "--training_test_fraction must equal 1.0."
        )
    if args.training_split_policy == "random":
        if args.training_train_fraction <= 0:
            raise ValueError("random training split requires --training_train_fraction > 0")
        if args.training_val_fraction <= 0:
            raise ValueError("random training split requires --training_val_fraction > 0")

    args.gate_order = clean_str(args.gate_order)
    args.gate_order_batches = parse_gate_order_schedule(args.gate_order) if args.gate_order else []
    args.gate_order_target_mode = clean_str(args.gate_order_target_mode).lower()
    if args.gate_order_target_mode not in {"count", "percent"}:
        raise ValueError("--gate_order_target_mode must be 'count' or 'percent'.")
    if args.gate_order_target_mode == "count":
        if args.gate_order_target_value <= 0:
            raise ValueError("--gate_order_target_value must be > 0 for count mode.")
    elif not (0 < args.gate_order_target_value <= 100):
        raise ValueError("--gate_order_target_value must be in (0, 100] for percent mode.")

    validate_range_pair(args.mw_min, args.mw_max, "MW")
    validate_range_pair(args.clogp_min, args.clogp_max, "clogP")
    validate_range_pair(args.tpsa_min, args.tpsa_max, "TPSA")
    validate_range_pair(args.hbd_min, args.hbd_max, "HBD")
    validate_range_pair(
        args.heavy_atom_count_min,
        args.heavy_atom_count_max,
        "heavy atom count",
    )
    validate_range_pair(
        args.stereocenter_count_min,
        args.stereocenter_count_max,
        "stereocenter count",
    )
    validate_range_pair(
        args.formal_charge_min,
        args.formal_charge_max,
        "formal charge",
    )
    validate_range_pair(
        args.cation_count_min,
        args.cation_count_max,
        "cation count",
    )
    validate_range_pair(
        args.rotatable_bonds_min,
        args.rotatable_bonds_max,
        "rotatable bonds",
    )
    validate_range_pair(
        args.consecutive_rotatable_bonds_min,
        args.consecutive_rotatable_bonds_max,
        "consecutive rotatable bonds",
    )
    validate_range_pair(args.qed_min, args.qed_max, "QED")
    validate_range_pair(args.sa_score_min, args.sa_score_max, "SA score")
    validate_range_pair(
        args.ecfp4_similarity_min,
        args.ecfp4_similarity_max,
        "ECFP4 similarity",
    )

    for name, value in [
        ("--heavy_atom_count_min", args.heavy_atom_count_min),
        ("--heavy_atom_count_max", args.heavy_atom_count_max),
        ("--stereocenter_count_min", args.stereocenter_count_min),
        ("--stereocenter_count_max", args.stereocenter_count_max),
        ("--cation_count_min", args.cation_count_min),
        ("--cation_count_max", args.cation_count_max),
        ("--rotatable_bonds_min", args.rotatable_bonds_min),
        ("--rotatable_bonds_max", args.rotatable_bonds_max),
        (
            "--consecutive_rotatable_bonds_min",
            args.consecutive_rotatable_bonds_min,
        ),
        (
            "--consecutive_rotatable_bonds_max",
            args.consecutive_rotatable_bonds_max,
        ),
    ]:
        if value is not None and value < 0:
            raise ValueError(f"{name} must be >= 0: {value}")

    for name, value in [
        ("--ecfp4_similarity_min", args.ecfp4_similarity_min),
        ("--ecfp4_similarity_max", args.ecfp4_similarity_max),
    ]:
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0 and 1 inclusive: {value}")

    if args.gate_order_batches:
        scheduled_gate_names = {
            gate_name
            for item in args.gate_order_batches
            for gate_name in item["gates"]
        }
        if "ecfp4_similarity" in scheduled_gate_names and args.no_ecfp4_similarity:
            raise ValueError(
                "--gate_order includes ecfp4_similarity, but --no_ecfp4_similarity disables "
                "its calculation. Remove --no_ecfp4_similarity or remove that gate."
            )

        configured_descriptor_keys = {
            item["key"] for item in descriptor_filter_config(args)
        }
        missing_gate_definitions: List[str] = []
        for item in args.gate_order_batches:
            for gate_name in item["gates"]:
                if gate_name in {
                    "mw",
                    "clogp",
                    "tpsa",
                    "hbd",
                    "heavy_atom_count",
                    "stereocenter_count",
                    "formal_charge",
                    "cation_count",
                    "rotatable_bonds",
                    "consecutive_rotatable_bonds",
                    "qed",
                    "sa_score",
                    "ecfp4_similarity",
                }:
                    if gate_name not in configured_descriptor_keys and not (
                        gate_name == "ecfp4_similarity"
                        and (args.ecfp4_similarity_min is not None or args.ecfp4_similarity_max is not None)
                    ):
                        missing_gate_definitions.append(gate_name)
                elif gate_name == "controlled_interaction" and not args.controlled_interaction:
                    missing_gate_definitions.append(gate_name)
                elif gate_name == "docking_score" and args.docking_score_min is None:
                    missing_gate_definitions.append(gate_name)
                elif gate_name in {
                    "boiled_egg_yolk",
                    "structural_alerts",
                    "chembl_ring_system",
                    "chembl_lacan",
                    "chembl_ring_lacan",
                }:
                    pass
        if missing_gate_definitions:
            raise ValueError(
                "--gate_order references gates without configured thresholds/ranges: "
                + ", ".join(sorted(set(missing_gate_definitions)))
            )




def main(argv: Optional[Sequence[str]] = None) -> int:
    args = normalize_paths(parse_args(argv))
    finalize_resume_args(args)
    validate_runtime_args(args)
    validate_initial_paths(args)

    scripts = {
        "al_scoring": find_script(
            explicit=args.al_scoring_script,
            tools_dir=args.tools_dir,
            candidate_names=["AL_scoring.py"],
            label="AL_scoring.py",
        ),
        "archive_update": find_script(
            explicit=args.archive_update_script,
            tools_dir=args.tools_dir,
            candidate_names=["archive_update.py"],
            label="archive_update.py",
        ),
        "process_training": find_script(
            explicit=args.process_training_script,
            tools_dir=args.tools_dir,
            candidate_names=["process_training_data.py"],
            label="process_training_data.py",
        ),
        "fine_tuning": find_script(
            explicit=args.fine_tuning_script,
            tools_dir=args.tools_dir,
            candidate_names=["fine_tuning.py", "fine_tunning.py", "finetune_al_round.py"],
            label="fine_tuning.py",
        ),
    }

    if args.run_dir.exists() and args.overwrite_run:
        shutil.rmtree(args.run_dir)

    args.run_dir.mkdir(parents=True, exist_ok=True)

    command_log: List[dict] = []

    loop_start = time.time()

    final_round_idx = args.start_round_index + args.num_rounds - 1
    first_round_to_run = args.resume_round if args.resume else args.start_round_index

    current_checkpoint, current_config = resolve_start_checkpoint_config(
        args=args,
        start_round_idx=first_round_to_run,
    )

    completed_rounds: List[dict] = []
    if args.resume:
        completed_rounds = load_completed_rounds_before(
            args=args,
            start_round_idx=first_round_to_run,
        )

    current_active_gate_batch = resolve_active_gate_batch_for_start(
        args=args,
        first_round_to_run=first_round_to_run,
    )

    atomic_write_json(
        args.run_dir / "active_learning_loop_config.json",
        {
            "argv": sys.argv,
            "run_dir": str(args.run_dir),
            "num_rounds": args.num_rounds,
            "start_round_index": args.start_round_index,
            "final_round_index": final_round_idx,
            "first_round_to_run": first_round_to_run,
            "resume": args.resume,
            "resume_round": args.resume_round,
            "resume_round_dir": str(args.resume_round_dir) if args.resume_round_dir else "",
            "resume_from": args.resume_from,
            "resume_loop_stage": args.resume_loop_stage,
            "al_resume_from": args.al_resume_from,
            "resume_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else "",
            "resume_config": str(args.resume_config) if args.resume_config else "",
            "initial_checkpoint": str(args.initial_checkpoint),
            "initial_config": str(args.initial_config),
            "resolved_start_checkpoint": str(current_checkpoint),
            "resolved_start_config": str(current_config),
            "scripts": {key: str(value) for key, value in scripts.items()},
            "target_unique": args.target_unique,
            "batch_n": args.batch_n,
            "max_batches": args.max_batches,
            "sampling_batch_multiplier": args.sampling_batch_multiplier,
            "allow_partial_sampling": args.allow_partial_sampling,
            "partial_min_unique": args.partial_min_unique,
            "parallel_sampling": bool(args.parallel_sampling),
            "sampling_gpus": args.sampling_gpus,
            "parallel_initial_oversample_factor": args.parallel_initial_oversample_factor,
            "parallel_fill_oversample_factor": args.parallel_fill_oversample_factor,
            "parallel_max_fill_rounds": args.parallel_max_fill_rounds,
            "parallel_per_gpu_target": args.parallel_per_gpu_target,
            "parallel_initial_targets": args.parallel_initial_targets,
            "parallel_fill_gpu": args.parallel_fill_gpu,
            "archive_training_mode": args.archive_training_mode,
            "archive_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else "",
            "archive_dedup_key_columns": args.archive_dedup_key_columns,
            "archive_keep_duplicate": args.archive_keep_duplicate,
            "archive_training_selected_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else "current_round_selected_csv",
            "training_split_seed_per_round": args.training_split_seed_per_round,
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
            "selection_policy": "all_final_filter_pass_variants_for_archive_training",
            "archive_max_size_ratio": args.archive_max_size_ratio,
            "archive_max_size": args.archive_max_size,
            "pose_metrics": args.pose_metrics,
            "variant_metrics": args.variant_metrics,
            "required_mode": args.required_mode,
            "descriptor_filters_requested": descriptor_filter_config(args),
            "selection_gates_requested": selection_gate_config(args),
            "dynamic_gate_state_at_start": dynamic_gate_config(args, current_active_gate_batch),
            "docking_score_min": args.docking_score_min,
            "ecfp4_similarity_min": args.ecfp4_similarity_min,
            "ecfp4_similarity_max": args.ecfp4_similarity_max,
            "require_boiled_egg_yolk": args.require_boiled_egg_yolk,
            "require_no_structural_alerts": args.require_no_structural_alerts,
            "require_chembl_ring_system": args.require_chembl_ring_system,
            "require_chembl_lacan": args.require_chembl_lacan,
            "require_chembl_ring_lacan": args.require_chembl_ring_lacan,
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
            "training_split_policy": args.training_split_policy,
            "training_train_fraction": args.training_train_fraction,
            "training_val_fraction": args.training_val_fraction,
            "training_test_fraction": args.training_test_fraction,
            "training_test_split_required": False,
            "training_dist_cutoff": args.training_dist_cutoff,
            "training_split": {
                "policy": args.training_split_policy,
                "train_fraction": args.training_train_fraction,
                "val_fraction": args.training_val_fraction,
                "test_fraction": args.training_test_fraction,
                "test_split_required": False,
            },
            "fixed_training_pocket": {
                "source_type": "reference_ligand" if args.ref_ligand is not None else "residue_list",
                "source": str(args.ref_ligand) if args.ref_ligand is not None else list(args.resi_list),
                "dist_cutoff": args.training_dist_cutoff if args.ref_ligand is not None else None,
            },
            "finetune_lr": args.finetune_lr,
            "finetune_n_epochs": args.finetune_n_epochs,
            "finetune_batch_size": args.finetune_batch_size,
            "finetune_size_distribution_policy": args.finetune_size_distribution_policy,
        },
    )

    try:
        for round_idx in range(first_round_to_run, final_round_idx + 1):
            resume_this_round = bool(args.resume and round_idx == first_round_to_run)

            next_paths = run_one_round(
                args=args,
                round_idx=round_idx,
                current_checkpoint=current_checkpoint,
                current_config=current_config,
                scripts=scripts,
                command_log=command_log,
                active_gate_batch=current_active_gate_batch,
                resume_this_round=resume_this_round,
                resume_loop_stage=args.resume_loop_stage if resume_this_round else "al_scoring",
                al_resume_from=args.al_resume_from if resume_this_round else "sampling",
            )

            round_dir = args.run_dir / f"round_{round_idx:03d}"

            round_record = {
                "round_index": round_idx,
                "round_dir": str(round_dir),
                "input_checkpoint": str(current_checkpoint),
                "input_config": str(current_config),
                "output_checkpoint": str(next_paths["checkpoint"]),
                "output_config": str(next_paths["config"]),
                "next_round_inputs_json": str(next_paths["next_round_inputs_json"]),
                "resume_this_round": resume_this_round,
                "descriptor_filters_requested": descriptor_filter_config(args),
                "selection_gates_requested": selection_gate_config(args),
                "dynamic_gate_result": next_paths["dynamic_gate_result"],
                "archive_training_enabled": bool(archive_training_enabled(args)),
                "archive_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else "",
                "training_selected_csv": str(archive_csv_path(args)) if archive_training_enabled(args) else str(round_dir / "selected" / "selected_best_poses.csv"),
                "training_loss_history_csv": str(round_dir / "08_finetune" / "training_loss_history.csv"),
            }
            completed_rounds.append(round_record)

            if not args.finetune_dry_run:
                current_checkpoint = next_paths["checkpoint"]
            current_config = next_paths["config"]

            # The transition is committed only after AL scoring, training-data
            # construction, and fine-tuning have all completed successfully.
            dynamic_result = next_paths["dynamic_gate_result"]
            if dynamic_result.get("enabled", False):
                current_active_gate_batch = int(
                    dynamic_result["active_gate_batch_for_next_round"]
                )

            write_loop_state(
                run_dir=args.run_dir,
                completed_rounds=completed_rounds,
                current_checkpoint=current_checkpoint,
                current_config=current_config,
                status="running",
                dynamic_gate_state=dynamic_gate_config(args, current_active_gate_batch),
            )

        elapsed = time.time() - loop_start

        summary = {
            "status": "ok",
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
            "run_dir": str(args.run_dir),
            "start_round_index": args.start_round_index,
            "final_round_index": final_round_idx,
            "first_round_run_this_time": first_round_to_run,
            "resume": args.resume,
            "resume_round": args.resume_round,
            "resume_from": args.resume_from,
            "resume_loop_stage": args.resume_loop_stage,
            "al_resume_from": args.al_resume_from,
            "descriptor_filters_requested": descriptor_filter_config(args),
            "selection_gates_requested": selection_gate_config(args),
            "dynamic_gate_state_for_next_round": dynamic_gate_config(args, current_active_gate_batch),
            "completed_rounds": completed_rounds,
            "final_checkpoint": str(current_checkpoint),
            "final_config": str(current_config),
            "command_log": command_log,
        }

        atomic_write_json(args.run_dir / "active_learning_loop_summary.json", summary)
        atomic_write_json(args.run_dir / "active_learning_loop_command_log.json", {"commands": command_log})

        write_loop_state(
            run_dir=args.run_dir,
            completed_rounds=completed_rounds,
            current_checkpoint=current_checkpoint,
            current_config=current_config,
            status="ok",
            dynamic_gate_state=dynamic_gate_config(args, current_active_gate_batch),
        )

        print()
        print("=" * 100)
        print("ACTIVE-LEARNING LOOP FINISHED")
        print("=" * 100)
        print(f"Run folder:       {args.run_dir}")
        print(f"Rounds completed: {len(completed_rounds)}")
        print(f"Final checkpoint: {current_checkpoint}")
        print(f"Final config:     {current_config}")
        print(f"Elapsed:          {fmt_time(elapsed)}")

        return 0

    except Exception as exc:
        elapsed = time.time() - loop_start

        failure = {
            "status": "failed",
            "error": str(exc),
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
            "run_dir": str(args.run_dir),
            "start_round_index": args.start_round_index,
            "final_round_index": final_round_idx,
            "first_round_run_this_time": first_round_to_run,
            "resume": args.resume,
            "resume_round": args.resume_round,
            "resume_from": args.resume_from,
            "resume_loop_stage": args.resume_loop_stage,
            "al_resume_from": args.al_resume_from,
            "descriptor_filters_requested": descriptor_filter_config(args),
            "selection_gates_requested": selection_gate_config(args),
            "dynamic_gate_state": dynamic_gate_config(args, current_active_gate_batch),
            "completed_rounds": completed_rounds,
            "current_checkpoint": str(current_checkpoint),
            "current_config": str(current_config),
            "command_log": command_log,
        }

        atomic_write_json(args.run_dir / "active_learning_loop_failed.json", failure)
        atomic_write_json(args.run_dir / "active_learning_loop_command_log.json", {"commands": command_log})

        write_loop_state(
            run_dir=args.run_dir,
            completed_rounds=completed_rounds,
            current_checkpoint=current_checkpoint,
            current_config=current_config,
            status="failed",
            dynamic_gate_state=dynamic_gate_config(args, current_active_gate_batch),
        )

        print()
        print("=" * 100)
        print("ACTIVE-LEARNING LOOP FAILED")
        print("=" * 100)
        print(str(exc), file=sys.stderr)
        print(f"Failure summary: {args.run_dir / 'active_learning_loop_failed.json'}", file=sys.stderr)

        return 1


if __name__ == "__main__":
    sys.exit(main())