#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect every filter-passing molecule from a multi-round run into one table.

Input:
    run_dir/round_XXX/selected/selected_best_poses.csv

    In AL_scoring.py, rank_and_select_variants does `selected = ranked.copy()`
    with no top-k pruning, so selected_best_poses.csv already contains exactly
    the variants whose representative pose passed every active gate. It is the
    pass set, not a ranked subset of it.

    If that file is missing, the collector falls back to
    round_XXX/06_selection/all_variant_best_poses.csv filtered on
    variant_final_filter_pass, which is the same set computed the long way.

Output:
    run_dir/collected/passing_molecules.csv
        One row per passing LigPrep variant per round, with the round index and
        seed, the SMILES, and every gate's value plus its pass/fail flag.

    run_dir/collected/passing_molecules.smi
        Tab-separated SMILES + name, for anything that wants a plain SMILES file.

    run_dir/collected/collection_summary.json
        Per-round counts, gate attrition, and column provenance.

Duplicate policy:
    None. Duplicates are kept exactly as produced. The same molecule sampled in
    three different rounds appears three times, which is what makes the
    per-round counts independent. Deduplicate later if you want unique-chemotype
    numbers; archive_update.py already implements that if you need it.

Column layout:
    identity -> SMILES -> per-gate blocks -> post-docking -> final verdict
    -> every remaining original column, so nothing from the source CSV is lost.

Standalone use:
    python collect_passing.py --run_dir /path/to/baseline_run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd


ROUND_RE = re.compile(r"^round_(\d+)$")


# Gate name -> (value column, kind). Mirrors PROPERTY_GATE_DEFINITIONS in
# variant_properties.py plus the two post-docking gates that live elsewhere.
# "range" gates carry a numeric value; "bool" gates carry true/false.
GATE_VALUE_COLUMNS: List[Tuple[str, str, str]] = [
    ("mw", "rdkit_mol_wt", "range"),
    ("clogp", "rdkit_clogp", "range"),
    ("tpsa", "rdkit_tpsa", "range"),
    ("hbd", "rdkit_hbond_donors", "range"),
    ("heavy_atom_count", "rdkit_heavy_atom_count", "range"),
    ("stereocenter_count", "rdkit_stereocenter_count", "range"),
    ("formal_charge", "rdkit_formal_charge", "range"),
    ("cation_count", "rdkit_cation_count", "range"),
    ("rotatable_bonds", "rdkit_rotatable_bonds", "range"),
    ("consecutive_rotatable_bonds", "rdkit_max_consecutive_rotatable_bonds", "range"),
    ("qed", "rdkit_qed", "range"),
    ("sa_score", "rdkit_sa_score", "range"),
    ("ecfp4_similarity", "ecfp4_unfolded_bit_tanimoto_to_ref", "range"),
    ("structural_alerts", "rdkit_structural_alerts_pass", "bool"),
    ("boiled_egg_yolk", "boiled_egg_in_bbb_yolk", "bool"),
    ("chembl_ring_system", "chembl_ring_system_pass", "bool"),
    ("chembl_lacan", "chembl_lacan_pass", "bool"),
    ("chembl_ring_lacan", "chembl_combined_gate_pass", "bool"),
]

# Per-gate result columns written by pre_docking_filter.annotate_gate_result.
GATE_RESULT_SUFFIXES = ["pass", "evaluated", "value", "minimum", "maximum", "status"]

IDENTITY_COLUMNS = [
    "baseline_round_index",
    "baseline_round_name",
    "baseline_round_seed",
    "variant_name",
    "ligprep_variant_label",
    "parent_index",
    "parent_name",
]

SMILES_COLUMNS = [
    "rdkit_smiles_noh",
    "parent_smiles_noh",
    "chembl_canonical_smiles",
]

# Extra descriptor context that is not itself a gate but is worth having beside
# the gate values.
EXTRA_PROPERTY_COLUMNS = [
    "rdkit_stereocenter_assigned_count",
    "rdkit_stereocenter_unassigned_count",
    "rdkit_structural_alerts_total_hits",
    "rdkit_structural_alerts_triggered_catalogs",
    "boiled_egg_in_gia_white",
    "boiled_egg_gia_ellipse_value",
    "boiled_egg_bbb_ellipse_value",
    "chembl_has_rings",
    "chembl_lacan_result",
    "chembl_rdkit_ring_count",
]

POSTDOCKING_COLUMNS = [
    "docking_score",
    "docking_status",
    "pose_name",
    "pose_file",
    "required_interactions_pass",
    "controlled_interaction_pass",
    "controlled_interaction_evaluated",
    "controlled_interactions_present",
    "controlled_interactions_missing",
    "shape_tanimoto_similarity",
    "shape_overlay_score",
]

VERDICT_COLUMNS = [
    "predocking_filter_pass",
    "predocking_filter_failed_reasons",
    "variant_final_filter_pass",
    "variant_final_filter_failed_reasons",
    "variant_final_docking_score",
    "variant_global_rank",
]


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def truthy(value) -> bool:
    return clean_str(value).lower() in {"1", "true", "yes", "y", "t"}


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_df(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_csv_df(path: Path) -> pd.DataFrame:
    """Read as text. These CSVs mix numbers, booleans and free-text reasons."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def discover_round_dirs(run_dir: Path) -> List[Path]:
    rounds = []
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and ROUND_RE.match(child.name):
            rounds.append(child)
    return sorted(rounds, key=lambda p: int(ROUND_RE.match(p.name).group(1)))


def round_index_of(round_dir: Path) -> int:
    match = ROUND_RE.match(round_dir.name)
    return int(match.group(1)) if match else 0


def round_seed_of(round_dir: Path) -> str:
    """Read the seed this round actually sampled with, if it was recorded."""
    for name in ["baseline_round_summary.json", "baseline_round_input.json"]:
        path = round_dir / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        seed = payload.get("round_seed")
        if seed is not None:
            return str(seed)
    return ""


def load_round_passing_rows(round_dir: Path) -> Tuple[pd.DataFrame, str]:
    """Return the filter-passing rows for one round, and which file they came from."""
    selected_csv = round_dir / "selected" / "selected_best_poses.csv"
    all_csv = round_dir / "06_selection" / "all_variant_best_poses.csv"

    if selected_csv.is_file():
        frame = read_csv_df(selected_csv)
        if not frame.empty:
            # selected_best_poses.csv is already the pass set, but re-assert the
            # flag when present so a future change to selection cannot silently
            # let non-passing rows through.
            if "variant_final_filter_pass" in frame.columns:
                frame = frame[frame["variant_final_filter_pass"].apply(truthy)].copy()
            return frame, str(selected_csv)
        return frame, str(selected_csv)

    if all_csv.is_file():
        frame = read_csv_df(all_csv)
        if "variant_final_filter_pass" not in frame.columns:
            raise ValueError(
                f"{all_csv} has no variant_final_filter_pass column, so passing "
                "molecules cannot be identified."
            )
        frame = frame[frame["variant_final_filter_pass"].apply(truthy)].copy()
        return frame, str(all_csv)

    raise FileNotFoundError(
        f"No selection output found for {round_dir.name}. Looked for:\n"
        f"  {selected_csv}\n  {all_csv}"
    )


def build_column_order(columns: Sequence[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """Order the output columns and report which gate blocks were found.

    Anything not explicitly placed is appended at the end, so the output is a
    reordering of the source rather than a lossy subset.
    """
    available = list(columns)
    available_set = set(available)
    ordered: List[str] = []
    seen = set()

    def take(name: str) -> None:
        if name in available_set and name not in seen:
            ordered.append(name)
            seen.add(name)

    for name in IDENTITY_COLUMNS:
        take(name)
    for name in SMILES_COLUMNS:
        take(name)

    gate_blocks: Dict[str, List[str]] = {}
    for gate_name, value_column, _kind in GATE_VALUE_COLUMNS:
        block: List[str] = []
        if value_column in available_set and value_column not in seen:
            block.append(value_column)
        for suffix in GATE_RESULT_SUFFIXES:
            column = f"predocking_gate_{gate_name}_{suffix}"
            if column in available_set and column not in seen:
                block.append(column)
        for column in block:
            take(column)
        if block:
            gate_blocks[gate_name] = block

    for name in EXTRA_PROPERTY_COLUMNS:
        take(name)
    for name in POSTDOCKING_COLUMNS:
        take(name)
    for name in VERDICT_COLUMNS:
        take(name)

    # Everything else, original order preserved.
    for name in available:
        take(name)

    return ordered, gate_blocks


def gate_attrition_for_round(round_dir: Path) -> Dict[str, int]:
    """Count how many variants each pre-docking gate rejected in this round.

    Reads all_variant_best_poses.csv, which retains failing rows. Answers the
    obvious follow-up to "how many passed": which gate is doing the killing.
    """
    all_csv = round_dir / "06_selection" / "all_variant_best_poses.csv"
    if not all_csv.is_file():
        return {}

    try:
        frame = read_csv_df(all_csv)
    except Exception:
        return {}
    if frame.empty:
        return {}

    counts: Dict[str, int] = {}
    for gate_name, _value_column, _kind in GATE_VALUE_COLUMNS:
        column = f"predocking_gate_{gate_name}_pass"
        if column not in frame.columns:
            continue
        values = frame[column]
        evaluated = values.apply(lambda v: clean_str(v) != "")
        failed = values.apply(lambda v: clean_str(v) != "" and not truthy(v))
        if int(evaluated.sum()) > 0:
            counts[gate_name] = int(failed.sum())

    for column, label in [
        ("required_interactions_pass", "required_interaction"),
        ("controlled_interaction_pass", "controlled_interaction"),
    ]:
        if column not in frame.columns:
            continue
        values = frame[column]
        evaluated = values.apply(lambda v: clean_str(v) != "")
        if int(evaluated.sum()) > 0:
            counts[label] = int(
                values.apply(lambda v: clean_str(v) != "" and not truthy(v)).sum()
            )

    return counts


def write_smi_file(path: Path, frame: pd.DataFrame, smiles_column: str) -> int:
    """Write a plain tab-separated SMILES file. Blank SMILES rows are skipped."""
    if smiles_column not in frame.columns:
        return 0

    name_column = "variant_name" if "variant_name" in frame.columns else None
    lines: List[str] = []
    for _, row in frame.iterrows():
        smiles = clean_str(row.get(smiles_column, ""))
        if not smiles:
            continue
        if name_column:
            name = clean_str(row.get(name_column, ""))
            round_index = clean_str(row.get("baseline_round_index", ""))
            label = f"{name}_r{round_index}" if round_index else name
        else:
            label = ""
        lines.append(f"{smiles}\t{label}".rstrip())

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, path)
    return len(lines)


def collect(args: argparse.Namespace) -> dict:
    run_dir = args.run_dir
    round_dirs = discover_round_dirs(run_dir)

    if args.rounds:
        wanted = set(args.rounds)
        round_dirs = [rd for rd in round_dirs if round_index_of(rd) in wanted]

    if not round_dirs:
        raise FileNotFoundError(f"No round_XXX directories found under {run_dir}")

    out_dir = args.out_dir
    frames: List[pd.DataFrame] = []
    per_round: List[dict] = []

    print()
    print("=" * 90)
    print("COLLECTING FILTER-PASSING MOLECULES")
    print("=" * 90)
    print(f"Run directory: {run_dir}")
    print(f"Rounds found:  {len(round_dirs)}")
    print()

    for round_dir in round_dirs:
        index = round_index_of(round_dir)
        seed = round_seed_of(round_dir)

        try:
            frame, source = load_round_passing_rows(round_dir)
        except (FileNotFoundError, ValueError) as error:
            if args.skip_missing_rounds:
                print(f"  {round_dir.name}: SKIPPED ({error})")
                per_round.append(
                    {
                        "round_index": index,
                        "round_name": round_dir.name,
                        "round_seed": seed,
                        "passing_count": 0,
                        "source_csv": "",
                        "skipped_reason": str(error),
                    }
                )
                continue
            raise

        count = len(frame)

        if count:
            frame = frame.copy()
            frame.insert(0, "baseline_round_index", index)
            frame.insert(1, "baseline_round_name", round_dir.name)
            frame.insert(2, "baseline_round_seed", seed)
            frames.append(frame)

        attrition = gate_attrition_for_round(round_dir) if args.gate_attrition else {}

        per_round.append(
            {
                "round_index": index,
                "round_name": round_dir.name,
                "round_seed": seed,
                "passing_count": count,
                "source_csv": source,
                "gate_rejections": attrition,
            }
        )
        print(f"  {round_dir.name}: {count:>6} passing   (seed {seed or 'n/a'})")

    if not frames:
        raise ValueError(
            "No passing molecules found in any round. Every round selected zero "
            "variants, or the selection outputs are missing."
        )

    pooled = pd.concat(frames, ignore_index=True, sort=False)
    ordered_columns, gate_blocks = build_column_order(list(pooled.columns))
    pooled = pooled[ordered_columns]

    csv_path = out_dir / "passing_molecules.csv"
    atomic_write_df(csv_path, pooled)

    smi_path = out_dir / "passing_molecules.smi"
    smi_count = write_smi_file(smi_path, pooled, args.smiles_column)

    counts = [entry["passing_count"] for entry in per_round if not entry.get("skipped_reason")]
    total = int(sum(counts))
    mean = (total / len(counts)) if counts else 0.0
    if len(counts) > 1:
        variance = sum((c - mean) ** 2 for c in counts) / (len(counts) - 1)
        stdev = variance ** 0.5
    else:
        stdev = 0.0

    unique_smiles = ""
    if args.smiles_column in pooled.columns:
        non_empty = [s for s in pooled[args.smiles_column].tolist() if clean_str(s)]
        unique_smiles = len(set(non_empty))

    summary = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "rounds_collected": len([e for e in per_round if not e.get("skipped_reason")]),
        "total_passing_rows": total,
        "duplicates_removed": False,
        "unique_smiles_in_pool": unique_smiles,
        "per_round_passing_count": {
            entry["round_name"]: entry["passing_count"] for entry in per_round
        },
        "passing_count_mean": mean,
        "passing_count_stdev": stdev,
        "passing_count_min": min(counts) if counts else 0,
        "passing_count_max": max(counts) if counts else 0,
        "smiles_column": args.smiles_column,
        "smi_rows_written": smi_count,
        "gate_blocks_found": {name: block for name, block in gate_blocks.items()},
        "gates_not_found": [
            name
            for name, _column, _kind in GATE_VALUE_COLUMNS
            if name not in gate_blocks
        ],
        "output_columns": ordered_columns,
        "rounds": per_round,
    }

    atomic_write_json(out_dir / "collection_summary.json", summary)

    print()
    print("-" * 90)
    print(f"Total passing rows:  {total} (duplicates kept)")
    if unique_smiles != "":
        print(f"Unique SMILES:       {unique_smiles}")
    print(f"Per round:           mean={mean:.1f}  stdev={stdev:.1f}  "
          f"min={min(counts) if counts else 0}  max={max(counts) if counts else 0}")
    print(f"Columns written:     {len(ordered_columns)}")
    if summary["gates_not_found"]:
        print(f"Gates with no columns in source: {', '.join(summary['gates_not_found'])}")
    print()
    print(f"  {csv_path}")
    print(f"  {smi_path}")
    print(f"  {out_dir / 'collection_summary.json'}")

    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect every filter-passing molecule from a multi-round run into "
            "one CSV with SMILES and all gate values. Duplicates are kept."
        )
    )
    parser.add_argument("--run_dir", required=True, type=Path)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Default: run_dir/collected",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of round indices, e.g. --rounds 1 2 3.",
    )
    parser.add_argument(
        "--smiles_column",
        default="rdkit_smiles_noh",
        help=(
            "SMILES column used for the .smi file and the unique count. "
            "rdkit_smiles_noh is the canonical de-H isomeric SMILES of the "
            "prepared LigPrep variant, which is the molecule that was docked."
        ),
    )
    parser.add_argument(
        "--gate_attrition",
        action="store_true",
        help=(
            "Also count per-gate rejections from all_variant_best_poses.csv, "
            "which shows which gate removed the most variants."
        ),
    )
    parser.add_argument(
        "--skip_missing_rounds",
        action="store_true",
        help="Continue when a round has no selection output instead of failing.",
    )
    args = parser.parse_args(argv)

    args.run_dir = args.run_dir.expanduser().resolve()
    if not args.run_dir.is_dir():
        raise FileNotFoundError(f"--run_dir not found: {args.run_dir}")
    if args.out_dir is None:
        args.out_dir = args.run_dir / "collected"
    args.out_dir = args.out_dir.expanduser().resolve()

    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    collect(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())