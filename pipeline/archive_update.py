#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cumulative filter-pass archive updater for DiffSBDD active learning.

This replaces the old fixed-size elite archive. It runs after AL_scoring.py and
before process_training_data.py.

Input:
    round_XXX/06_selection/all_variant_best_poses.csv

Current-round archive candidates:
    rows with variant_final_filter_pass == true

Archive behavior:
    previous archive + current passing rows
        -> global duplicate handling
        -> optional max archive-size pruning by docking score
        -> copy surviving pose files into run_dir/archive/files/
        -> write run_dir/archive/archive_selected_best_poses.csv

Training should then use the updated global archive CSV as --selected_csv.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def truthy(value) -> bool:
    return clean_str(value).lower() in {"1", "true", "t", "yes", "y", "ok"}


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


def atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.fillna("").to_csv(tmp, index=False)
    os.replace(tmp, path)


def read_csv_df(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str).fillna("")


def parse_csv_list(text: str) -> List[str]:
    return [x.strip() for x in clean_str(text).split(",") if x.strip()]


def pose_suffix(src: Path) -> str:
    name = src.name.lower()
    if name.endswith(".sdf.gz"):
        return ".sdf.gz"
    if name.endswith(".sdfgz"):
        return ".sdfgz"
    if name.endswith(".sdf"):
        return ".sdf"
    if name.endswith(".mol2"):
        return ".mol2"
    return src.suffix or ".sdf"


def safe_filename_piece(value: str, fallback: str) -> str:
    text = clean_str(value) or fallback
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text[:120] if text else fallback


def resolve_existing_path(value: str, base_dirs: Sequence[Path]) -> Optional[Path]:
    text = clean_str(value)
    if not text:
        return None
    p = Path(text)
    candidates: List[Path] = []
    if p.is_absolute():
        candidates.append(p)
    else:
        for base in base_dirs:
            candidates.append(base / p)
            candidates.append(base / p.name)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except Exception:
            pass
    return None


def source_pose_path(row: pd.Series, round_dir: Path, archive_files_dir: Path) -> Tuple[Optional[Path], str]:
    base_dirs = [
        round_dir,
        round_dir / "files",
        round_dir / "selected" / "files",
        round_dir / "06b_archive" / "files",
        archive_files_dir,
    ]
    for column in [
        "archive_pose_file",
        "shape_pose_file",
        "pose_file",
        "shape_pose_file_original",
        "pose_file_original",
    ]:
        if column not in row.index:
            continue
        p = resolve_existing_path(clean_str(row.get(column, "")), base_dirs)
        if p is not None:
            return p, column
    return None, ""


def current_pass_filter(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series([], dtype=bool)
    if "variant_final_filter_pass" in df.columns:
        return df["variant_final_filter_pass"].apply(truthy)
    if "variant_eligible_for_final_selection" in df.columns:
        return df["variant_eligible_for_final_selection"].apply(truthy)
    if "variant_required_pass" in df.columns:
        return df["variant_required_pass"].apply(truthy)
    if "required_interactions_pass" in df.columns:
        return df["required_interactions_pass"].apply(truthy)
    raise ValueError(
        "Current CSV does not contain variant_final_filter_pass, "
        "variant_eligible_for_final_selection, or required pass columns."
    )


def build_auto_dedup_key(row: pd.Series) -> str:
    parent = (
        clean_str(row.get("parent_smiles_noh", ""))
        or clean_str(row.get("smiles_noh", ""))
        or f"parent_index:{clean_str(row.get('parent_index', ''))}"
    )
    variant = (
        clean_str(row.get("ligprep_variant_label", ""))
        or clean_str(row.get("variant_index", ""))
        or clean_str(row.get("variant_name", ""))
        or clean_str(row.get("pose_name", ""))
    )
    return f"{parent}||{variant}"


def add_dedup_key(df: pd.DataFrame, key_spec: str) -> pd.DataFrame:
    out = df.copy()
    if clean_str(key_spec).lower() == "auto":
        out["archive_dedup_key"] = out.apply(build_auto_dedup_key, axis=1)
        out["archive_dedup_key_columns_used"] = "auto:parent_smiles_noh/smiles_noh + ligprep_variant_label/variant_index"
        return out
    cols = parse_csv_list(key_spec)
    if not cols:
        raise ValueError("--dedup_key_columns must be 'auto' or a comma-separated list")
    missing = [c for c in cols if c not in out.columns]
    if missing:
        raise ValueError("Dedup key column(s) missing from archive input: " + ", ".join(missing))
    out["archive_dedup_key"] = out[cols].fillna("").astype(str).agg("||".join, axis=1)
    out["archive_dedup_key_columns_used"] = ",".join(cols)
    return out


def numeric_series(df: pd.DataFrame, column: str, default: float) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def best_score_for_sort(df: pd.DataFrame) -> pd.Series:
    if "variant_final_docking_score" in df.columns:
        return numeric_series(df, "variant_final_docking_score", float("inf"))
    return numeric_series(df, "docking_score", float("inf"))


def prepare_current_rows(current_raw: pd.DataFrame, round_name: str, current_csv: Path) -> pd.DataFrame:
    mask = current_pass_filter(current_raw)
    current = current_raw[mask].copy()
    if current.empty:
        return current
    current["archive_origin_round"] = round_name
    current["archive_first_seen_round"] = round_name
    current["archive_updated_round"] = round_name
    current["archive_current_round_candidate"] = "true"
    current["archive_input_source_csv"] = str(current_csv)
    current["archive_gate_pass"] = "true"
    current["archive_gate_message"] = "variant_final_filter_pass_true"
    current["archive_update_action"] = "current_round_candidate"
    return current


def prepare_previous_rows(previous: pd.DataFrame, round_name: str) -> pd.DataFrame:
    if previous.empty:
        return previous
    out = previous.copy()
    if "archive_origin_round" not in out.columns:
        out["archive_origin_round"] = out.get("archive_first_seen_round", "")
    if "archive_first_seen_round" not in out.columns:
        out["archive_first_seen_round"] = out["archive_origin_round"]
    out["archive_updated_round"] = round_name
    out["archive_current_round_candidate"] = "false"
    out["archive_update_action"] = "previous_archive_candidate"
    return out


def choose_duplicate_survivors(combined: pd.DataFrame, keep_duplicate: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if combined.empty:
        return combined, combined
    out = combined.copy()
    out["_archive_sort_is_current"] = out["archive_current_round_candidate"].apply(lambda x: 1 if truthy(x) else 0)
    out["_archive_sort_score"] = best_score_for_sort(out)
    out["_archive_sort_first_seen"] = numeric_series(out, "archive_first_seen_index", 10**12)
    if keep_duplicate == "best_docking_score":
        sort_cols = ["archive_dedup_key", "_archive_sort_score", "_archive_sort_is_current", "_archive_sort_first_seen"]
        ascending = [True, True, True, True]
    elif keep_duplicate == "first_seen":
        sort_cols = ["archive_dedup_key", "_archive_sort_first_seen", "_archive_sort_is_current", "_archive_sort_score"]
        ascending = [True, True, True, True]
    elif keep_duplicate == "last_seen":
        sort_cols = ["archive_dedup_key", "_archive_sort_is_current", "_archive_sort_score", "_archive_sort_first_seen"]
        ascending = [True, False, True, True]
    else:
        raise ValueError(f"Unknown keep_duplicate mode: {keep_duplicate}")
    sorted_df = out.sort_values(sort_cols, ascending=ascending, kind="mergesort").copy()
    survivor_index = sorted_df.drop_duplicates(subset=["archive_dedup_key"], keep="first").index
    survivors = out.loc[survivor_index].copy()
    duplicates = out.drop(index=survivor_index).copy()
    drop_cols = ["_archive_sort_is_current", "_archive_sort_score", "_archive_sort_first_seen"]
    return survivors.drop(columns=drop_cols, errors="ignore"), duplicates.drop(columns=drop_cols, errors="ignore")


def order_archive_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_sort_score"] = best_score_for_sort(out)
    out["_sort_first_seen"] = numeric_series(out, "archive_first_seen_index", 10**12)
    out["_sort_parent"] = numeric_series(out, "parent_index", 10**12)
    out["_sort_variant"] = numeric_series(out, "variant_index", 10**12)
    out = out.sort_values(
        ["_sort_score", "_sort_first_seen", "_sort_parent", "_sort_variant", "archive_dedup_key"],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    ).drop(columns=["_sort_score", "_sort_first_seen", "_sort_parent", "_sort_variant"], errors="ignore")
    out = out.reset_index(drop=True)
    out["archive_rank"] = [str(i) for i in range(1, len(out) + 1)]
    return out


def resolve_max_archive_size(args: argparse.Namespace) -> int:
    """Return 0 for no maximum archive cap."""
    if args.archive_max_size is not None:
        return int(args.archive_max_size)
    if args.archive_max_size_ratio <= 0:
        return 0
    if args.sampling_target_unique is None or args.sampling_target_unique <= 0:
        raise ValueError(
            "--archive_max_size_ratio > 0 requires --sampling_target_unique, "
            "usually the same value as active_learning_loop.py --target_unique."
        )
    return max(1, int(math.floor(float(args.sampling_target_unique) * float(args.archive_max_size_ratio))))


def docking_prune_score(df: pd.DataFrame) -> pd.Series:
    # Lower/more-negative docking score is better. Prefer the post-funnel
    # representative score; fall back to the pose docking_score column.
    return best_score_for_sort(df)


def prune_archive_to_max_size(archive: pd.DataFrame, max_archive_size: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if archive.empty or max_archive_size <= 0 or len(archive) <= max_archive_size:
        return archive.copy(), archive.head(0).copy()
    out = archive.copy()
    out["_archive_prune_score"] = docking_prune_score(out)
    out["_archive_prune_first_seen"] = numeric_series(out, "archive_first_seen_index", 10**12)
    out["_archive_prune_parent"] = numeric_series(out, "parent_index", 10**12)
    out["_archive_prune_variant"] = numeric_series(out, "variant_index", 10**12)
    out = out.sort_values(
        [
            "_archive_prune_score",
            "_archive_prune_first_seen",
            "_archive_prune_parent",
            "_archive_prune_variant",
            "archive_dedup_key",
        ],
        ascending=[True, True, True, True, True],
        kind="mergesort",
    ).copy()
    kept = out.head(max_archive_size).copy()
    pruned = out.iloc[max_archive_size:].copy()
    if not pruned.empty:
        pruned["archive_prune_reason"] = "worse_docking_score_beyond_max_archive_size"
    drop_cols = [
        "_archive_prune_score",
        "_archive_prune_first_seen",
        "_archive_prune_parent",
        "_archive_prune_variant",
    ]
    kept = kept.drop(columns=drop_cols, errors="ignore")
    pruned = pruned.drop(columns=drop_cols, errors="ignore")
    return order_archive_rows(kept), pruned


def copy_archive_pose_files(
    archive_df: pd.DataFrame,
    archive_files_dir: Path,
    snapshot_files_dir: Path,
    round_dir: Path,
    round_name: str,
    no_copy_pose_files: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    out = archive_df.copy()
    copy_rows: List[dict] = []
    for col in [
        "archive_pose_file",
        "archive_pose_source_column",
        "round_local_archive_pose_file",
        "shape_pose_file_original",
        "pose_file_original",
    ]:
        if col not in out.columns:
            out[col] = ""
    if no_copy_pose_files:
        return out, pd.DataFrame(copy_rows)
    tmp_dir = archive_files_dir.parent / (archive_files_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if snapshot_files_dir.exists():
        shutil.rmtree(snapshot_files_dir)
    snapshot_files_dir.mkdir(parents=True, exist_ok=True)
    for i, row in out.iterrows():
        old_shape = clean_str(row.get("shape_pose_file", ""))
        old_pose = clean_str(row.get("pose_file", ""))
        if old_shape and not clean_str(row.get("shape_pose_file_original", "")):
            out.at[i, "shape_pose_file_original"] = old_shape
        if old_pose and not clean_str(row.get("pose_file_original", "")):
            out.at[i, "pose_file_original"] = old_pose
        src, src_col = source_pose_path(row, round_dir=round_dir, archive_files_dir=archive_files_dir)
        status = ""
        global_text = ""
        local_text = ""
        if src is None:
            status = "missing_source_pose"
        else:
            rank_text = clean_str(row.get("archive_rank", str(i + 1)))
            try:
                rank_int = int(float(rank_text))
            except Exception:
                rank_int = i + 1
            pose_piece = safe_filename_piece(clean_str(row.get("pose_name", src.stem)), src.stem)
            origin_piece = safe_filename_piece(clean_str(row.get("archive_origin_round", round_name)), round_name)
            dst_name = f"rank_{rank_int:06d}__{origin_piece}__{pose_piece}{pose_suffix(src)}"
            tmp_dst = tmp_dir / dst_name
            final_dst = archive_files_dir / dst_name
            try:
                shutil.copy2(src, tmp_dst)
                global_text = str(final_dst.resolve())
                status = "copied_global"
            except Exception as exc:
                status = f"global_copy_failed:{type(exc).__name__}:{exc}"
            is_current = truthy(row.get("archive_current_round_candidate", ""))
            if global_text and is_current:
                local_dst = snapshot_files_dir / dst_name
                try:
                    shutil.copy2(tmp_dst, local_dst)
                    local_text = str(local_dst.resolve())
                    status += ";copied_round_local"
                except Exception as exc:
                    status += f";round_local_copy_failed:{type(exc).__name__}:{exc}"
            if global_text:
                out.at[i, "archive_pose_file"] = global_text
                out.at[i, "archive_pose_source_column"] = src_col
                out.at[i, "shape_pose_file"] = global_text
                out.at[i, "pose_file"] = global_text
                out.at[i, "round_local_archive_pose_file"] = local_text
        copy_rows.append(
            {
                "archive_rank": clean_str(out.at[i, "archive_rank"] if "archive_rank" in out.columns else str(i + 1)),
                "archive_dedup_key": clean_str(row.get("archive_dedup_key", "")),
                "pose_name": clean_str(row.get("pose_name", "")),
                "source_pose_file": str(src) if src is not None else "",
                "global_archive_pose_file": global_text,
                "round_local_archive_pose_file": local_text,
                "copy_status": status,
            }
        )
    if archive_files_dir.exists():
        shutil.rmtree(archive_files_dir)
    os.replace(tmp_dir, archive_files_dir)
    return out, pd.DataFrame(copy_rows)


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    priority = [
        "archive_rank",
        "archive_dedup_key",
        "archive_dedup_key_columns_used",
        "archive_update_action",
        "archive_origin_round",
        "archive_first_seen_round",
        "archive_updated_round",
        "archive_current_round_candidate",
        "archive_gate_pass",
        "archive_gate_message",
        "archive_pose_file",
        "round_local_archive_pose_file",
        "archive_pose_source_column",
        "variant_final_filter_pass",
        "variant_final_filter_failed_reasons",
        "variant_required_pass",
        "variant_controlled_interaction_pass",
        "variant_docking_score_gate_pass",
        "variant_final_docking_score",
        "parent_index",
        "parent_name",
        "parent_smiles_noh",
        "smiles_noh",
        "variant_index",
        "variant_name",
        "ligprep_variant_label",
        "pose_rank",
        "pose_name",
        "pose_file",
        "shape_pose_file",
        "docking_score",
        "required_interactions_pass",
        "controlled_interaction_pass",
        "controlled_interactions_present",
        "controlled_interactions_missing",
    ]
    cols = []
    seen = set()
    for col in priority:
        if col in df.columns and col not in seen:
            cols.append(col)
            seen.add(col)
    for col in df.columns:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return df[cols].copy()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Update cumulative filter-pass active-learning archive.")
    parser.add_argument("--round_dir", required=True, type=Path)
    parser.add_argument("--current_csv", type=Path, default=None)
    parser.add_argument("--previous_archive_csv", type=Path, default=None)
    parser.add_argument("--archive_csv_out", type=Path, default=None)
    parser.add_argument("--archive_state_json_out", type=Path, default=None)
    parser.add_argument("--archive_files_dir", type=Path, default=None)
    parser.add_argument("--snapshot_dir", type=Path, default=None)
    parser.add_argument("--dedup_key_columns", default="auto")
    parser.add_argument("--keep_duplicate", choices=["best_docking_score", "first_seen", "last_seen"], default="best_docking_score")
    parser.add_argument(
        "--sampling_target_unique",
        type=int,
        default=None,
        help="Sampling target_unique from the active-learning loop. Used with --archive_max_size_ratio.",
    )
    parser.add_argument(
        "--archive_max_size_ratio",
        type=float,
        default=0.5,
        help=(
            "Maximum archive size as a ratio of --sampling_target_unique. "
            "Default 0.5 means sampling target 20000 gives max archive size 10000. "
            "Use 0 to disable ratio-based pruning."
        ),
    )
    parser.add_argument(
        "--archive_max_size",
        type=int,
        default=None,
        help="Optional absolute maximum archive size; overrides --archive_max_size_ratio.",
    )
    parser.add_argument("--min_archive_size_for_training", type=int, default=2)
    parser.add_argument("--no_copy_pose_files", action="store_true")
    parser.add_argument("--write_debug_csv", action="store_true")
    parser.add_argument("--fail_on_empty_current_round", action="store_true")
    parser.add_argument("--allow_empty_archive", action="store_true")
    args = parser.parse_args(argv)
    args.round_dir = args.round_dir.expanduser().resolve()
    run_dir = args.round_dir.parent
    archive_dir = run_dir / "archive"
    if args.current_csv is None:
        args.current_csv = args.round_dir / "06_selection" / "all_variant_best_poses.csv"
    args.current_csv = args.current_csv.expanduser().resolve()
    if args.archive_csv_out is None:
        args.archive_csv_out = archive_dir / "archive_selected_best_poses.csv"
    args.archive_csv_out = args.archive_csv_out.expanduser().resolve()
    if args.archive_state_json_out is None:
        args.archive_state_json_out = archive_dir / "archive_state.json"
    args.archive_state_json_out = args.archive_state_json_out.expanduser().resolve()
    if args.archive_files_dir is None:
        args.archive_files_dir = archive_dir / "files"
    args.archive_files_dir = args.archive_files_dir.expanduser().resolve()
    if args.snapshot_dir is None:
        args.snapshot_dir = args.round_dir / "06b_archive"
    args.snapshot_dir = args.snapshot_dir.expanduser().resolve()
    if args.previous_archive_csv is None and args.archive_csv_out.is_file():
        args.previous_archive_csv = args.archive_csv_out
    if args.previous_archive_csv is not None:
        args.previous_archive_csv = args.previous_archive_csv.expanduser().resolve()
    if args.min_archive_size_for_training < 0:
        raise ValueError("--min_archive_size_for_training must be >= 0")
    if args.sampling_target_unique is not None and args.sampling_target_unique < 1:
        raise ValueError("--sampling_target_unique must be >= 1 when provided")
    if args.archive_max_size_ratio < 0:
        raise ValueError("--archive_max_size_ratio must be >= 0")
    if args.archive_max_size is not None and args.archive_max_size < 1:
        raise ValueError("--archive_max_size must be >= 1 when provided")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    start = time.time()
    if not args.round_dir.is_dir():
        raise FileNotFoundError(f"round_dir not found: {args.round_dir}")
    if not args.current_csv.is_file():
        raise FileNotFoundError(f"current_csv not found: {args.current_csv}")
    round_name = args.round_dir.name
    current_raw = read_csv_df(args.current_csv)
    if current_raw.empty:
        raise ValueError(f"current_csv is empty: {args.current_csv}")
    max_archive_size = resolve_max_archive_size(args)
    current = prepare_current_rows(current_raw, round_name, args.current_csv)
    if current.empty and args.fail_on_empty_current_round:
        raise RuntimeError("No current-round rows passed variant_final_filter_pass=true.")
    previous = pd.DataFrame()
    if args.previous_archive_csv is not None and args.previous_archive_csv.is_file():
        previous = read_csv_df(args.previous_archive_csv)
    previous = prepare_previous_rows(previous, round_name)
    previous = previous.copy()
    current = current.copy()
    previous["archive_first_seen_index"] = [str(i) for i in range(1, len(previous) + 1)]
    current["archive_first_seen_index"] = [str(len(previous) + i) for i in range(1, len(current) + 1)]
    combined = pd.concat([previous, current], ignore_index=True, sort=False).fillna("")
    if combined.empty:
        if args.allow_empty_archive:
            args.archive_csv_out.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_csv(args.archive_csv_out, combined)
            atomic_write_json(args.archive_state_json_out, {"status": "empty_archive_allowed"})
            return 0
        raise RuntimeError("Archive would be empty: no previous archive and no current passing rows.")
    combined = add_dedup_key(combined, args.dedup_key_columns)
    survivors, duplicates = choose_duplicate_survivors(combined, args.keep_duplicate)
    archive_before_prune = order_archive_rows(survivors)
    archive, pruned_by_size = prune_archive_to_max_size(archive_before_prune, max_archive_size)
    if len(archive) < args.min_archive_size_for_training and not args.allow_empty_archive:
        raise RuntimeError(
            f"Archive has {len(archive)} row(s), below --min_archive_size_for_training="
            f"{args.min_archive_size_for_training}. For random 90/10 training, keep this at >=2."
        )
    args.archive_csv_out.parent.mkdir(parents=True, exist_ok=True)
    args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_files_dir = args.snapshot_dir / "files"
    archive, copy_manifest = copy_archive_pose_files(
        archive_df=archive,
        archive_files_dir=args.archive_files_dir,
        snapshot_files_dir=snapshot_files_dir,
        round_dir=args.round_dir,
        round_name=round_name,
        no_copy_pose_files=args.no_copy_pose_files,
    )
    archive = order_columns(archive)
    current_candidates_out = order_columns(add_dedup_key(current, args.dedup_key_columns)) if not current.empty else current
    duplicate_out = order_columns(duplicates) if not duplicates.empty else duplicates
    snapshot_csv = args.snapshot_dir / "archive_selected_best_poses.csv"
    current_csv = args.snapshot_dir / "current_round_archive_candidates.csv"
    duplicates_csv = args.snapshot_dir / "archive_duplicates_dropped.csv"
    pruned_csv = args.snapshot_dir / "archive_pruned_by_size.csv"
    copy_manifest_csv = args.snapshot_dir / "archive_pose_copy_manifest.csv"
    debug_csv = args.snapshot_dir / "archive_combined_debug.csv"
    summary_json = args.snapshot_dir / "archive_update_summary.json"
    atomic_write_csv(args.archive_csv_out, archive)
    atomic_write_csv(snapshot_csv, archive)
    atomic_write_csv(current_csv, current_candidates_out)
    if not duplicate_out.empty:
        atomic_write_csv(duplicates_csv, duplicate_out)
    pruned_out = order_columns(pruned_by_size) if not pruned_by_size.empty else pruned_by_size
    if not pruned_out.empty:
        atomic_write_csv(pruned_csv, pruned_out)
    if not copy_manifest.empty:
        atomic_write_csv(copy_manifest_csv, copy_manifest)
    if args.write_debug_csv:
        atomic_write_csv(debug_csv, order_columns(add_dedup_key(combined, args.dedup_key_columns)))
    if not archive.empty and "archive_current_round_candidate" in archive.columns:
        n_current_survivors = int(archive["archive_current_round_candidate"].apply(truthy).sum())
    else:
        n_current_survivors = 0
    n_previous_survivors = int(len(archive) - n_current_survivors)
    state = {
        "status": "ok",
        "archive_mode": "cumulative_filter_pass",
        "round": round_name,
        "current_csv": str(args.current_csv),
        "archive_csv": str(args.archive_csv_out),
        "archive_state_json": str(args.archive_state_json_out),
        "archive_files_dir": str(args.archive_files_dir) if not args.no_copy_pose_files else "",
        "snapshot_dir": str(args.snapshot_dir),
        "latest_snapshot_csv": str(snapshot_csv),
        "current_round_archive_candidates_csv": str(current_csv),
        "duplicates_dropped_csv": str(duplicates_csv) if not duplicate_out.empty else "",
        "copy_manifest_csv": str(copy_manifest_csv) if not copy_manifest.empty else "",
        "dedup_key_columns": args.dedup_key_columns,
        "keep_duplicate": args.keep_duplicate,
        "current_rows_input": int(len(current_raw)),
        "current_rows_passing_full_filter_stack": int(len(current)),
        "previous_archive_rows_input": int(len(previous)),
        "combined_rows_before_dedup": int(len(combined)),
        "duplicate_rows_dropped": int(len(duplicates)),
        "archive_rows_before_size_pruning": int(len(archive_before_prune)),
        "max_archive_size": int(max_archive_size),
        "archive_max_size_ratio": float(args.archive_max_size_ratio),
        "sampling_target_unique": int(args.sampling_target_unique) if args.sampling_target_unique is not None else None,
        "archive_rows_pruned_by_size": int(len(pruned_by_size)),
        "archive_pruned_by_size_csv": str(pruned_csv) if not pruned_out.empty else "",
        "archive_prune_metric": "variant_final_docking_score_then_docking_score",
        "archive_prune_direction": "lower_is_better",
        "archive_size": int(len(archive)),
        "current_round_rows_surviving_in_archive": int(n_current_survivors),
        "previous_rows_retained_in_archive": int(n_previous_survivors),
        "min_archive_size_for_training": int(args.min_archive_size_for_training),
        "train_on_whole_archive_next": True,
        "elapsed_seconds": time.time() - start,
        "elapsed": fmt_time(time.time() - start),
    }
    atomic_write_json(args.archive_state_json_out, state)
    atomic_write_json(summary_json, state)
    print()
    print("=" * 90)
    print("CUMULATIVE FILTER-PASS ARCHIVE UPDATED")
    print("=" * 90)
    print(f"Round:                          {round_name}")
    print(f"Current rows input:             {len(current_raw)}")
    print(f"Current rows passing filters:   {len(current)}")
    print(f"Previous archive rows:          {len(previous)}")
    print(f"Archive rows after dedup:       {len(archive_before_prune)}")
    print(f"Max archive size:               {max_archive_size if max_archive_size > 0 else 'disabled'}")
    print(f"Rows pruned by archive size:    {len(pruned_by_size)}")
    print(f"Final archive rows:             {len(archive)}")
    print(f"Current survivors in archive:   {n_current_survivors}")
    print(f"Previous retained in archive:   {n_previous_survivors}")
    print(f"Duplicates dropped:             {len(duplicates)}")
    print(f"Archive CSV:                    {args.archive_csv_out}")
    print(f"Archive state:                  {args.archive_state_json_out}")
    print(f"Round snapshot:                 {snapshot_csv}")
    print(f"Elapsed:                        {fmt_time(time.time() - start)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
