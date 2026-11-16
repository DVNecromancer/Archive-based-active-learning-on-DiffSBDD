#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
No-training baseline controller for the DiffSBDD active-learning workflow.

Purpose
-------
Answer the question: "if I never fine-tune, and just re-sample the same frozen
checkpoint N times through the identical filtering pipeline, what does the
funnel look like?"

That number is the control arm. Without it, a rising selected_variant_count in
a real active-learning run cannot be distinguished from sampling noise.

Relationship to active_learning_loop.py
---------------------------------------
This script is active_learning_loop.py with the two training steps removed:

    active_learning_loop.py    baseline_loop.py
    -----------------------    ----------------
    AL_scoring.py              AL_scoring.py      (kept, unchanged)
    archive_update.py          -                  (dropped: rounds are independent)
    process_training_data.py   -                  (dropped: no training)
    fine_tuning.py             -                  (dropped: no training)

Because nothing is trained, the checkpoint never changes. Every round samples
from the same frozen weights given by --checkpoint. There is no checkpoint
chaining, no next_round_inputs.json, and no config resolution.

No lower-level tool is modified. AL_scoring.py, sampling.py, parallel_sampling.py,
ligprep.py, pre_docking_filter.py, variant_properties.py, docking.py,
controlled_interaction.py, controlled_interaction_worker.py and
shape_similarity.py are all called exactly as the real loop calls them.

Experimental design notes
-------------------------
1. Seeds must differ per round.
   AL_scoring.py forwards --seed straight to sampling.py, which calls set_seed().
   A single fixed seed would make all rounds byte-identical and the benchmark
   would measure nothing. --seed_mode increment (the default) uses
   seed = --seed + (round_index - 1), matching the pattern parallel_sampling.py
   already uses internally for its per-GPU runs.

2. Gates must be static.
   --gate_order is rejected by this script. A between-round gate curriculum
   would make round 7 filter harder than round 1, so the rounds would not be
   comparable and the variance estimate would be meaningless.

3. Rounds are independent.
   No archive is written and nothing carries between rounds. Each round is a
   fresh independent draw, which is what makes the round-to-round spread a
   valid null distribution.

Outputs
-------
    run_dir/
        round_001/ ... round_NNN/      full AL_scoring round trees
        baseline_summary.csv           one row per round, the funnel counts
        baseline_statistics.json       mean/stdev/min/max across rounds
        baseline_loop_state.json       run configuration and command log
        pooled/                        only with --pool_outputs
            pooled_selected_best_poses.csv
            pooled_all_variant_best_poses.csv

Resume
------
--resume skips any round that already has a completed
baseline_round_summary.json, and hands --resume/--resume_from to AL_scoring.py
for the first incomplete round so within-round stage resume still works.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence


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

FUNNEL_FIELDS = [
    "ligprep_variant_count",
    "predocking_pass_variant_count",
    "predocking_fail_variant_count",
    "docking_submitted_variant_count",
    "docking_success_variant_count",
    "docking_failed_variant_count",
    "postdocking_eligible_variant_count",
    "selected_variant_count",
]

RATE_FIELDS = [
    "predocking_pass_rate",
    "docking_success_rate",
    "postdocking_eligible_rate",
    "selection_rate_vs_ligprep",
    "selection_rate_vs_target_unique",
]


# ----------------------------------------------------------------------------
# Small helpers. These are copied verbatim from active_learning_loop.py so the
# two controllers behave identically where they overlap.
# ----------------------------------------------------------------------------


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


def atomic_write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def validate_range_pair(min_value, max_value, label: str) -> None:
    if min_value is not None and max_value is not None and min_value > max_value:
        raise ValueError(f"{label} min cannot be greater than max: {min_value} > {max_value}")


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


def extract_argparse_long_flags(script_path: Path) -> set:
    """Statically collect long options declared by add_argument calls."""
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    flags = set()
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


def normalize_stage_key(value: str) -> str:
    return clean_str(value).lower().replace("-", "_").replace(" ", "_")


def resolve_al_resume_stage(value: str) -> str:
    key = normalize_stage_key(value)
    if key not in AL_STAGE_ALIASES:
        raise ValueError(
            f"Unknown --resume_from value: {value}. "
            f"Allowed: {', '.join(sorted(set(AL_STAGE_ALIASES.values())))}"
        )
    return AL_STAGE_ALIASES[key]


def read_round_funnel_counts(round_dir: Path) -> dict:
    """Collect the main pre- and post-docking funnel counts for reporting.

    Identical to active_learning_loop.read_round_funnel_counts so baseline rows
    and real active-learning rows are directly comparable.
    """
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


def safe_ratio(numerator, denominator) -> Optional[float]:
    try:
        denom = float(denominator)
    except Exception:
        return None
    if denom <= 0:
        return None
    return float(numerator) / denom


def compute_round_rates(counts: dict, target_unique: int) -> dict:
    return {
        "predocking_pass_rate": safe_ratio(
            counts["predocking_pass_variant_count"],
            counts["ligprep_variant_count"],
        ),
        "docking_success_rate": safe_ratio(
            counts["docking_success_variant_count"],
            counts["docking_submitted_variant_count"],
        ),
        "postdocking_eligible_rate": safe_ratio(
            counts["postdocking_eligible_variant_count"],
            counts["docking_success_variant_count"],
        ),
        "selection_rate_vs_ligprep": safe_ratio(
            counts["selected_variant_count"],
            counts["ligprep_variant_count"],
        ),
        "selection_rate_vs_target_unique": safe_ratio(
            counts["selected_variant_count"],
            target_unique,
        ),
    }


# ----------------------------------------------------------------------------
# Seeding
# ----------------------------------------------------------------------------


def seed_for_round(args: argparse.Namespace, round_idx: int) -> Optional[int]:
    """Return the sampling seed for one baseline round.

    increment : args.seed + stride * round_offset. Reproducible and distinct.
                This is the correct default for a benchmark.
    fixed     : args.seed for every round. Only useful for a determinism check;
                every round will generate identical molecules.
    none      : no seed forwarded. sampling.py stays unseeded and the run is
                not reproducible.

    Why the stride is large by default
    ----------------------------------
    parallel_sampling.py derives child seeds from the seed it is handed:

        initial GPU run i  ->  seed + i - 1          (i = 1..len(gpus))
        fill round f       ->  seed + 10000 + f

    So one round with base seed S actually consumes S..S+G-1 and
    S+10000..S+10000+F. A stride of 1 would make round N's second GPU reuse
    round N+1's first GPU seed, generating byte-identical molecules in two
    rounds that are supposed to be independent draws. The default stride of
    100000 clears both bands for any realistic GPU count and fill-round count.
    """
    if args.seed_mode == "none" or args.seed is None:
        return None
    if args.seed_mode == "fixed":
        return int(args.seed)
    return int(args.seed) + int(args.seed_stride) * (round_idx - args.start_round_index)


def validate_seed_plan(args: argparse.Namespace) -> None:
    """Fail if the seed stride is too small to keep rounds independent."""
    if args.seed_mode != "increment" or args.seed is None:
        return

    gpu_count = 1
    if args.parallel_sampling:
        gpu_count = max(1, len([g for g in clean_str(args.sampling_gpus).split(",") if clean_str(g)]))

    fill_rounds = int(args.parallel_max_fill_rounds) if args.parallel_sampling else 0
    # Highest child seed offset any single round can consume.
    max_offset = max(gpu_count - 1, 10000 + fill_rounds) if args.parallel_sampling else 0
    required = max_offset + 1

    if int(args.seed_stride) < required:
        raise ValueError(
            f"--seed_stride {args.seed_stride} is too small. With "
            f"--parallel_sampling across {gpu_count} GPU(s) and "
            f"--parallel_max_fill_rounds {fill_rounds}, one round consumes child "
            f"seeds up to base+{max_offset}, so consecutive rounds would reuse "
            f"seeds and generate identical molecules. Use --seed_stride "
            f"{required} or more (default 100000)."
        )


# ----------------------------------------------------------------------------
# AL_scoring command construction
# ----------------------------------------------------------------------------


def build_al_scoring_cmd(
    args: argparse.Namespace,
    round_dir: Path,
    round_idx: int,
    scripts: Dict[str, Path],
    resume_this_round: bool = False,
    al_resume_from: str = "auto",
) -> List[str]:
    """Build the AL_scoring.py command for one baseline round.

    Mirrors active_learning_loop.build_al_scoring_cmd, minus the gate-curriculum
    block and minus the archive-aware --cleanup_nonselected guard. The checkpoint
    is args.checkpoint on every round because nothing is ever trained.
    """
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
        str(args.checkpoint),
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

    # The one line that makes this a benchmark rather than one round repeated N times.
    add_if(cmd, "--seed", seed_for_round(args, round_idx))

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

    # No --gate_order block. Baseline rounds use static gates only, so that
    # every round applies exactly the same filtering and the rounds stay
    # comparable to each other.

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
    add_if(cmd, "--consecutive_rotatable_bonds_min", args.consecutive_rotatable_bonds_min)
    add_if(cmd, "--consecutive_rotatable_bonds_max", args.consecutive_rotatable_bonds_max)
    add_if(cmd, "--qed_min", args.qed_min)
    add_if(cmd, "--qed_max", args.qed_max)
    add_if(cmd, "--sa_score_min", args.sa_score_min)
    add_if(cmd, "--sa_score_max", args.sa_score_max)

    add_if(cmd, "--docking_score_min", args.docking_score_min)
    add_if(cmd, "--ecfp4_similarity_min", args.ecfp4_similarity_min)
    add_if(cmd, "--ecfp4_similarity_max", args.ecfp4_similarity_max)
    add_bool(cmd, "--require_boiled_egg_yolk", args.require_boiled_egg_yolk)
    add_bool(cmd, "--require_no_structural_alerts", args.require_no_structural_alerts)
    add_bool(cmd, "--require_chembl_ring_system", args.require_chembl_ring_system)
    add_bool(cmd, "--require_chembl_lacan", args.require_chembl_lacan)
    add_bool(cmd, "--require_chembl_ring_lacan", args.require_chembl_ring_lacan)

    add_if(cmd, "--failed_variant_pose_policy", args.failed_variant_pose_policy)
    add_bool(cmd, "--allow_zero_selection", args.allow_zero_selection)
    add_bool(cmd, "--overwrite_round_outputs", args.overwrite_round_outputs)
    # No archive stage exists here, so cleanup is forwarded unconditionally.
    add_bool(cmd, "--cleanup_nonselected", args.cleanup_nonselected)
    add_bool(cmd, "--dry_run_cleanup", args.dry_run_cleanup)
    add_bool(cmd, "--copy_selected_files", args.copy_selected_files)

    return cmd


# ----------------------------------------------------------------------------
# Round execution
# ----------------------------------------------------------------------------


def round_summary_path(round_dir: Path) -> Path:
    return round_dir / "baseline_round_summary.json"


def round_is_complete(round_dir: Path) -> bool:
    path = round_summary_path(round_dir)
    if not path.is_file():
        return False
    try:
        return read_json(path).get("status") == "ok"
    except Exception:
        return False


def validate_after_al_scoring(round_dir: Path) -> None:
    require_file(
        round_dir / "selected" / "selected_best_poses.csv",
        "AL_scoring selected_best_poses.csv",
    )
    require_file(
        round_dir / "06_selection" / "selection_summary.json",
        "AL_scoring selection_summary.json",
    )


def run_one_round(
    args: argparse.Namespace,
    round_idx: int,
    scripts: Dict[str, Path],
    command_log: List[dict],
    resume_this_round: bool = False,
    al_resume_from: str = "auto",
) -> dict:
    round_name = f"round_{round_idx:03d}"
    round_dir = args.run_dir / round_name
    round_seed = seed_for_round(args, round_idx)

    print()
    print("#" * 100)
    print(f"BASELINE ROUND {round_idx:03d}  (no training)")
    print("#" * 100)
    print(f"Round directory:     {round_dir}")
    print(f"Frozen checkpoint:   {args.checkpoint}")
    print(f"Sampling seed:       {round_seed if round_seed is not None else '(unseeded)'}")
    print(f"Resume this round:   {resume_this_round}")
    if resume_this_round:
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
        round_dir / "baseline_round_input.json",
        {
            "round_index": round_idx,
            "round_name": round_name,
            "round_dir": str(round_dir),
            "checkpoint": str(args.checkpoint),
            "training_performed": False,
            "seed_mode": args.seed_mode,
            "base_seed": args.seed,
            "round_seed": round_seed,
            "resume_this_round": resume_this_round,
            "al_resume_from": al_resume_from if resume_this_round else "",
            "controlled_interactions": list(args.controlled_interaction),
            "controlled_interaction_mode": args.controlled_interaction_mode,
            "no_shape_similarity": bool(args.no_shape_similarity),
            "target_unique": args.target_unique,
        },
    )

    al_cmd = build_al_scoring_cmd(
        args=args,
        round_dir=round_dir,
        round_idx=round_idx,
        scripts=scripts,
        resume_this_round=resume_this_round,
        al_resume_from=al_resume_from,
    )
    validate_forwarded_cli_flags(
        caller_label="baseline_loop.py -> AL_scoring.py",
        callee_script=scripts["al_scoring"],
        command=al_cmd,
    )
    run_command(
        step_name=f"baseline round {round_idx:03d} | AL_scoring",
        cmd=al_cmd,
        command_log=command_log,
    )
    validate_after_al_scoring(round_dir)

    elapsed = time.time() - round_start
    counts = read_round_funnel_counts(round_dir)
    rates = compute_round_rates(counts, args.target_unique)

    print()
    print("[ROUND FUNNEL]")
    print(
        "LigPrep variants -> pre-docking pass -> docking submitted -> "
        "docking success -> post-docking eligible -> selected: "
        f"{counts['ligprep_variant_count']} -> "
        f"{counts['predocking_pass_variant_count']} -> "
        f"{counts['docking_submitted_variant_count']} -> "
        f"{counts['docking_success_variant_count']} -> "
        f"{counts['postdocking_eligible_variant_count']} -> "
        f"{counts['selected_variant_count']}"
    )

    round_summary = {
        "status": "ok",
        "round_index": round_idx,
        "round_name": round_name,
        "round_dir": str(round_dir),
        "checkpoint": str(args.checkpoint),
        "training_performed": False,
        "seed_mode": args.seed_mode,
        "round_seed": round_seed,
        "resume_this_round": resume_this_round,
        "al_resume_from": al_resume_from if resume_this_round else "",
        "target_unique": args.target_unique,
        "funnel_counts": counts,
        "funnel_rates": rates,
        "selected_csv": str(round_dir / "selected" / "selected_best_poses.csv"),
        "all_variant_best_poses_csv": str(
            round_dir / "06_selection" / "all_variant_best_poses.csv"
        ),
        "elapsed_seconds": elapsed,
        "elapsed": fmt_time(elapsed),
    }

    atomic_write_json(round_summary_path(round_dir), round_summary)
    return round_summary


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------


def summary_row_from_round(summary: dict) -> dict:
    row = {
        "round_index": summary["round_index"],
        "round_name": summary["round_name"],
        "round_seed": "" if summary.get("round_seed") is None else summary["round_seed"],
        "target_unique": summary.get("target_unique", ""),
        "elapsed_seconds": round(float(summary.get("elapsed_seconds", 0.0)), 3),
        "elapsed": summary.get("elapsed", ""),
    }
    counts = summary.get("funnel_counts", {})
    for field in FUNNEL_FIELDS:
        row[field] = counts.get(field, 0)
    rates = summary.get("funnel_rates", {})
    for field in RATE_FIELDS:
        value = rates.get(field)
        row[field] = "" if value is None else round(float(value), 6)
    return row


def write_baseline_summary_csv(path: Path, round_summaries: List[dict]) -> None:
    rows = [summary_row_from_round(summary) for summary in round_summaries]
    fieldnames = (
        ["round_index", "round_name", "round_seed", "target_unique"]
        + FUNNEL_FIELDS
        + RATE_FIELDS
        + ["elapsed_seconds", "elapsed"]
    )
    atomic_write_csv(path, rows, fieldnames)


def describe(values: List[float]) -> dict:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "stdev": None, "min": None, "max": None, "cv": None}
    mean = statistics.fmean(clean)
    stdev = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return {
        "n": len(clean),
        "mean": mean,
        "stdev": stdev,
        "min": min(clean),
        "max": max(clean),
        "cv": (stdev / mean) if mean else None,
    }


def build_baseline_statistics(round_summaries: List[dict]) -> dict:
    stats: Dict[str, dict] = {}
    for field in FUNNEL_FIELDS:
        stats[field] = describe(
            [s.get("funnel_counts", {}).get(field, 0) for s in round_summaries]
        )
    for field in RATE_FIELDS:
        stats[field] = describe(
            [s.get("funnel_rates", {}).get(field) for s in round_summaries]
        )
    return {
        "rounds_completed": len(round_summaries),
        "training_performed": False,
        "interpretation": (
            "These are the untrained-baseline distributions. Compare a trained "
            "active-learning run against the mean and stdev of "
            "selected_variant_count and selection_rate_vs_ligprep. An improvement "
            "smaller than roughly two baseline standard deviations is not "
            "distinguishable from sampling noise."
        ),
        "statistics": stats,
    }


def run_collect_passing(
    args: argparse.Namespace,
    scripts: Dict[str, Path],
    command_log: List[dict],
) -> Optional[Path]:
    """Call collect_passing.py to build the single passing-molecules table.

    Kept as a separate tool called by subprocess, matching how every other stage
    in this workflow is invoked, so it can also be run standalone against a run
    directory that already exists.
    """
    script = scripts.get("collect_passing")
    if script is None:
        print()
        print("[COLLECT] collect_passing.py not found in --tools_dir. Skipping.")
        print("Run it later against this run_dir to build the passing table.")
        return None

    out_dir = args.run_dir / "collected"
    cmd = [
        str(args.python_executable),
        str(script),
        "--run_dir", str(args.run_dir),
        "--out_dir", str(out_dir),
        "--smiles_column", str(args.collect_smiles_column),
        "--gate_attrition",
        "--skip_missing_rounds",
    ]
    validate_forwarded_cli_flags(
        caller_label="baseline_loop.py -> collect_passing.py",
        callee_script=script,
        command=cmd,
    )
    run_command(
        step_name="collect passing molecules",
        cmd=cmd,
        command_log=command_log,
    )
    return out_dir / "passing_molecules.csv"


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run N independent no-training baseline rounds of the DiffSBDD "
            "evaluation pipeline against one frozen checkpoint."
        )
    )

    parser.add_argument("--run_dir", required=True, type=Path)
    parser.add_argument("--num_rounds", type=int, default=10)
    parser.add_argument("--start_round_index", type=int, default=1)
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="Frozen model checkpoint. Used unchanged in every round.",
    )
    parser.add_argument("--tools_dir", required=True, type=Path)
    parser.add_argument("--repo_dir", required=True, type=Path)
    parser.add_argument("--python_executable", default=sys.executable)
    parser.add_argument("--al_scoring_script", type=Path, default=None)

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_round", type=int, default=None)
    parser.add_argument(
        "--resume_from",
        default="auto",
        help="AL_scoring stage to resume the first incomplete round from.",
    )
    parser.add_argument("--overwrite_run", action="store_true")
    parser.add_argument("--overwrite_rounds", action="store_true")

    parser.add_argument(
        "--seed_mode",
        choices=["increment", "fixed", "none"],
        default="increment",
        help=(
            "increment (default): seed = --seed + round offset, so each round is a "
            "distinct reproducible draw. fixed: identical molecules every round, "
            "determinism check only. none: unseeded and not reproducible."
        ),
    )
    parser.add_argument(
        "--seed_stride",
        type=int,
        default=100000,
        help=(
            "Gap between consecutive round seeds in increment mode. Must exceed "
            "the child-seed range parallel_sampling.py consumes per round "
            "(GPU count, and 10000+fill rounds). Default 100000."
        ),
    )
    parser.add_argument(
        "--collect_passing",
        "--pool_outputs",
        action="store_true",
        help=(
            "After the last round, run collect_passing.py to build one CSV of "
            "every filter-passing molecule with SMILES and all gate values. "
            "Duplicates are kept. Read-only; rounds stay independent."
        ),
    )
    parser.add_argument(
        "--collect_smiles_column",
        default="rdkit_smiles_noh",
        help="SMILES column used by collect_passing.py for the .smi output.",
    )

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

    parser.add_argument("--parallel_sampling", action="store_true")
    parser.add_argument("--sampling_gpus", default="0,1")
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

    parser.add_argument("--check_required_saltbridge", action="store_true")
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

    parser.add_argument("--pose_metrics", default=None)
    parser.add_argument("--variant_metrics", default=None)
    parser.add_argument(
        "--failed_variant_pose_policy",
        choices=["docking_score", "weighted_metrics"],
        default=None,
    )
    parser.add_argument(
        "--allow_zero_selection",
        action="store_true",
        help=(
            "Strongly recommended for a baseline run. Without it a round that "
            "selects nothing aborts the whole benchmark, and a zero is itself a "
            "valid data point."
        ),
    )

    # Static pre- and post-docking hard gates. Identical in every round.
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
        "--stereocenter_count_min", "--stereocentre_count_min", "--stereo_center_count_min",
        "--stereo_centre_count_min", "--rdkit_stereocenter_count_min", type=float, default=None,
    )
    parser.add_argument(
        "--stereocenter_count_max", "--stereocentre_count_max", "--stereo_center_count_max",
        "--stereo_centre_count_max", "--rdkit_stereocenter_count_max", type=float, default=None,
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
        "--rotatable_bonds_min", "--rotatable_bond_min", "--rotb_min",
        "--rdkit_rotatable_bonds_min", type=float, default=None,
    )
    parser.add_argument(
        "--rotatable_bonds_max", "--rotatable_bond_max", "--rotb_max",
        "--rdkit_rotatable_bonds_max", type=float, default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_min", "--max_consecutive_rotatable_bonds_min",
        type=float, default=None,
    )
    parser.add_argument(
        "--consecutive_rotatable_bonds_max", "--max_consecutive_rotatable_bonds_max",
        type=float, default=None,
    )
    parser.add_argument("--qed_min", "--rdkit_qed_min", type=float, default=None)
    parser.add_argument("--qed_max", "--rdkit_qed_max", type=float, default=None)
    parser.add_argument("--sa_score_min", "--sa_min", "--rdkit_sa_score_min", type=float, default=None)
    parser.add_argument("--sa_score_max", "--sa_max", "--rdkit_sa_score_max", type=float, default=None)
    parser.add_argument("--docking_score_min", "--ds_min", type=float, default=None)
    parser.add_argument(
        "--ecfp4_similarity_min", "--ecfp4_min", "--ecfp4_ref_similarity_min",
        type=float, default=None,
    )
    parser.add_argument(
        "--ecfp4_similarity_max", "--ecfp4_max", "--ecfp4_ref_similarity_max",
        type=float, default=None,
    )
    parser.add_argument("--require_boiled_egg_yolk", action="store_true")
    parser.add_argument(
        "--require_no_structural_alerts", "--require_structural_alerts_pass",
        action="store_true",
    )
    parser.add_argument(
        "--require_chembl_ring_system", "--require_chembl_ring_check",
        action="store_true",
    )
    parser.add_argument("--require_chembl_lacan", action="store_true")
    parser.add_argument("--require_chembl_ring_lacan", action="store_true")

    parser.add_argument("--overwrite_round_outputs", action="store_true")
    parser.add_argument("--cleanup_nonselected", action="store_true")
    parser.add_argument("--dry_run_cleanup", action="store_true")
    parser.add_argument("--copy_selected_files", action="store_true")

    parser.add_argument(
        "--gate_order",
        default="",
        help=argparse.SUPPRESS,
    )

    return parser.parse_args(argv)


def normalize_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.run_dir = args.run_dir.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.tools_dir = args.tools_dir.expanduser().resolve()
    args.repo_dir = args.repo_dir.expanduser().resolve()

    args.pdbfile = args.pdbfile.expanduser().resolve()
    args.grid_zip = args.grid_zip.expanduser().resolve()
    args.reference_pose = args.reference_pose.expanduser().resolve()
    args.receptor_pdb = args.receptor_pdb.expanduser().resolve()

    for attr in [
        "schrodinger_run",
        "required_receptor_pdb",
        "ref_ligand",
        "shape_ref_sdf",
        "ecfp4_ref_sdf",
        "al_scoring_script",
    ]:
        value = getattr(args, attr, None)
        if value is not None:
            setattr(args, attr, Path(value).expanduser().resolve())

    return args


def metric_names_from_spec(spec: str) -> set:
    names = set()
    for raw_item in clean_str(spec).split(","):
        item = clean_str(raw_item)
        if not item:
            continue
        name = clean_str(item.split(":", 1)[0]).upper()
        if name:
            names.add(name)
    return names


def validate_runtime_args(args: argparse.Namespace) -> None:
    if clean_str(args.gate_order):
        raise ValueError(
            "--gate_order is not supported by baseline_loop.py. A between-round "
            "gate curriculum makes later rounds filter harder than earlier ones, "
            "so the rounds stop being comparable and the variance estimate is "
            "invalid. Use static gate flags, which apply identically every round."
        )

    args.al_resume_from = resolve_al_resume_stage(args.resume_from)
    if args.no_shape_similarity and args.al_resume_from == "shape":
        args.al_resume_from = "selection"

    if args.pose_metrics is None:
        args.pose_metrics = "DS:1"
    if args.variant_metrics is None:
        args.variant_metrics = "DS:1" if args.no_shape_similarity else "DS:1,SS:1"
    if args.failed_variant_pose_policy is None:
        args.failed_variant_pose_policy = "docking_score"

    configured_metric_names = (
        metric_names_from_spec(args.pose_metrics)
        | metric_names_from_spec(args.variant_metrics)
    )
    if configured_metric_names.intersection({"IS", "INTERACTION", "INTERACTION_SIMILARITY"}):
        raise ValueError(
            "IS/interaction_similarity is not part of this workflow. "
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
    if args.max_poses < 1:
        raise ValueError("--max_poses must be at least 1.")
    if args.dock_timeout < 0:
        raise ValueError("--dock_timeout must be >= 0.")

    if args.parallel_sampling:
        if not clean_str(args.sampling_gpus):
            raise ValueError("--parallel_sampling requires --sampling_gpus, e.g. 0,1")
        if args.parallel_initial_oversample_factor <= 0:
            raise ValueError("--parallel_initial_oversample_factor must be > 0")
        if args.parallel_fill_oversample_factor <= 0:
            raise ValueError("--parallel_fill_oversample_factor must be > 0")
        if args.parallel_max_fill_rounds < 0:
            raise ValueError("--parallel_max_fill_rounds must be >= 0")

    if args.seed_mode != "none" and args.seed is None:
        raise ValueError(
            f"--seed_mode {args.seed_mode} requires --seed. "
            "Use --seed_mode none for a deliberately unseeded run."
        )
    if args.seed_stride < 1:
        raise ValueError("--seed_stride must be at least 1.")
    validate_seed_plan(args)

    if args.seed_mode == "fixed" and args.num_rounds > 1:
        print()
        print("[WARNING] --seed_mode fixed with more than one round.")
        print("Every round will sample identical molecules from the frozen checkpoint.")
        print("This measures pipeline determinism, not baseline performance.")
        print("Use --seed_mode increment for a real benchmark.")

    if args.resume and args.overwrite_run:
        raise ValueError("--overwrite_run is not allowed with --resume.")

    final_round_idx = args.start_round_index + args.num_rounds - 1
    if args.resume_round is not None:
        args.resume = True
        if args.resume_round < args.start_round_index:
            raise ValueError(
                f"--resume_round={args.resume_round} is smaller than "
                f"--start_round_index={args.start_round_index}."
            )
        if args.resume_round > final_round_idx:
            raise ValueError(
                f"--resume_round={args.resume_round} is beyond the planned final round "
                f"{final_round_idx}."
            )

    validate_range_pair(args.mw_min, args.mw_max, "--mw")
    validate_range_pair(args.clogp_min, args.clogp_max, "--clogp")
    validate_range_pair(args.tpsa_min, args.tpsa_max, "--tpsa")
    validate_range_pair(args.hbd_min, args.hbd_max, "--hbd")
    validate_range_pair(args.heavy_atom_count_min, args.heavy_atom_count_max, "--heavy_atom_count")
    validate_range_pair(args.stereocenter_count_min, args.stereocenter_count_max, "--stereocenter_count")
    validate_range_pair(args.formal_charge_min, args.formal_charge_max, "--formal_charge")
    validate_range_pair(args.cation_count_min, args.cation_count_max, "--cation_count")
    validate_range_pair(args.rotatable_bonds_min, args.rotatable_bonds_max, "--rotatable_bonds")
    validate_range_pair(
        args.consecutive_rotatable_bonds_min,
        args.consecutive_rotatable_bonds_max,
        "--consecutive_rotatable_bonds",
    )
    validate_range_pair(args.qed_min, args.qed_max, "--qed")
    validate_range_pair(args.sa_score_min, args.sa_score_max, "--sa_score")
    validate_range_pair(args.ecfp4_similarity_min, args.ecfp4_similarity_max, "--ecfp4_similarity")


def validate_initial_paths(args: argparse.Namespace) -> None:
    require_dir(args.repo_dir, "--repo_dir")
    require_dir(args.tools_dir, "--tools_dir")
    require_file(args.checkpoint, "--checkpoint")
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
    if args.schrodinger_run is not None:
        require_file(args.schrodinger_run, "--schrodinger_run")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args = normalize_paths(args)
    validate_runtime_args(args)
    validate_initial_paths(args)

    scripts = {
        "al_scoring": find_script(
            args.al_scoring_script,
            args.tools_dir,
            ["AL_scoring.py", "al_scoring.py"],
            "AL_scoring.py",
        )
    }
    # Optional. Only needed when --collect_passing is used, and its absence must
    # not abort a run whose expensive stages have already completed.
    if args.collect_passing:
        try:
            scripts["collect_passing"] = find_script(
                None,
                args.tools_dir,
                ["collect_passing.py"],
                "collect_passing.py",
            )
        except FileNotFoundError:
            pass

    if args.overwrite_run and args.run_dir.exists():
        shutil.rmtree(args.run_dir)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    first_round = args.start_round_index
    last_round = args.start_round_index + args.num_rounds - 1
    command_log: List[dict] = []
    run_start = time.time()

    print()
    print("#" * 100)
    print("NO-TRAINING BASELINE RUN")
    print("#" * 100)
    print(f"Run directory:      {args.run_dir}")
    print(f"Frozen checkpoint:  {args.checkpoint}")
    print(f"Rounds:             {first_round}..{last_round} ({args.num_rounds} total)")
    print(f"Seed mode:          {args.seed_mode} (base seed {args.seed}, stride {args.seed_stride})")
    print(f"Target unique:      {args.target_unique} per round")
    print(f"Shape similarity:   {'skipped' if args.no_shape_similarity else 'enabled'}")
    print(
        "Controlled:         "
        + (", ".join(args.controlled_interaction) if args.controlled_interaction else "not configured")
    )
    print("Training:           never (this is the control arm)")

    round_summaries: List[dict] = []

    for round_idx in range(first_round, last_round + 1):
        round_dir = args.run_dir / f"round_{round_idx:03d}"

        if args.resume and round_is_complete(round_dir) and not args.overwrite_rounds:
            print()
            print(f"[SKIP] round {round_idx:03d} already complete. Reusing its summary.")
            round_summaries.append(read_json(round_summary_path(round_dir)))
            continue

        resume_this_round = bool(args.resume) and round_dir.exists()
        al_resume_from = args.al_resume_from if resume_this_round else "auto"
        if args.resume_round is not None and round_idx != args.resume_round:
            al_resume_from = "auto"

        summary = run_one_round(
            args=args,
            round_idx=round_idx,
            scripts=scripts,
            command_log=command_log,
            resume_this_round=resume_this_round,
            al_resume_from=al_resume_from,
        )
        round_summaries.append(summary)

        # Written after every round so a crash at round 7 still leaves a usable
        # 6-round benchmark on disk.
        write_baseline_summary_csv(args.run_dir / "baseline_summary.csv", round_summaries)
        atomic_write_json(
            args.run_dir / "baseline_statistics.json",
            build_baseline_statistics(round_summaries),
        )

    write_baseline_summary_csv(args.run_dir / "baseline_summary.csv", round_summaries)
    stats = build_baseline_statistics(round_summaries)
    atomic_write_json(args.run_dir / "baseline_statistics.json", stats)

    passing_csv: Optional[Path] = None
    if args.collect_passing:
        passing_csv = run_collect_passing(args, scripts, command_log)

    elapsed = time.time() - run_start

    atomic_write_json(
        args.run_dir / "baseline_loop_state.json",
        {
            "status": "ok",
            "training_performed": False,
            "run_dir": str(args.run_dir),
            "checkpoint": str(args.checkpoint),
            "first_round": first_round,
            "last_round": last_round,
            "rounds_completed": len(round_summaries),
            "seed_mode": args.seed_mode,
            "base_seed": args.seed,
            "seed_stride": args.seed_stride,
            "round_seeds": [s.get("round_seed") for s in round_summaries],
            "target_unique": args.target_unique,
            "no_shape_similarity": bool(args.no_shape_similarity),
            "controlled_interactions": list(args.controlled_interaction),
            "controlled_interaction_mode": args.controlled_interaction_mode,
            "required_mode": args.required_mode,
            "pose_metrics": args.pose_metrics,
            "variant_metrics": args.variant_metrics,
            "baseline_summary_csv": str(args.run_dir / "baseline_summary.csv"),
            "baseline_statistics_json": str(args.run_dir / "baseline_statistics.json"),
            "passing_molecules_csv": str(passing_csv) if passing_csv else "",
            "rounds": round_summaries,
            "command_log": command_log,
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
        },
    )

    selected = stats["statistics"]["selected_variant_count"]
    rate = stats["statistics"]["selection_rate_vs_ligprep"]

    print()
    print("#" * 100)
    print("BASELINE COMPLETE")
    print("#" * 100)
    print(f"Rounds completed:   {len(round_summaries)}")
    print(f"Total elapsed:      {fmt_time(elapsed)}")
    print()
    print("[BASELINE RESULT]")
    if selected["n"]:
        print(
            f"selected_variant_count      mean={selected['mean']:.1f}  "
            f"stdev={selected['stdev']:.1f}  min={selected['min']:.0f}  max={selected['max']:.0f}"
        )
    if rate["n"] and rate["mean"] is not None:
        print(
            f"selection_rate_vs_ligprep   mean={rate['mean']:.4f}  "
            f"stdev={rate['stdev']:.4f}"
        )
    print()
    print(f"Per-round table:    {args.run_dir / 'baseline_summary.csv'}")
    print(f"Statistics:         {args.run_dir / 'baseline_statistics.json'}")
    if passing_csv is not None:
        print(f"Passing molecules:  {passing_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
