#!/usr/bin/env python3
"""Single entry point for an active-learning campaign.

Reads one YAML configuration file, turns it into the arguments the pipeline
scripts expect, and launches the right loop for the chosen arm.

    python run.py --config configs/drd2_6cm4.yml --check
    python run.py --config configs/drd2_6cm4.yml --print-command
    python run.py --config configs/drd2_6cm4.yml
    python run.py --config configs/drd2_6cm4.yml --resume --resume_round 12

Anything this script does not recognise is forwarded verbatim to the loop
script, so resume flags and one-off overrides keep working.

This is a thin layer. It does not reimplement any pipeline logic - it only
builds a command line. The scripts in pipeline/ are unchanged and can still be
driven directly, which is what paper-runs/ does.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    sys.exit("PyYAML is required: pip install pyyaml")


ARMS = {
    "archive": "active_learning_loop.py",
    "classical": "active_learning_loop.py",
    "baseline": "baseline_loop.py",
}

DEFAULTS: Dict[str, Any] = {
    "name": "campaign",
    "run": {"arm": "archive", "rounds": 20},
    "paths": {"run_root": "./runs"},
    "target": {"prefix": "TARGET", "glide_constraint": None},
    "sampling": {
        "target_unique": 20000,
        "batch_n": 50,
        "min_unique_if_stalled": None,
        "gpus": [0],
        "batch_multiplier": 2.0,
        "seed": 42,
    },
    "docking": {
        "mode": "constrained",   # constrained | unconstrained
        "precision": "SP",
        "max_poses": 5,
        "timeout": 3600,
        "postdock_npose": 100,
        "progress_every": 25,
    },
    "gates": {
        "boiled_egg_yolk": False,
        "no_structural_alerts": False,
        "chembl_ring_system": False,
        "controlled_interactions": [],
        "required_interaction": None,
        "docking_score_max": None,
    },
    "finetune": {
        "learning_rate": 1.0e-5,
        "epochs": 60,
        "batch_size": 20,
        "train_fraction": 0.9,
        "dataset_name": "crossdock_full",
        "dist_cutoff": 8.0,
        "seed": 42,
    },
    "compute": {"workers": 40, "threads_per_worker": 1},
}

# gates key -> (min flag, max flag)
RANGE_GATES = {
    "hbd": ("--hbd_min", "--hbd_max"),
    "heavy_atoms": ("--heavy_atom_count_min", "--heavy_atom_count_max"),
    "formal_charge": ("--formal_charge_min", "--formal_charge_max"),
    "cations": ("--cation_count_min", "--cation_count_max"),
    "rotatable_bonds": ("--rotatable_bonds_min", "--rotatable_bonds_max"),
    "consecutive_rotatable_bonds": (
        "--consecutive_rotatable_bonds_min",
        "--consecutive_rotatable_bonds_max",
    ),
    "stereocentres": ("--stereocenter_count_min", "--stereocenter_count_max"),
    "mw": ("--mw_min", "--mw_max"),
    "clogp": ("--clogp_min", "--clogp_max"),
    "tpsa": ("--tpsa_min", "--tpsa_max"),
    "qed": ("--qed_min", "--qed_max"),
    "sa_score": ("--sa_score_min", "--sa_score_max"),
}

FLAG_GATES = {
    "boiled_egg_yolk": "--require_boiled_egg_yolk",
    "no_structural_alerts": "--require_no_structural_alerts",
    "chembl_ring_system": "--require_chembl_ring_system",
    "chembl_lacan": "--require_chembl_lacan",
}


# ---------------------------------------------------------------------------
# configuration loading
# ---------------------------------------------------------------------------


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def expand(value) -> str:
    return str(Path(str(value)).expanduser())


def load_config(path: Path) -> dict:
    if not path.is_file():
        sys.exit(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        sys.exit(f"Config file is not valid YAML:\n{exc}")
    if not isinstance(raw, dict):
        sys.exit("Config file must contain a YAML mapping at the top level.")

    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        sys.exit(
            f"Unknown top-level config section(s): {', '.join(sorted(unknown))}\n"
            f"Expected one of: {', '.join(sorted(DEFAULTS))}"
        )
    return deep_merge(DEFAULTS, raw)


def require(cfg: dict, section: str, key: str):
    value = cfg.get(section, {}).get(key)
    if value in (None, ""):
        sys.exit(f"Config is missing required value: {section}.{key}")
    return value


def resolve_grid(cfg: dict) -> str:
    """Pick the Glide grid that matches the docking mode.

    target.grid may be a single path, or a mapping with one entry per mode:

        grid:
          constrained:   6CM4_grid_ASP114_hbond.zip
          unconstrained: 6CM4_grid_plain.zip

    A constrained run needs a grid that actually defines the constraint, so the
    two are not interchangeable in that direction. An unconstrained run works
    against either, and falls back to the constrained grid if no separate plain
    grid was given.
    """
    mode = cfg["docking"]["mode"]
    grid = cfg["target"].get("grid")
    if grid in (None, ""):
        sys.exit("Config is missing required value: target.grid")
    if isinstance(grid, str):
        return expand(grid)
    if not isinstance(grid, dict):
        sys.exit(f"target.grid must be a path or a mapping of mode -> path, got {grid!r}")

    if mode in grid:
        return expand(grid[mode])
    if mode == "unconstrained" and "constrained" in grid:
        # Safe direction: a constrained grid can be docked into without
        # invoking its constraint.
        return expand(grid["constrained"])
    sys.exit(
        f"target.grid has no entry for docking.mode '{mode}'. "
        f"Available: {', '.join(sorted(grid))}"
    )


def pair(value, name: str):
    if value is None:
        return None, None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        sys.exit(f"gates.{name} must be a two-item list [min, max], got: {value!r}")
    return value[0], value[1]


# ---------------------------------------------------------------------------
# flag building
# ---------------------------------------------------------------------------


def add(flags: List[str], flag: str, value=None) -> None:
    if value is None:
        flags.append(flag)
    else:
        flags.extend([flag, str(value)])


def build_flags(cfg: dict, run_dir: Path) -> List[str]:
    arm = cfg["run"]["arm"]
    paths, target = cfg["paths"], cfg["target"]
    sampling, docking = cfg["sampling"], cfg["docking"]
    gates, compute = cfg["gates"], cfg["compute"]

    f: List[str] = ["--run_dir", str(run_dir)]

    # --- code and model ---------------------------------------------------
    add(f, "--repo_dir", expand(require(cfg, "paths", "repo_dir")))
    add(f, "--tools_dir", expand(require(cfg, "paths", "tools_dir")))
    checkpoint = expand(require(cfg, "paths", "checkpoint"))
    if arm == "baseline":
        # Never trained, so one frozen checkpoint and no architecture config.
        add(f, "--checkpoint", checkpoint)
    else:
        add(f, "--initial_checkpoint", checkpoint)
        add(f, "--initial_config", expand(require(cfg, "paths", "model_config")))

    # --- target -----------------------------------------------------------
    receptor = expand(require(cfg, "target", "receptor"))
    reference = expand(require(cfg, "target", "reference_ligand"))
    add(f, "--pdbfile", receptor)
    add(f, "--receptor_pdb", receptor)
    add(f, "--ref_ligand", reference)
    add(f, "--reference_pose", reference)
    add(f, "--grid_zip", resolve_grid(cfg))
    add(f, "--target_prefix", target["prefix"])
    add(f, "--glide_docking_mode", docking["mode"])
    if docking["mode"] == "constrained":
        if not target.get("glide_constraint"):
            sys.exit(
                "docking.mode is 'constrained' but target.glide_constraint is not set.\n"
                "Give the constraint label defined in your grid, or set "
                "docking.mode: unconstrained."
            )
        add(f, "--glide_constraint_label", target["glide_constraint"])

    # --- sampling ---------------------------------------------------------
    add(f, "--num_rounds", cfg["run"]["rounds"])
    add(f, "--target_unique", sampling["target_unique"])
    add(f, "--batch_n", sampling["batch_n"])
    add(f, "--sampling_batch_multiplier", sampling["batch_multiplier"])
    gpus = sampling["gpus"] or [0]
    if len(gpus) > 1:
        add(f, "--parallel_sampling")
        add(f, "--sampling_gpus", ",".join(str(g) for g in gpus))
        add(f, "--parallel_initial_oversample_factor", 1.20)
        add(f, "--parallel_fill_oversample_factor", 1.25)
        add(f, "--parallel_max_fill_rounds", 5)
        add(f, "--parallel_fill_gpu", gpus[0])
    if sampling.get("min_unique_if_stalled"):
        add(f, "--allow_partial_sampling")
        add(f, "--partial_min_unique", sampling["min_unique_if_stalled"])

    # --- docking ----------------------------------------------------------
    add(f, "--glide_precision", docking["precision"])
    add(f, "--glide_postdock_npose", docking["postdock_npose"])
    add(f, "--max_poses", docking["max_poses"])
    add(f, "--dock_timeout", docking["timeout"])
    add(f, "--docking_progress_write_every", docking["progress_every"])
    add(f, "--no_shape_similarity")

    # --- pre-docking gates ------------------------------------------------
    for key, (min_flag, max_flag) in RANGE_GATES.items():
        lo, hi = pair(gates.get(key), key)
        if lo is not None:
            add(f, min_flag, lo)
        if hi is not None:
            add(f, max_flag, hi)
    for key, flag in FLAG_GATES.items():
        if gates.get(key):
            add(f, flag)

    # --- pose-level gates -------------------------------------------------
    if gates.get("docking_score_max") is not None:
        # Flag is named _min but the rule is docking_score <= value.
        add(f, "--docking_score_min", gates["docking_score_max"])

    ri = gates.get("required_interaction")
    if ri:
        try:
            resname, chain, resnum = str(ri["residue"]).split(":")
        except (KeyError, ValueError):
            sys.exit(
                "gates.required_interaction.residue must be RESNAME:CHAIN:RESNUM, "
                f"e.g. ASP:A:114 (got {ri.get('residue')!r})"
            )
        add(f, "--required_mode", "explicit")
        add(f, "--check_required_saltbridge")
        add(f, "--required_resname", resname)
        add(f, "--required_chain", chain)
        add(f, "--required_resnum", resnum)
        f.append("--required_target_atom_names")
        f.extend(str(a) for a in ri.get("atoms", ["OD1", "OD2"]))
        add(f, "--required_pass_mode", "same_group")
        add(f, "--required_contact_dist_max", ri.get("contact_distance", 4.0))
        add(f, "--required_hbond_h_acceptor_dist_max", ri.get("hbond_h_acceptor", 2.5))
        add(f, "--required_hbond_donor_acceptor_dist_max", ri.get("hbond_donor_acceptor", 3.5))
        add(f, "--required_hbond_angle_min", ri.get("hbond_angle", 120))
        add(f, "--required_compat_interaction_similarity", "none")

    for item in gates.get("controlled_interactions") or []:
        add(f, "--controlled_interaction", item)
    if gates.get("controlled_interactions"):
        add(f, "--controlled_interaction_mode", "all")

    # --- selection --------------------------------------------------------
    add(f, "--pose_metrics", "DS:1")
    add(f, "--variant_metrics", "DS:1")
    add(f, "--failed_variant_pose_policy", "docking_score")
    add(f, "--allow_zero_selection")

    # --- compute ----------------------------------------------------------
    add(f, "--workers", compute["workers"])
    add(f, "--num_cpu_threads", compute["threads_per_worker"])

    # --- arm-specific -----------------------------------------------------
    if arm == "baseline":
        add(f, "--start_round_index", 1)
        add(f, "--seed", sampling["seed"])
        add(f, "--seed_mode", "increment")
        add(f, "--collect_passing")
        return f

    ft = cfg["finetune"]
    add(f, "--training_dataset_name", ft["dataset_name"])
    add(f, "--training_dist_cutoff", ft["dist_cutoff"])
    add(f, "--training_random_seed", ft["seed"])
    add(f, "--finetune_lr", ft["learning_rate"])
    add(f, "--finetune_n_epochs", ft["epochs"])
    add(f, "--finetune_batch_size", ft["batch_size"])
    add(f, "--finetune_gpus", 1)
    add(f, "--finetune_size_distribution_policy", "preserve_prior")
    add(f, "--disable_periodic_sampling_eval")
    add(f, "--wandb_mode", "disabled")

    train = float(ft["train_fraction"])
    add(f, "--training_split_policy", "random")
    add(f, "--training_train_fraction", train)
    add(f, "--training_val_fraction", round(1.0 - train, 6))
    add(f, "--training_test_fraction", 0.0)
    add(f, "--training_split_seed_per_round")

    if arm == "archive":
        add(f, "--archive_training_mode", "cumulative_filter_pass")
        add(f, "--archive_dedup_key_columns", "auto")
        add(f, "--archive_keep_duplicate", "best_docking_score")
        add(f, "--archive_max_size_ratio", 0.5)
        add(f, "--min_archive_size_for_training", 2)
    else:
        add(f, "--archive_training_mode", "disabled")
    return f


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an active-learning campaign from a YAML configuration.",
        epilog="Unrecognised arguments are forwarded to the loop script.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--arm", choices=sorted(ARMS), default=None,
                        help="Override run.arm from the config.")
    parser.add_argument("--check", action="store_true",
                        help="Validate the configuration and environment, then exit.")
    parser.add_argument("--print-command", action="store_true",
                        help="Print the command that would run, then exit.")
    parser.add_argument("--show-defaults", action="store_true",
                        help="Print the fully resolved configuration, then exit.")
    args, passthrough = parser.parse_known_args(argv)

    cfg = load_config(args.config)
    if args.arm:
        cfg["run"]["arm"] = args.arm
    arm = cfg["run"]["arm"]
    if arm not in ARMS:
        sys.exit(f"run.arm must be one of {', '.join(sorted(ARMS))}, got {arm!r}")

    if args.show_defaults:
        print(yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False))
        return 0

    run_dir = Path(expand(cfg["paths"]["run_root"])) / f"{cfg['name']}_{arm}"
    tools_dir = Path(expand(require(cfg, "paths", "tools_dir")))
    entrypoint = tools_dir / ARMS[arm]
    flags = build_flags(cfg, run_dir)

    if args.check:
        from preflight import run_checks
        return run_checks(cfg, entrypoint, run_dir)

    command = [sys.executable, "-u", str(entrypoint)] + flags + passthrough

    if args.print_command:
        print(" \\\n  ".join(command))
        return 0

    from preflight import run_checks
    if run_checks(cfg, entrypoint, run_dir, quiet=True) != 0:
        print("\nPreflight checks failed. Fix the problems above, or inspect them with:")
        print(f"  python run.py --config {args.config} --check")
        return 1

    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{arm}_{datetime.now():%Y%m%d_%H%M%S}.log"

    print(f"Arm:      {arm}")
    print(f"Run dir:  {run_dir}")
    print(f"Log:      {log}")
    print()

    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
        return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
