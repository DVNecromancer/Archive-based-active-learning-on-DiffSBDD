"""Pose-level controlled-interaction analysis for DiffSBDD active learning.

This stage is deliberately separate from the mandatory ASP114 required-
interaction check performed by docking.py.

Execution semantics:
    1. Read docked pose rows from master_evaluation.csv.
    2. Poses that failed required_interactions_pass are NOT evaluated here.
    3. For each required-passing pose, run the Schrodinger geometric interaction
       worker and test the user-requested exact residue|interaction pair(s).
    4. Record controlled-interaction results on every pose row.

The stage CALCULATES controlled interactions whenever configured. Whether these
results are an active hard gate is decided later by AL_scoring.py's dynamic or
static gate state.

Examples:
    --controlled_interaction 'TRP:A:386|PiPi_ETF'
    --controlled_interaction_mode all

Supported interaction classes are geometric worker classes, not fingerprint
similarity bits:
    PiPi_FTF, PiPi_ETF, HB_geom_Donor, HB_geom_Acceptor,
    PiCation, HalogenBond, AromaticHBond, SaltBridge
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


CPU_THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]

for _name in CPU_THREAD_ENV_VARS:
    os.environ.setdefault(_name, "1")


SUPPORTED_TYPES = [
    "PiPi_FTF",
    "PiPi_ETF",
    "HB_geom_Donor",
    "HB_geom_Acceptor",
    "PiCation",
    "HalogenBond",
    "AromaticHBond",
    "SaltBridge",
]

RESULT_FIELDS = [
    "pose_name",
    "pose_file",
    "parent_index",
    "variant_index",
    "variant_name",
    "pose_rank",
    "docking_score",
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

SUMMARY_APPEND_FIELDS = [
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


_G_RECEPTOR_PDB = ""
_G_WORKER = ""
_G_SCHRODINGER_RUN = ""
_G_REQUESTED: List[str] = []
_G_REQUESTED_TYPES: List[str] = []
_G_MODE = "all"
_G_OUT_HITS_DIR = ""
_G_TIMEOUT = 600.0
_G_KEEP_TEMP_ON_ERROR = False
_G_NUM_CPU_THREADS = 1
_G_WORKER_THRESHOLDS: Dict[str, Optional[float]] = {}


def clean_str(value) -> str:
    return "" if value is None else str(value).strip()


def truthy(value) -> bool:
    return clean_str(value).lower() in {"true", "1", "yes", "y", "ok"}


def bool_str(value: bool) -> str:
    return "true" if value else "false"


def safe_int(value, default=None):
    try:
        text = clean_str(value)
        if text == "":
            return default
        return int(float(text))
    except Exception:
        return default


def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def normalize_interaction_type(value: str) -> str:
    key = re.sub(r"[^A-Za-z0-9]+", "_", clean_str(value)).strip("_").upper()
    aliases = {
        "PIPI_FTF": "PiPi_FTF",
        "PI_PI_FTF": "PiPi_FTF",
        "PIPI_FACE_TO_FACE": "PiPi_FTF",
        "FACE_TO_FACE": "PiPi_FTF",
        "FTF": "PiPi_FTF",
        "PIPI_ETF": "PiPi_ETF",
        "PI_PI_ETF": "PiPi_ETF",
        "PIPI_EDGE_TO_FACE": "PiPi_ETF",
        "EDGE_TO_FACE": "PiPi_ETF",
        "ETF": "PiPi_ETF",
        "HB_GEOM_DONOR": "HB_geom_Donor",
        "HB_DONOR": "HB_geom_Donor",
        "HBOND_DONOR": "HB_geom_Donor",
        "HB_GEOM_ACCEPTOR": "HB_geom_Acceptor",
        "HB_ACCEPTOR": "HB_geom_Acceptor",
        "HBOND_ACCEPTOR": "HB_geom_Acceptor",
        "PICATION": "PiCation",
        "PI_CATION": "PiCation",
        "HALOGENBOND": "HalogenBond",
        "HALOGEN_BOND": "HalogenBond",
        "AROMATICHBOND": "AromaticHBond",
        "AROMATIC_HBOND": "AromaticHBond",
        "AROMATIC_H_BOND": "AromaticHBond",
        "SALTBRIDGE": "SaltBridge",
        "SALT_BRIDGE": "SaltBridge",
    }
    if key not in aliases:
        raise ValueError(
            f"Unsupported controlled interaction type {value!r}. "
            f"Allowed: {', '.join(SUPPORTED_TYPES)}"
        )
    return aliases[key]


def normalize_residue_label(value: str) -> str:
    """Normalize RES[:CHAIN]:NUM[ICODE] while preserving explicit chain."""
    text = clean_str(value).upper().replace(" ", "")
    parts = text.split(":")
    if len(parts) == 3:
        res, chain, number = parts
        if not res or not chain or not number:
            raise ValueError(f"Bad residue label {value!r}; expected RES:CHAIN:NUM.")
        return f"{res}:{chain}:{number}"
    if len(parts) == 2:
        res, number = parts
        if not res or not number:
            raise ValueError(f"Bad residue label {value!r}; expected RES:NUM or RES:CHAIN:NUM.")
        return f"{res}:{number}"
    raise ValueError(
        f"Bad residue label {value!r}; expected RES:CHAIN:NUM, for example TRP:A:386."
    )


def normalize_controlled_interaction(value: str) -> str:
    text = clean_str(value)
    if "|" not in text:
        raise ValueError(
            f"Bad controlled interaction {value!r}. Expected RES:CHAIN:NUM|TYPE, "
            "for example TRP:A:386|PiPi_ETF."
        )
    residue, interaction = text.rsplit("|", 1)
    return f"{normalize_residue_label(residue)}|{normalize_interaction_type(interaction)}"


def parse_controlled_interactions(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        if not clean_str(value):
            continue
        normalized = normalize_controlled_interaction(value)
        if normalized not in out:
            out.append(normalized)
    if not out:
        raise ValueError("At least one --controlled_interaction must be provided.")
    return out


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_csv_rows(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_fieldnames(rows: Sequence[Mapping[str, object]]) -> List[str]:
    seen = set()
    out: List[str] = []
    for field in RESULT_FIELDS:
        if field not in seen:
            out.append(field)
            seen.add(field)
    for row in rows:
        for key in row.keys():
            if key not in seen:
                out.append(key)
                seen.add(key)
    return out


def resolve_pose_file(path_text: str, shared_files_dir: Path) -> Path:
    p = Path(clean_str(path_text))
    if p.is_absolute():
        return p
    if p.is_file():
        return p.resolve()
    candidate = shared_files_dir / p
    if candidate.is_file():
        return candidate.resolve()
    return (shared_files_dir / p.name).resolve()


def load_pose_tasks(summary_csv: Path, shared_files_dir: Path) -> Tuple[List[dict], List[dict]]:
    rows = read_csv_rows(summary_csv)
    tasks: List[dict] = []
    immediate_rows: List[dict] = []

    for row in rows:
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file_text = clean_str(row.get("pose_file", ""))
        if not pose_name or not pose_file_text:
            continue

        docking_status = clean_str(row.get("docking_status", "")).lower()
        if docking_status and docking_status not in {"ok", "skipped_existing"}:
            continue

        pose_file = resolve_pose_file(pose_file_text, shared_files_dir)
        base = {
            "pose_name": pose_name,
            "pose_file": str(pose_file),
            "parent_index": clean_str(row.get("parent_index", "")),
            "variant_index": clean_str(row.get("variant_index", "")),
            "variant_name": clean_str(row.get("variant_name", "")),
            "pose_rank": clean_str(row.get("pose_rank", "")),
            "docking_score": clean_str(row.get("docking_score", "")),
        }

        required_value = clean_str(row.get("required_interactions_pass", ""))
        if required_value == "":
            raise RuntimeError(
                "controlled_interaction.py requires required_interactions_pass on every "
                f"docked pose. Missing for {pose_name}. Run the updated docking.py "
                "required-interaction check first."
            )

        if not truthy(required_value):
            immediate_rows.append(
                {
                    **base,
                    "pose_eligible_after_required": "false",
                    "controlled_interaction_status": "not_evaluated_required_fail",
                    "controlled_interaction_evaluated": "false",
                    "controlled_interaction_pass": "",
                    "controlled_interaction_mode": _G_MODE,
                    "controlled_interactions_requested": ";".join(_G_REQUESTED),
                    "controlled_interactions_present": "",
                    "controlled_interactions_missing": ";".join(_G_REQUESTED),
                    "controlled_interactions_present_count": "0",
                    "controlled_interactions_total": str(len(_G_REQUESTED)),
                    "controlled_interaction_worker_csv": "",
                    "controlled_interaction_message": "required_interactions_fail",
                    "pose_eligible_after_controlled": "false",
                }
            )
            continue

        tasks.append({**base, "pose_eligible_after_required": "true"})

    tasks.sort(
        key=lambda row: (
            safe_int(row.get("parent_index"), 10**12),
            safe_int(row.get("variant_index"), 10**12),
            safe_int(row.get("pose_rank"), 10**12),
            clean_str(row.get("pose_name", "")),
        )
    )
    immediate_rows.sort(
        key=lambda row: (
            safe_int(row.get("parent_index"), 10**12),
            safe_int(row.get("variant_index"), 10**12),
            safe_int(row.get("pose_rank"), 10**12),
            clean_str(row.get("pose_name", "")),
        )
    )
    return tasks, immediate_rows


def run_subprocess_with_timeout(cmd: List[str], timeout_s: float, env: dict) -> Tuple[int, str, str, bool]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=(timeout_s if timeout_s > 0 else None))
        return proc.returncode, out or "", err or "", False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            out, err = proc.communicate()
        return -9, out or "", err or "", True


def worker_init(
    receptor_pdb: str,
    worker: str,
    schrodinger_run: str,
    requested: List[str],
    mode: str,
    out_hits_dir: str,
    timeout_s: float,
    keep_temp_on_error: bool,
    num_cpu_threads: int,
    worker_thresholds: Dict[str, Optional[float]],
) -> None:
    global _G_RECEPTOR_PDB, _G_WORKER, _G_SCHRODINGER_RUN, _G_REQUESTED
    global _G_REQUESTED_TYPES, _G_MODE, _G_OUT_HITS_DIR, _G_TIMEOUT
    global _G_KEEP_TEMP_ON_ERROR, _G_NUM_CPU_THREADS, _G_WORKER_THRESHOLDS

    _G_RECEPTOR_PDB = receptor_pdb
    _G_WORKER = worker
    _G_SCHRODINGER_RUN = schrodinger_run
    _G_REQUESTED = list(requested)
    _G_REQUESTED_TYPES = list(dict.fromkeys(item.rsplit("|", 1)[1] for item in requested))
    _G_MODE = mode
    _G_OUT_HITS_DIR = out_hits_dir
    _G_TIMEOUT = timeout_s
    _G_KEEP_TEMP_ON_ERROR = keep_temp_on_error
    _G_NUM_CPU_THREADS = max(1, int(num_cpu_threads))
    _G_WORKER_THRESHOLDS = dict(worker_thresholds)

    for name in CPU_THREAD_ENV_VARS:
        os.environ[name] = str(_G_NUM_CPU_THREADS)


def read_hits_csv(path: Path) -> List[str]:
    hits: List[str] = []
    for row in read_csv_rows(path):
        residue = clean_str(row.get("residue", ""))
        interaction = clean_str(row.get("interaction", ""))
        if residue and interaction:
            key = f"{residue}|{interaction}"
            if key not in hits:
                hits.append(key)
    return hits


def process_pose(task: dict) -> dict:
    pose_name = clean_str(task.get("pose_name", ""))
    pose_file = Path(clean_str(task.get("pose_file", ""))).resolve()
    out_hits_dir = Path(_G_OUT_HITS_DIR)
    final_hits = out_hits_dir / f"{pose_name}_controlled_interactions.csv"

    if not pose_file.is_file():
        raise FileNotFoundError(f"Pose file missing: {pose_file}")

    out_hits_dir.mkdir(parents=True, exist_ok=True)
    temp_root = out_hits_dir / ".controlled_tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"{pose_name}__", dir=str(temp_root)))
    staged_out = work_dir / "hits.csv"

    cmd = [
        _G_SCHRODINGER_RUN,
        "python3",
        _G_WORKER,
        "--receptor",
        _G_RECEPTOR_PDB,
        "--ligand",
        str(pose_file),
        "--out",
        str(staged_out),
    ]
    for interaction_type in _G_REQUESTED_TYPES:
        cmd.extend(["--interaction_type", interaction_type])

    threshold_flags = {
        "hb_max_dist": "--hb-max-dist",
        "hb_min_donor_angle": "--hb-min-donor-angle",
        "hb_min_acceptor_angle": "--hb-min-acceptor-angle",
        "hb_max_acceptor_angle": "--hb-max-acceptor-angle",
        "pipi_ftf_max_dist": "--pipi-ftf-max-dist",
        "pipi_ftf_max_angle": "--pipi-ftf-max-angle",
        "pipi_etf_max_dist": "--pipi-etf-max-dist",
        "pipi_etf_min_angle": "--pipi-etf-min-angle",
        "picat_max_dist": "--picat-max-dist",
        "picat_max_angle": "--picat-max-angle",
        "saltbridge_cutoff": "--saltbridge-cutoff",
    }
    for key, flag in threshold_flags.items():
        value = _G_WORKER_THRESHOLDS.get(key)
        if value is not None:
            cmd.extend([flag, str(value)])

    env = os.environ.copy()
    for name in CPU_THREAD_ENV_VARS:
        env[name] = str(_G_NUM_CPU_THREADS)

    try:
        rc, stdout, stderr, timed_out = run_subprocess_with_timeout(cmd, _G_TIMEOUT, env)
        if timed_out:
            raise TimeoutError(f"controlled interaction worker timed out after {_G_TIMEOUT}s")
        if rc != 0:
            tail = (stderr or stdout)[-4000:]
            raise RuntimeError(f"controlled interaction worker rc={rc}: {tail}")
        if not staged_out.is_file():
            raise RuntimeError("controlled interaction worker returned success but hits.csv is missing")

        shutil.copy2(staged_out, final_hits)
        detected = read_hits_csv(final_hits)
        detected_set = set(detected)
        present = [item for item in _G_REQUESTED if item in detected_set]
        missing = [item for item in _G_REQUESTED if item not in detected_set]

        if _G_MODE == "all":
            passed = len(missing) == 0
        else:
            passed = len(present) > 0

        shutil.rmtree(work_dir, ignore_errors=True)
        return {
            **task,
            "controlled_interaction_status": "ok",
            "controlled_interaction_evaluated": "true",
            "controlled_interaction_pass": bool_str(passed),
            "controlled_interaction_mode": _G_MODE,
            "controlled_interactions_requested": ";".join(_G_REQUESTED),
            "controlled_interactions_present": ";".join(present),
            "controlled_interactions_missing": ";".join(missing),
            "controlled_interactions_present_count": str(len(present)),
            "controlled_interactions_total": str(len(_G_REQUESTED)),
            "controlled_interaction_worker_csv": str(final_hits),
            "controlled_interaction_message": "",
            "pose_eligible_after_controlled": bool_str(passed),
        }
    except Exception:
        if not _G_KEEP_TEMP_ON_ERROR:
            shutil.rmtree(work_dir, ignore_errors=True)
        raise


def failure_row(task: dict, error: Exception) -> dict:
    message = f"{type(error).__name__}: {error}"
    status = "timeout" if isinstance(error, TimeoutError) else "fail"
    return {
        **task,
        "controlled_interaction_status": status,
        "controlled_interaction_evaluated": "true",
        "controlled_interaction_pass": "false",
        "controlled_interaction_mode": _G_MODE,
        "controlled_interactions_requested": ";".join(_G_REQUESTED),
        "controlled_interactions_present": "",
        "controlled_interactions_missing": ";".join(_G_REQUESTED),
        "controlled_interactions_present_count": "0",
        "controlled_interactions_total": str(len(_G_REQUESTED)),
        "controlled_interaction_worker_csv": "",
        "controlled_interaction_message": message[-4000:],
        "pose_eligible_after_controlled": "false",
    }


def run_tasks(
    tasks: List[dict],
    immediate_rows: List[dict],
    workers: int,
    max_pending: int,
    checkpoint_every: int,
    out_dir: Path,
    initargs: tuple,
) -> List[dict]:
    rows = list(immediate_rows)
    if not tasks:
        return rows

    progress_json = out_dir / "controlled_interaction_progress.json"
    partial_csv = out_dir / "pose_controlled_interactions.partial.csv"
    total = len(tasks)
    submitted = 0
    completed = 0
    start = time.time()
    pending = {}

    executor = ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=initargs)

    def submit_until_full() -> None:
        nonlocal submitted
        while submitted < total and len(pending) < max_pending:
            task = tasks[submitted]
            future = executor.submit(process_pose, task)
            pending[future] = task
            submitted += 1

    try:
        submit_until_full()
        while pending:
            done, _ = wait(pending.keys(), timeout=1.0, return_when=FIRST_COMPLETED)
            if not done:
                continue
            for future in done:
                task = pending.pop(future)
                try:
                    row = future.result()
                except Exception as exc:
                    row = failure_row(task, exc)
                rows.append(row)
                completed += 1
            submit_until_full()

            if checkpoint_every > 0 and (completed % checkpoint_every == 0 or completed == total):
                sorted_rows = sort_rows(rows)
                atomic_write_csv(partial_csv, sorted_rows, RESULT_FIELDS)
                atomic_write_json(
                    progress_json,
                    {
                        "required_passing_pose_tasks": total,
                        "submitted": submitted,
                        "completed": completed,
                        "pending": len(pending),
                        "required_failing_pose_rows_not_evaluated": len(immediate_rows),
                        "elapsed_seconds": time.time() - start,
                    },
                )
        executor.shutdown(wait=True)
        return rows
    except BaseException:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        raise


def sort_rows(rows: Sequence[Mapping[str, object]]) -> List[dict]:
    return sorted(
        [dict(row) for row in rows],
        key=lambda row: (
            safe_int(row.get("parent_index"), 10**12),
            safe_int(row.get("variant_index"), 10**12),
            safe_int(row.get("pose_rank"), 10**12),
            clean_str(row.get("pose_name", "")),
        ),
    )


def make_result_lookup(rows: Sequence[Mapping[str, object]]) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}
    for raw in rows:
        row = dict(raw)
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))
        if pose_name:
            lookup[pose_name] = row
        if pose_file:
            lookup[pose_file] = row
            lookup[Path(pose_file).name] = row
            try:
                lookup[str(Path(pose_file).resolve())] = row
            except Exception:
                pass
    return lookup


def update_master_summary(summary_csv: Path, out_dir: Path, results: Sequence[Mapping[str, object]]) -> Tuple[int, Path]:
    rows = read_csv_rows(summary_csv)
    backup = out_dir / "master_evaluation_before_controlled_interaction.csv"
    shutil.copy2(summary_csv, backup)
    lookup = make_result_lookup(results)
    new_rows: List[dict] = []

    for old in rows:
        row = dict(old)
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))
        result = lookup.get(pose_name)
        if result is None and pose_file:
            result = lookup.get(pose_file) or lookup.get(Path(pose_file).name)
            if result is None:
                try:
                    result = lookup.get(str(Path(pose_file).resolve()))
                except Exception:
                    result = None
        if result is not None:
            for field in SUMMARY_APPEND_FIELDS:
                row[field] = clean_str(result.get(field, ""))
        new_rows.append(row)

    atomic_write_csv(summary_csv, new_rows, build_fieldnames(new_rows))
    return len(new_rows), backup


def resolve_schrodinger_run(value: Optional[Path]) -> Path:
    if value is not None:
        run_path = value.expanduser().resolve()
    else:
        root = os.environ.get("SCHRODINGER", "")
        if not root:
            raise RuntimeError(
                "SCHRODINGER is not set. Set it or provide --schrodinger_run /path/to/run."
            )
        run_path = (Path(root) / "run").resolve()
    if not run_path.is_file():
        raise FileNotFoundError(f"Schrodinger run executable not found: {run_path}")
    return run_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check exact pose-level controlled interactions after the mandatory required-interaction check."
    )
    parser.add_argument("--shared_files_dir", required=True, type=Path)
    parser.add_argument("--summary_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--receptor_pdb", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--schrodinger_run", type=Path, default=None)
    parser.add_argument(
        "--controlled_interaction",
        action="append",
        default=[],
        help="Exact RES:CHAIN:NUM|TYPE requirement, e.g. TRP:A:386|PiPi_ETF. Repeatable.",
    )
    parser.add_argument(
        "--controlled_interaction_mode",
        choices=["all", "any"],
        default="all",
        help="For multiple requested interactions, require all or any. Default: all.",
    )
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--num_cpu_threads", type=int, default=1)
    parser.add_argument("--pose_timeout", type=float, default=600.0)
    parser.add_argument("--max_pending_futures", type=int, default=0)
    parser.add_argument("--progress_write_every", type=int, default=1000)
    parser.add_argument("--keep_temp_on_error", action="store_true")

    parser.add_argument("--hb_max_dist", type=float)
    parser.add_argument("--hb_min_donor_angle", type=float)
    parser.add_argument("--hb_min_acceptor_angle", type=float)
    parser.add_argument("--hb_max_acceptor_angle", type=float)
    parser.add_argument("--pipi_ftf_max_dist", type=float)
    parser.add_argument("--pipi_ftf_max_angle", type=float)
    parser.add_argument("--pipi_etf_max_dist", type=float)
    parser.add_argument("--pipi_etf_min_angle", type=float)
    parser.add_argument("--picat_max_dist", type=float)
    parser.add_argument("--picat_max_angle", type=float)
    parser.add_argument("--saltbridge_cutoff", type=float)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    global _G_REQUESTED, _G_MODE
    _G_REQUESTED = parse_controlled_interactions(args.controlled_interaction)
    _G_MODE = args.controlled_interaction_mode

    shared_files_dir = args.shared_files_dir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    receptor_pdb = args.receptor_pdb.expanduser().resolve()
    worker = args.worker.expanduser().resolve()

    if not shared_files_dir.is_dir():
        raise SystemExit(f"shared_files_dir not found: {shared_files_dir}")
    if not summary_csv.is_file():
        raise SystemExit(f"summary_csv not found: {summary_csv}")
    if not receptor_pdb.is_file():
        raise SystemExit(f"receptor_pdb not found: {receptor_pdb}")
    if not worker.is_file():
        raise SystemExit(f"controlled interaction worker not found: {worker}")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.num_cpu_threads < 1:
        raise SystemExit("--num_cpu_threads must be >= 1")
    if args.pose_timeout < 0:
        raise SystemExit("--pose_timeout must be >= 0")
    if args.max_pending_futures < 0:
        raise SystemExit("--max_pending_futures must be >= 0")
    if args.progress_write_every < 0:
        raise SystemExit("--progress_write_every must be >= 0")

    schrodinger_run = resolve_schrodinger_run(args.schrodinger_run)
    out_dir.mkdir(parents=True, exist_ok=True)
    hits_dir = out_dir / "pose_hits"
    hits_dir.mkdir(parents=True, exist_ok=True)

    tasks, immediate_rows = load_pose_tasks(summary_csv, shared_files_dir)
    if not tasks and not immediate_rows:
        raise SystemExit("No docked pose rows found for controlled-interaction analysis.")

    worker_thresholds = {
        "hb_max_dist": args.hb_max_dist,
        "hb_min_donor_angle": args.hb_min_donor_angle,
        "hb_min_acceptor_angle": args.hb_min_acceptor_angle,
        "hb_max_acceptor_angle": args.hb_max_acceptor_angle,
        "pipi_ftf_max_dist": args.pipi_ftf_max_dist,
        "pipi_ftf_max_angle": args.pipi_ftf_max_angle,
        "pipi_etf_max_dist": args.pipi_etf_max_dist,
        "pipi_etf_min_angle": args.pipi_etf_min_angle,
        "picat_max_dist": args.picat_max_dist,
        "picat_max_angle": args.picat_max_angle,
        "saltbridge_cutoff": args.saltbridge_cutoff,
    }

    max_pending = args.max_pending_futures or max(args.workers, args.workers * 4)
    initargs = (
        str(receptor_pdb),
        str(worker),
        str(schrodinger_run),
        list(_G_REQUESTED),
        args.controlled_interaction_mode,
        str(hits_dir),
        float(args.pose_timeout),
        bool(args.keep_temp_on_error),
        int(args.num_cpu_threads),
        worker_thresholds,
    )

    start = time.time()
    results = run_tasks(
        tasks=tasks,
        immediate_rows=immediate_rows,
        workers=args.workers,
        max_pending=max_pending,
        checkpoint_every=args.progress_write_every,
        out_dir=out_dir,
        initargs=initargs,
    )
    results = sort_rows(results)

    result_csv = out_dir / "pose_controlled_interactions.csv"
    error_csv = out_dir / "pose_controlled_interaction_errors.csv"
    atomic_write_csv(result_csv, results, RESULT_FIELDS)
    errors = [
        row for row in results
        if clean_str(row.get("controlled_interaction_status", "")) in {"fail", "timeout"}
    ]
    if errors:
        atomic_write_csv(error_csv, errors, RESULT_FIELDS)

    summary_rows, backup = update_master_summary(summary_csv, out_dir, results)
    evaluated = [row for row in results if truthy(row.get("controlled_interaction_evaluated", ""))]
    passed = [row for row in evaluated if truthy(row.get("controlled_interaction_pass", ""))]

    summary = {
        "status": "ok" if not errors else "ok_with_pose_errors",
        "summary_csv": str(summary_csv),
        "summary_backup": str(backup),
        "summary_rows_written": summary_rows,
        "receptor_pdb": str(receptor_pdb),
        "worker": str(worker),
        "schrodinger_run": str(schrodinger_run),
        "controlled_interactions": list(_G_REQUESTED),
        "controlled_interaction_mode": args.controlled_interaction_mode,
        "supported_interaction_types": SUPPORTED_TYPES,
        "pose_rows_total": len(results),
        "pose_rows_required_pass": len(tasks),
        "pose_rows_required_fail_not_evaluated": len(immediate_rows),
        "pose_rows_controlled_evaluated": len(evaluated),
        "pose_rows_controlled_pass": len(passed),
        "pose_rows_controlled_fail": len(evaluated) - len(passed),
        "pose_rows_worker_error": len(errors),
        "pose_results_csv": str(result_csv),
        "pose_errors_csv": str(error_csv) if errors else "",
        "pose_hits_dir": str(hits_dir),
        "worker_thresholds": worker_thresholds,
        "workers": args.workers,
        "num_cpu_threads": args.num_cpu_threads,
        "pose_timeout": args.pose_timeout,
        "max_pending_futures": max_pending,
        "elapsed_seconds": time.time() - start,
        "semantics": {
            "mandatory_required_interaction_source": "docking.py",
            "required_fail_poses_are_not_evaluated": True,
            "controlled_gate_activation_is_decided_by": "AL_scoring.py",
        },
    }
    summary_json = out_dir / "controlled_interaction_summary.json"
    atomic_write_json(summary_json, summary)

    print(f"Controlled interactions:          {'; '.join(_G_REQUESTED)}")
    print(f"Mode:                             {args.controlled_interaction_mode}")
    print(f"Required-passing poses evaluated: {len(evaluated)}")
    print(f"Controlled-interaction passes:    {len(passed)}")
    print(f"Required-failing poses skipped:   {len(immediate_rows)}")
    print(f"Worker errors:                    {len(errors)}")
    print(f"Updated master summary:           {summary_csv}")
    print(f"Results CSV:                      {result_csv}")
    print(f"Summary JSON:                     {summary_json}")
    print(f"Finished in {fmt_time(time.time() - start)}")
    return 0 if evaluated or immediate_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())