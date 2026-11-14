"""
RDKit pose shape-similarity tool for the DiffSBDD active-learning evaluation workflow.

This script only performs RDKit shape similarity evaluation.

Input:
    shared files folder containing docked pose files:
        files/
            1-1_pose_1.sdfgz
            1-1_pose_2.sdfgz
            1-2_pose_1.sdfgz
            ...

    pose-level master summary CSV:
        master_evaluation.csv

Output:
    out_dir/
        pose_shape_scores.csv
        shape_summary.json

Summary update:
    The input summary CSV is already pose-level after docking.py.
    This script does not expand rows.
    It appends shape columns to each pose row:

        shape_status
        shape_tanimoto_similarity
        shape_overlay_score
        shape_overlay_method
        shape_include_hydrogens
        shape_pose_file
        shape_pose_file_original
        shape_pose_replaced_sdfgz
        shape_message

Default behavior:
    - heavy atoms only
    - temporarily unpack .sdfgz files to temporary .sdf files
    - delete temporary unpacked .sdf files after scoring
    - keep original .sdfgz pose files

Optional behavior:
    --include_hydrogens
        include hydrogens in alignment and shape comparison

    --replace_sdfgz_with_sdf
        permanently unpack each successfully scored .sdfgz pose to .sdf,
        delete the original .sdfgz, and update pose_file in the summary CSV
        to point to the new .sdf file.
"""

from __future__ import annotations

import os
import sys


CPU_THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]


def early_num_cpu_threads(default: int = 1):
    flag = "--num_cpu_threads"

    for i, arg in enumerate(sys.argv[1:], start=1):
        if arg == flag and i + 1 < len(sys.argv):
            try:
                return max(1, int(sys.argv[i + 1])), True
            except ValueError:
                return default, True

        if arg.startswith(flag + "="):
            try:
                return max(1, int(arg.split("=", 1)[1])), True
            except ValueError:
                return default, True

    return default, False


EARLY_NUM_CPU_THREADS, EARLY_NUM_CPU_THREADS_FROM_CLI = early_num_cpu_threads(default=1)

for _thread_var in CPU_THREAD_ENV_VARS:
    if EARLY_NUM_CPU_THREADS_FROM_CLI:
        os.environ[_thread_var] = str(EARLY_NUM_CPU_THREADS)
    else:
        os.environ.setdefault(_thread_var, str(EARLY_NUM_CPU_THREADS))


import argparse
import csv
import gzip
import json
import multiprocessing as mp
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdShapeHelpers


_REF_MOL = None
_REF_MMFF_PROPS = None
_REF_HAS_MMFF = False
_INCLUDE_HYDROGENS = False
_TEMP_ROOT = None
_REPLACE_SDFGZ_WITH_SDF = False
_OVERWRITE_SDF = False
_NUM_CPU_THREADS = 1


SHAPE_SCORE_FIELDS = [
    "pose_name",
    "pose_file",
    "pose_file_original",
    "parent_index",
    "variant_index",
    "variant_name",
    "pose_rank",
    "docking_score",
    "shape_status",
    "shape_tanimoto_similarity",
    "shape_overlay_score",
    "shape_overlay_method",
    "shape_include_hydrogens",
    "shape_pose_file",
    "shape_pose_file_original",
    "shape_pose_replaced_sdfgz",
    "shape_message",
]

SUMMARY_APPEND_FIELDS = [
    "shape_status",
    "shape_tanimoto_similarity",
    "shape_overlay_score",
    "shape_overlay_method",
    "shape_include_hydrogens",
    "shape_pose_file",
    "shape_pose_file_original",
    "shape_pose_replaced_sdfgz",
    "shape_message",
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
    "interaction_status",
    "interaction_similarity",
    "ifp_intersection",
    "ifp_union",
    "reference_active_count",
    "pose_active_count",
    "required_interaction_score",
    "required_interactions_pass",
    "required_interactions_present_count",
    "required_interactions_total",
    "required_interactions_missing",
    "dense_ifp_csv",
    "interaction_message",
] + SUMMARY_APPEND_FIELDS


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
        if value is None:
            return default
        if pd.isna(value):
            return default
        text = str(value).strip()
        if text == "":
            return default
        return int(float(text))
    except Exception:
        return default


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        if pd.isna(value):
            return default
        text = str(value).strip()
        if text == "":
            return default
        return float(text)
    except Exception:
        return default


def bool_str(value: bool) -> str:
    return "true" if value else "false"


def fmt_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"


def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def atomic_write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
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


def strip_pose_ext(name: str) -> str:
    for suffix in [
        ".sdfgz",
        ".sdf.gz",
        ".sd.gz",
        ".sdf",
        ".sd",
    ]:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def pose_name_from_path(path: str | Path) -> str:
    return strip_pose_ext(Path(path).name)


def parse_pose_metadata(path: str | Path) -> Dict[str, object]:
    pose_name = pose_name_from_path(path)

    m = re.match(r"^(?P<variant_name>\d+-\d+)_pose_(?P<pose_rank>\d+)$", pose_name)

    if m:
        variant_name = m.group("variant_name")
        pose_rank = int(m.group("pose_rank"))

        m2 = re.match(r"^(?P<parent>\d+)-(?P<variant>\d+)$", variant_name)
        if m2:
            parent_index = int(m2.group("parent"))
            variant_index = int(m2.group("variant"))
        else:
            parent_index = None
            variant_index = None
    else:
        variant_name = ""
        pose_rank = None
        parent_index = None
        variant_index = None

    return {
        "pose_name": pose_name,
        "parent_index": parent_index,
        "variant_index": variant_index,
        "variant_name": variant_name,
        "pose_rank": pose_rank,
    }


def is_compressed_sdf(path: Path) -> bool:
    lower = path.name.lower()
    return lower.endswith(".sdfgz") or lower.endswith(".sdf.gz") or lower.endswith(".sd.gz")


def permanent_sdf_path_for_pose(path: Path) -> Path:
    return path.parent / f"{pose_name_from_path(path)}.sdf"


def resolve_pose_file(path_text: str, pose_name: str, shared_files_dir: Path) -> Path:
    """
    Resolve a pose path from the summary CSV.

    If the original compressed file has already been replaced with SDF, this
    function falls back to the .sdf path.
    """
    candidates: List[Path] = []

    if path_text:
        p = Path(path_text)
        candidates.append(p)

        if not p.is_absolute():
            candidates.append(shared_files_dir / p)
            candidates.append(shared_files_dir / p.name)

        if is_compressed_sdf(p):
            candidates.append(p.with_suffix(""))
            candidates.append(shared_files_dir / f"{pose_name}.sdf")

    if pose_name:
        candidates.append(shared_files_dir / f"{pose_name}.sdf")
        candidates.append(shared_files_dir / f"{pose_name}.sdfgz")
        candidates.append(shared_files_dir / f"{pose_name}.sdf.gz")

    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate.resolve()
        except Exception:
            pass

    if path_text:
        p = Path(path_text)
        if p.is_absolute():
            return p
        return (shared_files_dir / p.name).resolve()

    return (shared_files_dir / f"{pose_name}.sdfgz").resolve()


def load_pose_tasks_from_summary(
    summary_csv: Path,
    shared_files_dir: Path,
    limit: int,
    offset: int,
) -> List[dict]:
    rows = read_csv_rows(summary_csv)
    tasks: List[dict] = []

    for row in rows:
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file_text = clean_str(row.get("pose_file", ""))

        if not pose_name and not pose_file_text:
            continue

        docking_status = clean_str(row.get("docking_status", "")).lower()
        if docking_status and docking_status not in {"ok", "skipped_existing"}:
            continue

        if not pose_name and pose_file_text:
            pose_name = pose_name_from_path(pose_file_text)

        pose_file = resolve_pose_file(
            path_text=pose_file_text,
            pose_name=pose_name,
            shared_files_dir=shared_files_dir,
        )

        meta = parse_pose_metadata(pose_file)

        tasks.append(
            {
                "pose_name": pose_name or meta["pose_name"],
                "pose_file": str(pose_file),
                "parent_index": clean_str(row.get("parent_index", meta["parent_index"])),
                "variant_index": clean_str(row.get("variant_index", meta["variant_index"])),
                "variant_name": clean_str(row.get("variant_name", meta["variant_name"])),
                "pose_rank": clean_str(row.get("pose_rank", meta["pose_rank"])),
                "docking_score": clean_str(row.get("docking_score", "")),
            }
        )

    tasks.sort(
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            safe_int(r.get("pose_rank"), 10**12),
            clean_str(r.get("pose_name", "")),
        )
    )

    if offset < 0:
        raise ValueError("--offset must be >= 0")
    if limit < 0:
        raise ValueError("--limit must be >= 0")

    tasks = tasks[offset:]

    if limit > 0:
        tasks = tasks[:limit]

    return tasks


def unpack_sdfgz_to_sdf(src: Path, dst: Path, overwrite: bool = False) -> Path:
    if dst.exists() and not overwrite:
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        shutil.copyfileobj(fin, fout)

    return dst


def prepare_pose_file_for_scoring(path: Path) -> Tuple[Path, Optional[Path], bool]:
    """
    Returns:
        scoring_path:
            SDF file used by RDKit

        temporary_path:
            temporary SDF file to delete after scoring, or None

        replaced_original:
            true if the original compressed pose should be deleted after
            successful scoring
    """
    path = path.resolve()

    if not path.exists():
        raise FileNotFoundError(f"Pose file not found: {path}")

    if not is_compressed_sdf(path):
        return path, None, False

    if _REPLACE_SDFGZ_WITH_SDF:
        permanent_sdf = permanent_sdf_path_for_pose(path)
        unpack_sdfgz_to_sdf(path, permanent_sdf, overwrite=_OVERWRITE_SDF)
        return permanent_sdf, None, True

    temp_root = Path(_TEMP_ROOT)
    temp_root.mkdir(parents=True, exist_ok=True)

    work_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{pose_name_from_path(path)}__",
            dir=str(temp_root),
        )
    )

    temp_sdf = work_dir / f"{pose_name_from_path(path)}.sdf"
    unpack_sdfgz_to_sdf(path, temp_sdf, overwrite=True)

    return temp_sdf, temp_sdf, False


def cleanup_temporary_file(temp_sdf: Optional[Path]) -> None:
    if temp_sdf is None:
        return

    try:
        shutil.rmtree(temp_sdf.parent, ignore_errors=True)
    except Exception:
        pass


def read_first_mol_from_sdf(path: Path) -> Optional[Chem.Mol]:
    lower = path.name.lower()

    if is_compressed_sdf(path):
        with gzip.open(str(path), "rb") as fh:
            supplier = Chem.ForwardSDMolSupplier(
                fh,
                sanitize=False,
                removeHs=False,
            )
            for mol in supplier:
                if mol is not None:
                    return mol
        return None

    supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)

    for mol in supplier:
        if mol is not None:
            return mol

    return None


def prepare_mol_for_shape(
    mol: Optional[Chem.Mol],
    include_hydrogens: bool,
) -> Tuple[Optional[Chem.Mol], str, Optional[str]]:
    """
    Prepare molecule for O3A and shape calculation.

    Returns:
        score_mol
        smiles_noh
        error
    """
    if mol is None:
        return None, "", "parse_fail"

    try:
        m = Chem.Mol(mol)
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m)
    except Exception as e:
        return None, "", f"sanitize_fail: {e}"

    if m.GetNumConformers() == 0:
        return None, "", "no_3d_conformer"

    try:
        smiles_mol = Chem.RemoveHs(Chem.Mol(m))
        Chem.SanitizeMol(smiles_mol)
        smiles_noh = Chem.MolToSmiles(
            smiles_mol,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        smiles_noh = ""

    if include_hydrogens:
        score_mol = Chem.Mol(m)
    else:
        try:
            score_mol = Chem.RemoveHs(Chem.Mol(m))
            Chem.SanitizeMol(score_mol)
        except Exception as e:
            return None, smiles_noh, f"removeHs_fail: {e}"

    if score_mol.GetNumConformers() == 0:
        return None, smiles_noh, "no_3d_conformer_after_preparation"

    return score_mol, smiles_noh, None


def prepare_reference(path: Path, include_hydrogens: bool) -> Chem.Mol:
    mol = read_first_mol_from_sdf(path)
    ref, _smiles_noh, err = prepare_mol_for_shape(
        mol,
        include_hydrogens=include_hydrogens,
    )

    if ref is None:
        raise ValueError(f"No valid 3D reference molecule found in {path}: {err}")

    return ref


def worker_init(
    ref_sdf_path: str,
    include_hydrogens: bool,
    temp_root: str,
    replace_sdfgz_with_sdf: bool,
    overwrite_sdf: bool,
    num_cpu_threads: int,
):
    global _REF_MOL, _REF_MMFF_PROPS, _REF_HAS_MMFF
    global _INCLUDE_HYDROGENS, _TEMP_ROOT
    global _REPLACE_SDFGZ_WITH_SDF, _OVERWRITE_SDF
    global _NUM_CPU_THREADS

    _NUM_CPU_THREADS = max(1, int(num_cpu_threads))
    configure_cpu_threads(_NUM_CPU_THREADS)

    _INCLUDE_HYDROGENS = bool(include_hydrogens)
    _TEMP_ROOT = temp_root
    _REPLACE_SDFGZ_WITH_SDF = bool(replace_sdfgz_with_sdf)
    _OVERWRITE_SDF = bool(overwrite_sdf)

    _REF_MOL = prepare_reference(
        Path(ref_sdf_path),
        include_hydrogens=_INCLUDE_HYDROGENS,
    )

    _REF_HAS_MMFF = AllChem.MMFFHasAllMoleculeParams(_REF_MOL)

    if _REF_HAS_MMFF:
        _REF_MMFF_PROPS = AllChem.MMFFGetMoleculeProperties(
            _REF_MOL,
            mmffVariant="MMFF94",
        )
    else:
        _REF_MMFF_PROPS = None


def align_and_score(probe_mol: Chem.Mol) -> Tuple[float, float, str]:
    """
    Align probe to reference with O3A and compute:
        shape_tanimoto_similarity = 1 - ShapeTanimotoDist
    """
    probe = Chem.Mol(probe_mol)

    if _REF_HAS_MMFF and AllChem.MMFFHasAllMoleculeParams(probe):
        probe_mmff = AllChem.MMFFGetMoleculeProperties(
            probe,
            mmffVariant="MMFF94",
        )

        o3a = rdMolAlign.GetO3A(
            probe,
            _REF_MOL,
            probe_mmff,
            _REF_MMFF_PROPS,
        )

        overlay_method = "O3A_MMFF"

    else:
        o3a = rdMolAlign.GetCrippenO3A(probe, _REF_MOL)
        overlay_method = "O3A_Crippen"

    o3a.Align()
    overlay_score = float(o3a.Score())

    shape_tanimoto_similarity = 1.0 - rdShapeHelpers.ShapeTanimotoDist(
        _REF_MOL,
        probe,
        confId1=-1,
        confId2=-1,
        ignoreHs=(not _INCLUDE_HYDROGENS),
    )

    return float(shape_tanimoto_similarity), overlay_score, overlay_method


def base_row(
    task: dict,
    status: str,
    message: str,
    shape_sim: str = "",
    overlay_score: str = "",
    overlay_method: str = "",
    shape_pose_file: str = "",
    shape_pose_file_original: str = "",
    replaced_sdfgz: bool = False,
) -> dict:
    pose_file = clean_str(task.get("pose_file", ""))
    pose_name = clean_str(task.get("pose_name", "")) or pose_name_from_path(pose_file)

    return {
        "pose_name": pose_name,
        "pose_file": shape_pose_file or pose_file,
        "pose_file_original": pose_file,
        "parent_index": clean_str(task.get("parent_index", "")),
        "variant_index": clean_str(task.get("variant_index", "")),
        "variant_name": clean_str(task.get("variant_name", "")),
        "pose_rank": clean_str(task.get("pose_rank", "")),
        "docking_score": clean_str(task.get("docking_score", "")),
        "shape_status": status,
        "shape_tanimoto_similarity": shape_sim,
        "shape_overlay_score": overlay_score,
        "shape_overlay_method": overlay_method,
        "shape_include_hydrogens": bool_str(bool(_INCLUDE_HYDROGENS)),
        "shape_pose_file": shape_pose_file or pose_file,
        "shape_pose_file_original": shape_pose_file_original or pose_file,
        "shape_pose_replaced_sdfgz": bool_str(replaced_sdfgz),
        "shape_message": message,
    }


def worker_score(task: dict) -> dict:
    configure_cpu_threads(_NUM_CPU_THREADS)

    pose_path = Path(task["pose_file"]).resolve()
    scoring_path = None
    temp_sdf = None
    replaced_original = False
    delete_message = ""

    try:
        scoring_path, temp_sdf, replaced_original = prepare_pose_file_for_scoring(pose_path)

        mol = read_first_mol_from_sdf(scoring_path)

        score_mol, _smiles_noh, err = prepare_mol_for_shape(
            mol,
            include_hydrogens=_INCLUDE_HYDROGENS,
        )

        if score_mol is None:
            return base_row(
                task=task,
                status="fail",
                message=err or "prepare_fail",
                shape_pose_file=str(scoring_path),
                shape_pose_file_original=str(pose_path),
                replaced_sdfgz=False,
            )

        shape_sim, overlay_score, overlay_method = align_and_score(score_mol)

        if replaced_original:
            try:
                pose_path.unlink()
            except Exception as e:
                delete_message = f"scored_ok_but_failed_to_delete_original_sdfgz: {e}"

        return base_row(
            task=task,
            status="ok",
            message=delete_message,
            shape_sim=fmt_float(shape_sim),
            overlay_score=fmt_float(overlay_score),
            overlay_method=overlay_method,
            shape_pose_file=str(scoring_path.resolve()),
            shape_pose_file_original=str(pose_path.resolve()),
            replaced_sdfgz=bool(replaced_original and not pose_path.exists()),
        )

    except Exception as e:
        return base_row(
            task=task,
            status="fail",
            message=f"score_fail: {e}",
            shape_pose_file=str(scoring_path.resolve()) if scoring_path is not None else str(pose_path),
            shape_pose_file_original=str(pose_path),
            replaced_sdfgz=False,
        )

    finally:
        cleanup_temporary_file(temp_sdf)


def sort_rows(rows: List[dict]) -> List[dict]:
    return sorted(
        rows,
        key=lambda r: (
            safe_int(r.get("parent_index"), 10**12),
            safe_int(r.get("variant_index"), 10**12),
            safe_int(r.get("pose_rank"), 10**12),
            clean_str(r.get("pose_name", "")),
        ),
    )


def build_summary_fieldnames(rows: List[dict]) -> List[str]:
    seen = set()
    out: List[str] = []

    for field in SUMMARY_PRIORITY_FIELDS:
        out.append(field)
        seen.add(field)

    for row in rows:
        for key in row.keys():
            if key not in seen:
                out.append(key)
                seen.add(key)

    return out


def backup_summary(summary_csv: Path, out_dir: Path) -> Path:
    backup = out_dir / "summary_before_shape_similarity.csv"

    if summary_csv.exists():
        shutil.copy2(summary_csv, backup)

    return backup


def make_score_lookup(score_rows: List[dict]) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}

    for row in score_rows:
        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))
        original_file = clean_str(row.get("shape_pose_file_original", ""))

        if pose_name:
            lookup[pose_name] = row

        for path_text in [pose_file, original_file]:
            if not path_text:
                continue

            lookup[path_text] = row
            lookup[Path(path_text).name] = row
            lookup[pose_name_from_path(path_text)] = row

            try:
                lookup[str(Path(path_text).resolve())] = row
            except Exception:
                pass

    return lookup


def update_summary_with_shape(
    summary_csv: Path,
    out_dir: Path,
    score_rows: List[dict],
) -> Tuple[int, Path]:
    old_rows = read_csv_rows(summary_csv)
    backup_path = backup_summary(summary_csv, out_dir)

    score_lookup = make_score_lookup(score_rows)
    new_rows: List[dict] = []

    for row in old_rows:
        out = dict(row)

        pose_name = clean_str(row.get("pose_name", ""))
        pose_file = clean_str(row.get("pose_file", ""))

        score = None

        if pose_name and pose_name in score_lookup:
            score = score_lookup[pose_name]
        elif pose_file:
            if pose_file in score_lookup:
                score = score_lookup[pose_file]
            elif Path(pose_file).name in score_lookup:
                score = score_lookup[Path(pose_file).name]
            elif pose_name_from_path(pose_file) in score_lookup:
                score = score_lookup[pose_name_from_path(pose_file)]
            else:
                try:
                    resolved = str(Path(pose_file).resolve())
                    if resolved in score_lookup:
                        score = score_lookup[resolved]
                except Exception:
                    pass

        if score is not None:
            for field in SUMMARY_APPEND_FIELDS:
                out[field] = clean_str(score.get(field, ""))

            if clean_str(score.get("shape_pose_replaced_sdfgz", "")).lower() == "true":
                new_pose_file = clean_str(score.get("shape_pose_file", ""))
                if new_pose_file:
                    out["pose_file"] = new_pose_file

        new_rows.append(out)

    fieldnames = build_summary_fieldnames(new_rows)
    atomic_write_csv(summary_csv, new_rows, fieldnames)

    return len(new_rows), backup_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute RDKit O3A shape similarity for pose rows in the master summary "
            "and append shape values to the summary CSV."
        )
    )

    parser.add_argument(
        "--shared_files_dir",
        "--files-dir",
        dest="shared_files_dir",
        required=True,
        type=Path,
        help="Shared folder containing pose files.",
    )
    parser.add_argument(
        "--summary_csv",
        "--summary-csv",
        dest="summary_csv",
        required=True,
        type=Path,
        help="Pose-level master summary CSV. This file is updated in place.",
    )
    parser.add_argument(
        "--ref_sdf",
        "--ref-sdf",
        dest="ref_sdf",
        required=True,
        type=Path,
        help="Reference ligand SDF, for example co-crystallized risperidone.",
    )
    parser.add_argument(
        "--out_dir",
        "--out-dir",
        dest="out_dir",
        required=True,
        type=Path,
        help="Output folder for pose_shape_scores.csv and shape_summary.json.",
    )

    parser.add_argument(
        "--include_hydrogens",
        "--include-hydrogens",
        dest="include_hydrogens",
        action="store_true",
        help="Include hydrogens in O3A alignment and shape comparison. Default is heavy atoms only.",
    )
    parser.add_argument(
        "--replace_sdfgz_with_sdf",
        "--replace-sdfgz-with-sdf",
        dest="replace_sdfgz_with_sdf",
        action="store_true",
        help=(
            "Permanently unpack each successfully scored .sdfgz pose to .sdf, "
            "delete the original .sdfgz, and update pose_file in the summary."
        ),
    )
    parser.add_argument(
        "--overwrite_sdf",
        "--overwrite-sdf",
        dest="overwrite_sdf",
        action="store_true",
        help="Overwrite existing permanent .sdf files when using --replace_sdfgz_with_sdf.",
    )

    parser.add_argument(
        "--n_workers",
        "--n-workers",
        dest="n_workers",
        type=int,
        default=20,
        help="Number of pose files to score in parallel.",
    )
    parser.add_argument(
        "--num_cpu_threads",
        type=int,
        default=EARLY_NUM_CPU_THREADS,
        help="CPU thread limit per worker process. Default is 1.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=10,
        help="Multiprocessing chunksize.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N sorted pose rows. 0 means all.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first OFFSET sorted pose rows.",
    )

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    configure_cpu_threads(args.num_cpu_threads)

    shared_files_dir = args.shared_files_dir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve()
    ref_sdf = args.ref_sdf.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not shared_files_dir.is_dir():
        raise SystemExit(f"shared_files_dir not found: {shared_files_dir}")
    if not summary_csv.is_file():
        raise SystemExit(f"summary_csv not found: {summary_csv}")
    if not ref_sdf.is_file():
        raise SystemExit(f"ref_sdf not found: {ref_sdf}")
    if args.n_workers < 1:
        raise SystemExit("--n_workers must be at least 1")
    if args.num_cpu_threads < 1:
        raise SystemExit("--num_cpu_threads must be at least 1")
    if args.chunksize < 1:
        raise SystemExit("--chunksize must be at least 1")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    if args.offset < 0:
        raise SystemExit("--offset must be >= 0")

    out_dir.mkdir(parents=True, exist_ok=True)

    pose_tasks = load_pose_tasks_from_summary(
        summary_csv=summary_csv,
        shared_files_dir=shared_files_dir,
        limit=args.limit,
        offset=args.offset,
    )

    if not pose_tasks:
        raise SystemExit(f"No pose rows found in summary CSV: {summary_csv}")

    temp_root = shared_files_dir / ".shape_tmp"
    temp_root.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / "pose_shape_scores.csv"
    summary_json = out_dir / "shape_summary.json"

    print(f"Shared files folder:        {shared_files_dir}")
    print(f"Summary CSV:                {summary_csv}")
    print(f"Reference SDF:              {ref_sdf}")
    print(f"Output CSV:                 {out_csv}")
    print(f"Pose rows to process:       {len(pose_tasks)}")
    print(f"Heavy atoms only:           {not args.include_hydrogens}")
    print(f"Include hydrogens:          {args.include_hydrogens}")
    print(f"Replace SDFGZ with SDF:     {args.replace_sdfgz_with_sdf}")
    print(f"Workers:                    {args.n_workers}")
    print(f"CPU threads per worker:     {args.num_cpu_threads}")

    start = time.time()
    rows: List[dict] = []

    ctx = mp.get_context("spawn")

    with ctx.Pool(
        processes=args.n_workers,
        initializer=worker_init,
        initargs=(
            str(ref_sdf),
            bool(args.include_hydrogens),
            str(temp_root),
            bool(args.replace_sdfgz_with_sdf),
            bool(args.overwrite_sdf),
            int(args.num_cpu_threads),
        ),
    ) as pool:
        for i, result in enumerate(
            pool.imap_unordered(worker_score, pose_tasks, chunksize=args.chunksize),
            start=1,
        ):
            rows.append(result)

            if i % 50 == 0 or i == len(pose_tasks):
                elapsed = time.time() - start
                rate = i / elapsed if elapsed > 0 else 0.0
                remaining = (len(pose_tasks) - i) / rate if rate > 0 else 0.0
                print(
                    f"Processed {i}/{len(pose_tasks)} | elapsed {fmt_time(elapsed)} | ETA {fmt_time(remaining)}"
                )

    rows = sort_rows(rows)

    atomic_write_csv(out_csv, rows, SHAPE_SCORE_FIELDS)

    summary_rows_written, summary_backup = update_summary_with_shape(
        summary_csv=summary_csv,
        out_dir=out_dir,
        score_rows=rows,
    )

    n_ok = sum(1 for r in rows if r["shape_status"] == "ok")
    n_fail = len(rows) - n_ok

    try:
        temp_root.rmdir()
    except Exception:
        pass

    elapsed = time.time() - start

    shape_summary = {
        "shared_files_dir": str(shared_files_dir),
        "summary_csv": str(summary_csv),
        "summary_backup_before_shape_similarity": str(summary_backup),
        "summary_rows_written": summary_rows_written,
        "ref_sdf": str(ref_sdf),
        "out_dir": str(out_dir),
        "pose_rows_total": len(rows),
        "pose_rows_successful": n_ok,
        "pose_rows_failed": n_fail,
        "include_hydrogens": args.include_hydrogens,
        "heavy_atoms_only": not args.include_hydrogens,
        "replace_sdfgz_with_sdf": args.replace_sdfgz_with_sdf,
        "overwrite_sdf": args.overwrite_sdf,
        "n_workers": args.n_workers,
        "num_cpu_threads": args.num_cpu_threads,
        "chunksize": args.chunksize,
        "pose_shape_scores_csv": str(out_csv),
        "elapsed_seconds": elapsed,
    }

    atomic_write_json(summary_json, shape_summary)

    print()
    print("Finished shape scoring.")
    print(f"Rows written:                  {len(rows)}")
    print(f"Scored successfully:           {n_ok}")
    print(f"Failed:                        {n_fail}")
    print(f"Pose shape score CSV:          {out_csv}")
    print(f"Updated master summary CSV:    {summary_csv}")
    print(f"Summary backup before shape:   {summary_backup}")
    print(f"Shape summary JSON:            {summary_json}")
    print(f"Elapsed:                       {fmt_time(elapsed)}")

    return 0 if n_ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())