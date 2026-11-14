"""
LigPrep tool for the DiffSBDD active-learning evaluation workflow.

This script only performs LigPrep.

Input:
    candidates.sdf from sampling.py

Shared files folder:
    files/
        1-1_prepared.sdf
        1-2_prepared.sdf
        2-1_prepared.sdf
        ...

Stage outputs:
    parent_manifest.csv
    prepared_variant_manifest.csv
    parent_run_summary.csv
    ligprep_summary.json
    progress.json
    ligprep_runner.log

Summary update:
    The input summary CSV from sampling.py is expanded from parent-level rows to
    variant-level rows.

    Before LigPrep:
        one row per accepted parent molecule

    After LigPrep:
        one row per LigPrep variant

    Example:
        parent 1 -> 1-1, 1-2
        parent 2 -> 2-1

    Summary rows become:
        parent 1, variant 1-1
        parent 1, variant 1-2
        parent 2, variant 2-1

Later docking.py will expand these variant rows to pose rows.

Important robustness note:
    LigPrep itself writes the prepared SDF records. This script now splits
    LigPrep's raw SDF output as raw text instead of rewriting each prepared
    variant through RDKit. This avoids RDKit SDF writer crashes such as:
        Invariant Violation: no eligible neighbors for chiral center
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
    """
    Read --num_cpu_threads before importing RDKit or multiprocessing workers.
    """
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
import json
import logging
import multiprocessing as mp
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from rdkit import Chem


LICENSE_ERROR_PATTERNS = [
    r"license.*(not available|unavailable|no.*license|denied|failed|expired)",
    r"feature.*ligprep.*(not available|no such feature|denied|failed)",
    r"cannot (connect|checkout).*license",
    r"licensed number of users.*reached",
    r"all licenses.*in use",
    r"flex(net|lm).*error",
    r"\b(-97|-15|-4),",
]

LOG_NAME = "ligprep_active_learning"

_G_LIGPREP_BIN: Optional[str] = None
_G_RAW_PREPARED_DIR: Optional[str] = None
_G_SHARED_FILES_DIR: Optional[str] = None
_G_PARAMS: Optional[dict] = None
_G_EXTRA_ARGS: Optional[List[str]] = None
_G_NUM_CPU_THREADS: int = 1


@dataclass
class LigPrepParams:
    pH: float = 7.0
    pHt: float = 1.0
    bff: int = 16
    max_stereo: int = 8
    queue_for_license: bool = True
    timeout: float = 120.0
    max_retries: int = 0
    backoff_s: float = 30.0


@dataclass
class ParentTask:
    parent_index: int
    parent_name: str
    parent_source_name: str
    parent_smiles_noh: str
    gen_unique_id: str
    molecule_index: str
    molecule_name: str
    input_sdf: str


PARENT_MANIFEST_FIELDS = [
    "parent_index",
    "parent_name",
    "parent_source_name",
    "parent_smiles_noh",
    "gen_unique_id",
    "molecule_index",
    "molecule_name",
    "input_sdf",
]

VARIANT_MANIFEST_FIELDS = [
    "parent_index",
    "parent_name",
    "parent_smiles_noh",
    "parent_source_name",
    "gen_unique_id",
    "molecule_index",
    "molecule_name",
    "variant_index",
    "variant_name",
    "prepared_name",
    "ligprep_variant_label",
    "variant_file",
]

PARENT_RUN_SUMMARY_FIELDS = [
    "parent_index",
    "parent_name",
    "parent_source_name",
    "status",
    "seconds",
    "n_variants",
    "message",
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
]


def configure_cpu_threads(num_threads: int) -> None:
    num_threads = max(1, int(num_threads))

    for thread_var in CPU_THREAD_ENV_VARS:
        os.environ[thread_var] = str(num_threads)


def is_license_error(out: str, err: str) -> bool:
    text = f"{out}\n{err}".lower()
    return any(re.search(pat, text) for pat in LICENSE_ERROR_PATTERNS)


def safe_int(value, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def truthy(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ok"}


def get_prop(mol: Chem.Mol, key: str, default: str = "") -> str:
    if mol is not None and mol.HasProp(key):
        value = mol.GetProp(key).strip()
        if value:
            return value
    return default


def get_best_sdf_name(mol: Chem.Mol, idx: int) -> str:
    for key in (
        "MOL_NAME",
        "_Name",
        "PARENT_NAME",
        "GEN_SOURCE_NAME",
        "MOLECULE_NAME",
        "NAME",
        "TITLE",
    ):
        value = get_prop(mol, key, "")
        if value:
            return value

    return f"GEN_{idx:06d}"


def compute_smiles_noh(mol: Chem.Mol) -> str:
    for key in ("PARENT_SMILES_NOH", "GEN_SMILES_NOH", "SMILES_NOH"):
        value = get_prop(mol, key, "")
        if value:
            return value

    try:
        m = Chem.Mol(mol)
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m)
        m_noh = Chem.RemoveHs(Chem.Mol(m))
        Chem.SanitizeMol(m_noh)
        return Chem.MolToSmiles(
            m_noh,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        return ""


def setup_logger(out_dir: Path, verbose: bool) -> logging.Logger:
    logger = logging.getLogger(LOG_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    fh = logging.FileHandler(out_dir / "ligprep_runner.log", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def log_progress(
    logger: logging.Logger,
    processed: int,
    total: int,
    start_time: float,
    succeeded: int,
    license_failures: int,
    other_failures: int,
    total_variants: int,
) -> None:
    elapsed = time.time() - start_time
    remaining = total - processed
    pct = (processed / total * 100.0) if total else 100.0

    avg_per_parent = elapsed / processed if processed > 0 else 0.0
    eta_seconds = avg_per_parent * remaining
    eta_finish = datetime.now() + timedelta(seconds=eta_seconds)

    logger.info(
        "[progress] %d/%d processed | %d remaining | %.1f%% | ok=%d | lic_fail=%d | other_fail=%d | variants=%d | elapsed %s | avg %s/parent | ETA %s | finish ~ %s",
        processed,
        total,
        remaining,
        pct,
        succeeded,
        license_failures,
        other_failures,
        total_variants,
        format_seconds(elapsed),
        format_seconds(avg_per_parent),
        format_seconds(eta_seconds),
        eta_finish.strftime("%Y-%m-%d %H:%M:%S"),
    )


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


def write_progress_json(
    out_path: Path,
    total: int,
    processed: int,
    succeeded: int,
    license_failures: List[str],
    other_failures: List[str],
    total_variants: int,
    start_time: float,
) -> None:
    elapsed = time.time() - start_time
    remaining = total - processed
    avg_per_parent = elapsed / processed if processed > 0 else None
    eta_seconds = avg_per_parent * remaining if avg_per_parent is not None else None
    eta_finish = (
        (datetime.now() + timedelta(seconds=eta_seconds)).strftime("%Y-%m-%d %H:%M:%S")
        if eta_seconds is not None
        else None
    )

    data = {
        "total_parents": total,
        "processed_parents": processed,
        "remaining_parents": remaining,
        "succeeded": succeeded,
        "license_failures_count": len(license_failures),
        "other_failures_count": len(other_failures),
        "license_failures": license_failures,
        "other_failures": other_failures,
        "total_variants_written": total_variants,
        "elapsed_seconds": elapsed,
        "average_seconds_per_parent": avg_per_parent,
        "eta_seconds": eta_seconds,
        "eta_finish": eta_finish,
    }

    atomic_write_json(out_path, data)


def remove_stereochemistry_for_safe_write(mol: Chem.Mol) -> Chem.Mol:
    """
    Return a copy with stereo annotations removed.

    This is only used as a fallback for writing one-parent input SDF files.
    LigPrep variant output is split as raw text and is not rewritten by RDKit.
    """
    m = Chem.Mol(mol)

    try:
        Chem.RemoveStereochemistry(m)
    except Exception:
        pass

    try:
        for atom in m.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    except Exception:
        pass

    try:
        for bond in m.GetBonds():
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            bond.SetBondDir(Chem.BondDir.NONE)
    except Exception:
        pass

    return m


def safe_rdkit_write_sdf(
    mol: Chem.Mol,
    path: Path,
    kekulize: bool = False,
) -> Tuple[bool, str]:
    """
    Safely write a molecule with RDKit.

    First try normal writing. If RDKit hits a stereo writer invariant, retry
    with stereo annotations removed. This protects parent input SDF writing.
    """
    last_error = ""

    attempts = [
        ("normal", Chem.Mol(mol)),
        ("stereo_removed", remove_stereochemistry_for_safe_write(mol)),
    ]

    for mode, candidate in attempts:
        writer = None

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = Chem.SDWriter(str(path))
            writer.SetKekulize(kekulize)
            writer.write(candidate)
            writer.close()
            writer = None
            return True, mode

        except Exception as e:
            last_error = f"{mode}: {type(e).__name__}: {e}"

            try:
                if writer is not None:
                    writer.close()
            except Exception:
                pass

            try:
                if path.exists():
                    path.unlink()
            except Exception:
                pass

    return False, last_error


def parse_sdf_properties_from_text(record_text: str) -> Dict[str, str]:
    """
    Parse SDF property blocks from a raw SDF record.

    This avoids RDKit and is intentionally permissive.
    """
    lines = record_text.splitlines()
    props: Dict[str, str] = {}
    i = 0

    while i < len(lines):
        line = lines[i]

        if line.lstrip().startswith(">"):
            m = re.search(r"<([^>]+)>", line)
            if m:
                prop_name = m.group(1).strip()
                i += 1

                values = []
                while i < len(lines):
                    current = lines[i]

                    if current.strip() == "$$$$":
                        break

                    if current.strip() == "":
                        break

                    values.append(current)
                    i += 1

                props[prop_name] = "\n".join(values).strip()
                continue

        i += 1

    return props


def get_sdf_text_prop(props: Dict[str, str], key: str, default: str = "") -> str:
    key_lower = key.lower()

    for prop_key, value in props.items():
        if prop_key.lower() == key_lower:
            return clean_str(value)

    return default


def iter_sdf_records_text(path: Path):
    """
    Yield raw SDF records from a plain SDF file as text.

    LigPrep writes plain SDF here because the command uses -osd.
    """
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        buf: List[str] = []

        for line in fh:
            buf.append(line)

            if line.strip() == "$$$$":
                record = "".join(buf)
                buf = []

                if record.strip():
                    yield record

        if buf:
            record = "".join(buf)
            if record.strip():
                if "$$$$" not in record:
                    record = record.rstrip() + "\n$$$$\n"
                yield record


def sdf_safe_value(value) -> str:
    text = clean_str(value)
    text = text.replace("\r", " ")
    if text == "":
        return ""
    return text


def make_sdf_property_block(key: str, value) -> List[str]:
    value_text = sdf_safe_value(value)
    lines = [f">  <{key}>"]

    if value_text:
        lines.extend(value_text.splitlines())
    else:
        lines.append("")

    lines.append("")
    return lines


def rewrite_sdf_record_title_and_append_props(
    record_text: str,
    title: str,
    properties: Dict[str, str],
) -> str:
    """
    Preserve LigPrep's original SDF mol block and properties, but replace the
    title line and append workflow metadata properties before $$$$.
    """
    lines = record_text.splitlines()

    if not lines:
        lines = [title]
    else:
        lines[0] = title

    delimiter_idx = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == "$$$$":
            delimiter_idx = i
            break

    if delimiter_idx is None:
        body = lines
    else:
        body = lines[:delimiter_idx]

    while body and body[-1].strip() == "":
        body.pop()

    out_lines = list(body)

    for key, value in properties.items():
        out_lines.extend(make_sdf_property_block(key, value))

    out_lines.append("$$$$")

    return "\n".join(out_lines) + "\n"


def write_raw_ligprep_variant_sdf(
    record_text: str,
    variant_file: Path,
    variant_name: str,
    metadata: Dict[str, str],
) -> None:
    variant_file.parent.mkdir(parents=True, exist_ok=True)

    tmp = variant_file.with_name(variant_file.name + ".tmp")
    text = rewrite_sdf_record_title_and_append_props(
        record_text=record_text,
        title=variant_name,
        properties=metadata,
    )

    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, variant_file)


def build_parent_tasks_from_sdf(
    input_sdf: Path,
    temp_inputs_dir: Path,
) -> List[ParentTask]:
    temp_inputs_dir.mkdir(parents=True, exist_ok=True)

    supplier = Chem.SDMolSupplier(str(input_sdf), sanitize=False, removeHs=False)

    tasks: List[ParentTask] = []

    for record_idx, mol in enumerate(supplier, start=1):
        if mol is None:
            continue

        parent_index = safe_int(get_prop(mol, "PARENT_INDEX", ""), record_idx)
        parent_name = str(parent_index)

        parent_source_name = get_best_sdf_name(mol, record_idx)
        parent_smiles_noh = compute_smiles_noh(mol)
        gen_unique_id = get_prop(mol, "GEN_UNIQUE_ID", parent_name)
        molecule_index = get_prop(mol, "MOLECULE_INDEX", "")
        molecule_name = get_prop(mol, "MOLECULE_NAME", "")

        mol_out = Chem.Mol(mol)

        mol_out.SetProp("_Name", parent_name)
        mol_out.SetProp("MOL_NAME", parent_name)

        mol_out.SetProp("PARENT_INDEX", str(parent_index))
        mol_out.SetProp("PARENT_NAME", parent_name)
        mol_out.SetProp("PARENT_SOURCE_NAME", parent_source_name)
        mol_out.SetProp("PARENT_SMILES_NOH", parent_smiles_noh)
        mol_out.SetProp("GEN_UNIQUE_ID", gen_unique_id)

        if parent_smiles_noh:
            mol_out.SetProp("GEN_SMILES_NOH", parent_smiles_noh)
        if molecule_index:
            mol_out.SetProp("MOLECULE_INDEX", molecule_index)
        if molecule_name:
            mol_out.SetProp("MOLECULE_NAME", molecule_name)

        input_path = temp_inputs_dir / f"{parent_name}.sdf"

        ok, write_mode_or_error = safe_rdkit_write_sdf(
            mol=mol_out,
            path=input_path,
            kekulize=False,
        )

        if not ok:
            print(
                f"[WARN] skipped parent {parent_name}: could not write LigPrep input SDF: {write_mode_or_error}",
                file=sys.stderr,
            )
            continue

        tasks.append(
            ParentTask(
                parent_index=parent_index,
                parent_name=parent_name,
                parent_source_name=parent_source_name,
                parent_smiles_noh=parent_smiles_noh,
                gen_unique_id=gen_unique_id,
                molecule_index=molecule_index,
                molecule_name=molecule_name,
                input_sdf=str(input_path),
            )
        )

    tasks.sort(key=lambda t: t.parent_index)
    return tasks


def build_ligprep_cmd(
    ligprep_bin: Path,
    input_sdf: Path,
    output_sdf: Path,
    params: LigPrepParams,
    extra_args: Sequence[str],
) -> List[str]:
    cmd = [
        str(ligprep_bin),
        "-isd",
        str(input_sdf),
        "-osd",
        str(output_sdf),
        "-ph",
        str(params.pH),
        "-pht",
        str(params.pHt),
        "-bff",
        str(params.bff),
        "-s",
        str(params.max_stereo),
        "-epik",
    ]

    if extra_args:
        cmd.extend(extra_args)

    cmd.append("-WAIT")

    if not params.queue_for_license:
        cmd.append("-NOJOBID")

    return cmd


def worker_init(
    ligprep_bin: str,
    raw_prepared_dir: str,
    shared_files_dir: str,
    params_dict: dict,
    extra_args: List[str],
    num_cpu_threads: int,
):
    global _G_LIGPREP_BIN, _G_RAW_PREPARED_DIR
    global _G_SHARED_FILES_DIR, _G_PARAMS, _G_EXTRA_ARGS
    global _G_NUM_CPU_THREADS

    _G_LIGPREP_BIN = ligprep_bin
    _G_RAW_PREPARED_DIR = raw_prepared_dir
    _G_SHARED_FILES_DIR = shared_files_dir
    _G_PARAMS = params_dict
    _G_EXTRA_ARGS = extra_args
    _G_NUM_CPU_THREADS = max(1, int(num_cpu_threads))

    configure_cpu_threads(_G_NUM_CPU_THREADS)


def split_variants_for_parent(
    raw_prepared_sdf: Path,
    parent_index: int,
    parent_name: str,
    parent_source_name: str,
    parent_smiles_noh: str,
    gen_unique_id: str,
    molecule_index: str,
    molecule_name: str,
    shared_files_dir: Path,
) -> List[dict]:
    """
    Split LigPrep's raw parent output SDF into one file per variant.

    This intentionally avoids Chem.SDWriter for LigPrep variants. LigPrep
    already wrote the SDF records, and rewriting them with RDKit can crash
    on rare stereo annotations.
    """
    shared_files_dir.mkdir(parents=True, exist_ok=True)

    for old in shared_files_dir.glob(f"{parent_name}-*_prepared.sdf"):
        try:
            old.unlink()
        except Exception:
            pass

    rows: List[dict] = []
    variant_index = 0

    for record_text in iter_sdf_records_text(raw_prepared_sdf):
        if not record_text.strip():
            continue

        variant_index += 1
        variant_name = f"{parent_name}-{variant_index}"
        variant_file = shared_files_dir / f"{variant_name}_prepared.sdf"

        props = parse_sdf_properties_from_text(record_text)
        ligprep_variant_label = get_sdf_text_prop(props, "s_lp_Variant", "")

        metadata = {
            "MOL_NAME": variant_name,
            "PARENT_INDEX": str(parent_index),
            "PARENT_NAME": parent_name,
            "PARENT_SOURCE_NAME": parent_source_name,
            "PARENT_SMILES_NOH": parent_smiles_noh,
            "GEN_UNIQUE_ID": gen_unique_id,
            "VARIANT_INDEX": str(variant_index),
            "VARIANT_NAME": variant_name,
            "PREPARED_NAME": variant_name,
            "VARIANT_FILE": str(variant_file),
        }

        if parent_smiles_noh:
            metadata["GEN_SMILES_NOH"] = parent_smiles_noh
        if molecule_index:
            metadata["MOLECULE_INDEX"] = molecule_index
        if molecule_name:
            metadata["MOLECULE_NAME"] = molecule_name
        if ligprep_variant_label:
            metadata["LIGPREP_VARIANT_LABEL"] = ligprep_variant_label

        try:
            write_raw_ligprep_variant_sdf(
                record_text=record_text,
                variant_file=variant_file,
                variant_name=variant_name,
                metadata=metadata,
            )
        except Exception as e:
            try:
                if variant_file.exists():
                    variant_file.unlink()
            except Exception:
                pass

            print(
                f"[WARN] parent {parent_name} variant {variant_name}: could not write split SDF: {type(e).__name__}: {e}",
                file=sys.stderr,
            )
            continue

        rows.append(
            {
                "parent_index": str(parent_index),
                "parent_name": parent_name,
                "parent_smiles_noh": parent_smiles_noh,
                "parent_source_name": parent_source_name,
                "gen_unique_id": gen_unique_id,
                "molecule_index": molecule_index,
                "molecule_name": molecule_name,
                "variant_index": str(variant_index),
                "variant_name": variant_name,
                "prepared_name": variant_name,
                "ligprep_variant_label": ligprep_variant_label,
                "variant_file": str(variant_file),
            }
        )

    return rows


def worker_run_parent(task_dict: dict) -> dict:
    t0 = time.time()

    parent_index = safe_int(task_dict.get("parent_index", 0), 0)
    parent_name = clean_str(task_dict.get("parent_name", str(parent_index)))
    parent_source_name = clean_str(task_dict.get("parent_source_name", ""))
    parent_smiles_noh = clean_str(task_dict.get("parent_smiles_noh", ""))
    gen_unique_id = clean_str(task_dict.get("gen_unique_id", ""))
    molecule_index = clean_str(task_dict.get("molecule_index", ""))
    molecule_name = clean_str(task_dict.get("molecule_name", ""))

    stdout_tail = ""
    stderr_tail = ""

    try:
        configure_cpu_threads(_G_NUM_CPU_THREADS)

        input_sdf = Path(task_dict["input_sdf"])

        ligprep_bin = Path(_G_LIGPREP_BIN)
        raw_prepared_dir = Path(_G_RAW_PREPARED_DIR)
        shared_files_dir = Path(_G_SHARED_FILES_DIR)
        params = LigPrepParams(**_G_PARAMS)
        extra_args = list(_G_EXTRA_ARGS or [])

        raw_prepared_dir.mkdir(parents=True, exist_ok=True)
        shared_files_dir.mkdir(parents=True, exist_ok=True)

        raw_prepared_sdf = raw_prepared_dir / f"{parent_name}_prepared.sdf"

        if raw_prepared_sdf.exists():
            try:
                raw_prepared_sdf.unlink()
            except Exception:
                pass

        cmd = build_ligprep_cmd(
            ligprep_bin=ligprep_bin,
            input_sdf=input_sdf,
            output_sdf=raw_prepared_sdf,
            params=params,
            extra_args=extra_args,
        )

        attempts = 0

        while True:
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=(None if params.queue_for_license else params.timeout),
                    cwd=str(raw_prepared_dir),
                    env=os.environ.copy(),
                )
                out, err = proc.stdout or "", proc.stderr or ""
            except subprocess.TimeoutExpired:
                out, err = "", f"Timed out after {params.timeout}s"

            stdout_tail = out[-4000:] if out else ""
            stderr_tail = err[-4000:] if err else ""

            if raw_prepared_sdf.exists() and raw_prepared_sdf.stat().st_size > 0:
                try:
                    variant_rows = split_variants_for_parent(
                        raw_prepared_sdf=raw_prepared_sdf,
                        parent_index=parent_index,
                        parent_name=parent_name,
                        parent_source_name=parent_source_name,
                        parent_smiles_noh=parent_smiles_noh,
                        gen_unique_id=gen_unique_id,
                        molecule_index=molecule_index,
                        molecule_name=molecule_name,
                        shared_files_dir=shared_files_dir,
                    )
                except Exception as e:
                    return {
                        "parent_index": parent_index,
                        "parent_name": parent_name,
                        "parent_source_name": parent_source_name,
                        "status": "split_error",
                        "message": f"{type(e).__name__}: {e}",
                        "seconds": time.time() - t0,
                        "n_variants": 0,
                        "variant_rows": [],
                        "stdout_tail": stdout_tail,
                        "stderr_tail": stderr_tail,
                    }

                if variant_rows:
                    return {
                        "parent_index": parent_index,
                        "parent_name": parent_name,
                        "parent_source_name": parent_source_name,
                        "status": "ok",
                        "message": "",
                        "seconds": time.time() - t0,
                        "n_variants": len(variant_rows),
                        "variant_rows": variant_rows,
                        "stdout_tail": stdout_tail,
                        "stderr_tail": stderr_tail,
                    }

                return {
                    "parent_index": parent_index,
                    "parent_name": parent_name,
                    "parent_source_name": parent_source_name,
                    "status": "no_variants",
                    "message": "LigPrep wrote an output SDF, but no variants were split successfully.",
                    "seconds": time.time() - t0,
                    "n_variants": 0,
                    "variant_rows": [],
                    "stdout_tail": stdout_tail,
                    "stderr_tail": stderr_tail,
                }

            if is_license_error(out, err):
                if not params.queue_for_license and attempts < params.max_retries:
                    sleep_s = params.backoff_s * (2 ** attempts)
                    time.sleep(sleep_s)
                    attempts += 1
                    continue

                return {
                    "parent_index": parent_index,
                    "parent_name": parent_name,
                    "parent_source_name": parent_source_name,
                    "status": "license_error",
                    "message": "license_error",
                    "seconds": time.time() - t0,
                    "n_variants": 0,
                    "variant_rows": [],
                    "stdout_tail": stdout_tail,
                    "stderr_tail": stderr_tail,
                }

            return {
                "parent_index": parent_index,
                "parent_name": parent_name,
                "parent_source_name": parent_source_name,
                "status": "no_output",
                "message": "LigPrep did not produce an output SDF.",
                "seconds": time.time() - t0,
                "n_variants": 0,
                "variant_rows": [],
                "stdout_tail": stdout_tail,
                "stderr_tail": stderr_tail,
            }

    except Exception as e:
        return {
            "parent_index": parent_index,
            "parent_name": parent_name,
            "parent_source_name": parent_source_name,
            "status": "worker_exception",
            "message": f"{type(e).__name__}: {e}",
            "seconds": time.time() - t0,
            "n_variants": 0,
            "variant_rows": [],
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }


def make_parent_lookup_from_summary(summary_rows: List[dict]) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}

    for row in summary_rows:
        parent_index = clean_str(row.get("parent_index", ""))
        if not parent_index:
            continue

        accepted = (
            truthy(row.get("accepted_for_ligprep", ""))
            or clean_str(row.get("candidate_status", "")) == "accepted"
        )

        if not accepted:
            continue

        if parent_index not in lookup:
            lookup[parent_index] = dict(row)

    return lookup


def make_parent_lookup_from_tasks(tasks: List[ParentTask]) -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}

    for task in tasks:
        parent_index = str(task.parent_index)
        lookup[parent_index] = {
            "workflow_row_level": "parent",
            "parent_index": parent_index,
            "parent_name": task.parent_name,
            "parent_smiles_noh": task.parent_smiles_noh,
            "smiles_noh": task.parent_smiles_noh,
            "molecule_index": task.molecule_index,
            "molecule_name": task.molecule_name,
            "validity": "true",
            "accepted_for_ligprep": "true",
            "candidate_status": "accepted",
            "invalid_reason": "",
            "duplicate_of_parent_index": "",
            "source_name": task.parent_source_name,
            "parent_source_name": task.parent_source_name,
            "gen_unique_id": task.gen_unique_id,
        }

    return lookup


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
    backup = out_dir / "summary_before_ligprep.csv"

    if summary_csv.exists():
        shutil.copy2(summary_csv, backup)

    return backup


def update_summary_with_ligprep_variants(
    summary_csv: Path,
    out_dir: Path,
    tasks: List[ParentTask],
    variant_rows: List[dict],
    parent_status_rows: List[dict],
    keep_failed_parents: bool,
) -> tuple[int, Path]:
    """
    Expand the master summary from parent-level rows to variant-level rows.

    Default behavior:
        only successful variant rows are written.

    Optional behavior:
        failed parents can be retained with blank variant fields by using
        --keep_failed_parents_in_summary.
    """
    old_summary_rows = read_csv_rows(summary_csv)
    backup_path = backup_summary(summary_csv, out_dir)

    parent_lookup = make_parent_lookup_from_summary(old_summary_rows)
    if not parent_lookup:
        parent_lookup = make_parent_lookup_from_tasks(tasks)

    status_lookup = {
        clean_str(row.get("parent_index", "")): row
        for row in parent_status_rows
        if clean_str(row.get("parent_index", ""))
    }

    new_rows: List[dict] = []

    for variant in sorted(
        variant_rows,
        key=lambda r: (safe_int(r["parent_index"]), safe_int(r["variant_index"])),
    ):
        parent_index = clean_str(variant.get("parent_index", ""))
        parent_row = dict(parent_lookup.get(parent_index, {}))

        if not parent_row:
            parent_row = {
                "parent_index": parent_index,
                "parent_name": clean_str(variant.get("parent_name", parent_index)),
                "parent_smiles_noh": clean_str(variant.get("parent_smiles_noh", "")),
                "smiles_noh": clean_str(variant.get("parent_smiles_noh", "")),
                "validity": "true",
                "accepted_for_ligprep": "true",
                "candidate_status": "accepted",
            }

        row = dict(parent_row)

        row.update(
            {
                "workflow_row_level": "variant",
                "parent_index": clean_str(variant.get("parent_index", row.get("parent_index", ""))),
                "parent_name": clean_str(variant.get("parent_name", row.get("parent_name", ""))),
                "parent_smiles_noh": clean_str(
                    variant.get(
                        "parent_smiles_noh",
                        row.get("parent_smiles_noh", row.get("smiles_noh", "")),
                    )
                ),
                "smiles_noh": clean_str(
                    row.get(
                        "smiles_noh",
                        variant.get("parent_smiles_noh", ""),
                    )
                ),
                "parent_source_name": clean_str(
                    variant.get(
                        "parent_source_name",
                        row.get("parent_source_name", row.get("source_name", "")),
                    )
                ),
                "gen_unique_id": clean_str(
                    variant.get("gen_unique_id", row.get("gen_unique_id", ""))
                ),
                "molecule_index": clean_str(
                    variant.get("molecule_index", row.get("molecule_index", ""))
                ),
                "molecule_name": clean_str(
                    variant.get("molecule_name", row.get("molecule_name", ""))
                ),
                "variant_index": clean_str(variant.get("variant_index", "")),
                "variant_name": clean_str(variant.get("variant_name", "")),
                "prepared_name": clean_str(
                    variant.get("prepared_name", variant.get("variant_name", ""))
                ),
                "variant_file": clean_str(variant.get("variant_file", "")),
                "ligprep_variant_label": clean_str(variant.get("ligprep_variant_label", "")),
                "ligprep_status": "ok",
                "ligprep_message": "",
            }
        )

        new_rows.append(row)

    if keep_failed_parents:
        parents_with_variants = {clean_str(r.get("parent_index", "")) for r in variant_rows}

        for parent_index, parent_row in sorted(
            parent_lookup.items(),
            key=lambda item: safe_int(item[0]),
        ):
            if parent_index in parents_with_variants:
                continue

            status_row = status_lookup.get(parent_index, {})
            status = clean_str(status_row.get("status", "not_processed"))
            message = clean_str(status_row.get("message", ""))

            row = dict(parent_row)
            row.update(
                {
                    "workflow_row_level": "variant",
                    "variant_index": "",
                    "variant_name": "",
                    "prepared_name": "",
                    "variant_file": "",
                    "ligprep_variant_label": "",
                    "ligprep_status": status,
                    "ligprep_message": message,
                }
            )
            new_rows.append(row)

    fieldnames = build_summary_fieldnames(new_rows)
    atomic_write_csv(summary_csv, new_rows, fieldnames)

    return len(new_rows), backup_path


def cleanup_optional_dir(path: Path, keep: bool) -> None:
    if keep:
        return

    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run LigPrep for generated DiffSBDD candidates, write variant SDFs "
            "to a shared files folder, and expand the master summary to variant rows."
        )
    )

    ap.add_argument(
        "--input_sdf",
        required=True,
        type=Path,
        help="Input candidates.sdf from sampling.py.",
    )
    ap.add_argument(
        "-o",
        "--out_dir",
        required=True,
        type=Path,
        help="LigPrep output directory.",
    )
    ap.add_argument(
        "--shared_files_dir",
        required=True,
        type=Path,
        help="Shared folder for prepared variants, docked poses, and dense IFP files.",
    )
    ap.add_argument(
        "--summary_csv",
        required=True,
        type=Path,
        help="Master summary CSV created by sampling.py. This file is expanded to variant rows.",
    )

    ap.add_argument("--pH", type=float, default=7.0)
    ap.add_argument("--pHt", type=float, default=1.0)
    ap.add_argument("--bff", type=int, default=16)
    ap.add_argument("--max_stereo", type=int, default=8)

    queue_grp = ap.add_mutually_exclusive_group()
    queue_grp.add_argument("--queue", dest="queue", action="store_true")
    queue_grp.add_argument("--no_queue", dest="queue", action="store_false")
    ap.set_defaults(queue=True)

    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max_retries", type=int, default=0)
    ap.add_argument("--backoff_s", type=float, default=30.0)

    ap.add_argument(
        "--n_workers",
        type=int,
        default=20,
        help="Number of parent molecules to process in parallel.",
    )
    ap.add_argument(
        "--num_cpu_threads",
        type=int,
        default=EARLY_NUM_CPU_THREADS,
        help=(
            "CPU thread limit per worker process and inherited LigPrep subprocess environment. "
            "Default is 1."
        ),
    )
    ap.add_argument("--chunksize", type=int, default=1)

    ap.add_argument(
        "--extra_ligprep_args",
        default="",
        help=(
            "Extra raw LigPrep CLI args to append, for example '-nt'. "
            "Use local ligprep -h to verify support."
        ),
    )

    ap.add_argument(
        "--keep_failed_parents_in_summary",
        action="store_true",
        help=(
            "Keep failed LigPrep parents in the master summary with blank variant fields. "
            "Default behavior keeps only successful variant rows."
        ),
    )
    ap.add_argument(
        "--keep_temp_inputs",
        action="store_true",
        help="Keep temporary one-parent input SDF files.",
    )
    ap.add_argument(
        "--keep_raw_prepared",
        action="store_true",
        help="Keep raw LigPrep parent output SDF files before variant splitting.",
    )
    ap.add_argument("--verbose", action="store_true")

    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    configure_cpu_threads(args.num_cpu_threads)

    input_sdf = args.input_sdf.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    shared_files_dir = args.shared_files_dir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve()

    if not input_sdf.exists():
        print(f"Input SDF not found: {input_sdf}", file=sys.stderr)
        return 2

    if not summary_csv.exists():
        print(f"Summary CSV not found: {summary_csv}", file=sys.stderr)
        return 2

    if args.n_workers < 1:
        print("--n_workers must be at least 1.", file=sys.stderr)
        return 2

    if args.num_cpu_threads < 1:
        print("--num_cpu_threads must be at least 1.", file=sys.stderr)
        return 2

    if args.chunksize < 1:
        print("--chunksize must be at least 1.", file=sys.stderr)
        return 2

    schrodinger = os.environ.get("SCHRODINGER")
    if not schrodinger:
        print("SCHRODINGER environment variable is not set.", file=sys.stderr)
        return 2

    ligprep_bin = Path(schrodinger) / "ligprep"
    if not ligprep_bin.exists():
        print(f"LigPrep binary not found at: {ligprep_bin}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    shared_files_dir.mkdir(parents=True, exist_ok=True)

    temp_root = out_dir / "_ligprep_tmp"
    temp_inputs_dir = temp_root / "temp_inputs"
    raw_prepared_dir = temp_root / "raw_prepared"

    temp_inputs_dir.mkdir(parents=True, exist_ok=True)
    raw_prepared_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(out_dir, verbose=args.verbose)

    params = LigPrepParams(
        pH=args.pH,
        pHt=args.pHt,
        bff=args.bff,
        max_stereo=args.max_stereo,
        queue_for_license=args.queue,
        timeout=args.timeout,
        max_retries=args.max_retries,
        backoff_s=args.backoff_s,
    )

    logger.info("Input SDF: %s", input_sdf)
    logger.info("Summary CSV: %s", summary_csv)
    logger.info("Output dir: %s", out_dir)
    logger.info("Shared files dir: %s", shared_files_dir)
    logger.info("LigPrep workers: %d", args.n_workers)
    logger.info("CPU thread limit per worker: %d", args.num_cpu_threads)
    logger.info(
        "Approximate maximum CPU pressure if LigPrep uses threads: %d",
        args.n_workers * args.num_cpu_threads,
    )

    tasks = build_parent_tasks_from_sdf(input_sdf, temp_inputs_dir)
    if not tasks:
        logger.error("No readable molecules found in the input SDF.")
        return 1

    total_parents = len(tasks)

    logger.info("Prepared %d parent input file(s)", total_parents)
    logger.info("Running LigPrep with %d worker(s)", args.n_workers)

    parent_rows = [
        {
            "parent_index": str(t.parent_index),
            "parent_name": t.parent_name,
            "parent_source_name": t.parent_source_name,
            "parent_smiles_noh": t.parent_smiles_noh,
            "gen_unique_id": t.gen_unique_id,
            "molecule_index": t.molecule_index,
            "molecule_name": t.molecule_name,
            "input_sdf": t.input_sdf,
        }
        for t in tasks
    ]

    parent_manifest_csv = out_dir / "parent_manifest.csv"
    atomic_write_csv(
        parent_manifest_csv,
        parent_rows,
        fieldnames=PARENT_MANIFEST_FIELDS,
    )

    extra_args = (
        shlex.split(args.extra_ligprep_args)
        if args.extra_ligprep_args.strip()
        else []
    )

    start_time = time.time()
    progress_json = out_dir / "progress.json"

    processed = 0
    succeeded = 0
    total_variants = 0
    license_failures: List[str] = []
    other_failures: List[str] = []

    variant_rows: List[dict] = []
    parent_status_rows: List[dict] = []

    ctx = mp.get_context("spawn")

    with ctx.Pool(
        processes=args.n_workers,
        initializer=worker_init,
        initargs=(
            str(ligprep_bin),
            str(raw_prepared_dir),
            str(shared_files_dir),
            asdict(params),
            extra_args,
            args.num_cpu_threads,
        ),
    ) as pool:
        task_dicts = [asdict(t) for t in tasks]

        for result in pool.imap_unordered(
            worker_run_parent,
            task_dicts,
            chunksize=args.chunksize,
        ):
            processed += 1

            status = result["status"]

            if status == "ok":
                succeeded += 1
                total_variants += result["n_variants"]
                variant_rows.extend(result["variant_rows"])
            elif status == "license_error":
                license_failures.append(result["parent_name"])
            else:
                other_failures.append(result["parent_name"])

            parent_status_rows.append(
                {
                    "parent_index": str(result["parent_index"]),
                    "parent_name": result["parent_name"],
                    "parent_source_name": result["parent_source_name"],
                    "status": status,
                    "seconds": f"{result['seconds']:.3f}",
                    "n_variants": str(result["n_variants"]),
                    "message": result["message"],
                }
            )

            log_progress(
                logger=logger,
                processed=processed,
                total=total_parents,
                start_time=start_time,
                succeeded=succeeded,
                license_failures=len(license_failures),
                other_failures=len(other_failures),
                total_variants=total_variants,
            )

            if result["stdout_tail"]:
                logger.debug(
                    "[parent %s] stdout tail:\n%s",
                    result["parent_name"],
                    result["stdout_tail"],
                )

            if result["stderr_tail"]:
                logger.debug(
                    "[parent %s] stderr tail:\n%s",
                    result["parent_name"],
                    result["stderr_tail"],
                )

            write_progress_json(
                out_path=progress_json,
                total=total_parents,
                processed=processed,
                succeeded=succeeded,
                license_failures=license_failures,
                other_failures=other_failures,
                total_variants=total_variants,
                start_time=start_time,
            )

    parent_run_summary_csv = out_dir / "parent_run_summary.csv"
    atomic_write_csv(
        parent_run_summary_csv,
        sorted(parent_status_rows, key=lambda r: safe_int(r["parent_index"])),
        fieldnames=PARENT_RUN_SUMMARY_FIELDS,
    )

    prepared_variant_manifest_csv = out_dir / "prepared_variant_manifest.csv"
    atomic_write_csv(
        prepared_variant_manifest_csv,
        sorted(
            variant_rows,
            key=lambda r: (safe_int(r["parent_index"]), safe_int(r["variant_index"])),
        ),
        fieldnames=VARIANT_MANIFEST_FIELDS,
    )

    summary_rows_written, summary_backup = update_summary_with_ligprep_variants(
        summary_csv=summary_csv,
        out_dir=out_dir,
        tasks=tasks,
        variant_rows=variant_rows,
        parent_status_rows=parent_status_rows,
        keep_failed_parents=args.keep_failed_parents_in_summary,
    )

    elapsed = time.time() - start_time

    summary = {
        "input_sdf": str(input_sdf),
        "summary_csv": str(summary_csv),
        "summary_backup_before_ligprep": str(summary_backup),
        "summary_rows_written": summary_rows_written,
        "out_dir": str(out_dir),
        "shared_files_dir": str(shared_files_dir),
        "total_parents": total_parents,
        "processed_parents": processed,
        "succeeded": succeeded,
        "license_failures": license_failures,
        "other_failures": other_failures,
        "n_workers": args.n_workers,
        "num_cpu_threads": args.num_cpu_threads,
        "chunksize": args.chunksize,
        "extra_ligprep_args": args.extra_ligprep_args,
        "elapsed_seconds": elapsed,
        "total_variants_written": total_variants,
        "parent_manifest_csv": str(parent_manifest_csv),
        "prepared_variant_manifest_csv": str(prepared_variant_manifest_csv),
        "parent_run_summary_csv": str(parent_run_summary_csv),
        "progress_json": str(progress_json),
        "keep_failed_parents_in_summary": args.keep_failed_parents_in_summary,
        "keep_temp_inputs": args.keep_temp_inputs,
        "keep_raw_prepared": args.keep_raw_prepared,
        "temp_inputs_dir": str(temp_inputs_dir),
        "raw_prepared_dir": str(raw_prepared_dir),
        "variant_splitting_method": "raw_ligprep_sdf_text_split_no_rdkit_writer",
        "parent_input_writer": "rdkit_safe_writer_with_stereo_removed_fallback",
    }

    summary_json = out_dir / "ligprep_summary.json"
    atomic_write_json(summary_json, summary)

    cleanup_optional_dir(temp_inputs_dir, keep=args.keep_temp_inputs)
    cleanup_optional_dir(raw_prepared_dir, keep=args.keep_raw_prepared)

    if not args.keep_temp_inputs and not args.keep_raw_prepared:
        try:
            temp_root.rmdir()
        except Exception:
            pass

    logger.info("Done.")
    logger.info("Total elapsed time: %s", format_seconds(elapsed))
    logger.info("Prepared variants written to: %s", shared_files_dir)
    logger.info("Prepared variant manifest: %s", prepared_variant_manifest_csv)
    logger.info("Parent run summary: %s", parent_run_summary_csv)
    logger.info("Updated master summary CSV: %s", summary_csv)
    logger.info("Summary backup before LigPrep: %s", summary_backup)
    logger.info("LigPrep summary JSON: %s", summary_json)

    return 0 if succeeded > 0 and total_variants > 0 else 1


if __name__ == "__main__":
    sys.exit(main())