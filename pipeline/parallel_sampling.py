"""
Parallel DiffSBDD sampling wrapper.

Purpose
-------
Run the existing single-GPU sampling.py independently on multiple GPUs, merge the
candidate SDFs, globally de-duplicate by canonical de-H isomeric SMILES, and then
optionally run one-GPU fill rounds until the requested final unique target is met.

This script is intentionally a wrapper around the existing sampling.py. It does
not modify DiffSBDD generation internals and downstream workflow stages still see
normal sampling outputs:

    candidates.sdf
    master_evaluation.csv
    generation_manifest.csv
    generation_batch_summary.csv
    generation_config.json

Recommended use
---------------
Keep your original single-GPU sampling tool as sampling.py and install this file
as parallel_sampling.py. Later, AL_scoring.py can be updated to call this wrapper
instead of sampling.py when multi-GPU sampling is requested.

Example
-------
python parallel_sampling.py \
  --sampling_script /path/to/sampling.py \
  --gpus 0,1 \
  --repo_dir /path/to/DiffSBDD_model \
  --checkpoint /path/to/checkpoint.ckpt \
  --pdbfile /path/to/receptor.pdb \
  --ref_ligand /path/to/ref.sdf \
  --outdir /path/to/round_001/01_sampling \
  --target_unique 20000 \
  --batch_n 50 \
  --max_batches 1000 \
  --initial_oversample_factor 1.20 \
  --fill_oversample_factor 1.25 \
  --num_cpu_threads 1 \
  --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


CPU_THREAD_ENV_VARS = [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]

SUMMARY_FIELDS = [
    "molecule_index",
    "molecule_name",
    "parent_index",
    "parent_name",
    "parent_smiles_noh",
    "smiles_noh",
    "validity",
    "accepted_for_ligprep",
    "candidate_status",
    "invalid_reason",
    "duplicate_of_parent_index",
    "ecfp4_tanimoto_to_ref",
    "batch_id",
    "batch_record_index",
    "source_name",
    "raw_batch_sdf",
]

MANIFEST_FIELDS = [
    "parent_index",
    "parent_name",
    "parent_smiles_noh",
    "smiles_noh",
    "ecfp4_tanimoto_to_ref",
    "molecule_index",
    "molecule_name",
    "batch_id",
    "batch_record_index",
    "source_name",
]

BATCH_SUMMARY_FIELDS = [
    "batch_id",
    "requested_n",
    "returned_by_model",
    "records_read_from_sdf",
    "valid_records",
    "invalid_records",
    "parse_fail",
    "addHs_fail",
    "sanitize_after_h_fail",
    "removeHs_fail",
    "duplicates_vs_cumulative",
    "new_unique_valid",
    "valid_not_accepted_target_reached",
    "cumulative_unique_valid",
    "seconds",
    "raw_batch_sdf",
]

RUN_FIELDS = [
    "run_id",
    "run_type",
    "gpu",
    "target_unique",
    "seed",
    "returncode",
    "accepted_partial_output",
    "outdir",
    "log_file",
    "candidates_sdf",
    "elapsed_seconds",
    "records_read_from_sdf",
    "valid_records",
    "invalid_records",
    "duplicates_vs_global",
    "new_unique_valid",
    "valid_not_accepted_target_reached",
    "cumulative_unique_valid_after_merge",
    "command_json",
]

DUPLICATE_FIELDS = [
    "molecule_index",
    "molecule_name",
    "smiles_noh",
    "duplicate_of_parent_index",
    "source_run_id",
    "source_gpu",
    "source_parent_index",
    "source_molecule_index",
    "source_batch_id",
    "source_name",
]

INVALID_FIELDS = [
    "molecule_index",
    "molecule_name",
    "invalid_reason",
    "source_run_id",
    "source_gpu",
    "source_record_index",
    "source_name",
]


def now_s() -> float:
    return time.time()


def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes}m{sec:02d}s"
    return f"{sec}s"


def bool_str(value: bool) -> str:
    return "true" if bool(value) else "false"


def clean_str(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_int(value, default: int = 0) -> int:
    try:
        text = str(value).strip()
        if text == "":
            return default
        return int(float(text))
    except Exception:
        return default


def atomic_write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def parse_gpu_list(value: str) -> List[str]:
    out: List[str] = []
    for raw in str(value).split(","):
        item = raw.strip()
        if item:
            out.append(item)
    if not out:
        raise ValueError("--gpus must contain at least one GPU id, for example 0 or 0,1")
    if len(set(out)) != len(out):
        raise ValueError(f"--gpus contains duplicate GPU ids: {value!r}")
    return out


def parse_int_list(value: Optional[str], expected_len: int, label: str) -> Optional[List[int]]:
    if value is None or str(value).strip() == "":
        return None
    out: List[int] = []
    for raw in str(value).split(","):
        raw = raw.strip()
        if raw:
            out.append(int(raw))
    if len(out) != expected_len:
        raise ValueError(
            f"{label} must contain exactly {expected_len} comma-separated integers; got {len(out)}"
        )
    if any(x <= 0 for x in out):
        raise ValueError(f"{label} values must all be positive: {value!r}")
    return out


def configure_child_env(gpu_id: str, num_cpu_threads: int) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    for name in CPU_THREAD_ENV_VARS:
        env[name] = str(max(1, int(num_cpu_threads)))
    return env


def import_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import rdmolops
    except Exception as exc:
        raise RuntimeError(
            "RDKit import failed. Run this wrapper in the same environment used by sampling.py."
        ) from exc
    return Chem, rdmolops


def get_prop(mol, key: str, default: str = "") -> str:
    try:
        if mol is not None and mol.HasProp(key):
            value = mol.GetProp(key).strip()
            if value:
                return value
    except Exception:
        pass
    return default


def get_best_source_name(mol, fallback: str) -> str:
    for key in (
        "GEN_SOURCE_NAME",
        "MOLECULE_NAME",
        "MOL_NAME",
        "_Name",
        "PARENT_NAME",
        "NAME",
        "TITLE",
    ):
        value = get_prop(mol, key, "")
        if value:
            return value
    return fallback


def format_optional_float_text(value: str) -> str:
    value = clean_str(value)
    if value == "":
        return ""
    try:
        return f"{float(value):.6f}"
    except Exception:
        return value


def validate_candidate_from_sdf_record(mol) -> Tuple[object, Optional[str], Optional[str]]:
    """
    Return sanitized H-added mol, canonical de-H SMILES, error.

    The single-GPU sampling.py already writes H-added accepted candidates. This
    function re-validates the record, uses de-H canonical SMILES for global
    de-duplication, and preserves/creates explicit hydrogens in the output SDF.
    """
    Chem, rdmolops = import_rdkit()

    if mol is None:
        return None, None, "parse_fail"

    try:
        m = Chem.Mol(mol)
        m.UpdatePropertyCache(strict=False)
        status = rdmolops.SanitizeMol(m, catchErrors=True)
        if int(status) != 0:
            # Try once with normal exception text for a better diagnostic.
            Chem.SanitizeMol(m)
    except Exception as exc:
        return None, None, f"sanitize_fail: {exc}"

    try:
        mol_noh = Chem.RemoveHs(Chem.Mol(m))
        Chem.SanitizeMol(mol_noh)
        smiles_noh = Chem.MolToSmiles(
            mol_noh,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception as exc:
        return None, None, f"removeHs_or_smiles_fail: {exc}"

    try:
        has_explicit_h = any(atom.GetAtomicNum() == 1 for atom in m.GetAtoms())
        if not has_explicit_h:
            m = Chem.AddHs(m, addCoords=(m.GetNumConformers() > 0))
            Chem.SanitizeMol(m)
    except Exception as exc:
        return None, None, f"addHs_or_resanitize_fail: {exc}"

    return m, smiles_noh, None


def annotate_final_candidate(
    mol,
    *,
    parent_index: int,
    molecule_index: int,
    molecule_name: str,
    batch_id: int,
    batch_record_index: int,
    smiles_noh: str,
    ecfp4_sim: str,
    source_name: str,
    source_run_id: str,
    source_gpu: str,
    source_parent_index: str,
    source_molecule_index: str,
    source_batch_id: str,
):
    Chem, _rdmolops = import_rdkit()
    out = Chem.Mol(mol)
    parent_name = str(parent_index)

    out.SetProp("_Name", parent_name)
    out.SetProp("MOL_NAME", parent_name)
    out.SetProp("PARENT_INDEX", parent_name)
    out.SetProp("PARENT_NAME", parent_name)
    out.SetProp("PARENT_SMILES_NOH", smiles_noh)

    out.SetProp("GEN_UNIQUE_ID", parent_name)
    out.SetProp("GEN_SMILES_NOH", smiles_noh)
    out.SetProp("GEN_BATCH_ID", str(batch_id))
    out.SetProp("GEN_BATCH_RECORD_INDEX", str(batch_record_index))
    out.SetProp("MOLECULE_INDEX", str(molecule_index))
    out.SetProp("MOLECULE_NAME", molecule_name)

    if source_name:
        out.SetProp("GEN_SOURCE_NAME", source_name)
    if ecfp4_sim:
        out.SetProp("ECFP4_TANIMOTO_TO_REF", format_optional_float_text(ecfp4_sim))

    out.SetProp("PARALLEL_SOURCE_RUN", source_run_id)
    out.SetProp("PARALLEL_SOURCE_GPU", source_gpu)
    out.SetProp("PARALLEL_SOURCE_PARENT_INDEX", source_parent_index)
    out.SetProp("PARALLEL_SOURCE_MOLECULE_INDEX", source_molecule_index)
    out.SetProp("PARALLEL_SOURCE_BATCH_ID", source_batch_id)

    return out


def atomic_write_sdf(path: Path, mols: Sequence[object]) -> None:
    Chem, _rdmolops = import_rdkit()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    writer = Chem.SDWriter(str(tmp))
    writer.SetKekulize(False)
    for mol in mols:
        if mol is not None:
            writer.write(mol)
    writer.close()
    os.replace(tmp, path)


@dataclass
class SamplingRun:
    run_id: str
    run_type: str
    gpu: str
    target_unique: int
    seed: Optional[int]
    outdir: Path
    log_file: Path
    command: List[str]
    returncode: Optional[int] = None
    elapsed_seconds: float = 0.0
    accepted_partial_output: bool = False
    records_read_from_sdf: int = 0
    valid_records: int = 0
    invalid_records: int = 0
    duplicates_vs_global: int = 0
    new_unique_valid: int = 0
    valid_not_accepted_target_reached: int = 0
    cumulative_unique_valid_after_merge: int = 0

    @property
    def candidates_sdf(self) -> Path:
        return self.outdir / "candidates.sdf"

    def to_row(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_type": self.run_type,
            "gpu": self.gpu,
            "target_unique": str(self.target_unique),
            "seed": "" if self.seed is None else str(self.seed),
            "returncode": "" if self.returncode is None else str(self.returncode),
            "accepted_partial_output": bool_str(self.accepted_partial_output),
            "outdir": str(self.outdir),
            "log_file": str(self.log_file),
            "candidates_sdf": str(self.candidates_sdf),
            "elapsed_seconds": f"{float(self.elapsed_seconds):.3f}",
            "records_read_from_sdf": str(self.records_read_from_sdf),
            "valid_records": str(self.valid_records),
            "invalid_records": str(self.invalid_records),
            "duplicates_vs_global": str(self.duplicates_vs_global),
            "new_unique_valid": str(self.new_unique_valid),
            "valid_not_accepted_target_reached": str(self.valid_not_accepted_target_reached),
            "cumulative_unique_valid_after_merge": str(self.cumulative_unique_valid_after_merge),
            "command_json": json.dumps(self.command),
        }


@dataclass
class MergeState:
    target_unique: int
    final_mols: List[object] = field(default_factory=list)
    summary_rows: List[dict] = field(default_factory=list)
    manifest_rows: List[dict] = field(default_factory=list)
    duplicate_rows: List[dict] = field(default_factory=list)
    invalid_rows: List[dict] = field(default_factory=list)
    seen_smiles: set = field(default_factory=set)
    smiles_to_parent: Dict[str, int] = field(default_factory=dict)
    molecule_index: int = 0
    merge_batch_id: int = 0

    @property
    def accepted_unique(self) -> int:
        return len(self.final_mols)


def build_sampling_command(
    args: argparse.Namespace,
    *,
    run_outdir: Path,
    run_target: int,
    seed: Optional[int],
    extra_sampling_args: Sequence[str],
) -> List[str]:
    sampling_script = args.sampling_script.expanduser().resolve()

    cmd: List[str] = [
        sys.executable,
        str(sampling_script),
        "--repo_dir",
        str(args.repo_dir.expanduser().resolve()),
        "--checkpoint",
        str(args.checkpoint.expanduser().resolve()),
        "--pdbfile",
        str(args.pdbfile.expanduser().resolve()),
        "--outdir",
        str(run_outdir),
        "--target_unique",
        str(int(run_target)),
        "--batch_n",
        str(int(args.batch_n)),
        "--max_batches",
        str(int(args.max_batches)),
        "--num_cpu_threads",
        str(int(args.num_cpu_threads)),
        "--overwrite",
    ]

    if args.ref_ligand is not None:
        cmd.extend(["--ref_ligand", str(args.ref_ligand)])
    else:
        cmd.append("--resi_list")
        cmd.extend([str(x) for x in args.resi_list])

    if args.sanitize_generation:
        cmd.append("--sanitize_generation")
    if args.relax_generation:
        cmd.append("--relax_generation")
    if args.all_frags:
        cmd.append("--all_frags")
    if args.keep_raw_batches:
        cmd.append("--keep_raw_batches")
    if args.num_nodes_lig is not None:
        cmd.extend(["--num_nodes_lig", str(args.num_nodes_lig)])
    if args.resamplings is not None:
        cmd.extend(["--resamplings", str(args.resamplings)])
    if args.jump_length is not None:
        cmd.extend(["--jump_length", str(args.jump_length)])
    if args.timesteps is not None:
        cmd.extend(["--timesteps", str(args.timesteps)])
    if args.ecfp4_ref_sdf is not None:
        cmd.extend(["--ecfp4_ref_sdf", str(args.ecfp4_ref_sdf.expanduser().resolve())])
    if args.ecfp4_nbits is not None:
        cmd.extend(["--ecfp4_nbits", str(args.ecfp4_nbits)])
    if args.no_ecfp4_similarity:
        cmd.append("--no_ecfp4_similarity")
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])

    cmd.extend(list(extra_sampling_args))
    return cmd


def launch_sampling_run(run: SamplingRun, num_cpu_threads: int) -> subprocess.Popen:
    run.outdir.mkdir(parents=True, exist_ok=True)
    run.log_file.parent.mkdir(parents=True, exist_ok=True)
    env = configure_child_env(run.gpu, num_cpu_threads)

    log_fh = run.log_file.open("w", encoding="utf-8")
    log_fh.write("Command:\n" + " ".join(run.command) + "\n\n")
    log_fh.write(f"CUDA_VISIBLE_DEVICES={run.gpu}\n\n")
    log_fh.flush()

    proc = subprocess.Popen(
        run.command,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(Path.cwd()),
    )
    # Keep the file handle attached to the process object so it can be closed later.
    proc._parallel_sampling_log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def wait_for_sampling_run(run: SamplingRun, proc: subprocess.Popen) -> None:
    start = now_s()
    rc = proc.wait()
    run.elapsed_seconds = now_s() - start
    run.returncode = int(rc)
    log_fh = getattr(proc, "_parallel_sampling_log_fh", None)
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass


def check_run_output(run: SamplingRun, accept_partial: bool) -> None:
    candidates_ok = run.candidates_sdf.is_file() and run.candidates_sdf.stat().st_size > 0
    if run.returncode == 0 and candidates_ok:
        return
    if run.returncode != 0 and accept_partial and candidates_ok:
        run.accepted_partial_output = True
        return
    raise RuntimeError(
        f"Sampling run {run.run_id} failed without usable candidates. "
        f"rc={run.returncode}; candidates={run.candidates_sdf}; log={run.log_file}"
    )


def merge_one_run(run: SamplingRun, state: MergeState) -> None:
    Chem, _rdmolops = import_rdkit()
    supplier = Chem.SDMolSupplier(str(run.candidates_sdf), sanitize=False, removeHs=False)

    local_records = 0
    local_valid = 0
    local_invalid = 0
    local_duplicates = 0
    local_new = 0
    local_valid_not_accepted = 0

    state.merge_batch_id += 1
    merge_batch_id = state.merge_batch_id

    try:
        for source_record_index, mol in enumerate(supplier, start=1):
            local_records += 1
            state.molecule_index += 1
            molecule_index = state.molecule_index
            molecule_name = f"GEN_RAW_{molecule_index:06d}"

            source_parent_index = get_prop(mol, "PARENT_INDEX", "")
            source_molecule_index = get_prop(mol, "MOLECULE_INDEX", "")
            source_batch_id = get_prop(mol, "GEN_BATCH_ID", "")
            source_batch_record_index = get_prop(mol, "GEN_BATCH_RECORD_INDEX", str(source_record_index))
            source_name = get_best_source_name(mol, f"{run.run_id}_record_{source_record_index}")
            ecfp4_sim = get_prop(mol, "ECFP4_TANIMOTO_TO_REF", "")

            mol_h, smiles_noh, err = validate_candidate_from_sdf_record(mol)

            base_row = {
                "molecule_index": str(molecule_index),
                "molecule_name": molecule_name,
                "parent_index": "",
                "parent_name": "",
                "parent_smiles_noh": "",
                "smiles_noh": smiles_noh or "",
                "validity": bool_str(False),
                "accepted_for_ligprep": bool_str(False),
                "candidate_status": "invalid",
                "invalid_reason": err or "",
                "duplicate_of_parent_index": "",
                "ecfp4_tanimoto_to_ref": format_optional_float_text(ecfp4_sim),
                "batch_id": str(merge_batch_id),
                "batch_record_index": str(source_record_index),
                "source_name": source_name,
                "raw_batch_sdf": str(run.candidates_sdf),
            }

            if mol_h is None or smiles_noh is None:
                local_invalid += 1
                state.summary_rows.append(base_row)
                state.invalid_rows.append(
                    {
                        "molecule_index": str(molecule_index),
                        "molecule_name": molecule_name,
                        "invalid_reason": err or "unknown_invalid_record",
                        "source_run_id": run.run_id,
                        "source_gpu": run.gpu,
                        "source_record_index": str(source_record_index),
                        "source_name": source_name,
                    }
                )
                continue

            local_valid += 1

            if smiles_noh in state.seen_smiles:
                local_duplicates += 1
                duplicate_parent = state.smiles_to_parent.get(smiles_noh, "")
                row = dict(base_row)
                row.update(
                    {
                        "smiles_noh": smiles_noh,
                        "validity": bool_str(True),
                        "accepted_for_ligprep": bool_str(False),
                        "candidate_status": "duplicate",
                        "invalid_reason": "",
                        "duplicate_of_parent_index": str(duplicate_parent),
                    }
                )
                state.summary_rows.append(row)
                state.duplicate_rows.append(
                    {
                        "molecule_index": str(molecule_index),
                        "molecule_name": molecule_name,
                        "smiles_noh": smiles_noh,
                        "duplicate_of_parent_index": str(duplicate_parent),
                        "source_run_id": run.run_id,
                        "source_gpu": run.gpu,
                        "source_parent_index": source_parent_index,
                        "source_molecule_index": source_molecule_index,
                        "source_batch_id": source_batch_id,
                        "source_name": source_name,
                    }
                )
                continue

            if state.accepted_unique >= state.target_unique:
                local_valid_not_accepted += 1
                row = dict(base_row)
                row.update(
                    {
                        "smiles_noh": smiles_noh,
                        "validity": bool_str(True),
                        "accepted_for_ligprep": bool_str(False),
                        "candidate_status": "valid_not_accepted_target_reached",
                        "invalid_reason": "",
                        "duplicate_of_parent_index": "",
                    }
                )
                state.summary_rows.append(row)
                continue

            parent_index = state.accepted_unique + 1
            parent_name = str(parent_index)

            final_mol = annotate_final_candidate(
                mol_h,
                parent_index=parent_index,
                molecule_index=molecule_index,
                molecule_name=molecule_name,
                batch_id=merge_batch_id,
                batch_record_index=safe_int(source_batch_record_index, source_record_index),
                smiles_noh=smiles_noh,
                ecfp4_sim=ecfp4_sim,
                source_name=source_name,
                source_run_id=run.run_id,
                source_gpu=run.gpu,
                source_parent_index=source_parent_index,
                source_molecule_index=source_molecule_index,
                source_batch_id=source_batch_id,
            )

            state.seen_smiles.add(smiles_noh)
            state.smiles_to_parent[smiles_noh] = parent_index
            state.final_mols.append(final_mol)
            local_new += 1

            row = dict(base_row)
            row.update(
                {
                    "parent_index": parent_name,
                    "parent_name": parent_name,
                    "parent_smiles_noh": smiles_noh,
                    "smiles_noh": smiles_noh,
                    "validity": bool_str(True),
                    "accepted_for_ligprep": bool_str(True),
                    "candidate_status": "accepted",
                    "invalid_reason": "",
                    "duplicate_of_parent_index": "",
                }
            )
            state.summary_rows.append(row)

            state.manifest_rows.append(
                {
                    "parent_index": parent_name,
                    "parent_name": parent_name,
                    "parent_smiles_noh": smiles_noh,
                    "smiles_noh": smiles_noh,
                    "ecfp4_tanimoto_to_ref": format_optional_float_text(ecfp4_sim),
                    "molecule_index": str(molecule_index),
                    "molecule_name": molecule_name,
                    "batch_id": str(merge_batch_id),
                    "batch_record_index": str(source_record_index),
                    "source_name": source_name,
                }
            )

    finally:
        supplier = None

    run.records_read_from_sdf = local_records
    run.valid_records = local_valid
    run.invalid_records = local_invalid
    run.duplicates_vs_global = local_duplicates
    run.new_unique_valid = local_new
    run.valid_not_accepted_target_reached = local_valid_not_accepted
    run.cumulative_unique_valid_after_merge = state.accepted_unique


def run_to_batch_summary_row(run: SamplingRun, batch_id: int) -> dict:
    return {
        "batch_id": str(batch_id),
        "requested_n": str(run.target_unique),
        "returned_by_model": "",
        "records_read_from_sdf": str(run.records_read_from_sdf),
        "valid_records": str(run.valid_records),
        "invalid_records": str(run.invalid_records),
        "parse_fail": "",
        "addHs_fail": "",
        "sanitize_after_h_fail": "",
        "removeHs_fail": "",
        "duplicates_vs_cumulative": str(run.duplicates_vs_global),
        "new_unique_valid": str(run.new_unique_valid),
        "valid_not_accepted_target_reached": str(run.valid_not_accepted_target_reached),
        "cumulative_unique_valid": str(run.cumulative_unique_valid_after_merge),
        "seconds": f"{float(run.elapsed_seconds):.2f}",
        "raw_batch_sdf": str(run.candidates_sdf),
    }


def write_outputs(
    args: argparse.Namespace,
    state: MergeState,
    runs: Sequence[SamplingRun],
    *,
    started_at: float,
    status: str,
) -> None:
    outdir = args.outdir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve() if args.summary_csv else outdir / "master_evaluation.csv"
    manifest_csv = args.manifest_csv.expanduser().resolve() if args.manifest_csv else outdir / "generation_manifest.csv"
    candidates_sdf = outdir / "candidates.sdf"
    batch_summary_csv = outdir / "generation_batch_summary.csv"
    config_json = outdir / "generation_config.json"
    wrapper_summary_json = outdir / "parallel_sampling_summary.json"
    runs_csv = outdir / "parallel_sampling_runs.csv"
    duplicate_csv = outdir / "parallel_sampling_global_duplicates.csv"
    invalid_csv = outdir / "parallel_sampling_invalid_records.csv"

    atomic_write_sdf(candidates_sdf, state.final_mols[: state.target_unique])
    atomic_write_csv(summary_csv, state.summary_rows, SUMMARY_FIELDS)
    atomic_write_csv(manifest_csv, state.manifest_rows[: state.target_unique], MANIFEST_FIELDS)
    atomic_write_csv(
        batch_summary_csv,
        [run_to_batch_summary_row(run, i) for i, run in enumerate(runs, start=1)],
        BATCH_SUMMARY_FIELDS,
    )
    atomic_write_csv(runs_csv, [run.to_row() for run in runs], RUN_FIELDS)

    if state.duplicate_rows:
        atomic_write_csv(duplicate_csv, state.duplicate_rows, DUPLICATE_FIELDS)
    if state.invalid_rows:
        atomic_write_csv(invalid_csv, state.invalid_rows, INVALID_FIELDS)

    elapsed = now_s() - started_at
    atomic_write_json(
        wrapper_summary_json,
        {
            "status": status,
            "target_unique": state.target_unique,
            "accepted_unique": state.accepted_unique,
            "shortfall": max(0, state.target_unique - state.accepted_unique),
            "outdir": str(outdir),
            "candidates_sdf": str(candidates_sdf),
            "summary_csv": str(summary_csv),
            "manifest_csv": str(manifest_csv),
            "batch_summary_csv": str(batch_summary_csv),
            "parallel_runs_csv": str(runs_csv),
            "duplicate_csv": str(duplicate_csv) if state.duplicate_rows else "",
            "invalid_csv": str(invalid_csv) if state.invalid_rows else "",
            "sampling_script": str(args.sampling_script.expanduser().resolve()),
            "gpus": parse_gpu_list(args.gpus),
            "initial_oversample_factor": args.initial_oversample_factor,
            "fill_oversample_factor": args.fill_oversample_factor,
            "max_fill_rounds": args.max_fill_rounds,
            "num_runs_total": len(runs),
            "num_initial_runs": sum(1 for r in runs if r.run_type == "initial"),
            "num_fill_runs": sum(1 for r in runs if r.run_type == "fill"),
            "global_duplicate_count": len(state.duplicate_rows),
            "invalid_record_count": len(state.invalid_rows),
            "elapsed_seconds": elapsed,
            "elapsed": fmt_time(elapsed),
            "runs": [run.to_row() for run in runs],
        },
    )

    atomic_write_json(
        config_json,
        {
            "wrapper": "parallel_sampling.py",
            "sampling_script": str(args.sampling_script.expanduser().resolve()),
            "repo_dir": str(args.repo_dir.expanduser().resolve()),
            "checkpoint": str(args.checkpoint.expanduser().resolve()),
            "pdbfile": str(args.pdbfile.expanduser().resolve()),
            "ref_ligand": args.ref_ligand,
            "resi_list": args.resi_list,
            "outdir": str(outdir),
            "target_unique": args.target_unique,
            "batch_n": args.batch_n,
            "max_batches": args.max_batches,
            "num_cpu_threads": args.num_cpu_threads,
            "gpus": parse_gpu_list(args.gpus),
            "initial_oversample_factor": args.initial_oversample_factor,
            "fill_oversample_factor": args.fill_oversample_factor,
            "per_gpu_target": args.per_gpu_target,
            "initial_targets": args.initial_targets,
            "fill_gpu": args.fill_gpu,
            "seed": args.seed,
            "candidate_sdf": str(candidates_sdf),
            "summary_csv": str(summary_csv),
            "manifest_csv": str(manifest_csv),
            "parallel_sampling_summary_json": str(wrapper_summary_json),
        },
    )


def remove_outputs_for_overwrite(args: argparse.Namespace) -> None:
    outdir = args.outdir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve() if args.summary_csv else outdir / "master_evaluation.csv"
    manifest_csv = args.manifest_csv.expanduser().resolve() if args.manifest_csv else outdir / "generation_manifest.csv"
    paths = [
        outdir / "candidates.sdf",
        summary_csv,
        manifest_csv,
        outdir / "generation_batch_summary.csv",
        outdir / "generation_config.json",
        outdir / "parallel_sampling_summary.json",
        outdir / "parallel_sampling_runs.csv",
        outdir / "parallel_sampling_global_duplicates.csv",
        outdir / "parallel_sampling_invalid_records.csv",
    ]
    for path in paths:
        try:
            if path.exists():
                path.unlink()
        except FileNotFoundError:
            pass

    worker_root = args.worker_root.expanduser().resolve() if args.worker_root else outdir / "parallel_sampling_workers"
    if worker_root.exists():
        shutil.rmtree(worker_root)


def validate_output_absence(args: argparse.Namespace) -> None:
    outdir = args.outdir.expanduser().resolve()
    summary_csv = args.summary_csv.expanduser().resolve() if args.summary_csv else outdir / "master_evaluation.csv"
    manifest_csv = args.manifest_csv.expanduser().resolve() if args.manifest_csv else outdir / "generation_manifest.csv"
    paths = [
        outdir / "candidates.sdf",
        summary_csv,
        manifest_csv,
        outdir / "generation_batch_summary.csv",
        outdir / "generation_config.json",
        outdir / "parallel_sampling_summary.json",
        outdir / "parallel_sampling_runs.csv",
    ]
    existing = [p for p in paths if p.exists()]
    worker_root = args.worker_root.expanduser().resolve() if args.worker_root else outdir / "parallel_sampling_workers"
    if worker_root.exists():
        existing.append(worker_root)
    if existing:
        joined = "\n".join(str(p) for p in existing)
        raise FileExistsError("Existing parallel sampling outputs found. Use --overwrite.\n" + joined)


def make_initial_runs(
    args: argparse.Namespace,
    gpus: Sequence[str],
    worker_root: Path,
    extra_sampling_args: Sequence[str],
) -> List[SamplingRun]:
    initial_targets = parse_int_list(args.initial_targets, len(gpus), "--initial_targets")
    if initial_targets is None:
        if args.per_gpu_target is not None:
            initial_targets = [int(args.per_gpu_target)] * len(gpus)
        else:
            per_gpu = int(math.ceil(float(args.target_unique) * float(args.initial_oversample_factor) / len(gpus)))
            initial_targets = [max(1, per_gpu)] * len(gpus)

    runs: List[SamplingRun] = []
    for i, (gpu, run_target) in enumerate(zip(gpus, initial_targets), start=1):
        run_id = f"initial_gpu{gpu}_rank{i:02d}"
        outdir = worker_root / run_id
        seed = None if args.seed is None else int(args.seed) + i - 1
        cmd = build_sampling_command(
            args,
            run_outdir=outdir,
            run_target=run_target,
            seed=seed,
            extra_sampling_args=extra_sampling_args,
        )
        runs.append(
            SamplingRun(
                run_id=run_id,
                run_type="initial",
                gpu=str(gpu),
                target_unique=int(run_target),
                seed=seed,
                outdir=outdir,
                log_file=outdir / "sampling.log",
                command=cmd,
            )
        )
    return runs


def make_fill_run(
    args: argparse.Namespace,
    gpu: str,
    worker_root: Path,
    fill_round: int,
    need: int,
    extra_sampling_args: Sequence[str],
) -> SamplingRun:
    fill_target = int(math.ceil(float(need) * float(args.fill_oversample_factor)))
    min_fill_target = int(args.min_fill_target) if args.min_fill_target is not None else int(args.batch_n)
    fill_target = max(1, min_fill_target, fill_target)

    run_id = f"fill_{fill_round:03d}_gpu{gpu}"
    outdir = worker_root / run_id
    seed = None if args.seed is None else int(args.seed) + 10000 + fill_round
    cmd = build_sampling_command(
        args,
        run_outdir=outdir,
        run_target=fill_target,
        seed=seed,
        extra_sampling_args=extra_sampling_args,
    )
    return SamplingRun(
        run_id=run_id,
        run_type="fill",
        gpu=str(gpu),
        target_unique=fill_target,
        seed=seed,
        outdir=outdir,
        log_file=outdir / "sampling.log",
        command=cmd,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> Tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run DiffSBDD sampling.py on multiple GPUs, globally de-duplicate, "
            "and fill with one GPU until target_unique is reached."
        )
    )

    wrapper = parser.add_argument_group("parallel wrapper")
    wrapper.add_argument(
        "--sampling_script",
        type=Path,
        default=None,
        help="Path to the existing single-GPU sampling.py. Default: <this script dir>/sampling.py",
    )
    wrapper.add_argument("--gpus", "--gpu_ids", dest="gpus", default="0", help="Comma-separated GPU ids, e.g. 0,1")
    wrapper.add_argument("--worker_root", type=Path, default=None, help="Worker output root. Default: <outdir>/parallel_sampling_workers")
    wrapper.add_argument("--initial_oversample_factor", type=float, default=1.20)
    wrapper.add_argument("--per_gpu_target", type=int, default=None, help="Override same initial target for every GPU.")
    wrapper.add_argument("--initial_targets", default=None, help="Comma-separated per-GPU initial targets, e.g. 12000,12000")
    wrapper.add_argument("--fill_oversample_factor", type=float, default=1.25)
    wrapper.add_argument("--fill_gpu", default=None, help="GPU id for sequential fill rounds. Default: first id in --gpus.")
    wrapper.add_argument("--max_fill_rounds", type=int, default=5)
    wrapper.add_argument("--min_fill_target", type=int, default=None, help="Minimum target_unique requested in each fill round. Default: --batch_n")
    wrapper.add_argument("--accept_partial_worker_outputs", action=argparse.BooleanOptionalAction, default=True)
    wrapper.add_argument("--stop_if_fill_adds_zero", action=argparse.BooleanOptionalAction, default=True)

    # Core sampling.py-compatible arguments.
    parser.add_argument("--repo_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pdbfile", type=Path, required=True)

    pocket_group = parser.add_mutually_exclusive_group(required=True)
    pocket_group.add_argument("--ref_ligand", type=str, default=None)
    pocket_group.add_argument("--resi_list", type=str, nargs="+", default=None)

    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--summary_csv", type=Path, default=None)
    parser.add_argument("--manifest_csv", type=Path, default=None)
    parser.add_argument("--target_unique", type=int, default=1000)
    parser.add_argument("--batch_n", type=int, default=80)
    parser.add_argument("--max_batches", type=int, default=1000)
    parser.add_argument("--num_cpu_threads", type=int, default=1)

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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Not supported by this wrapper yet.")
    parser.add_argument("--keep_raw_batches", action="store_true")

    args, unknown = parser.parse_known_args(argv)
    return args, unknown


def validate_args(args: argparse.Namespace) -> None:
    this_script = Path(__file__).expanduser().resolve()
    if args.sampling_script is None:
        args.sampling_script = this_script.parent / "sampling.py"
    args.sampling_script = args.sampling_script.expanduser().resolve()

    if args.sampling_script == this_script:
        raise ValueError(
            "--sampling_script resolves to this wrapper itself. Keep the original "
            "single-GPU script as sampling.py and install this wrapper as parallel_sampling.py."
        )
    if not args.sampling_script.is_file():
        raise FileNotFoundError(f"sampling.py not found: {args.sampling_script}")
    if not args.repo_dir.expanduser().resolve().is_dir():
        raise FileNotFoundError(f"DiffSBDD repo not found: {args.repo_dir}")
    if not args.checkpoint.expanduser().resolve().is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.pdbfile.expanduser().resolve().is_file():
        raise FileNotFoundError(f"PDB file not found: {args.pdbfile}")

    if args.target_unique <= 0:
        raise ValueError("--target_unique must be positive")
    if args.batch_n <= 0:
        raise ValueError("--batch_n must be positive")
    if args.max_batches <= 0:
        raise ValueError("--max_batches must be positive")
    if args.num_cpu_threads <= 0:
        raise ValueError("--num_cpu_threads must be positive")
    if args.initial_oversample_factor <= 0:
        raise ValueError("--initial_oversample_factor must be positive")
    if args.fill_oversample_factor <= 0:
        raise ValueError("--fill_oversample_factor must be positive")
    if args.per_gpu_target is not None and args.per_gpu_target <= 0:
        raise ValueError("--per_gpu_target must be positive")
    if args.max_fill_rounds < 0:
        raise ValueError("--max_fill_rounds must be >= 0")
    if args.min_fill_target is not None and args.min_fill_target <= 0:
        raise ValueError("--min_fill_target must be positive")
    if args.resume:
        raise ValueError("--resume is not supported by parallel_sampling.py yet; use --overwrite for a fresh run.")

    parse_gpu_list(args.gpus)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args, extra_sampling_args = parse_args(argv)
    validate_args(args)

    gpus = parse_gpu_list(args.gpus)
    fill_gpu = str(args.fill_gpu) if args.fill_gpu is not None else gpus[0]
    if fill_gpu not in gpus:
        print(
            f"[warning] --fill_gpu {fill_gpu!r} is not in --gpus {gpus}; using it anyway.",
            file=sys.stderr,
        )

    outdir = args.outdir.expanduser().resolve()
    worker_root = args.worker_root.expanduser().resolve() if args.worker_root else outdir / "parallel_sampling_workers"
    outdir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        remove_outputs_for_overwrite(args)
        outdir.mkdir(parents=True, exist_ok=True)
    else:
        validate_output_absence(args)

    if extra_sampling_args:
        print("Extra arguments passed through to sampling.py:")
        print(" ".join(extra_sampling_args))
        print()

    started_at = now_s()
    state = MergeState(target_unique=int(args.target_unique))
    all_runs: List[SamplingRun] = []

    initial_runs = make_initial_runs(args, gpus, worker_root, extra_sampling_args)

    print("=" * 90)
    print("[PARALLEL SAMPLING] Initial multi-GPU sampling")
    print("=" * 90)
    print(f"Target final unique molecules: {args.target_unique}")
    print(f"GPUs:                          {', '.join(gpus)}")
    print(f"Initial oversample factor:     {args.initial_oversample_factor}")
    print("Initial worker targets:        " + ", ".join(str(r.target_unique) for r in initial_runs))
    print(f"Worker root:                   {worker_root}")
    print()

    procs: List[Tuple[SamplingRun, subprocess.Popen, float]] = []
    for run in initial_runs:
        print(f"[launch] {run.run_id} | gpu={run.gpu} | target={run.target_unique} | log={run.log_file}")
        proc = launch_sampling_run(run, args.num_cpu_threads)
        procs.append((run, proc, now_s()))

    for run, proc, launch_time in procs:
        rc = proc.wait()
        run.elapsed_seconds = now_s() - launch_time
        run.returncode = int(rc)
        log_fh = getattr(proc, "_parallel_sampling_log_fh", None)
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass
        print(f"[done]   {run.run_id} | rc={run.returncode} | elapsed={fmt_time(run.elapsed_seconds)}")
        check_run_output(run, args.accept_partial_worker_outputs)

    print()
    print("=" * 90)
    print("[MERGE] Initial worker outputs")
    print("=" * 90)

    for run in initial_runs:
        before = state.accepted_unique
        merge_one_run(run, state)
        after = state.accepted_unique
        all_runs.append(run)
        print(
            f"[merge] {run.run_id}: +{after - before} global unique "
            f"| duplicates={run.duplicates_vs_global} "
            f"| cumulative={after}/{state.target_unique}"
        )
        write_outputs(args, state, all_runs, started_at=started_at, status="running")

    fill_round = 0
    while state.accepted_unique < state.target_unique and fill_round < args.max_fill_rounds:
        fill_round += 1
        need = state.target_unique - state.accepted_unique
        run = make_fill_run(args, fill_gpu, worker_root, fill_round, need, extra_sampling_args)

        print()
        print("=" * 90)
        print(f"[FILL] round {fill_round}/{args.max_fill_rounds}")
        print("=" * 90)
        print(f"Current global unique: {state.accepted_unique}/{state.target_unique}")
        print(f"Need:                  {need}")
        print(f"Fill GPU:              {run.gpu}")
        print(f"Fill target request:   {run.target_unique}")
        print(f"Log:                   {run.log_file}")

        launch_time = now_s()
        proc = launch_sampling_run(run, args.num_cpu_threads)
        rc = proc.wait()
        run.elapsed_seconds = now_s() - launch_time
        run.returncode = int(rc)
        log_fh = getattr(proc, "_parallel_sampling_log_fh", None)
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:
                pass

        print(f"[done] {run.run_id} | rc={run.returncode} | elapsed={fmt_time(run.elapsed_seconds)}")
        check_run_output(run, args.accept_partial_worker_outputs)

        before = state.accepted_unique
        merge_one_run(run, state)
        after = state.accepted_unique
        all_runs.append(run)
        print(
            f"[merge] {run.run_id}: +{after - before} global unique "
            f"| duplicates={run.duplicates_vs_global} "
            f"| cumulative={after}/{state.target_unique}"
        )
        write_outputs(args, state, all_runs, started_at=started_at, status="running")

        if args.stop_if_fill_adds_zero and after == before:
            print(
                "[STOP] Fill round added zero new global unique molecules. "
                "Stopping to avoid wasting GPU time.",
                file=sys.stderr,
            )
            break

    status = "ok" if state.accepted_unique >= state.target_unique else "shortfall"
    write_outputs(args, state, all_runs, started_at=started_at, status=status)

    print()
    print("=" * 90)
    print("[PARALLEL SAMPLING DONE]")
    print("=" * 90)
    print(f"Status:                 {status}")
    print(f"Final global unique:    {state.accepted_unique}/{state.target_unique}")
    print(f"Candidates SDF:         {outdir / 'candidates.sdf'}")
    print(f"Summary CSV:            {args.summary_csv.expanduser().resolve() if args.summary_csv else outdir / 'master_evaluation.csv'}")
    print(f"Manifest CSV:           {args.manifest_csv.expanduser().resolve() if args.manifest_csv else outdir / 'generation_manifest.csv'}")
    print(f"Run details CSV:        {outdir / 'parallel_sampling_runs.csv'}")
    print(f"Wrapper summary JSON:   {outdir / 'parallel_sampling_summary.json'}")
    print(f"Elapsed:                {fmt_time(now_s() - started_at)}")

    return 0 if status == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())