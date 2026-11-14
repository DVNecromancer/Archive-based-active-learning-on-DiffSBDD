"""
DiffSBDD sampling tool for the active-learning evaluation workflow.

This script only performs model sampling and candidate cleanup.

It writes:

    candidates.sdf
        H-added, valid, unique molecules accepted for LigPrep.

    generation_manifest.csv
        One row per accepted parent molecule.

    master_evaluation.csv, or the path given by --summary_csv
        Initial workflow summary.
        One row per generated SDF record processed.
        Invalid and duplicate records are retained here.
        Accepted records have parent_index / parent_name assigned.

    generation_batch_summary.csv
        One row per model sampling batch.

    generation_config.json
        Run configuration.

Main resource controls:

    --batch_n
        Number of molecules requested from DiffSBDD per model call.

    --num_cpu_threads
        Limits CPU thread pools used by PyTorch, OpenMP, MKL, OpenBLAS,
        NumExpr, and similar libraries.

The active-learning logic belongs to the upper-level workflow script.
This script is only a sampling tool.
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


def early_num_cpu_threads(default: int = 4):
    """
    Read --num_cpu_threads before importing numpy, torch, or RDKit.
    This lets BLAS/OpenMP libraries see the thread limit early.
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


EARLY_NUM_CPU_THREADS, EARLY_NUM_CPU_THREADS_FROM_CLI = early_num_cpu_threads(default=4)

for _thread_var in CPU_THREAD_ENV_VARS:
    if EARLY_NUM_CPU_THREADS_FROM_CLI:
        os.environ[_thread_var] = str(EARLY_NUM_CPU_THREADS)
    else:
        os.environ.setdefault(_thread_var, str(EARLY_NUM_CPU_THREADS))


import argparse
import csv
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdmolops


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


def configure_cpu_threads(num_threads: int) -> None:
    """
    Limit CPU thread pools used by torch and common BLAS/OpenMP backends.
    """
    num_threads = max(1, int(num_threads))

    for thread_var in CPU_THREAD_ENV_VARS:
        os.environ[thread_var] = str(num_threads)

    torch.set_num_threads(num_threads)

    try:
        torch.set_num_interop_threads(num_threads)
    except RuntimeError:
        pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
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


def atomic_write_sdf(path: Path, mols: Sequence[Chem.Mol]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")

    writer = Chem.SDWriter(str(tmp))
    writer.SetKekulize(False)

    for mol in mols:
        if mol is not None:
            writer.write(mol)

    writer.close()
    os.replace(tmp, path)


def bool_str(value: bool) -> str:
    return "true" if value else "false"


def format_optional_float(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"


def safe_int(value, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


def get_prop(mol: Optional[Chem.Mol], key: str, default: str = "") -> str:
    if mol is not None and mol.HasProp(key):
        value = mol.GetProp(key).strip()
        if value:
            return value
    return default


def get_best_sdf_name(mol: Optional[Chem.Mol], fallback_index: int) -> str:
    if mol is None:
        return f"GEN_RAW_{fallback_index:06d}"

    for key in (
        "MOL_NAME",
        "_Name",
        "PARENT_NAME",
        "GEN_SOURCE_NAME",
        "NAME",
        "TITLE",
    ):
        value = get_prop(mol, key, "")
        if value:
            return value

    return f"GEN_RAW_{fallback_index:06d}"


def sanitize_and_remove_hs(
    mol: Optional[Chem.Mol],
) -> Tuple[Optional[Chem.Mol], Optional[str], Optional[str]]:
    if mol is None:
        return None, None, "parse_fail"

    try:
        m = Chem.Mol(mol)
        m.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m)
    except Exception as e:
        return None, None, f"sanitize_fail: {e}"

    try:
        mol_noh = Chem.RemoveHs(Chem.Mol(m))
        Chem.SanitizeMol(mol_noh)
        smiles_noh = Chem.MolToSmiles(
            mol_noh,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception as e:
        return None, None, f"removeHs_or_smiles_fail: {e}"

    return mol_noh, smiles_noh, None


def validate_h_added_from_sdf_record(
    mol: Optional[Chem.Mol],
) -> Tuple[Optional[Chem.Mol], Optional[Chem.Mol], Optional[str], Optional[str]]:
    """
    Source of truth is the written SDF entry.

    Steps:
      1. read SDF record as RDKit Mol
      2. add explicit H
      3. sanitize the H-added molecule
      4. remove H again only for canonical SMILES and ECFP4 deduplication

    Returns:
      mol_h:
          sanitized H-added molecule to save in candidates.sdf, or None

      mol_noh:
          sanitized de-H molecule used for SMILES and ECFP4, or None

      smiles_noh:
          canonical isomeric SMILES of de-H molecule, or None

      error:
          None if valid, otherwise a short error string
    """
    if mol is None:
        return None, None, None, "parse_fail"

    try:
        m = Chem.Mol(mol)
        m.UpdatePropertyCache(strict=False)
        has_3d = m.GetNumConformers() > 0
        mol_h = Chem.AddHs(m, addCoords=has_3d)
    except Exception as e:
        return None, None, None, f"addHs_fail: {e}"

    status = rdmolops.SanitizeMol(mol_h, catchErrors=True)
    if int(status) != 0:
        try:
            tmp = Chem.Mol(mol_h)
            Chem.SanitizeMol(tmp)
            msg = f"sanitize_after_H_fail_code_{int(status)}"
        except Exception as e:
            msg = f"sanitize_after_H_fail_code_{int(status)}: {e}"
        return None, None, None, msg

    try:
        mol_noh = Chem.RemoveHs(Chem.Mol(mol_h))
        Chem.SanitizeMol(mol_noh)
        smiles_noh = Chem.MolToSmiles(
            mol_noh,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception as e:
        return None, None, None, f"removeHs_or_resanitize_fail: {e}"

    return mol_h, mol_noh, smiles_noh, None


def count_error(err: Optional[str], counters: Dict[str, int]) -> None:
    counters["invalid_records"] += 1

    if err == "parse_fail":
        counters["parse_fail"] += 1
    elif err and err.startswith("addHs_fail"):
        counters["addHs_fail"] += 1
    elif err and err.startswith("sanitize_after_H_fail"):
        counters["sanitize_after_h_fail"] += 1
    elif err and err.startswith("removeHs_or_resanitize_fail"):
        counters["removeHs_fail"] += 1
    else:
        counters["sanitize_after_h_fail"] += 1


def make_ecfp4_generator(nbits: int):
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=int(nbits),
        )
        return "rdFingerprintGenerator", gen
    except Exception:
        return "AllChem.GetMorganFingerprintAsBitVect", None


def compute_ecfp4_fp(mol: Chem.Mol, method: str, generator, nbits: int):
    if method == "rdFingerprintGenerator" and generator is not None:
        return generator.GetFingerprint(mol)

    return AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=int(nbits),
    )


def load_reference_ecfp4(
    ref_sdf: Path,
    nbits: int,
) -> Tuple[object, str, str, object]:
    if not ref_sdf.exists():
        raise FileNotFoundError(f"ECFP4 reference SDF not found: {ref_sdf}")

    method, generator = make_ecfp4_generator(nbits)

    supplier = Chem.SDMolSupplier(str(ref_sdf), sanitize=False, removeHs=False)

    for mol in supplier:
        mol_noh, smiles_noh, err = sanitize_and_remove_hs(mol)
        if mol_noh is None:
            continue

        ref_fp = compute_ecfp4_fp(mol_noh, method, generator, nbits)
        return ref_fp, smiles_noh or "", method, generator

    raise ValueError(f"No valid molecule found in ECFP4 reference SDF: {ref_sdf}")


def compute_ecfp4_similarity(
    mol_noh: Optional[Chem.Mol],
    ref_fp,
    method: str,
    generator,
    nbits: int,
) -> Optional[float]:
    if mol_noh is None or ref_fp is None:
        return None

    try:
        fp = compute_ecfp4_fp(mol_noh, method, generator, nbits)
        return float(DataStructs.TanimotoSimilarity(ref_fp, fp))
    except Exception:
        return None


def annotate_candidate(
    mol: Chem.Mol,
    parent_index: int,
    molecule_index: int,
    molecule_name: str,
    batch_id: int,
    batch_record_index: int,
    smiles_noh: str,
    ecfp4_sim: Optional[float],
    source_name: str,
) -> Chem.Mol:
    parent_name = str(parent_index)

    mol_out = Chem.Mol(mol)

    mol_out.SetProp("_Name", parent_name)
    mol_out.SetProp("MOL_NAME", parent_name)

    mol_out.SetProp("PARENT_INDEX", str(parent_index))
    mol_out.SetProp("PARENT_NAME", parent_name)
    mol_out.SetProp("PARENT_SMILES_NOH", smiles_noh)

    mol_out.SetProp("GEN_UNIQUE_ID", str(parent_index))
    mol_out.SetProp("GEN_SMILES_NOH", smiles_noh)
    mol_out.SetProp("GEN_BATCH_ID", str(batch_id))
    mol_out.SetProp("GEN_BATCH_RECORD_INDEX", str(batch_record_index))

    mol_out.SetProp("MOLECULE_INDEX", str(molecule_index))
    mol_out.SetProp("MOLECULE_NAME", molecule_name)

    if source_name:
        mol_out.SetProp("GEN_SOURCE_NAME", source_name)

    if ecfp4_sim is not None:
        mol_out.SetProp("ECFP4_TANIMOTO_TO_REF", f"{ecfp4_sim:.6f}")

    return mol_out


def load_existing_candidates(
    candidates_sdf: Path,
    ref_fp,
    fp_method: str,
    fp_generator,
    ecfp4_nbits: int,
) -> Tuple[List[Chem.Mol], set, Dict[str, int], List[dict]]:
    if not candidates_sdf.exists():
        return [], set(), {}, []

    supplier = Chem.SDMolSupplier(str(candidates_sdf), sanitize=False, removeHs=False)

    final_mols_h: List[Chem.Mol] = []
    seen_smiles = set()
    smiles_to_parent: Dict[str, int] = {}
    manifest_rows: List[dict] = []

    for idx, mol in enumerate(supplier, start=1):
        mol_h, mol_noh, smiles_noh, err = validate_h_added_from_sdf_record(mol)

        if mol_h is None or mol_noh is None or smiles_noh is None:
            continue

        if smiles_noh in seen_smiles:
            continue

        parent_index = len(final_mols_h) + 1
        parent_name = str(parent_index)

        molecule_index = safe_int(get_prop(mol, "MOLECULE_INDEX", ""), idx)
        molecule_name = get_prop(mol, "MOLECULE_NAME", f"GEN_RAW_{molecule_index:06d}")

        batch_id = safe_int(get_prop(mol, "GEN_BATCH_ID", ""), 0)
        batch_record_index = safe_int(get_prop(mol, "GEN_BATCH_RECORD_INDEX", ""), idx)
        source_name = get_prop(mol, "GEN_SOURCE_NAME", get_best_sdf_name(mol, idx))

        ecfp4_sim = compute_ecfp4_similarity(
            mol_noh=mol_noh,
            ref_fp=ref_fp,
            method=fp_method,
            generator=fp_generator,
            nbits=ecfp4_nbits,
        )

        mol_h = annotate_candidate(
            mol=mol_h,
            parent_index=parent_index,
            molecule_index=molecule_index,
            molecule_name=molecule_name,
            batch_id=batch_id,
            batch_record_index=batch_record_index,
            smiles_noh=smiles_noh,
            ecfp4_sim=ecfp4_sim,
            source_name=source_name,
        )

        seen_smiles.add(smiles_noh)
        smiles_to_parent[smiles_noh] = parent_index
        final_mols_h.append(mol_h)

        manifest_rows.append(
            {
                "parent_index": str(parent_index),
                "parent_name": parent_name,
                "parent_smiles_noh": smiles_noh,
                "smiles_noh": smiles_noh,
                "ecfp4_tanimoto_to_ref": format_optional_float(ecfp4_sim),
                "molecule_index": str(molecule_index),
                "molecule_name": molecule_name,
                "batch_id": str(batch_id),
                "batch_record_index": str(batch_record_index),
                "source_name": source_name,
            }
        )

    return final_mols_h, seen_smiles, smiles_to_parent, manifest_rows


def max_int_from_rows(rows: Sequence[dict], key: str) -> int:
    values = []

    for row in rows:
        try:
            values.append(int(str(row.get(key, "")).strip()))
        except Exception:
            pass

    return max(values) if values else 0


def remove_existing_outputs(paths: Sequence[Path], outdir: Path) -> None:
    for path in set(paths):
        if path.exists():
            path.unlink()

    raw_batches = outdir / "raw_batches"
    if raw_batches.exists():
        shutil.rmtree(raw_batches)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample molecules from a DiffSBDD checkpoint and create the initial "
            "active-learning summary CSV."
        )
    )

    parser.add_argument("--repo_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pdbfile", type=Path, required=True)

    pocket_group = parser.add_mutually_exclusive_group(required=True)
    pocket_group.add_argument("--ref_ligand", type=str, default=None)
    pocket_group.add_argument("--resi_list", type=str, nargs="+", default=None)

    parser.add_argument("--outdir", type=Path, required=True)

    parser.add_argument(
        "--summary_csv",
        type=Path,
        default=None,
        help="Initial master summary CSV. Default: <outdir>/master_evaluation.csv",
    )

    parser.add_argument(
        "--manifest_csv",
        type=Path,
        default=None,
        help="Accepted parent manifest CSV. Default: <outdir>/generation_manifest.csv",
    )

    parser.add_argument("--target_unique", type=int, default=1000)
    parser.add_argument("--batch_n", type=int, default=80)
    parser.add_argument("--max_batches", type=int, default=1000)

    parser.add_argument(
        "--num_cpu_threads",
        type=int,
        default=EARLY_NUM_CPU_THREADS,
        help=(
            "Limit CPU thread pools used by PyTorch, OpenMP, MKL, OpenBLAS, "
            "NumExpr, and related libraries. Default is 4."
        ),
    )

    parser.add_argument("--sanitize_generation", action="store_true")
    parser.add_argument("--relax_generation", action="store_true")
    parser.add_argument("--all_frags", action="store_true")

    parser.add_argument("--num_nodes_lig", type=int, default=None)
    parser.add_argument("--resamplings", type=int, default=10)
    parser.add_argument("--jump_length", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=None)

    parser.add_argument(
        "--ecfp4_ref_sdf",
        type=Path,
        default=None,
        help=(
            "Optional reference SDF for ECFP4 Tanimoto similarity. "
            "If omitted and --ref_ligand is an existing SDF path, --ref_ligand is used."
        ),
    )
    parser.add_argument(
        "--ecfp4_nbits",
        type=int,
        default=16384,
        help="ECFP4 bit vector length. Default: 16384.",
    )
    parser.add_argument(
        "--no_ecfp4_similarity",
        action="store_true",
        help="Disable ECFP4 similarity calculation.",
    )

    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing sampling outputs before starting. Cannot be used with --resume.",
    )
    parser.add_argument(
        "--keep_raw_batches",
        action="store_true",
        help="Keep raw DiffSBDD batch SDF files for debugging.",
    )

    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    configure_cpu_threads(args.num_cpu_threads)

    args.repo_dir = args.repo_dir.expanduser().resolve()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.pdbfile = args.pdbfile.expanduser().resolve()
    args.outdir = args.outdir.expanduser().resolve()

    if args.summary_csv is None:
        summary_csv = args.outdir / "master_evaluation.csv"
    else:
        summary_csv = args.summary_csv.expanduser().resolve()

    if args.manifest_csv is None:
        manifest_csv = args.outdir / "generation_manifest.csv"
    else:
        manifest_csv = args.manifest_csv.expanduser().resolve()

    candidates_sdf = args.outdir / "candidates.sdf"
    batch_summary_csv = args.outdir / "generation_batch_summary.csv"
    config_json = args.outdir / "generation_config.json"

    if args.resume and args.overwrite:
        raise ValueError("Use either --resume or --overwrite, not both.")

    if args.target_unique <= 0:
        raise ValueError("--target_unique must be positive.")
    if args.batch_n <= 0:
        raise ValueError("--batch_n must be positive.")
    if args.max_batches <= 0:
        raise ValueError("--max_batches must be positive.")
    if args.ecfp4_nbits <= 0:
        raise ValueError("--ecfp4_nbits must be positive.")
    if args.num_cpu_threads <= 0:
        raise ValueError("--num_cpu_threads must be positive.")

    if not args.repo_dir.exists():
        raise FileNotFoundError(f"DiffSBDD repo not found: {args.repo_dir}")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.pdbfile.exists():
        raise FileNotFoundError(f"PDB file not found: {args.pdbfile}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    if not args.resume and not args.overwrite:
        existing = [
            p
            for p in [
                candidates_sdf,
                summary_csv,
                manifest_csv,
                batch_summary_csv,
                config_json,
            ]
            if p.exists()
        ]
        if existing:
            joined = "\n".join(str(p) for p in existing)
            raise FileExistsError(
                "Existing sampling outputs found. Use --resume or --overwrite.\n"
                + joined
            )

    if args.overwrite:
        remove_existing_outputs(
            [
                candidates_sdf,
                summary_csv,
                manifest_csv,
                batch_summary_csv,
                config_json,
            ],
            outdir=args.outdir,
        )

    if args.seed is not None:
        set_seed(args.seed)

    ecfp4_ref_sdf = args.ecfp4_ref_sdf
    if (
        ecfp4_ref_sdf is None
        and args.ref_ligand is not None
        and Path(args.ref_ligand).expanduser().exists()
    ):
        ecfp4_ref_sdf = Path(args.ref_ligand).expanduser().resolve()

    ref_fp = None
    ref_smiles = ""
    fp_method = ""
    fp_generator = None

    if not args.no_ecfp4_similarity and ecfp4_ref_sdf is not None:
        ecfp4_ref_sdf = ecfp4_ref_sdf.expanduser().resolve()
        ref_fp, ref_smiles, fp_method, fp_generator = load_reference_ecfp4(
            ref_sdf=ecfp4_ref_sdf,
            nbits=args.ecfp4_nbits,
        )

    raw_batches_dir = args.outdir / "raw_batches"
    if args.keep_raw_batches:
        raw_batches_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_json(
        config_json,
        {
            "repo_dir": str(args.repo_dir),
            "checkpoint": str(args.checkpoint),
            "pdbfile": str(args.pdbfile),
            "ref_ligand": args.ref_ligand,
            "resi_list": args.resi_list,
            "outdir": str(args.outdir),
            "candidates_sdf": str(candidates_sdf),
            "summary_csv": str(summary_csv),
            "manifest_csv": str(manifest_csv),
            "batch_summary_csv": str(batch_summary_csv),
            "target_unique": args.target_unique,
            "batch_n": args.batch_n,
            "max_batches": args.max_batches,
            "num_cpu_threads": args.num_cpu_threads,
            "sanitize_generation": args.sanitize_generation,
            "relax_generation": args.relax_generation,
            "all_frags": args.all_frags,
            "num_nodes_lig": args.num_nodes_lig,
            "resamplings": args.resamplings,
            "jump_length": args.jump_length,
            "timesteps": args.timesteps,
            "seed": args.seed,
            "resume": args.resume,
            "keep_raw_batches": args.keep_raw_batches,
            "ecfp4_similarity_enabled": bool(ref_fp is not None),
            "ecfp4_ref_sdf": str(ecfp4_ref_sdf) if ecfp4_ref_sdf else "",
            "ecfp4_ref_smiles_noh": ref_smiles,
            "ecfp4_nbits": args.ecfp4_nbits,
            "ecfp4_method": fp_method,
        },
    )

    os.chdir(args.repo_dir)
    sys.path.insert(0, str(args.repo_dir))

    from openbabel import openbabel

    openbabel.obErrorLog.StopLogging()

    import utils
    from lightning_modules import LigandPocketDDPM

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"CPU thread limit: {args.num_cpu_threads}")
    print(f"Model batch size requested by --batch_n: {args.batch_n}")

    model = LigandPocketDDPM.load_from_checkpoint(
        args.checkpoint,
        map_location=device,
    )
    model = model.to(device)
    model.eval()

    final_mols_h: List[Chem.Mol] = []
    seen_smiles = set()
    smiles_to_parent: Dict[str, int] = {}
    manifest_rows: List[dict] = []
    summary_rows: List[dict] = []
    batch_summary_rows: List[dict] = []

    if args.resume:
        final_mols_h, seen_smiles, smiles_to_parent, manifest_rows = load_existing_candidates(
            candidates_sdf=candidates_sdf,
            ref_fp=ref_fp,
            fp_method=fp_method,
            fp_generator=fp_generator,
            ecfp4_nbits=args.ecfp4_nbits,
        )

        summary_rows = read_csv_rows(summary_csv)
        batch_summary_rows = read_csv_rows(batch_summary_csv)

        atomic_write_sdf(candidates_sdf, final_mols_h[: args.target_unique])
        atomic_write_csv(manifest_csv, manifest_rows[: args.target_unique], MANIFEST_FIELDS)

    molecule_index = max_int_from_rows(summary_rows, "molecule_index")
    batch_id = max_int_from_rows(batch_summary_rows, "batch_id")

    while len(final_mols_h) < args.target_unique and batch_id < args.max_batches:
        batch_id += 1
        t0 = time.time()

        if args.num_nodes_lig is not None:
            num_nodes_lig = torch.ones(args.batch_n, dtype=int) * args.num_nodes_lig
        else:
            num_nodes_lig = None

        with torch.no_grad():
            molecules_batch = model.generate_ligands(
                str(args.pdbfile),
                args.batch_n,
                args.resi_list,
                args.ref_ligand,
                num_nodes_lig,
                args.sanitize_generation,
                largest_frag=not args.all_frags,
                relax_iter=(200 if args.relax_generation else 0),
                resamplings=args.resamplings,
                jump_length=args.jump_length,
                timesteps=args.timesteps,
            )

        returned_by_model = len(molecules_batch) if molecules_batch is not None else 0

        if args.keep_raw_batches:
            batch_sdf = raw_batches_dir / f"batch_{batch_id:04d}.sdf"
            utils.write_sdf_file(batch_sdf, molecules_batch)
            temp_dir_obj = None
            raw_batch_for_csv = str(batch_sdf)
        else:
            temp_dir_obj = tempfile.TemporaryDirectory(
                prefix=f"diffsbdd_batch_{batch_id:04d}_",
                dir=str(args.outdir),
            )
            batch_sdf = Path(temp_dir_obj.name) / "batch.sdf"
            utils.write_sdf_file(batch_sdf, molecules_batch)
            raw_batch_for_csv = ""

        supplier = Chem.SDMolSupplier(str(batch_sdf), sanitize=False, removeHs=False)

        counters = {
            "records_read_from_sdf": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "parse_fail": 0,
            "addHs_fail": 0,
            "sanitize_after_h_fail": 0,
            "removeHs_fail": 0,
            "duplicates_vs_cumulative": 0,
            "new_unique_valid": 0,
            "valid_not_accepted_target_reached": 0,
        }

        try:
            for rec_idx, mol in enumerate(supplier, start=1):
                counters["records_read_from_sdf"] += 1

                molecule_index += 1
                molecule_name = f"GEN_RAW_{molecule_index:06d}"
                source_name = get_best_sdf_name(mol, molecule_index)

                mol_h, mol_noh, smiles_noh, err = validate_h_added_from_sdf_record(mol)

                base_row = {
                    "molecule_index": str(molecule_index),
                    "molecule_name": molecule_name,
                    "parent_index": "",
                    "parent_name": "",
                    "parent_smiles_noh": "",
                    "smiles_noh": "",
                    "validity": bool_str(False),
                    "accepted_for_ligprep": bool_str(False),
                    "candidate_status": "invalid",
                    "invalid_reason": err or "",
                    "duplicate_of_parent_index": "",
                    "ecfp4_tanimoto_to_ref": "",
                    "batch_id": str(batch_id),
                    "batch_record_index": str(rec_idx),
                    "source_name": source_name,
                    "raw_batch_sdf": raw_batch_for_csv,
                }

                if mol_h is None or mol_noh is None or smiles_noh is None:
                    count_error(err, counters)
                    summary_rows.append(base_row)
                    continue

                counters["valid_records"] += 1

                ecfp4_sim = compute_ecfp4_similarity(
                    mol_noh=mol_noh,
                    ref_fp=ref_fp,
                    method=fp_method,
                    generator=fp_generator,
                    nbits=args.ecfp4_nbits,
                )

                if smiles_noh in seen_smiles:
                    counters["duplicates_vs_cumulative"] += 1
                    duplicate_parent = smiles_to_parent.get(smiles_noh, "")

                    row = dict(base_row)
                    row.update(
                        {
                            "smiles_noh": smiles_noh,
                            "validity": bool_str(True),
                            "accepted_for_ligprep": bool_str(False),
                            "candidate_status": "duplicate",
                            "invalid_reason": "",
                            "duplicate_of_parent_index": str(duplicate_parent),
                            "ecfp4_tanimoto_to_ref": format_optional_float(ecfp4_sim),
                        }
                    )
                    summary_rows.append(row)
                    continue

                if len(final_mols_h) >= args.target_unique:
                    counters["valid_not_accepted_target_reached"] += 1

                    row = dict(base_row)
                    row.update(
                        {
                            "smiles_noh": smiles_noh,
                            "validity": bool_str(True),
                            "accepted_for_ligprep": bool_str(False),
                            "candidate_status": "valid_not_accepted_target_reached",
                            "invalid_reason": "",
                            "duplicate_of_parent_index": "",
                            "ecfp4_tanimoto_to_ref": format_optional_float(ecfp4_sim),
                        }
                    )
                    summary_rows.append(row)
                    continue

                parent_index = len(final_mols_h) + 1
                parent_name = str(parent_index)

                mol_h = annotate_candidate(
                    mol=mol_h,
                    parent_index=parent_index,
                    molecule_index=molecule_index,
                    molecule_name=molecule_name,
                    batch_id=batch_id,
                    batch_record_index=rec_idx,
                    smiles_noh=smiles_noh,
                    ecfp4_sim=ecfp4_sim,
                    source_name=source_name,
                )

                seen_smiles.add(smiles_noh)
                smiles_to_parent[smiles_noh] = parent_index
                final_mols_h.append(mol_h)
                counters["new_unique_valid"] += 1

                row = dict(base_row)
                row.update(
                    {
                        "parent_index": str(parent_index),
                        "parent_name": parent_name,
                        "parent_smiles_noh": smiles_noh,
                        "smiles_noh": smiles_noh,
                        "validity": bool_str(True),
                        "accepted_for_ligprep": bool_str(True),
                        "candidate_status": "accepted",
                        "invalid_reason": "",
                        "duplicate_of_parent_index": "",
                        "ecfp4_tanimoto_to_ref": format_optional_float(ecfp4_sim),
                    }
                )
                summary_rows.append(row)

                manifest_rows.append(
                    {
                        "parent_index": str(parent_index),
                        "parent_name": parent_name,
                        "parent_smiles_noh": smiles_noh,
                        "smiles_noh": smiles_noh,
                        "ecfp4_tanimoto_to_ref": format_optional_float(ecfp4_sim),
                        "molecule_index": str(molecule_index),
                        "molecule_name": molecule_name,
                        "batch_id": str(batch_id),
                        "batch_record_index": str(rec_idx),
                        "source_name": source_name,
                    }
                )

        finally:
            if temp_dir_obj is not None:
                temp_dir_obj.cleanup()

        atomic_write_sdf(candidates_sdf, final_mols_h[: args.target_unique])
        atomic_write_csv(summary_csv, summary_rows, SUMMARY_FIELDS)
        atomic_write_csv(manifest_csv, manifest_rows[: args.target_unique], MANIFEST_FIELDS)

        batch_summary_rows.append(
            {
                "batch_id": str(batch_id),
                "requested_n": str(args.batch_n),
                "returned_by_model": str(returned_by_model),
                "records_read_from_sdf": str(counters["records_read_from_sdf"]),
                "valid_records": str(counters["valid_records"]),
                "invalid_records": str(counters["invalid_records"]),
                "parse_fail": str(counters["parse_fail"]),
                "addHs_fail": str(counters["addHs_fail"]),
                "sanitize_after_h_fail": str(counters["sanitize_after_h_fail"]),
                "removeHs_fail": str(counters["removeHs_fail"]),
                "duplicates_vs_cumulative": str(counters["duplicates_vs_cumulative"]),
                "new_unique_valid": str(counters["new_unique_valid"]),
                "valid_not_accepted_target_reached": str(counters["valid_not_accepted_target_reached"]),
                "cumulative_unique_valid": str(min(len(final_mols_h), args.target_unique)),
                "seconds": f"{time.time() - t0:.2f}",
                "raw_batch_sdf": raw_batch_for_csv,
            }
        )

        atomic_write_csv(
            batch_summary_csv,
            batch_summary_rows,
            BATCH_SUMMARY_FIELDS,
        )

        print(
            f"[batch {batch_id:04d}] "
            f"requested={args.batch_n} "
            f"returned={returned_by_model} "
            f"records={counters['records_read_from_sdf']} "
            f"valid={counters['valid_records']} "
            f"invalid={counters['invalid_records']} "
            f"duplicates={counters['duplicates_vs_cumulative']} "
            f"new_unique_valid={counters['new_unique_valid']} "
            f"cumulative_unique_valid={min(len(final_mols_h), args.target_unique)}"
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print()
    print("Finished sampling.")
    print(f"Target unique valid H-added molecules: {args.target_unique}")
    print(f"Final accepted parent molecules:        {min(len(final_mols_h), args.target_unique)}")
    print(f"Candidate SDF:                          {candidates_sdf}")
    print(f"Initial summary CSV:                    {summary_csv}")
    print(f"Generation manifest:                    {manifest_csv}")
    print(f"Batch summary CSV:                      {batch_summary_csv}")
    print(f"Generation config JSON:                 {config_json}")

    if len(final_mols_h) < args.target_unique:
        print(
            f"Warning: only {len(final_mols_h)} unique valid molecules were accepted "
            f"before reaching max_batches={args.max_batches}."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())