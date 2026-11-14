#!/usr/bin/env python3
"""
Validate that ligand heavy-atom coordinates in a DiffSBDD NPZ split match the
selected docked pose SDF files listed in selected_best_poses.csv.

This is an inspection utility. It assumes the dataset-processing script copied
heavy atoms from the selected SDF in atom order while skipping H/D/T atoms.

Output:
    CSV with one row per NPZ ligand example:
        name
        pose_file
        n_heavy_atoms_npz
        n_heavy_atoms_sdf
        rmsd_same_order
        max_atom_distance_same_order
        max_abs_coordinate_difference
        status
        message
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem
except ImportError as exc:
    raise SystemExit("RDKit is required for coordinate validation.") from exc


def nonempty(value: Optional[str]) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_element_symbol(symbol: str) -> str:
    text = nonempty(symbol)
    if not text:
        return ""
    if len(text) == 1:
        return text.upper()
    return text[0].upper() + text[1:].lower()


def is_hydrogen_symbol(symbol: str) -> bool:
    return normalize_element_symbol(symbol) in {"H", "D", "T"}


def read_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def resolve_path(path_value: str, base_dir: Path) -> Optional[Path]:
    text = nonempty(path_value)
    if not text:
        return None
    path = Path(text)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def choose_pose_path(row: Dict[str, str], path_columns: Sequence[str], selected_csv: Path, round_dir: Optional[Path]) -> Optional[Path]:
    bases: List[Path] = []
    if round_dir is not None:
        bases.append(round_dir)
    bases.append(selected_csv.parent)
    for col in path_columns:
        value = nonempty(row.get(col, ""))
        if not value:
            continue
        for base in bases:
            path = resolve_path(value, base)
            if path is not None:
                return path
    return None


def load_first_mol_from_sdf(path: Path) -> Chem.Mol:
    if not path.exists():
        raise FileNotFoundError(f"pose file does not exist: {path}")
    name = path.name.lower()
    suffixes = [s.lower() for s in path.suffixes]
    is_gz = suffixes[-2:] == [".sdf", ".gz"] or name.endswith(".sdfgz")
    if is_gz:
        with gzip.open(str(path), "rb") as handle:
            supplier = Chem.ForwardSDMolSupplier(handle, sanitize=False, removeHs=False)
            mol = next((m for m in supplier if m is not None), None)
    else:
        supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
        mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        raise ValueError(f"RDKit could not read a molecule from {path}")
    if mol.GetNumConformers() < 1:
        raise ValueError(f"molecule has no conformer: {path}")
    return mol


def heavy_coords_from_sdf(path: Path) -> Tuple[np.ndarray, List[str]]:
    mol = load_first_mol_from_sdf(path)
    conf = mol.GetConformer(0)
    coords = []
    symbols = []
    for atom in mol.GetAtoms():
        symbol = normalize_element_symbol(atom.GetSymbol())
        if is_hydrogen_symbol(symbol):
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        coords.append([float(pos.x), float(pos.y), float(pos.z)])
        symbols.append(symbol)
    if not coords:
        raise ValueError(f"no heavy atoms found in {path}")
    return np.asarray(coords, dtype=np.float32), symbols


def make_name_to_pose_map(
    selected_csv: Path,
    round_dir: Optional[Path],
    path_columns: Sequence[str],
    name_column: str,
) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    rows = read_csv_rows(selected_csv)
    for row in rows:
        name = nonempty(row.get(name_column, "")) or nonempty(row.get("pose_name", ""))
        if not name:
            continue
        pose_path = choose_pose_path(row, path_columns, selected_csv, round_dir)
        if pose_path is not None:
            mapping[name] = pose_path
    return mapping


def split_npz_ligands(npz_path: Path) -> List[Tuple[str, np.ndarray]]:
    data = np.load(npz_path, allow_pickle=True)
    required = ["names", "lig_coords", "lig_mask"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"NPZ is missing required keys: {missing}")
    names = np.asarray(data["names"]).astype(str)
    coords = np.asarray(data["lig_coords"], dtype=np.float32)
    mask = np.asarray(data["lig_mask"])
    out = []
    for idx in sorted(int(i) for i in np.unique(mask)):
        name = names[idx] if idx < len(names) else f"ligand_{idx}"
        out.append((str(name), coords[mask == idx]))
    return out


def compare_coords(npz_coords: np.ndarray, sdf_coords: np.ndarray) -> Tuple[str, str, str]:
    if npz_coords.shape != sdf_coords.shape:
        raise ValueError(f"shape mismatch: NPZ {npz_coords.shape}, SDF {sdf_coords.shape}")
    diff = npz_coords.astype(np.float64) - sdf_coords.astype(np.float64)
    per_atom = np.sqrt(np.sum(diff * diff, axis=1))
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    max_atom_dist = float(np.max(per_atom))
    max_abs = float(np.max(np.abs(diff)))
    return f"{rmsd:.8g}", f"{max_atom_dist:.8g}", f"{max_abs:.8g}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate NPZ ligand heavy-atom coordinates against selected pose SDFs.")
    parser.add_argument("--npz", type=Path, required=True, help="Input DiffSBDD split NPZ, e.g. train.npz")
    parser.add_argument("--selected_csv", type=Path, required=True, help="selected_best_poses.csv used to build the NPZ")
    parser.add_argument("--round_dir", type=Path, default=None, help="Round directory for resolving relative paths")
    parser.add_argument("--out_csv", type=Path, required=True, help="Output validation CSV")
    parser.add_argument("--pose_path_columns", default="shape_pose_file,pose_file", help="Comma-separated pose path columns")
    parser.add_argument("--name_column", default="pose_name", help="CSV column matching NPZ names")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Max atom-distance tolerance in Angstrom")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.npz = args.npz.resolve()
    args.selected_csv = args.selected_csv.resolve()
    args.out_csv = args.out_csv.resolve()
    if args.round_dir is not None:
        args.round_dir = args.round_dir.resolve()
    path_columns = [x.strip() for x in str(args.pose_path_columns).split(",") if x.strip()]

    name_to_pose = make_name_to_pose_map(args.selected_csv, args.round_dir, path_columns, args.name_column)
    npz_ligands = split_npz_ligands(args.npz)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "pose_file",
        "n_heavy_atoms_npz",
        "n_heavy_atoms_sdf",
        "rmsd_same_order",
        "max_atom_distance_same_order",
        "max_abs_coordinate_difference",
        "status",
        "message",
    ]
    ok_count = 0
    fail_count = 0
    with args.out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for name, npz_coords in npz_ligands:
            row = {
                "name": name,
                "pose_file": "",
                "n_heavy_atoms_npz": str(npz_coords.shape[0]),
                "n_heavy_atoms_sdf": "",
                "rmsd_same_order": "",
                "max_atom_distance_same_order": "",
                "max_abs_coordinate_difference": "",
                "status": "failed",
                "message": "",
            }
            try:
                pose_path = name_to_pose.get(name)
                if pose_path is None and "__dup" in name:
                    pose_path = name_to_pose.get(name.split("__dup", 1)[0])
                if pose_path is None:
                    raise KeyError(f"no selected CSV row found for NPZ name {name}")
                row["pose_file"] = str(pose_path)
                sdf_coords, _symbols = heavy_coords_from_sdf(pose_path)
                row["n_heavy_atoms_sdf"] = str(sdf_coords.shape[0])
                rmsd, max_atom_dist, max_abs = compare_coords(npz_coords, sdf_coords)
                row["rmsd_same_order"] = rmsd
                row["max_atom_distance_same_order"] = max_atom_dist
                row["max_abs_coordinate_difference"] = max_abs
                if float(max_atom_dist) <= args.tolerance:
                    row["status"] = "ok"
                    ok_count += 1
                else:
                    row["status"] = "failed"
                    row["message"] = f"max atom distance exceeds tolerance {args.tolerance}"
                    fail_count += 1
            except Exception as exc:
                row["status"] = "failed"
                row["message"] = f"{type(exc).__name__}: {exc}"
                fail_count += 1
            writer.writerow(row)

    print(f"Validated {len(npz_ligands)} NPZ ligand examples")
    print(f"OK: {ok_count}")
    print(f"Failed: {fail_count}")
    print(f"Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()