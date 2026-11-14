"""
Prepare DiffSBDD fine-tuning data from selected active-learning docked poses.

This version is intentionally checkpoint-compatible with the released
crossdocked_fullatom_cond.ckpt that expects:

    ligand feature dimension = 3 xyz + 10 atom classes = 13

Therefore this script writes exactly 10 atom classes:

    C, N, O, S, B, Br, Cl, P, I, F

No "others" class is written.

Important policy:
    - ligand hydrogens are skipped
    - pocket hydrogens are skipped
    - ligand heavy-atom coordinates are copied from the selected docked SDF
    - pocket heavy-atom coordinates are copied from the receptor PDB
    - the receptor pocket is defined once and then reused for every example
    - the fixed pocket must be supplied using the same --ref_ligand or
      --resi_list definition used during DiffSBDD sampling
    - no ligand re-embedding
    - no optimization
    - no alignment
    - no charge features
    - no SDF property features
    - test.npz is optional; a normal fit-only run may contain only train.npz
      and val.npz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from rdkit import Chem
except ImportError as exc:
    raise SystemExit("RDKit is required in the DiffSBDD environment.") from exc

try:
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import is_aa
except ImportError as exc:
    raise SystemExit("Biopython is required in the DiffSBDD environment.") from exc

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    gaussian_filter = None


ATOM_CLASSES = ["C", "N", "O", "S", "B", "Br", "Cl", "P", "I", "F"]
ATOM_ENCODER = {symbol: idx for idx, symbol in enumerate(ATOM_CLASSES)}
EXPECTED_ONE_HOT_DIM = 10


@dataclass
class SelectedPoseRecord:
    row_index: int
    name: str
    pose_path: Optional[Path]
    pose_path_column: str
    smiles: str
    parent_index: str = ""
    parent_name: str = ""
    variant_name: str = ""
    pose_name: str = ""
    docking_score: str = ""
    interaction_similarity: str = ""
    required_interactions_pass: str = ""
    shape_tanimoto_similarity: str = ""
    source_csv: str = ""


@dataclass
class ProcessedExample:
    record: SelectedPoseRecord
    lig_coords: np.ndarray
    lig_one_hot: np.ndarray
    pocket_coords: np.ndarray
    pocket_one_hot: np.ndarray
    pocket_ids: List[str]
    regenerated_smiles_noh: str
    input_lig_atom_count: int
    input_lig_h_count: int
    ligand_formal_charge_sum: int
    num_lig_atoms_noh: int
    input_pocket_h_skipped: int
    num_pocket_atoms_noh: int
    ligand_atom_symbols: List[str]
    pocket_atom_symbols: List[str]


@dataclass
class FixedPocket:
    source_type: str
    source_value: str
    dist_cutoff: Optional[float]
    reference_atom_count: int
    residues: List
    residue_ids: List[str]
    coords: np.ndarray
    one_hot: np.ndarray
    atom_symbols: List[str]
    pocket_h_skipped: int


@dataclass
class ManifestRow:
    row_index: int
    name: str
    split_membership: str
    parent_index: str
    parent_name: str
    variant_name: str
    pose_name: str
    pose_file_used: str
    pose_path_column: str
    parent_smiles_noh: str
    regenerated_pose_smiles_noh: str
    smiles_match: str
    input_lig_atom_count: str
    ligand_h_removed: str
    ligand_formal_charge_sum_ignored: str
    num_lig_atoms_noh: str
    pocket_h_skipped: str
    num_pocket_atoms_noh: str
    num_pocket_residues: str
    docking_score: str
    interaction_similarity: str
    required_interactions_pass: str
    shape_tanimoto_similarity: str
    status: str
    message: str


def nonempty(value: Optional[str]) -> str:
    if value is None:
        return ""
    return str(value).strip()


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def fraction(value: str) -> float:
    parsed = float(value)
    if parsed < 0 or parsed > 1:
        raise argparse.ArgumentTypeError("fraction must be between 0 and 1")
    return parsed


def is_truthy_csv_value(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def normalize_element_symbol(symbol: str, atom_name: str = "") -> str:
    text = nonempty(symbol)
    if text:
        text = text.strip()
        if len(text) == 1:
            return text.upper()
        return text[0].upper() + text[1:].lower()

    name = nonempty(atom_name).replace(" ", "")
    name = "".join(ch for ch in name if ch.isalpha())
    if not name:
        return ""

    upper = name.upper()
    if upper.startswith("CL"):
        return "Cl"
    if upper.startswith("BR"):
        return "Br"
    return upper[0]


def is_hydrogen_symbol(symbol: str) -> bool:
    return normalize_element_symbol(symbol) in {"H", "D", "T"}


def one_hot_for_supported_symbol(symbol: str) -> np.ndarray:
    symbol = normalize_element_symbol(symbol)
    if symbol not in ATOM_ENCODER:
        raise ValueError(
            f"Unsupported atom type {symbol!r}. "
            f"This checkpoint-compatible script only allows: {ATOM_CLASSES}. "
            "No 'others' class is allowed for this checkpoint."
        )

    arr = np.zeros(EXPECTED_ONE_HOT_DIM, dtype=np.float32)
    arr[ATOM_ENCODER[symbol]] = 1.0
    return arr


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


def choose_pose_path(
    row: Dict[str, str],
    path_columns: Sequence[str],
    selected_csv: Path,
    round_dir: Optional[Path],
) -> Tuple[Optional[Path], str]:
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
                return path, col

    return None, ""


def unique_name(base_name: str, seen: Dict[str, int]) -> str:
    base_name = nonempty(base_name) or "selected_pose"
    if base_name not in seen:
        seen[base_name] = 1
        return base_name
    seen[base_name] += 1
    return f"{base_name}__dup{seen[base_name]}"


def collect_selected_records(
    selected_csv: Path,
    round_dir: Optional[Path],
    path_columns: Sequence[str],
    smiles_column: str,
    name_column: str,
    require_selected_topk: bool,
) -> List[SelectedPoseRecord]:
    rows = read_csv_rows(selected_csv)
    records: List[SelectedPoseRecord] = []
    seen_names: Dict[str, int] = {}

    for idx, row in enumerate(rows):
        if require_selected_topk and "variant_selected_topk" in row:
            if not is_truthy_csv_value(row.get("variant_selected_topk", "")):
                continue

        pose_path, pose_path_column = choose_pose_path(
            row=row,
            path_columns=path_columns,
            selected_csv=selected_csv,
            round_dir=round_dir,
        )

        smiles = nonempty(row.get(smiles_column, ""))
        raw_name = nonempty(row.get(name_column, "")) or nonempty(row.get("pose_name", ""))
        name = unique_name(raw_name, seen_names)

        records.append(
            SelectedPoseRecord(
                row_index=idx,
                name=name,
                pose_path=pose_path,
                pose_path_column=pose_path_column,
                smiles=smiles,
                parent_index=nonempty(row.get("parent_index", "")),
                parent_name=nonempty(row.get("parent_name", "")),
                variant_name=nonempty(row.get("variant_name", "")),
                pose_name=nonempty(row.get("pose_name", "")),
                docking_score=nonempty(row.get("docking_score", "")),
                interaction_similarity=nonempty(row.get("interaction_similarity", "")),
                required_interactions_pass=nonempty(row.get("required_interactions_pass", "")),
                shape_tanimoto_similarity=nonempty(row.get("shape_tanimoto_similarity", "")),
                source_csv=str(selected_csv),
            )
        )

    return records


def load_first_mol_from_sdf(path: Path) -> Chem.Mol:
    if not path.exists():
        raise FileNotFoundError(f"pose file does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"pose path is not a file: {path}")

    lower_name = path.name.lower()
    suffixes = [s.lower() for s in path.suffixes]
    is_gz = suffixes[-2:] == [".sdf", ".gz"] or lower_name.endswith(".sdfgz")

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
        raise ValueError(f"molecule has no conformer coordinates: {path}")

    return mol


def sanitize_copy_for_smiles(mol: Chem.Mol) -> Optional[Chem.Mol]:
    try:
        mol_copy = Chem.Mol(mol)
        Chem.SanitizeMol(mol_copy)
        return mol_copy
    except Exception:
        return None


def canonical_smiles_noh_from_pose(mol: Chem.Mol) -> str:
    try:
        mol_copy = Chem.Mol(mol)
        Chem.SanitizeMol(mol_copy)
        mol_noh = Chem.RemoveHs(mol_copy, sanitize=False)
        mol_for_smiles = sanitize_copy_for_smiles(mol_noh)
        if mol_for_smiles is None:
            return ""
        return Chem.MolToSmiles(mol_for_smiles, canonical=True, isomericSmiles=True)
    except Exception:
        return ""


def finite_array_or_raise(array: np.ndarray, label: str) -> None:
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{label} must have shape [n_atoms, 3], found {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{label} contains zero atoms")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} contains non-finite coordinates")


def ligand_arrays_from_original_pose(
    mol: Chem.Mol,
) -> Tuple[np.ndarray, np.ndarray, List[str], str, int, int, int]:
    """Extract ligand heavy atoms directly from the docked pose conformer."""
    conf = mol.GetConformer(0)

    coords: List[List[float]] = []
    one_hot: List[np.ndarray] = []
    symbols: List[str] = []

    input_atom_count = int(mol.GetNumAtoms())
    h_count = 0
    formal_charge_sum = 0

    for atom in mol.GetAtoms():
        symbol = normalize_element_symbol(atom.GetSymbol())

        if is_hydrogen_symbol(symbol):
            h_count += 1
            continue

        if symbol not in ATOM_ENCODER:
            raise ValueError(
                f"Unsupported ligand atom type {symbol!r}. "
                f"Allowed atom types for this checkpoint are {ATOM_CLASSES}."
            )

        formal_charge_sum += int(atom.GetFormalCharge())

        pos = conf.GetAtomPosition(atom.GetIdx())
        coords.append([float(pos.x), float(pos.y), float(pos.z)])
        one_hot.append(one_hot_for_supported_symbol(symbol))
        symbols.append(symbol)

    coords_array = np.asarray(coords, dtype=np.float32)
    one_hot_array = np.asarray(one_hot, dtype=np.float32)

    finite_array_or_raise(coords_array, "lig_coords")

    if one_hot_array.shape != (coords_array.shape[0], EXPECTED_ONE_HOT_DIM):
        raise ValueError(
            f"lig_one_hot has wrong shape {one_hot_array.shape}; "
            f"expected ({coords_array.shape[0]}, {EXPECTED_ONE_HOT_DIM})"
        )

    regenerated = canonical_smiles_noh_from_pose(mol)

    return (
        coords_array,
        one_hot_array,
        symbols,
        regenerated,
        input_atom_count,
        h_count,
        formal_charge_sum,
    )


def load_receptor_model(receptor_pdb: Path):
    if not receptor_pdb.exists():
        raise FileNotFoundError(f"receptor PDB does not exist: {receptor_pdb}")
    if not receptor_pdb.is_file():
        raise FileNotFoundError(f"receptor PDB path is not a file: {receptor_pdb}")

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("receptor", str(receptor_pdb))

    try:
        return next(structure.get_models())
    except StopIteration as exc:
        raise ValueError(f"no model found in receptor PDB: {receptor_pdb}") from exc


def atom_is_hydrogen(atom) -> bool:
    symbol = normalize_element_symbol(getattr(atom, "element", ""), atom.get_name())
    return is_hydrogen_symbol(symbol)


def residue_heavy_atom_coords(residue) -> np.ndarray:
    coords = []
    for atom in residue.get_atoms():
        if atom_is_hydrogen(atom):
            continue

        symbol = normalize_element_symbol(getattr(atom, "element", ""), atom.get_name())
        if symbol not in ATOM_ENCODER:
            raise ValueError(
                f"Unsupported pocket atom type {symbol!r} in residue "
                f"{residue.get_resname()} {residue.id}. "
                f"Allowed atom types are {ATOM_CLASSES}."
            )

        coords.append(atom.get_coord())

    if not coords:
        return np.zeros((0, 3), dtype=np.float32)

    return np.asarray(coords, dtype=np.float32)


def residue_id_string(residue) -> str:
    chain_id = str(residue.parent.id).strip() or "_"
    res_id = int(residue.id[1])
    insertion_code = str(residue.id[2]).strip()

    if insertion_code:
        return f"{chain_id}:{res_id}{insertion_code}"
    return f"{chain_id}:{res_id}"


def parse_residue_selector(selector: str) -> Tuple[str, int, str]:
    text = nonempty(selector)

    match = re.fullmatch(r"([^:]+):(-?\d+)(?::([^:]+))?", text)
    if match:
        chain_id = match.group(1)
        resnum = int(match.group(2))
        insertion_code = nonempty(match.group(3))
        if chain_id == "_":
            chain_id = " "
        return chain_id, resnum, insertion_code

    match = re.fullmatch(r"([^:]+):(-?\d+)([A-Za-z])", text)
    if match:
        chain_id = match.group(1)
        resnum = int(match.group(2))
        insertion_code = match.group(3)
        if chain_id == "_":
            chain_id = " "
        return chain_id, resnum, insertion_code

    raise ValueError(
        f"Bad residue selector {selector!r}. Use CHAIN:RESNUM, for example A:114, "
        "or CHAIN:RESNUM:ICODE for an insertion code."
    )


def find_residue_by_selector(
    receptor_model,
    selector: str,
    require_standard_aa: bool,
):
    chain_id, resnum, insertion_code = parse_residue_selector(selector)
    matches = []

    for residue in receptor_model.get_residues():
        residue_chain = str(residue.parent.id)
        residue_resnum = int(residue.id[1])
        residue_icode = str(residue.id[2]).strip()

        if residue_chain != chain_id:
            continue
        if residue_resnum != resnum:
            continue
        if insertion_code and residue_icode != insertion_code:
            continue
        if require_standard_aa and not is_aa(residue, standard=True):
            continue

        matches.append(residue)

    if not matches:
        aa_text = " standard amino-acid" if require_standard_aa else ""
        raise ValueError(
            f"Could not find{aa_text} residue {selector!r} in the receptor PDB."
        )

    if len(matches) == 1:
        return matches[0]

    if not require_standard_aa:
        non_aa = [res for res in matches if not is_aa(res, standard=True)]
        if len(non_aa) == 1:
            return non_aa[0]

    labels = [
        f"{residue_id_string(res)}:{res.get_resname()}:{res.id[0]}"
        for res in matches
    ]
    raise ValueError(
        f"Residue selector {selector!r} is ambiguous in the receptor PDB: {labels}"
    )


def nonhydrogen_coords_from_biopython_residue(residue) -> np.ndarray:
    coords = []

    for atom in residue.get_atoms():
        if atom_is_hydrogen(atom):
            continue
        coords.append(atom.get_coord())

    if not coords:
        raise ValueError(
            f"Reference residue {residue_id_string(residue)} contains zero non-hydrogen atoms."
        )

    coords_array = np.asarray(coords, dtype=np.float32)
    finite_array_or_raise(coords_array, "reference_ligand_coords")
    return coords_array


def heavy_coords_from_reference_sdf(path: Path) -> np.ndarray:
    mol = load_first_mol_from_sdf(path)
    conf = mol.GetConformer(0)
    coords: List[List[float]] = []

    for atom in mol.GetAtoms():
        if is_hydrogen_symbol(atom.GetSymbol()):
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        coords.append([float(pos.x), float(pos.y), float(pos.z)])

    if not coords:
        raise ValueError(f"Reference ligand contains zero heavy atoms: {path}")

    coords_array = np.asarray(coords, dtype=np.float32)
    finite_array_or_raise(coords_array, "reference_ligand_coords")
    return coords_array


def select_pocket_residues_by_distance(
    receptor_model,
    reference_coords: np.ndarray,
    dist_cutoff: float,
) -> List:
    pocket_residues = []
    cutoff_sq = float(dist_cutoff) ** 2

    for residue in receptor_model.get_residues():
        if not is_aa(residue, standard=True):
            continue

        coords = residue_heavy_atom_coords(residue)
        if coords.shape[0] == 0:
            continue

        diff = coords[:, None, :] - reference_coords[None, :, :]
        min_dist_sq = np.min(np.sum(diff * diff, axis=-1))

        if float(min_dist_sq) < cutoff_sq:
            pocket_residues.append(residue)

    return pocket_residues


def resolve_explicit_pocket_residues(
    receptor_model,
    residue_selectors: Sequence[str],
) -> List:
    residues = []
    seen = set()

    for selector in residue_selectors:
        residue = find_residue_by_selector(
            receptor_model=receptor_model,
            selector=selector,
            require_standard_aa=True,
        )
        key = (
            str(residue.parent.id),
            int(residue.id[1]),
            str(residue.id[2]).strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        residues.append(residue)

    if not residues:
        raise ValueError("--resi_list did not resolve to any standard amino-acid residues.")

    return residues


def pocket_arrays_from_residues(
    pocket_residues: Sequence,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], int]:
    coords: List[np.ndarray] = []
    one_hot: List[np.ndarray] = []
    symbols: List[str] = []
    pocket_ids: List[str] = []
    h_skipped = 0

    for residue in pocket_residues:
        pocket_ids.append(residue_id_string(residue))

        for atom in residue.get_atoms():
            if atom_is_hydrogen(atom):
                h_skipped += 1
                continue

            symbol = normalize_element_symbol(getattr(atom, "element", ""), atom.get_name())

            if symbol not in ATOM_ENCODER:
                raise ValueError(
                    f"Unsupported pocket atom type {symbol!r} in residue "
                    f"{residue.get_resname()} {residue.id}. "
                    f"Allowed atom types are {ATOM_CLASSES}."
                )

            coords.append(atom.get_coord().astype(np.float32))
            one_hot.append(one_hot_for_supported_symbol(symbol))
            symbols.append(symbol)

    if not coords:
        raise ValueError("selected pocket contains zero heavy atoms")

    coords_array = np.asarray(coords, dtype=np.float32)
    one_hot_array = np.asarray(one_hot, dtype=np.float32)

    finite_array_or_raise(coords_array, "pocket_coords")

    if one_hot_array.shape != (coords_array.shape[0], EXPECTED_ONE_HOT_DIM):
        raise ValueError(
            f"pocket_one_hot has wrong shape {one_hot_array.shape}; "
            f"expected ({coords_array.shape[0]}, {EXPECTED_ONE_HOT_DIM})"
        )

    return coords_array, one_hot_array, pocket_ids, symbols, h_skipped


def build_fixed_pocket(
    receptor_model,
    ref_ligand: Optional[str],
    resi_list: Optional[Sequence[str]],
    dist_cutoff: float,
) -> FixedPocket:
    if bool(ref_ligand) == bool(resi_list):
        raise ValueError("Provide exactly one of --ref_ligand or --resi_list.")

    source_type: str
    source_value: str
    reference_atom_count = 0
    pocket_dist_cutoff: Optional[float] = None

    if resi_list:
        residues = resolve_explicit_pocket_residues(
            receptor_model=receptor_model,
            residue_selectors=resi_list,
        )
        source_type = "explicit_residue_list"
        source_value = " ".join(str(x) for x in resi_list)

    else:
        ref_text = nonempty(ref_ligand)
        ref_path = Path(ref_text).expanduser()

        if ref_path.is_file():
            ref_path = ref_path.resolve()
            reference_coords = heavy_coords_from_reference_sdf(ref_path)
            source_type = "reference_ligand_sdf"
            source_value = str(ref_path)
        else:
            lower_ref = ref_text.lower()
            if lower_ref.endswith((".sdf", ".sd", ".sdf.gz", ".sd.gz", ".sdfgz")):
                raise FileNotFoundError(f"Reference ligand file does not exist: {ref_path}")

            reference_residue = find_residue_by_selector(
                receptor_model=receptor_model,
                selector=ref_text,
                require_standard_aa=False,
            )
            reference_coords = nonhydrogen_coords_from_biopython_residue(
                reference_residue
            )
            source_type = "reference_ligand_pdb_residue"
            source_value = (
                f"{residue_id_string(reference_residue)}:"
                f"{reference_residue.get_resname()}"
            )

        reference_atom_count = int(reference_coords.shape[0])
        pocket_dist_cutoff = float(dist_cutoff)
        residues = select_pocket_residues_by_distance(
            receptor_model=receptor_model,
            reference_coords=reference_coords,
            dist_cutoff=dist_cutoff,
        )

        if not residues:
            raise ValueError(
                f"No standard amino-acid residues were found within {dist_cutoff} A "
                f"of the fixed reference ligand {ref_text!r}."
            )

    (
        pocket_coords,
        pocket_one_hot,
        pocket_ids,
        pocket_symbols,
        pocket_h_skipped,
    ) = pocket_arrays_from_residues(residues)

    return FixedPocket(
        source_type=source_type,
        source_value=source_value,
        dist_cutoff=pocket_dist_cutoff,
        reference_atom_count=reference_atom_count,
        residues=list(residues),
        residue_ids=list(pocket_ids),
        coords=pocket_coords,
        one_hot=pocket_one_hot,
        atom_symbols=list(pocket_symbols),
        pocket_h_skipped=int(pocket_h_skipped),
    )


def fixed_pocket_payload(
    fixed_pocket: FixedPocket,
    receptor_pdb: Path,
) -> Dict[str, object]:
    atom_counts = {key: 0 for key in ATOM_CLASSES}
    for symbol in fixed_pocket.atom_symbols:
        atom_counts[symbol] = atom_counts.get(symbol, 0) + 1

    return {
        "policy": "fixed_for_all_training_examples",
        "receptor_pdb": str(receptor_pdb),
        "source_type": fixed_pocket.source_type,
        "source_value": fixed_pocket.source_value,
        "dist_cutoff": fixed_pocket.dist_cutoff,
        "reference_atom_count": fixed_pocket.reference_atom_count,
        "residue_ids": fixed_pocket.residue_ids,
        "num_residues": len(fixed_pocket.residue_ids),
        "num_heavy_atoms": int(fixed_pocket.coords.shape[0]),
        "pocket_hydrogens_skipped_per_example": fixed_pocket.pocket_h_skipped,
        "pocket_atom_counts_per_example": atom_counts,
    }


def write_fixed_pocket_definition(
    path: Path,
    fixed_pocket: FixedPocket,
    receptor_pdb: Path,
) -> None:
    with path.open("w") as handle:
        json.dump(
            fixed_pocket_payload(fixed_pocket, receptor_pdb),
            handle,
            indent=2,
        )


def process_record(
    record: SelectedPoseRecord,
    fixed_pocket: FixedPocket,
) -> ProcessedExample:
    if record.pose_path is None:
        raise ValueError("missing pose path in selected CSV")
    if not record.smiles:
        raise ValueError("missing parent_smiles_noh in selected CSV")

    mol = load_first_mol_from_sdf(record.pose_path)

    (
        lig_coords,
        lig_one_hot,
        ligand_symbols,
        regenerated_smiles_noh,
        input_lig_atom_count,
        input_lig_h_count,
        ligand_formal_charge_sum,
    ) = ligand_arrays_from_original_pose(mol)

    return ProcessedExample(
        record=record,
        lig_coords=lig_coords,
        lig_one_hot=lig_one_hot,
        pocket_coords=fixed_pocket.coords,
        pocket_one_hot=fixed_pocket.one_hot,
        pocket_ids=fixed_pocket.residue_ids,
        regenerated_smiles_noh=regenerated_smiles_noh,
        input_lig_atom_count=input_lig_atom_count,
        input_lig_h_count=input_lig_h_count,
        ligand_formal_charge_sum=ligand_formal_charge_sum,
        num_lig_atoms_noh=int(lig_coords.shape[0]),
        input_pocket_h_skipped=fixed_pocket.pocket_h_skipped,
        num_pocket_atoms_noh=int(fixed_pocket.coords.shape[0]),
        ligand_atom_symbols=ligand_symbols,
        pocket_atom_symbols=fixed_pocket.atom_symbols,
    )


def _allocate_random_split_counts(
    n: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
) -> Dict[str, int]:
    """Allocate nonempty requested splits, allowing test=0.

    Train and validation are mandatory for fit-only fine-tuning. Test is
    optional and is created only when test_fraction > 0.
    """
    fractions = {
        "train": float(train_fraction),
        "val": float(val_fraction),
        "test": float(test_fraction),
    }
    total = sum(fractions.values())
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train_fraction + val_fraction + test_fraction must equal 1.0")
    if fractions["train"] <= 0 or fractions["val"] <= 0:
        raise ValueError("random split requires train_fraction > 0 and val_fraction > 0")

    requested = [name for name, frac in fractions.items() if frac > 0]
    if n < len(requested):
        raise ValueError(
            f"random split needs at least {len(requested)} processed examples for "
            f"the requested nonempty splits {requested}; found {n}."
        )

    # Largest-remainder allocation from the full requested fractions. This
    # gives exact 900/100/0 for n=1000 and 0.9/0.1/0.0, while the correction
    # below protects small datasets from an empty requested split.
    quotas = {name: n * fractions[name] for name in fractions}
    counts = {name: int(math.floor(quotas[name])) for name in fractions}
    leftovers = n - sum(counts.values())
    order = sorted(
        fractions,
        key=lambda name: (quotas[name] - counts[name], fractions[name]),
        reverse=True,
    )
    for name in order[:leftovers]:
        counts[name] += 1

    # Ensure each positive-fraction split has at least one example. Transfer
    # from the currently largest donor rather than duplicating examples.
    for name in requested:
        if counts[name] > 0:
            continue
        donors = sorted(
            (candidate for candidate in requested if counts[candidate] > 1),
            key=lambda candidate: (counts[candidate], fractions[candidate]),
            reverse=True,
        )
        if not donors:
            raise ValueError(
                f"cannot create nonempty requested split {name!r} from n={n}: {counts}"
            )
        donor = donors[0]
        counts[donor] -= 1
        counts[name] += 1

    if counts["train"] <= 0 or counts["val"] <= 0:
        raise RuntimeError(f"internal split allocation error: {counts}")
    if test_fraction == 0 and counts["test"] != 0:
        raise RuntimeError(f"test split should be absent when test_fraction=0: {counts}")
    if sum(counts.values()) != n:
        raise RuntimeError(f"split allocation does not sum to n={n}: {counts}")
    return counts


def split_indices(
    n: int,
    policy: str,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
    random_seed: int,
) -> Dict[str, List[int]]:
    if n <= 0:
        raise ValueError("no processed examples available for splitting")

    all_indices = list(range(n))

    if policy in {"duplicate_all", "smoke_test_duplicate_all"}:
        return {"train": all_indices, "val": all_indices, "test": all_indices}

    if policy == "train_only":
        # Retained for backward compatibility. DiffSBDD fit requires validation,
        # so this historical policy duplicates the data into train and val. It
        # does not create a test split in the updated fit-only workflow.
        return {"train": all_indices, "val": all_indices, "test": []}

    if policy != "random":
        raise ValueError(f"unknown split_policy: {policy}")

    counts = _allocate_random_split_counts(
        n=n,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
    )

    rng = random.Random(random_seed)
    indices = list(range(n))
    rng.shuffle(indices)

    train_end = counts["train"]
    val_end = train_end + counts["val"]
    test_end = val_end + counts["test"]

    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:test_end],
    }


def concatenate_split(
    examples: Sequence[ProcessedExample],
    indices: Sequence[int],
) -> Dict[str, np.ndarray]:
    if not indices:
        raise ValueError("cannot write an empty DiffSBDD split")

    names: List[str] = []
    lig_coords: List[np.ndarray] = []
    lig_one_hot: List[np.ndarray] = []
    lig_mask: List[np.ndarray] = []
    pocket_coords: List[np.ndarray] = []
    pocket_one_hot: List[np.ndarray] = []
    pocket_mask: List[np.ndarray] = []

    for local_idx, example_index in enumerate(indices):
        example = examples[example_index]

        names.append(example.record.name)

        if example.lig_one_hot.shape[1] != EXPECTED_ONE_HOT_DIM:
            raise ValueError(
                f"{example.record.name} ligand one-hot dimension is "
                f"{example.lig_one_hot.shape[1]}, expected {EXPECTED_ONE_HOT_DIM}"
            )

        if example.pocket_one_hot.shape[1] != EXPECTED_ONE_HOT_DIM:
            raise ValueError(
                f"{example.record.name} pocket one-hot dimension is "
                f"{example.pocket_one_hot.shape[1]}, expected {EXPECTED_ONE_HOT_DIM}"
            )

        lig_coords.append(example.lig_coords)
        lig_one_hot.append(example.lig_one_hot)
        lig_mask.append(np.full(example.lig_coords.shape[0], local_idx, dtype=np.int64))

        pocket_coords.append(example.pocket_coords)
        pocket_one_hot.append(example.pocket_one_hot)
        pocket_mask.append(np.full(example.pocket_coords.shape[0], local_idx, dtype=np.int64))

    data = {
        "names": np.asarray(names, dtype=str),
        "lig_coords": np.concatenate(lig_coords, axis=0).astype(np.float32),
        "lig_one_hot": np.concatenate(lig_one_hot, axis=0).astype(np.float32),
        "lig_mask": np.concatenate(lig_mask, axis=0).astype(np.int64),
        "pocket_coords": np.concatenate(pocket_coords, axis=0).astype(np.float32),
        "pocket_one_hot": np.concatenate(pocket_one_hot, axis=0).astype(np.float32),
        "pocket_mask": np.concatenate(pocket_mask, axis=0).astype(np.int64),
    }

    if data["lig_one_hot"].shape[1] != EXPECTED_ONE_HOT_DIM:
        raise ValueError(
            f"Final lig_one_hot dimension is {data['lig_one_hot'].shape[1]}, "
            f"expected {EXPECTED_ONE_HOT_DIM}"
        )

    if data["pocket_one_hot"].shape[1] != EXPECTED_ONE_HOT_DIM:
        raise ValueError(
            f"Final pocket_one_hot dimension is {data['pocket_one_hot'].shape[1]}, "
            f"expected {EXPECTED_ONE_HOT_DIM}"
        )

    return data


def save_npz(path: Path, split_data: Dict[str, np.ndarray]) -> None:
    np.savez(
        path,
        names=split_data["names"],
        lig_coords=split_data["lig_coords"],
        lig_one_hot=split_data["lig_one_hot"],
        lig_mask=split_data["lig_mask"],
        pocket_coords=split_data["pocket_coords"],
        pocket_one_hot=split_data["pocket_one_hot"],
        pocket_mask=split_data["pocket_mask"],
    )


def get_n_nodes(
    lig_mask: np.ndarray,
    pocket_mask: np.ndarray,
    smooth_sigma: Optional[float],
) -> np.ndarray:
    idx_lig, n_nodes_lig = np.unique(lig_mask, return_counts=True)
    idx_pocket, n_nodes_pocket = np.unique(pocket_mask, return_counts=True)

    if not np.all(idx_lig == idx_pocket):
        raise ValueError("lig_mask and pocket_mask contain different example indices")

    joint_histogram = np.zeros(
        (int(np.max(n_nodes_lig)) + 1, int(np.max(n_nodes_pocket)) + 1),
        dtype=np.float32,
    )

    for nlig, npocket in zip(n_nodes_lig, n_nodes_pocket):
        joint_histogram[int(nlig), int(npocket)] += 1.0

    if smooth_sigma is not None and smooth_sigma > 0:
        if gaussian_filter is None:
            raise RuntimeError(
                "scipy is required for histogram smoothing. "
                "Use --smooth_sigma 0 to disable smoothing."
            )

        joint_histogram = gaussian_filter(
            joint_histogram,
            sigma=float(smooth_sigma),
            order=0,
            mode="constant",
            cval=0.0,
            truncate=4.0,
        ).astype(np.float32)

    return joint_histogram


def smiles_match(csv_smiles: str, regenerated_smiles: str) -> str:
    if not csv_smiles or not regenerated_smiles:
        return "unknown"

    try:
        csv_mol = Chem.MolFromSmiles(csv_smiles)
        regen_mol = Chem.MolFromSmiles(regenerated_smiles)

        if csv_mol is None or regen_mol is None:
            return "unknown"

        csv_can = Chem.MolToSmiles(csv_mol, canonical=True, isomericSmiles=True)
        regen_can = Chem.MolToSmiles(regen_mol, canonical=True, isomericSmiles=True)

        return "true" if csv_can == regen_can else "false"
    except Exception:
        return "unknown"


def split_membership_for_example(example_index: int, splits: Dict[str, List[int]]) -> str:
    member = [name for name, values in splits.items() if example_index in values]
    return ";".join(member)


def pose_file_string(record: SelectedPoseRecord) -> str:
    return "" if record.pose_path is None else str(record.pose_path)


def failure_row(record: SelectedPoseRecord, message: str) -> ManifestRow:
    return ManifestRow(
        row_index=record.row_index,
        name=record.name,
        split_membership="",
        parent_index=record.parent_index,
        parent_name=record.parent_name,
        variant_name=record.variant_name,
        pose_name=record.pose_name,
        pose_file_used=pose_file_string(record),
        pose_path_column=record.pose_path_column,
        parent_smiles_noh=record.smiles,
        regenerated_pose_smiles_noh="",
        smiles_match="unknown",
        input_lig_atom_count="",
        ligand_h_removed="",
        ligand_formal_charge_sum_ignored="",
        num_lig_atoms_noh="",
        pocket_h_skipped="",
        num_pocket_atoms_noh="",
        num_pocket_residues="",
        docking_score=record.docking_score,
        interaction_similarity=record.interaction_similarity,
        required_interactions_pass=record.required_interactions_pass,
        shape_tanimoto_similarity=record.shape_tanimoto_similarity,
        status="failed",
        message=message,
    )


def write_manifest(
    path: Path,
    examples: Sequence[ProcessedExample],
    failures: Sequence[ManifestRow],
    splits: Dict[str, List[int]],
) -> None:
    rows: List[ManifestRow] = []

    for i, example in enumerate(examples):
        record = example.record

        rows.append(
            ManifestRow(
                row_index=record.row_index,
                name=record.name,
                split_membership=split_membership_for_example(i, splits),
                parent_index=record.parent_index,
                parent_name=record.parent_name,
                variant_name=record.variant_name,
                pose_name=record.pose_name,
                pose_file_used=pose_file_string(record),
                pose_path_column=record.pose_path_column,
                parent_smiles_noh=record.smiles,
                regenerated_pose_smiles_noh=example.regenerated_smiles_noh,
                smiles_match=smiles_match(record.smiles, example.regenerated_smiles_noh),
                input_lig_atom_count=str(example.input_lig_atom_count),
                ligand_h_removed=str(example.input_lig_h_count),
                ligand_formal_charge_sum_ignored=str(example.ligand_formal_charge_sum),
                num_lig_atoms_noh=str(example.num_lig_atoms_noh),
                pocket_h_skipped=str(example.input_pocket_h_skipped),
                num_pocket_atoms_noh=str(example.num_pocket_atoms_noh),
                num_pocket_residues=str(len(example.pocket_ids)),
                docking_score=record.docking_score,
                interaction_similarity=record.interaction_similarity,
                required_interactions_pass=record.required_interactions_pass,
                shape_tanimoto_similarity=record.shape_tanimoto_similarity,
                status="ok",
                message="",
            )
        )

    rows.extend(failures)

    fieldnames = list(ManifestRow.__dataclass_fields__.keys())

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_summary(
    path: Path,
    args: argparse.Namespace,
    records: Sequence[SelectedPoseRecord],
    examples: Sequence[ProcessedExample],
    failures: Sequence[ManifestRow],
    splits: Dict[str, List[int]],
    size_distribution: np.ndarray,
    fixed_pocket: FixedPocket,
) -> None:
    ligand_atom_counts = {key: 0 for key in ATOM_CLASSES}
    pocket_atom_counts = {key: 0 for key in ATOM_CLASSES}

    total_lig_h_removed = 0
    total_pocket_h_skipped = 0
    formal_charge_sums = []

    for example in examples:
        total_lig_h_removed += example.input_lig_h_count
        total_pocket_h_skipped += example.input_pocket_h_skipped
        formal_charge_sums.append(example.ligand_formal_charge_sum)

        for symbol in example.ligand_atom_symbols:
            ligand_atom_counts[symbol] = ligand_atom_counts.get(symbol, 0) + 1

        for symbol in example.pocket_atom_symbols:
            pocket_atom_counts[symbol] = pocket_atom_counts.get(symbol, 0) + 1

    test_path = args.outdir / "test.npz"
    test_created = len(splits.get("test", [])) > 0 and test_path.is_file()

    payload = {
        "selected_csv": str(args.selected_csv),
        "round_dir": str(args.round_dir) if args.round_dir else "",
        "receptor_pdb": str(args.receptor_pdb),
        "outdir": str(args.outdir),
        "dataset_name": args.dataset_name,
        "dist_cutoff": args.dist_cutoff,
        "fixed_pocket": fixed_pocket_payload(fixed_pocket, args.receptor_pdb),
        "fixed_pocket_consistency": {
            "same_residue_ids_for_every_successful_example": all(
                example.pocket_ids == fixed_pocket.residue_ids
                for example in examples
            ),
            "unique_num_pocket_residues": sorted(
                {len(example.pocket_ids) for example in examples}
            ),
            "unique_num_pocket_atoms_noh": sorted(
                {example.num_pocket_atoms_noh for example in examples}
            ),
        },
        "atom_classes": ATOM_CLASSES,
        "expected_one_hot_dim": EXPECTED_ONE_HOT_DIM,
        "others_class_used": False,
        "hydrogen_policy": {
            "ligand_hydrogens_in_output": False,
            "pocket_hydrogens_in_output": False,
            "ligand_heavy_atom_coordinates_source": "selected docked pose SDF conformer",
            "pocket_heavy_atom_coordinates_source": "one fixed subset of the input receptor PDB reused for every example",
        },
        "geometry_policy": {
            "ligand_reembedding_performed": False,
            "ligand_force_field_optimization_performed": False,
            "ligand_alignment_or_shape_overlay_performed": False,
        },
        "feature_policy": {
            "model_features": ["coordinates", "10-class atom_symbol_one_hot"],
            "formal_charges_used_as_model_features": False,
            "sdf_properties_used_as_model_features": False,
            "docking_scores_used_as_model_features": False,
            "interaction_or_shape_scores_used_as_model_features": False,
            "ligand_formal_charge_sums_recorded_for_manifest_only": formal_charge_sums,
        },
        "split_policy": args.split_policy,
        "requested_split_fractions": {
            "train": args.train_fraction,
            "val": args.val_fraction,
            "test": args.test_fraction,
        },
        "fit_only_without_test_supported": True,
        "test_split_created": test_created,
        "num_records_read": len(records),
        "num_examples_written": len(examples),
        "num_failures": len(failures),
        "split_sizes": {key: len(value) for key, value in splits.items()},
        "ligand_atom_counts": ligand_atom_counts,
        "pocket_atom_counts": pocket_atom_counts,
        "total_ligand_h_removed": total_lig_h_removed,
        "total_pocket_h_skipped": total_pocket_h_skipped,
        "size_distribution_shape": list(size_distribution.shape),
        "size_distribution_nonzero_bins": int(np.count_nonzero(size_distribution)),
        "outputs": {
            "train_npz": str(args.outdir / "train.npz"),
            "val_npz": str(args.outdir / "val.npz"),
            "test_npz": str(test_path) if test_created else "",
            "test_npz_optional": True,
            "train_smiles_npy": str(args.outdir / "train_smiles.npy"),
            "size_distribution_npy": str(args.outdir / "size_distribution.npy"),
            "manifest_csv": str(args.outdir / "training_data_manifest.csv"),
            "summary_json": str(args.outdir / "training_data_summary.json"),
            "fixed_pocket_definition_json": str(args.outdir / "fixed_pocket_definition.json"),
        },
    }

    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare DiffSBDD fine-tuning NPZ files from selected docked poses."
    )

    parser.add_argument(
        "--round_dir",
        type=Path,
        default=None,
        help="Active-learning round directory.",
    )
    parser.add_argument(
        "--selected_csv",
        type=Path,
        default=None,
        help="Path to selected_best_poses.csv. Defaults to round_dir/selected/selected_best_poses.csv.",
    )
    parser.add_argument(
        "--receptor_pdb",
        type=Path,
        required=True,
        help="Same receptor PDB used for DiffSBDD generation and IFP scoring.",
    )

    pocket_group = parser.add_mutually_exclusive_group(required=True)
    pocket_group.add_argument(
        "--ref_ligand",
        type=str,
        default=None,
        help=(
            "Use the same fixed reference-ligand definition used during sampling. "
            "This may be an SDF/SDFGZ path or a PDB ligand selector such as A:330. "
            "The pocket is calculated once using --dist_cutoff and then reused."
        ),
    )
    pocket_group.add_argument(
        "--resi_list",
        nargs="+",
        default=None,
        help=(
            "Use exactly this fixed list of receptor residues for every example, "
            "using DiffSBDD selectors such as A:110 A:114 A:118."
        ),
    )

    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Output processed data directory. Defaults to round_dir/07_training_data.",
    )
    parser.add_argument(
        "--repo_dir",
        type=Path,
        default=None,
        help="Accepted for command compatibility. Atom classes are not imported from constants.py.",
    )
    parser.add_argument(
        "--dataset_name",
        default="crossdock_full",
        help="Recorded in summary only. Atom classes are fixed to 10 checkpoint-compatible classes.",
    )
    parser.add_argument(
        "--pose_path_columns",
        default="shape_pose_file,pose_file",
        help="Comma-separated CSV columns for pose paths, in priority order.",
    )
    parser.add_argument(
        "--smiles_column",
        default="parent_smiles_noh",
        help="CSV column used for train_smiles.npy.",
    )
    parser.add_argument(
        "--name_column",
        default="pose_name",
        help="CSV column used for NPZ names.",
    )
    parser.add_argument(
        "--filter_selected_topk",
        action="store_true",
        help="If variant_selected_topk exists, keep only rows where it is true.",
    )
    parser.add_argument(
        "--dist_cutoff",
        type=positive_float,
        default=8.0,
        help=(
            "Distance cutoff in Angstrom used once to build the fixed pocket when "
            "--ref_ligand is supplied. Ignored when --resi_list is supplied."
        ),
    )
    parser.add_argument(
        "--split_policy",
        choices=["duplicate_all", "smoke_test_duplicate_all", "random", "train_only"],
        default="random",
        help=(
            "How to create data splits. For normal fine-tuning use random with "
            "train/val/test fractions 0.9/0.1/0.0; test.npz is then omitted."
        ),
    )
    parser.add_argument("--train_fraction", type=fraction, default=0.9)
    parser.add_argument("--val_fraction", type=fraction, default=0.1)
    parser.add_argument("--test_fraction", type=fraction, default=0.0)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument(
        "--smooth_sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma for size_distribution.npy. Use 0 to disable.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately on the first bad selected pose.",
    )

    args = parser.parse_args()

    if args.selected_csv is None:
        if args.round_dir is None:
            parser.error("provide --selected_csv or --round_dir")
        args.selected_csv = args.round_dir / "selected" / "selected_best_poses.csv"

    if args.outdir is None:
        if args.round_dir is None:
            parser.error("provide --outdir or --round_dir")
        args.outdir = args.round_dir / "07_training_data"

    args.pose_path_columns = [
        col.strip()
        for col in str(args.pose_path_columns).split(",")
        if col.strip()
    ]

    if not args.pose_path_columns:
        parser.error("--pose_path_columns must contain at least one column")

    if args.smooth_sigma <= 0:
        args.smooth_sigma = None

    return args


def main() -> None:
    args = parse_args()

    args.selected_csv = args.selected_csv.resolve()
    args.receptor_pdb = args.receptor_pdb.resolve()
    args.outdir = args.outdir.resolve()

    if args.round_dir is not None:
        args.round_dir = args.round_dir.resolve()

    if not args.selected_csv.exists():
        raise FileNotFoundError(f"selected CSV does not exist: {args.selected_csv}")

    args.outdir.mkdir(parents=True, exist_ok=True)

    print("Using checkpoint-compatible atom classes:")
    print("  " + ", ".join(ATOM_CLASSES))
    print(f"Expected one-hot dimension: {EXPECTED_ONE_HOT_DIM}")
    print("No 'others' class will be written.")

    records = collect_selected_records(
        selected_csv=args.selected_csv,
        round_dir=args.round_dir,
        path_columns=args.pose_path_columns,
        smiles_column=args.smiles_column,
        name_column=args.name_column,
        require_selected_topk=args.filter_selected_topk,
    )

    if not records:
        raise ValueError(f"no selected rows found in {args.selected_csv}")

    receptor_model = load_receptor_model(args.receptor_pdb)
    fixed_pocket = build_fixed_pocket(
        receptor_model=receptor_model,
        ref_ligand=args.ref_ligand,
        resi_list=args.resi_list,
        dist_cutoff=args.dist_cutoff,
    )

    fixed_pocket_json = args.outdir / "fixed_pocket_definition.json"
    write_fixed_pocket_definition(
        path=fixed_pocket_json,
        fixed_pocket=fixed_pocket,
        receptor_pdb=args.receptor_pdb,
    )

    print("Fixed pocket definition:")
    print(f"  source type:           {fixed_pocket.source_type}")
    print(f"  source value:          {fixed_pocket.source_value}")
    print(f"  residues:              {len(fixed_pocket.residue_ids)}")
    print(f"  pocket heavy atoms:    {fixed_pocket.coords.shape[0]}")
    print(f"  residue IDs:           {' '.join(fixed_pocket.residue_ids)}")
    print(f"  definition JSON:       {fixed_pocket_json}")

    examples: List[ProcessedExample] = []
    failures: List[ManifestRow] = []

    for record in records:
        try:
            example = process_record(
                record=record,
                fixed_pocket=fixed_pocket,
            )
            examples.append(example)

            print(
                f"OK {record.name}: "
                f"lig_heavy_atoms={example.num_lig_atoms_noh}, "
                f"lig_H_removed={example.input_lig_h_count}, "
                f"formal_charge_ignored={example.ligand_formal_charge_sum}, "
                f"pocket_residues={len(example.pocket_ids)}, "
                f"pocket_heavy_atoms={example.num_pocket_atoms_noh}, "
                f"pose={pose_file_string(record)}"
            )

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append(failure_row(record, message))
            print(f"FAILED {record.name}: {message}", file=sys.stderr)

            if args.strict:
                raise

    empty_splits = {"train": [], "val": [], "test": []}

    if not examples:
        write_manifest(
            args.outdir / "training_data_manifest.csv",
            examples,
            failures,
            empty_splits,
        )
        raise ValueError("all selected poses failed processing")

    inconsistent_examples = [
        example.record.name
        for example in examples
        if example.pocket_ids != fixed_pocket.residue_ids
        or example.num_pocket_atoms_noh != int(fixed_pocket.coords.shape[0])
    ]
    if inconsistent_examples:
        raise RuntimeError(
            "Fixed-pocket consistency check failed for examples: "
            + ", ".join(inconsistent_examples[:20])
        )

    splits = split_indices(
        n=len(examples),
        policy=args.split_policy,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        random_seed=args.random_seed,
    )

    split_payloads: Dict[str, Dict[str, np.ndarray]] = {}

    for split_name in ["train", "val", "test"]:
        split_indices_for_name = splits.get(split_name, [])
        split_path = args.outdir / f"{split_name}.npz"
        if not split_indices_for_name:
            # Remove a stale test file from a previous run when the new fit-only
            # policy intentionally has no test split.
            if split_name == "test" and split_path.exists():
                split_path.unlink()
            continue
        payload = concatenate_split(examples, split_indices_for_name)
        split_payloads[split_name] = payload
        save_npz(split_path, payload)

    if "train" not in split_payloads or "val" not in split_payloads:
        raise RuntimeError("train.npz and val.npz must both be created for fine-tuning")

    train_indices = splits["train"]
    train_smiles = np.asarray([examples[i].record.smiles for i in train_indices], dtype=str)
    np.save(args.outdir / "train_smiles.npy", train_smiles)

    train_payload = split_payloads["train"]
    size_distribution = get_n_nodes(
        train_payload["lig_mask"],
        train_payload["pocket_mask"],
        smooth_sigma=args.smooth_sigma,
    )
    np.save(args.outdir / "size_distribution.npy", size_distribution)

    write_manifest(
        args.outdir / "training_data_manifest.csv",
        examples,
        failures,
        splits,
    )

    write_summary(
        path=args.outdir / "training_data_summary.json",
        args=args,
        records=records,
        examples=examples,
        failures=failures,
        splits=splits,
        size_distribution=size_distribution,
        fixed_pocket=fixed_pocket,
    )

    print("\nFinished processing selected poses.")
    print(f"Selected records read: {len(records)}")
    print(f"Examples written: {len(examples)}")
    print(f"Failures: {len(failures)}")
    print(f"Output directory: {args.outdir}")
    print(f"train.npz examples: {len(splits['train'])}")
    print(f"val.npz examples: {len(splits['val'])}")
    if splits["test"]:
        print(f"test.npz examples: {len(splits['test'])}")
    else:
        print("test.npz: not created (fit-only train/validation workflow)")
    print(f"Final train lig_one_hot shape: {train_payload['lig_one_hot'].shape}")
    print(f"Final train pocket_one_hot shape: {train_payload['pocket_one_hot'].shape}")
    print(f"Fixed pocket residues per example: {len(fixed_pocket.residue_ids)}")
    print(f"Fixed pocket heavy atoms per example: {fixed_pocket.coords.shape[0]}")
    print(f"Fixed pocket definition: {fixed_pocket_json}")

    if train_payload["lig_one_hot"].shape[1] != EXPECTED_ONE_HOT_DIM:
        raise RuntimeError("lig_one_hot dimension check failed after writing")

    if train_payload["pocket_one_hot"].shape[1] != EXPECTED_ONE_HOT_DIM:
        raise RuntimeError("pocket_one_hot dimension check failed after writing")


if __name__ == "__main__":
    main()