"""Schrodinger worker for pose-level controlled interactions.

This is intentionally *not* an interaction-fingerprint similarity worker.
It detects only explicit geometric interaction classes and reports the
receptor residue involved in each detected interaction.

Run through Schrodinger, for example:
    $SCHRODINGER/run python3 controlled_interaction_worker.py \
        --receptor receptor.pdb --ligand pose.sdf --out hits.csv \
        --interaction_type PiPi_ETF

Supported controlled interaction types:
    PiPi_FTF, PiPi_ETF,
    HB_geom_Donor, HB_geom_Acceptor,
    PiCation, HalogenBond, AromaticHBond, SaltBridge

SaltBridge uses Schrodinger's salt_bridge.get_salt_bridges independently of
hydrogen-bond detection. It is therefore not defined as ionic + H-bond here.
The workflow's mandatory ASP114 required-interaction rule remains separate in
docking.py.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from schrodinger import structure
from schrodinger.infra import structure as infra
from schrodinger.structutils import interactions
from schrodinger.structutils.interactions import hbond as hb

try:
    from schrodinger.structutils.interactions import salt_bridge as sb
except Exception:
    sb = None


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


def clean_str(value) -> str:
    return "" if value is None else str(value).strip()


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
            f"Unsupported interaction type {value!r}. Allowed: {', '.join(SUPPORTED_TYPES)}"
        )
    return aliases[key]


def same_struct(a, b) -> bool:
    try:
        return int(a) == int(b)
    except Exception:
        return a is b


def residue_label(res) -> str:
    resname = clean_str(getattr(res, "pdbres", "")).upper()
    chain = clean_str(getattr(res, "chain", "")).upper()
    resnum = getattr(res, "resnum", "")
    inscode = clean_str(getattr(res, "inscode", "")).upper()
    number = f"{resnum}{inscode}"
    if chain:
        return f"{resname}:{chain}:{number}"
    return f"{resname}:{number}"


def maybe_decompress_sdf(path: Path) -> Tuple[Path, bool]:
    lower = path.name.lower()
    if lower.endswith((".sdfgz", ".sdf.gz", ".sd.gz", ".gz")):
        fd, tmp_name = tempfile.mkstemp(suffix=".sdf")
        os.close(fd)
        tmp = Path(tmp_name)
        with gzip.open(path, "rb") as fin, tmp.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        return tmp, True
    return path, False


def read_receptor(path: Path):
    with structure.StructureReader(str(path)) as reader:
        return next(reader)


def read_ligands(path: Path) -> List[structure.Structure]:
    staged, temporary = maybe_decompress_sdf(path)
    try:
        with structure.StructureReader(str(staged)) as reader:
            return [st for st in reader]
    finally:
        if temporary:
            try:
                staged.unlink()
            except Exception:
                pass


def make_pipi_params(args):
    values = [
        args.pipi_ftf_max_dist,
        args.pipi_ftf_max_angle,
        args.pipi_etf_max_dist,
        args.pipi_etf_min_angle,
    ]
    if all(value is None for value in values):
        return None
    params = infra.PiPiParams()
    if args.pipi_ftf_max_dist is not None:
        params.setFaceToFaceMaximumDistance(args.pipi_ftf_max_dist)
    if args.pipi_ftf_max_angle is not None:
        params.setFaceToFaceMaximumAngle(args.pipi_ftf_max_angle)
    if args.pipi_etf_max_dist is not None:
        params.setEdgeToFaceMaximumDistance(args.pipi_etf_max_dist)
    if args.pipi_etf_min_angle is not None:
        params.setEdgeToFaceMinimumAngle(args.pipi_etf_min_angle)
    return params


def make_picat_params(args):
    if args.picat_max_dist is None and args.picat_max_angle is None:
        return None
    params = infra.PiCationParams()
    if args.picat_max_dist is not None:
        params.setMaximumDistance(args.picat_max_dist)
    if args.picat_max_angle is not None:
        params.setMaximumAngle(args.picat_max_angle)
    return params


def receptor_ring_residue(hit, receptor_st):
    try:
        if hasattr(hit, "struct1") and same_struct(hit.struct1, receptor_st):
            atoms = hit.ring1.atoms
            if atoms:
                return receptor_st.atom[atoms[0]].getResidue()
        if hasattr(hit, "struct2") and same_struct(hit.struct2, receptor_st):
            atoms = hit.ring2.atoms
            if atoms:
                return receptor_st.atom[atoms[0]].getResidue()
    except Exception:
        pass

    try:
        if hit.ring1.atoms:
            idx = hit.ring1.atoms[0]
            atom = receptor_st.atom[idx]
            if same_struct(atom.structure, receptor_st):
                return atom.getResidue()
    except Exception:
        pass

    try:
        if hit.ring2.atoms:
            idx = hit.ring2.atoms[0]
            atom = receptor_st.atom[idx]
            if same_struct(atom.structure, receptor_st):
                return atom.getResidue()
    except Exception:
        pass

    return None


def detect_pipi(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if not requested.intersection({"PiPi_FTF", "PiPi_ETF"}):
        return set()
    params = make_pipi_params(args)
    try:
        hits = interactions.find_pi_pi_interactions(receptor_st, struct2=ligand_st, params=params)
    except TypeError:
        hits = interactions.find_pi_pi_interactions(receptor_st, struct2=ligand_st)

    out: Set[Tuple[str, str]] = set()
    for hit in hits:
        interaction_type = "PiPi_FTF" if getattr(hit, "face_to_face", False) else "PiPi_ETF"
        if interaction_type not in requested:
            continue
        res = receptor_ring_residue(hit, receptor_st)
        if res is not None:
            out.add((residue_label(res), interaction_type))
    return out


def detect_hbonds(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if not requested.intersection({"HB_geom_Donor", "HB_geom_Acceptor"}):
        return set()
    pairs = hb.get_hydrogen_bonds(
        receptor_st,
        st2=ligand_st,
        max_dist=args.hb_max_dist,
        min_donor_angle=args.hb_min_donor_angle,
        min_acceptor_angle=args.hb_min_acceptor_angle,
        max_acceptor_angle=args.hb_max_acceptor_angle,
    )
    out: Set[Tuple[str, str]] = set()
    for donor, acceptor in pairs:
        donor_is_rec = same_struct(donor.structure, receptor_st)
        acceptor_is_rec = same_struct(acceptor.structure, receptor_st)
        if donor_is_rec and not acceptor_is_rec and "HB_geom_Donor" in requested:
            out.add((residue_label(donor.getResidue()), "HB_geom_Donor"))
        elif acceptor_is_rec and not donor_is_rec and "HB_geom_Acceptor" in requested:
            out.add((residue_label(acceptor.getResidue()), "HB_geom_Acceptor"))
    return out


def detect_picat(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if "PiCation" not in requested:
        return set()
    params = make_picat_params(args)
    try:
        hits = interactions.find_pi_cation_interactions(receptor_st, struct2=ligand_st, params=params)
    except TypeError:
        hits = interactions.find_pi_cation_interactions(receptor_st, struct2=ligand_st)

    out: Set[Tuple[str, str]] = set()
    for hit in hits:
        res = None
        try:
            if getattr(hit, "cation_centroid", None) is not None and hit.cation_centroid.atoms:
                idx = hit.cation_centroid.atoms[0]
                atom = receptor_st.atom[idx]
                if same_struct(atom.structure, receptor_st):
                    res = atom.getResidue()
        except Exception:
            res = None
        if res is None:
            try:
                if getattr(hit, "pi_centroid", None) is not None and hit.pi_centroid.atoms:
                    idx = hit.pi_centroid.atoms[0]
                    atom = receptor_st.atom[idx]
                    if same_struct(atom.structure, receptor_st):
                        res = atom.getResidue()
            except Exception:
                res = None
        if res is not None:
            out.add((residue_label(res), "PiCation"))
    return out


def detect_two_atom_helper(
    helper,
    receptor_st,
    ligand_st,
    interaction_type: str,
    args,
) -> Set[Tuple[str, str]]:
    if helper is None:
        return set()
    pairs = helper(
        receptor_st,
        st2=ligand_st,
        max_dist=args.hb_max_dist,
        min_donor_angle=args.hb_min_donor_angle,
        min_acceptor_angle=args.hb_min_acceptor_angle,
        max_acceptor_angle=args.hb_max_acceptor_angle,
    )
    out: Set[Tuple[str, str]] = set()
    for a1, a2 in pairs:
        rec_atom = a1 if same_struct(a1.structure, receptor_st) else (
            a2 if same_struct(a2.structure, receptor_st) else None
        )
        if rec_atom is not None:
            out.add((residue_label(rec_atom.getResidue()), interaction_type))
    return out


def detect_halogen(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if "HalogenBond" not in requested:
        return set()
    return detect_two_atom_helper(
        getattr(hb, "get_halogen_bonds", None),
        receptor_st,
        ligand_st,
        "HalogenBond",
        args,
    )


def detect_aromatic_hbond(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if "AromaticHBond" not in requested:
        return set()
    return detect_two_atom_helper(
        getattr(hb, "get_aromatic_hydrogen_bonds", None),
        receptor_st,
        ligand_st,
        "AromaticHBond",
        args,
    )


def detect_saltbridge(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    if "SaltBridge" not in requested or sb is None:
        return set()
    try:
        pairs = sb.get_salt_bridges(receptor_st, struc2=ligand_st, cutoff=args.saltbridge_cutoff)
    except TypeError:
        try:
            pairs = sb.get_salt_bridges(receptor_st, ligand_st, cutoff=args.saltbridge_cutoff)
        except TypeError:
            pairs = sb.get_salt_bridges(receptor_st, ligand_st)

    out: Set[Tuple[str, str]] = set()
    for a1, a2 in pairs:
        rec_atom = a1 if same_struct(a1.structure, receptor_st) else (
            a2 if same_struct(a2.structure, receptor_st) else None
        )
        if rec_atom is not None:
            out.add((residue_label(rec_atom.getResidue()), "SaltBridge"))
    return out


def detect_for_ligand(receptor_st, ligand_st, requested: Set[str], args) -> Set[Tuple[str, str]]:
    hits: Set[Tuple[str, str]] = set()
    hits.update(detect_pipi(receptor_st, ligand_st, requested, args))
    hits.update(detect_hbonds(receptor_st, ligand_st, requested, args))
    hits.update(detect_picat(receptor_st, ligand_st, requested, args))
    hits.update(detect_halogen(receptor_st, ligand_st, requested, args))
    hits.update(detect_aromatic_hbond(receptor_st, ligand_st, requested, args))
    hits.update(detect_saltbridge(receptor_st, ligand_st, requested, args))
    return hits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect explicit receptor-ligand controlled interactions.")
    parser.add_argument("--receptor", required=True, type=Path)
    parser.add_argument("--ligand", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--interaction_type",
        "--interaction-type",
        dest="interaction_type",
        action="append",
        default=[],
        help="Interaction type to calculate. Repeatable. If omitted, calculate all supported geometric types.",
    )

    parser.add_argument("--hb-max-dist", type=float)
    parser.add_argument("--hb-min-donor-angle", type=float)
    parser.add_argument("--hb-min-acceptor-angle", type=float)
    parser.add_argument("--hb-max-acceptor-angle", type=float)
    parser.add_argument("--pipi-ftf-max-dist", type=float)
    parser.add_argument("--pipi-ftf-max-angle", type=float)
    parser.add_argument("--pipi-etf-max-dist", type=float)
    parser.add_argument("--pipi-etf-min-angle", type=float)
    parser.add_argument("--picat-max-dist", type=float)
    parser.add_argument("--picat-max-angle", type=float)
    parser.add_argument("--saltbridge-cutoff", type=float)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    receptor_path = args.receptor.expanduser().resolve()
    ligand_path = args.ligand.expanduser().resolve()
    out_path = args.out.expanduser().resolve()

    if not receptor_path.is_file():
        raise SystemExit(f"Receptor not found: {receptor_path}")
    if not ligand_path.is_file():
        raise SystemExit(f"Ligand pose not found: {ligand_path}")

    requested = {
        normalize_interaction_type(value)
        for value in args.interaction_type
        if clean_str(value)
    }
    if not requested:
        requested = set(SUPPORTED_TYPES)

    receptor_st = read_receptor(receptor_path)
    ligands = read_ligands(ligand_path)
    if not ligands:
        raise SystemExit(f"No ligand structure found: {ligand_path}")

    all_hits: Set[Tuple[str, str]] = set()
    for ligand_st in ligands:
        all_hits.update(detect_for_ligand(receptor_st, ligand_st, requested, args))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["residue", "interaction"])
        writer.writeheader()
        for residue, interaction_type in sorted(all_hits):
            writer.writerow({"residue": residue, "interaction": interaction_type})
    os.replace(tmp, out_path)

    print(f"[controlled_interaction_worker] Wrote {out_path} ({len(all_hits)} hit(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())