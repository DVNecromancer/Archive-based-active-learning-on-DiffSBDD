#!/usr/bin/env python3
"""Validate a campaign configuration and environment before anything runs.

A full campaign takes days. Most failures are avoidable and detectable in a few
seconds: an unset $SCHRODINGER, a path typo, a receptor whose residue numbering
changed during preparation. This module checks for them up front.

Used by run.py --check, and importable:

    from preflight import run_checks
    run_checks(cfg, entrypoint, run_dir)

Checks are grouped. A FAIL means the campaign cannot work. A WARN means it will
run but something looks wrong and is worth a glance.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

OK, WARN, FAIL = "ok", "warn", "fail"

MARK = {OK: "  ok  ", WARN: " warn ", FAIL: " FAIL "}


class Report:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str, str, str]] = []

    def add(self, group: str, status: str, name: str, detail: str = "") -> None:
        self.rows.append((group, status, name, detail))

    def ok(self, group, name, detail=""):
        self.add(group, OK, name, detail)

    def warn(self, group, name, detail=""):
        self.add(group, WARN, name, detail)

    def fail(self, group, name, detail=""):
        self.add(group, FAIL, name, detail)

    @property
    def failures(self) -> int:
        return sum(1 for _g, s, _n, _d in self.rows if s == FAIL)

    @property
    def warnings(self) -> int:
        return sum(1 for _g, s, _n, _d in self.rows if s == WARN)

    def render(self) -> None:
        current = None
        for group, status, name, detail in self.rows:
            if group != current:
                print(f"\n{group}")
                current = group
            line = f"  [{MARK[status]}] {name}"
            if detail:
                line += f"\n             {detail}"
            print(line)


def expand(value) -> Path:
    return Path(str(value)).expanduser()


# ---------------------------------------------------------------------------
# individual check groups
# ---------------------------------------------------------------------------


def check_python_packages(report: Report) -> None:
    group = "Python packages"
    required = [
        ("rdkit", "RDKit"),
        ("torch", "PyTorch"),
        ("pytorch_lightning", "PyTorch Lightning"),
        ("numpy", "NumPy"),
        ("pandas", "pandas"),
        ("scipy", "SciPy"),
        ("yaml", "PyYAML"),
    ]
    for module, label in required:
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "")
            report.ok(group, label, str(version))
        except ImportError as exc:
            report.fail(group, label, f"not importable: {exc}")

    try:
        import chembl_gen_check  # noqa: F401
        report.ok(group, "chembl-gen-check")
    except ImportError:
        report.fail(group, "chembl-gen-check",
                    "required for the ChEMBL ring/LACAN gate: pip install chembl-gen-check")

    try:
        from rdkit.Chem import RDConfig
        sa = Path(RDConfig.RDContribDir) / "SA_Score" / "sascorer.py"
        if sa.is_file():
            report.ok(group, "RDKit SA_Score contrib")
        else:
            report.warn(group, "RDKit SA_Score contrib",
                        "sascorer.py not found; the SA gate will fail closed if active")
    except Exception as exc:
        report.warn(group, "RDKit SA_Score contrib", str(exc))


def check_schrodinger(report: Report) -> None:
    group = "Schrodinger"
    root = os.environ.get("SCHRODINGER", "")
    if not root:
        report.fail(group, "$SCHRODINGER", "not set; source the Schrodinger environment")
        return
    root_path = Path(root)
    if not root_path.is_dir():
        report.fail(group, "$SCHRODINGER", f"set to {root}, which is not a directory")
        return
    report.ok(group, "$SCHRODINGER", str(root_path))

    for name in ("glide", "ligprep", "run"):
        exe = root_path / name
        if exe.exists():
            report.ok(group, f"{name} executable")
        else:
            report.fail(group, f"{name} executable", f"not found at {exe}")

    version = root_path / "version.txt"
    if version.is_file():
        first = version.read_text(errors="replace").strip().splitlines()
        report.ok(group, "release", first[0] if first else "")


def check_paths(report: Report, cfg: dict, entrypoint: Path) -> None:
    group = "Files and directories"
    paths = cfg["paths"]
    target = cfg["target"]

    repo = expand(paths["repo_dir"])
    if not repo.is_dir():
        report.fail(group, "DiffSBDD clone", f"not found: {repo}")
    elif not (repo / "lightning_modules.py").is_file():
        report.fail(group, "DiffSBDD clone",
                    f"{repo} has no lightning_modules.py - is this the DiffSBDD repo?")
    else:
        report.ok(group, "DiffSBDD clone", str(repo))

    tools = expand(paths["tools_dir"])
    if not tools.is_dir():
        report.fail(group, "tools_dir", f"not found: {tools}")
    else:
        missing = [s for s in ("AL_scoring.py", "sampling.py", "docking.py",
                               "ligprep.py", "pre_docking_filter.py")
                   if not (tools / s).is_file()]
        if missing:
            report.fail(group, "tools_dir", f"missing scripts: {', '.join(missing)}")
        else:
            report.ok(group, "tools_dir", str(tools))

    if entrypoint.is_file():
        report.ok(group, "loop script", entrypoint.name)
    else:
        report.fail(group, "loop script", f"not found: {entrypoint}")

    for label, key, section in [
        ("checkpoint", "checkpoint", "paths"),
        ("model config", "model_config", "paths"),
        ("receptor", "receptor", "target"),
        ("Glide grid", "grid", "target"),
        ("reference ligand", "reference_ligand", "target"),
    ]:
        value = cfg[section].get(key)
        if key == "grid" and isinstance(value, dict):
            mode = cfg["docking"].get("mode", "constrained")
            value = value.get(mode) or value.get("constrained")
        if value in (None, ""):
            if key == "model_config" and cfg["run"]["arm"] == "baseline":
                continue  # baseline never trains, so it needs no architecture config
            report.fail(group, label, f"{section}.{key} is not set")
            continue
        path = expand(value)
        if path.is_file():
            size = path.stat().st_size
            report.ok(group, label, f"{path}  ({size / 1e6:.1f} MB)")
        else:
            report.fail(group, label, f"not found: {path}")


def check_reference_ligand(report: Report, cfg: dict) -> None:
    group = "Target inputs"
    ref = cfg["target"].get("reference_ligand")
    if not ref:
        return
    path = expand(ref)
    if not path.is_file():
        return  # already reported
    try:
        from rdkit import Chem
    except ImportError:
        return
    supplier = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
    mol = next((m for m in supplier if m is not None), None)
    if mol is None:
        report.fail(group, "reference ligand parses", f"RDKit read no molecule from {path.name}")
        return
    if mol.GetNumConformers() == 0:
        report.fail(group, "reference ligand has 3D coordinates",
                    "no conformer; the pocket definition and shape reference need coordinates")
        return
    report.ok(group, "reference ligand",
              f"{mol.GetNumAtoms()} atoms, 3D conformer present")


def check_required_residue(report: Report, cfg: dict) -> None:
    """The most valuable check: can the mandatory gate ever pass?

    Receptor preparation can renumber residues or relabel chains. If the
    residue named in the config is not in the receptor with the expected atoms,
    every pose fails the mandatory interaction gate and the campaign produces
    nothing - after days of compute.
    """
    group = "Target inputs"
    ri = cfg["gates"].get("required_interaction")
    receptor = cfg["target"].get("receptor")
    if not ri or not receptor:
        return
    path = expand(receptor)
    if not path.is_file():
        return

    try:
        resname, chain, resnum = str(ri["residue"]).split(":")
    except (KeyError, ValueError):
        report.fail(group, "required residue", f"malformed residue: {ri.get('residue')!r}")
        return
    wanted_atoms = {str(a).upper() for a in ri.get("atoms", ["OD1", "OD2"])}

    found_atoms = set()
    residue_exists = False
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            atom_name = line[12:16].strip().upper()
            line_resname = line[17:20].strip().upper()
            line_chain = line[21].strip()
            line_resnum = line[22:26].strip()
        except IndexError:
            continue
        if line_resnum != str(resnum) or line_chain != chain:
            continue
        if line_resname != resname.upper():
            continue
        residue_exists = True
        if atom_name in wanted_atoms:
            found_atoms.add(atom_name)

    label = f"required residue {resname}:{chain}:{resnum}"
    if not residue_exists:
        report.fail(group, label,
                    f"not present in {path.name}. The mandatory interaction gate can "
                    f"never pass, so every round would select zero molecules. Check the "
                    f"chain ID and numbering in the prepared receptor.")
        return
    missing = wanted_atoms - found_atoms
    if missing:
        report.fail(group, label,
                    f"residue found but missing atom(s): {', '.join(sorted(missing))}")
        return
    report.ok(group, label, f"present with {', '.join(sorted(found_atoms))}")


def check_grid(report: Report, cfg: dict) -> None:
    group = "Target inputs"
    mode = cfg["docking"].get("mode", "constrained")
    grid = cfg["target"].get("grid")
    if not grid:
        return
    if isinstance(grid, dict):
        grid = grid.get(mode) or grid.get("constrained")
        if not grid:
            return
    path = expand(grid)
    if not path.is_file():
        return
    if not zipfile.is_zipfile(path):
        report.fail(group, "Glide grid", f"{path.name} is not a valid zip archive")
        return
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    report.ok(group, "Glide grid", f"{len(names)} files in archive")

    if mode != "constrained":
        report.ok(group, "docking mode", "unconstrained; no receptor constraint required")
        return
    constraint = cfg["target"].get("glide_constraint")
    if not constraint:
        report.fail(group, "grid constraint",
                    "docking.mode is 'constrained' but target.glide_constraint is not set")
        return
    # Constraint label looks like A:ASP:114:OD2(hbond):1 - check the residue
    # number appears somewhere in the grid's text files.
    parts = str(constraint).split(":")
    resnum = parts[2] if len(parts) > 2 else None
    if not resnum:
        return
    try:
        with zipfile.ZipFile(path) as archive:
            blob = b"".join(
                archive.read(n) for n in names
                if n.endswith((".in", ".txt", ".log")) and archive.getinfo(n).file_size < 2_000_000
            )
        if resnum.encode() in blob:
            report.ok(group, "grid constraint", f"residue {resnum} referenced in grid files")
        else:
            report.warn(group, "grid constraint",
                        f"residue {resnum} not found in the grid's text files. The "
                        f"constraint label may not match this grid; Glide will error at "
                        f"docking time if so.")
    except Exception:
        pass  # best-effort only


def check_gpus(report: Report, cfg: dict) -> None:
    group = "Compute"
    requested = cfg["sampling"].get("gpus") or [0]
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        report.fail(group, "CUDA", "torch.cuda.is_available() is False; sampling needs a GPU")
        return
    count = torch.cuda.device_count()
    names = {i: torch.cuda.get_device_name(i) for i in range(count)}
    report.ok(group, "CUDA", f"{count} device(s): " +
              ", ".join(f"{i}={n}" for i, n in names.items()))
    out_of_range = [g for g in requested if int(g) >= count]
    if out_of_range:
        report.fail(group, "requested GPUs",
                    f"config asks for GPU {out_of_range} but only {count} visible")
    else:
        report.ok(group, "requested GPUs", str(requested))


def check_workers(report: Report, cfg: dict) -> None:
    group = "Compute"
    workers = int(cfg["compute"]["workers"])
    cpus = os.cpu_count() or 1
    if workers > cpus:
        report.warn(group, "workers",
                    f"{workers} requested but only {cpus} CPUs visible; "
                    f"docking will oversubscribe the machine")
    else:
        report.ok(group, "workers", f"{workers} of {cpus} CPUs")


def check_output(report: Report, run_dir: Path) -> None:
    group = "Output"
    parent = run_dir if run_dir.exists() else run_dir.parent
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not os.access(parent, os.W_OK):
        report.fail(group, "run directory", f"not writable: {parent}")
        return
    if run_dir.exists() and any(run_dir.iterdir()):
        report.warn(group, "run directory",
                    f"{run_dir} already exists and is not empty; use --resume to continue it")
    else:
        report.ok(group, "run directory", str(run_dir))

    free_gb = shutil.disk_usage(parent).free / 1e9
    if free_gb < 50:
        report.warn(group, "free disk", f"{free_gb:.0f} GB on {parent}; a campaign needs more")
    else:
        report.ok(group, "free disk", f"{free_gb:.0f} GB")


# ---------------------------------------------------------------------------


def run_checks(cfg: dict, entrypoint: Path, run_dir: Path, quiet: bool = False) -> int:
    report = Report()
    check_python_packages(report)
    check_schrodinger(report)
    check_paths(report, cfg, entrypoint)
    check_reference_ligand(report, cfg)
    check_required_residue(report, cfg)
    check_grid(report, cfg)
    check_gpus(report, cfg)
    check_workers(report, cfg)
    check_output(report, run_dir)

    if not quiet or report.failures:
        print("=" * 72)
        print(f"PREFLIGHT  —  arm: {cfg['run']['arm']},  rounds: {cfg['run']['rounds']}")
        print("=" * 72)
        report.render()
        print()
        print("-" * 72)
        summary = f"{len(report.rows)} checks, {report.failures} failed, {report.warnings} warnings"
        print(summary)
        if report.failures == 0:
            print("Ready to run.")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit("Run this through: python run.py --config <file> --check")
