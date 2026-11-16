# Backend contracts

Three of the nine pipeline stages depend on licensed software. This document
defines what each of those stages must receive and must produce, so that an
alternative implementation can be dropped in without any other stage knowing.

| Stage | Current implementation | Licence | Planned alternatives |
| --- | --- | --- | --- |
| Ligand preparation | LigPrep + Epik | Schrödinger | RDKit + Dimorphite-DL, gypsum-dl |
| Docking | Glide SP | Schrödinger | AutoDock Vina, smina, gnina |
| Interaction detection | `structutils.interactions` | Schrödinger | ProLIF, PLIP |

The other six stages — sampling, the pre-docking property filter, shape
similarity, selection, archive update, and training/fine-tuning — use only
RDKit and PyTorch and need no abstraction.

**The contract is defined by what downstream stages read, not by what the
current implementation happens to write.** Everything below was derived from
the existing code; column names are exact.

## Invariants every backend must preserve

Stages are joined by identifier strings, not by row order. Three naming rules
hold the whole pipeline together, and a backend that breaks one silently
decouples every table that follows it.

| Identifier | Constructed as | Set by | Example |
| --- | --- | --- | --- |
| `parent_name` | `str(parent_index)`, 1-based | sampling | `47` |
| `variant_name` | `f"{parent_name}-{variant_index}"` | ligand preparation | `47-3` |
| `pose_name` | `f"{variant_name}_pose_{pose_rank}"` | docking | `47-3_pose_2` |

All per-molecule files live flat in one shared directory (`--shared_files_dir`),
named after their identifier. Resolution is by filename, so the directory layout
is part of the contract.

## 1. Ligand preparation backend

Turns each generated molecule into one or more prepared, protonated,
stereochemically enumerated 3D variants. Each variant is an independent
candidate from this point on.

**Receives**

| | |
| --- | --- |
| `--input_sdf` | Accepted molecules from sampling (`candidates.sdf`), H-added, one record per parent |
| `--shared_files_dir` | Where to write prepared variant files |
| `--summary_csv` | Master CSV to append to |
| pH / ionisation settings | Target pH and range |
| stereo settings | Max variants per parent, whether to enumerate unspecified centres |

**Must produce**

One SDF per variant at `{shared_files_dir}/{variant_name}_prepared.sdf`,
containing a single molecule with 3D coordinates and explicit formal charges —
the protonation state matters, because `formal_charge` and `cation_count` are
hard gates read straight off this file's molecular graph.

One row per variant in the master CSV:

| Column | Type | Notes |
| --- | --- | --- |
| `parent_index` | int | Carried through from sampling |
| `parent_name` | str | |
| `parent_smiles_noh` | str | |
| `variant_index` | int | 1-based within the parent |
| `variant_name` | str | `{parent_name}-{variant_index}` |
| `prepared_name` | str | Backend's internal name; falls back to `variant_name` |
| `ligprep_variant_label` | str | Free text describing the variant (tautomer/protomer) |
| `variant_file` | path | Absolute or resolvable against `shared_files_dir` |
| `ligprep_status` | enum | **`ok` or `skipped_existing` mean usable.** Anything else excludes the row |
| `ligprep_message` | str | Failure detail |

**Consumed by** `pre_docking_filter.py`, which treats a row as a real variant
only when `ligprep_status` is in `{"", "ok", "skipped_existing"}` **and** either
`variant_name` or `prepared_name` is non-empty.

**Note for open-source implementations.** Epik's pKa prediction is the hard part
to replace; Dimorphite-DL enumerates protomers at a given pH but does not rank
them. Since `formal_charge` 0→+1 and `cation_count` 0–1 are hard gates, a
backend that enumerates more aggressively will change the pass rate. Any
replacement should be validated by comparing the charge distribution on a fixed
molecule set before being used for a campaign.

## 2. Docking backend

Docks each eligible variant and returns ranked poses with scores.

**Receives**

| | |
| --- | --- |
| `--summary_csv` | Master CSV; dock only rows where `eligible_for_docking` is true |
| `--shared_files_dir` | Prepared variants in, pose files out |
| receptor | Prepared receptor (PDB) and/or a backend-specific grid |
| `--max_poses` | Poses to keep per variant |
| `--dock_timeout` | Per-variant wall-clock limit |
| backend-specific options | Glide: precision, grid zip, constraint label. Vina: box centre/size, exhaustiveness |

**Must produce**

One single-pose file per pose at
`{shared_files_dir}/{pose_name}.sdf` (or `.sdfgz`), and **one row per pose** in
the master CSV — the table expands from variant-level to pose-level here:

| Column | Type | Notes |
| --- | --- | --- |
| `pose_rank` | int | 1 = best. Ordering is the backend's own |
| `pose_name` | str | `{variant_name}_pose_{pose_rank}` |
| `pose_file` | path | Single pose, with 3D coordinates |
| `docking_score` | float | See the units problem below |
| `docking_status` | enum | **`ok` or `skipped_existing` mean usable** |
| `docking_message` | str | Failure detail |

**Three fields to add that do not exist today**

| Column | Why |
| --- | --- |
| `docking_backend` | Name and version, e.g. `glide-SP/2024-2`. Without it a pooled results table is uninterpretable |
| `docking_score_units` | e.g. `glide_sp_kcal_per_mol`, `vina_kcal_per_mol`, `gnina_cnn_affinity` |
| `docking_score_direction` | `lower_is_better` or `higher_is_better` |

### The score comparability problem

**Docking scores are not comparable across backends, and for at least one
backend the comparison direction flips.**

| Backend | Scale | Better is |
| --- | --- | --- |
| Glide SP | Empirical, roughly kcal/mol | Lower |
| AutoDock Vina / smina | Predicted affinity, kcal/mol | Lower |
| gnina `CNNaffinity` | CNN-predicted pK | **Higher** |

The published gate, `--docking_score_min -8.687`, is a Glide SP number derived
from risperidone cross-docked into two DRD2 structures minus one standard
deviation. Carrying it to Vina would compare incommensurable quantities;
carrying it to gnina would additionally invert the test and silently keep the
worst poses.

So the gate must be expressed per backend, the backend must declare its
direction, and the selection stage must apply the comparison the backend
declares rather than assuming `<=`. Any new backend needs its threshold derived
the same way the Glide one was: dock a known reference ligand into independent
structures of the target and take mean − 1 SD.

### The Glide receptor constraint has no Vina equivalent

Glide docking here runs with a grid H-bond constraint on ASP114 OD2
(`USE_CONS`, `NREQUIRED_CONS ALL`, `GLIDE_CONS_FINALONLY True`), which biases
*pose generation* toward the salt bridge. Vina has no equivalent.

This is survivable because the constraint is an enrichment, not the gate — the
gate is the independent geometric check described next, which runs on the
finished pose regardless of how it was produced. A Vina backend docks freely
into the box and lets that check do the filtering. Expect a lower pass rate for
the same number of poses, not a different definition of passing.

## 3. Interaction detection backend

Two distinct checks run against finished poses. Only one of them is
licence-bound, which is better than it first appears.

### 3a. The mandatory required-interaction check — already portable

The ASP114 H-bond-supported salt bridge is the pipeline's mandatory pose gate.
It currently lives inside `docking.py`, which makes it look Schrödinger-bound.
**It is not.** `req_parse_pdb_atom_line` reads the receptor by parsing PDB ATOM
records as plain text, and the ligand is read with RDKit. There is no
Schrödinger, and no Biopython. The geometry — a cationic ligand atom within
`contact_dist_max` of OD1/OD2, plus an explicit H-bond from the same cationic
group within distance and angle cutoffs — is computed directly.

**Action: extract this into a backend-free module** (`pipeline/required_interaction.py`)
and call it after whichever docking backend ran. The scientifically central gate
then survives a backend swap for free, which is the single biggest de-risking
step available in this refactor.

Its output columns stay as they are: `required_interactions_pass`,
`required_interaction_score`, `required_interactions_present_count`,
`required_interactions_total`, `required_interactions_missing`,
`interaction_status`, `interaction_message`, plus the residue/atom provenance
fields.

### 3b. The controlled-interaction check — already a clean plug

`controlled_interaction_worker.py` is already a backend in all but name. It is
invoked as a subprocess under Schrödinger's own Python and communicates only
through files:

**Receives**

```
--receptor <receptor.pdb>
--ligand <pose.sdf|.sdfgz>
--out <hits.csv>
--interaction_type <TYPE>     # repeatable
[geometry threshold flags]
```

**Must produce** a CSV with exactly two columns:

```csv
residue,interaction
TRP:A:386,PiPi_ETF
ASP:A:114,SaltBridge
```

`residue` is `RESNAME:CHAIN:RESNUM` (uppercase, chain optional as
`RESNAME:RESNUM`). `interaction` is one of `PiPi_FTF`, `PiPi_ETF`,
`HB_geom_Donor`, `HB_geom_Acceptor`, `PiCation`, `HalogenBond`,
`AromaticHBond`, `SaltBridge`.

The caller, `controlled_interaction.py`, reads only those two columns and
matches `f"{residue}|{interaction}"` against what was requested. **A ProLIF or
PLIP implementation needs only to write this CSV**; nothing upstream or
downstream changes. The main work is mapping each library's interaction
vocabulary onto these eight names and documenting any behavioural differences —
ProLIF's π-stacking geometry definitions are not identical to Schrödinger's, so
pass rates will shift even when both are "correct".

## Summary of work implied

| Task | Effort | Risk |
| --- | --- | --- |
| Extract the required-interaction check out of `docking.py` | Small | Low — pure code movement, behaviour testable against existing runs |
| Add `docking_backend` / `_units` / `_direction` columns and make the gate direction-aware | Small | Low |
| ProLIF controlled-interaction backend | Small | Medium — vocabulary mapping shifts pass rates |
| Vina docking backend | Medium | Medium — needs its own score threshold derived from scratch |
| Open-source ligand preparation | Large | **High** — protonation drives two hard gates |

Ligand preparation is the one to do last. It is the least mechanical, and it
perturbs gates that everything downstream depends on.
