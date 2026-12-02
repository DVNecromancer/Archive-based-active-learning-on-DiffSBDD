# Archive-Based Active Learning for Constrained Molecular Generation with DiffSBDD

Pocket-conditioned diffusion models generate structurally diverse molecules, but
their outputs do not reliably satisfy the physicochemical and interaction
requirements of a real design campaign. This repository contains the
active-learning workflow that adapts a pretrained [DiffSBDD][diffsbdd] model
under **hard selection gates**, and the **archive-based** strategy that makes
that adaptation work when very few molecules pass.

**Classical active learning** fine-tunes on the molecules that passed in the
current round only. **Archive-based active learning** keeps every successful
molecule in a cumulative, deduplicated archive and fine-tunes on the whole
archive, so earlier successes keep contributing after the round that produced
them.

Over 20 rounds against the dopamine D2 receptor (DRD2, PDB `6CM4`) with 13 hard
gates:

| Model | Pre-docking passes | Pose-level passes |
| --- | --- | --- |
| Archive-based active learning | 9,110 | **832** |
| Classical active learning | 6,443 | 291 |
| Unchanged pretrained DiffSBDD | 4,602 | 74 |

Structural diversity was retained throughout: no identical molecules recurred
across rounds and mean pairwise ECFP4 similarity stayed around 0.1–0.2 both
within and between rounds, despite repeated reuse of archived molecules.

## Status

> This repository is under construction ahead of publication. The code here
> reproduces the campaign described in the manuscript; the tag `v1.0-paper`
> will mark the exact state used for the published results, while `main`
> continues to develop the workflow into a general-purpose tool.

## Base model

This workflow does not train a generative model from scratch. It starts from a
**pretrained DiffSBDD checkpoint and fine-tunes it**, so all generative
capability here is DiffSBDD's; the contribution of this work is the selection
and training-set-construction loop wrapped around it.

The checkpoint used throughout is **`crossdocked_fullatom_cond.ckpt`**, from the
[DiffSBDD release][diffsbdd]. The filename encodes three independent choices:

| Part | Meaning |
| --- | --- |
| `crossdocked` | Pretrained on **CrossDocked2020**, not Binding MOAD |
| `fullatom` | **All-atom** pocket representation — the pocket enters the model as full residue atoms, rather than the `ca` variant's Cα-only backbone trace |
| `cond` | The **conditional** variant — the pocket is fixed context and only the ligand is generated, rather than the `joint` variant, which models ligand and pocket together and conditions by inpainting |

The all-atom conditional model is the right starting point for this campaign
because the gates are defined by specific side-chain interactions — an ASP114
salt bridge and a TRP386 edge-to-face π–π contact. A Cα-only pocket
representation does not see the side-chain atoms those requirements depend on.

Sampling calls `LigandPocketDDPM.generate_ligands` from the DiffSBDD clone with
inpainting-style resampling (`--resamplings 10`, `--jump_length 1`). Fine-tuning
continues training the same checkpoint on the selected molecules and passes
`last.ckpt` forward to the next round's sampling.

> **Note on the config file.** `fine_tuning.py` merges the checkpoint's own
> stored hyperparameters over the YAML given by `--initial_config`, recording
> `architecture_source: previous_checkpoint_hyper_parameters`. The architecture
> therefore comes from the checkpoint, not the YAML. See
> [`docs/toolset-provenance.md`](docs/toolset-provenance.md) for why this
> matters to one of the published runs.

DiffSBDD's weights are **not redistributed here** — download them from the
upstream repository.

## Pipeline

One active-learning round runs nine stages, each writing into its own
subdirectory of `round_XXX/`:

| Stage | Directory | Script | What it does |
| --- | --- | --- | --- |
| 1 | `01_sampling` | `sampling.py`, `parallel_sampling.py` | Sample a DiffSBDD checkpoint in the target pocket until N unique valid molecules are collected (deduplicated by canonical isomeric SMILES) |
| 2 | `02_ligprep` | `ligprep.py` | Generate ionization, tautomer and stereoisomer variants; each variant is a separate candidate from here on |
| 3 | `02b_pre_docking_filter` | `variant_properties.py`, `pre_docking_filter.py` | Calculate every pose-independent property for every variant, then apply the active pre-docking hard gates |
| 4 | `03_docking` | `docking.py` | Dock the surviving variants, and apply the mandatory receptor-interaction check to each pose |
| 5 | `04_controlled_interaction` | `controlled_interaction.py`, `controlled_interaction_worker.py` | Test required-passing poses for an exact `RESIDUE|INTERACTION` requirement |
| 6 | `05_shape` | `shape_similarity.py` | Optional RDKit O3A shape/overlay scoring against a reference ligand |
| 7 | `06_selection` | `AL_scoring.py` | Choose one representative pose per molecule and apply the docking-score gate |
| 8 | `06b_archive` | `archive_update.py` | Merge the round's passing molecules into the cumulative archive (archive-based arm only) |
| 9 | `07_training_data`, `08_finetune` | `process_training_data.py`, `fine_tuning.py` | Convert selected poses to DiffSBDD training tensors and fine-tune the checkpoint |

`test_npz.py` is a standalone check that the ligand coordinates written into
the training tensors match the selected pose SDFs they came from.

`active_learning_loop.py` orchestrates the rounds and carries the
checkpoint/config state forward. `AL_scoring.py` orchestrates the stages within
a round. Both support resume at their own level, so an interrupted run restarts
from the stage it stopped at rather than from the beginning.

The unchanged-baseline arm uses `baseline_loop.py` in place of
`active_learning_loop.py`. It runs stages 1–7 only: there is no archive and no
fine-tuning, so the checkpoint never changes and every round is an independent
draw from the same frozen weights. It calls the same `AL_scoring.py` with the
same gates, takes one `--checkpoint` rather than a checkpoint/config pair, and
rejects `--gate_order` so no round can filter harder than another.
`collect_passing.py` then pools every round's passing molecules into a single
table for the round-to-round statistics.

Properties are always **calculated** for every variant; the gate flags only
control **rejection**. This means every run produces a complete property record
for all variants, whether or not they passed.

## Selection gates

Gates are hard: a molecule must satisfy all of them. The values below are the
DRD2 campaign from the paper and live in
[`configs/gates_drd2_6cm4.env`](configs/gates_drd2_6cm4.env).

**Pre-docking (pose-independent).** Hydrogen-bond donors 0–2; heavy atoms
24–34; formal charge 0 to +1; cationic centres 0–1; rotatable bonds 0–6;
maximum consecutive rotatable bonds 0–5; stereocentres 0–3; BOILED-Egg yolk
(predicted blood–brain-barrier permeation) required; no PAINS A/B/C or NIH
structural alerts; ChEMBL ring-system precedent required for ring-containing
molecules.

**Pose-level.** An H-bond-supported salt bridge to ASP114(3.32) — a cationic
ligand atom within 4.0 Å of OD1 or OD2 *and* an explicit hydrogen bond from the
same cationic group (H···A ≤ 2.5 Å, D···A ≤ 3.5 Å, D–H···A ≥ 120°); an
edge-to-face π–π interaction with TRP386(6.48); and a representative-pose Glide
score ≤ −8.687 (the mean score of risperidone cross-docked into 6LUQ and 7DFP,
minus one standard deviation).

## What you need to run this

Most readers will only want to read the code and the published commands, for
which nothing is required. To actually execute a campaign you need all four of
the following.

### 1. Hardware

The published campaign ran on a single workstation: an AMD Ryzen Threadripper
PRO 5975WX (32 cores / 64 threads), 125 GB RAM, and **2 × NVIDIA RTX 4090**
with 24 GB VRAM each.

Both GPUs are used for sampling in parallel (`--sampling_gpus 0,1`); fine-tuning
uses one (`--finetune_gpus 1`). Docking and interaction detection are the
wall-clock bottleneck and are CPU-bound — the runs used `--workers 40`, one
thread each.

Smaller setups work with adjustments. A single GPU is fine if you drop
`--parallel_sampling`, roughly doubling sampling time per round. Less VRAM needs
a lower `--batch_n`. Fewer cores means lowering `--workers`, which slows docking
roughly proportionally. None of these change the chemistry — only the time.

> **Exact hardware, software versions and per-round runtimes used for the
> published campaign are listed in [`docs/environment.md`](docs/environment.md).**

### 2. Open-source software

A working [DiffSBDD][diffsbdd] installation (PyTorch, PyTorch Lightning,
Open Babel) plus the packages in [`requirements.txt`](requirements.txt): RDKit —
including `Contrib/SA_Score/sascorer.py` — NumPy, SciPy, pandas, PyYAML,
Biopython and [`chembl-gen-check`](https://pypi.org/project/chembl-gen-check/)
for the ChEMBL ring-system and LACAN checks.

DiffSBDD is **not** redistributed here. These scripts import `lightning_modules`
and `utils` from your own clone, whose path you pass as `--repo_dir`.

### 3. A Schrödinger licence

The ligand-preparation, docking and interaction stages require **Schrödinger**
(LigPrep, Glide, Epik, and the `structutils.interactions` modules used by
`controlled_interaction_worker.py`). `$SCHRODINGER` must be set: the interaction
worker runs under Schrödinger's own Python via `$SCHRODINGER/run python3`, not
the DiffSBDD environment.

This is the main barrier to running the workflow, and removing it is the main
planned development — see [`docs/backends.md`](docs/backends.md) for the
open-source replacement plan.

### 4. Prepared target files

The DRD2 target is included in this repository, under
[`6CM4_case_study/`](6CM4_case_study/):

| File | What it is | Passed as |
| --- | --- | --- |
| `6CM4_grid_4_inter.pdb` | Prepared receptor, protonated and minimised | `--pdbfile`, `--receptor_pdb` |
| `6CM4_grid_ASP114_hbond.zip` | Glide grid with the ASP114 receptor H-bond constraint | `--grid_zip` |
| `6CM4_ref_pose.sdf` | Crystal risperidone pose, used for the pocket definition and as the ECFP4/shape reference | `--ref_ligand`, `--reference_pose` |

`6CM4_ref_pose.sdfgz` is the same reference pose compressed, for stages that
read `.sdfgz` directly.

These are target preparation output rather than code — how they were built is
described under [Target preparation](#target-preparation). For a different
target you prepare your own; see
[Applying the workflow to another target](#applying-the-workflow-to-another-target).

The pretrained starting checkpoint, `crossdocked_fullatom_cond.ckpt`, comes from
[DiffSBDD][diffsbdd] and is not redistributed here.


## Running

`configs/drd2_6cm4.yml` is the published campaign, and its target paths already
point at [`6CM4_case_study/`](6CM4_case_study/). Set `paths.repo_dir`,
`paths.tools_dir` and `paths.checkpoint` to your own DiffSBDD clone and
checkpoint, then **check it before committing to a multi-day run**:

```bash
python run.py --config configs/drd2_6cm4.yml --check
```

That validates everything in a few seconds — packages importable, `$SCHRODINGER`
set with `glide` and `ligprep` present, every path resolving, the reference
ligand parsing with 3D coordinates, the requested GPUs visible, the output
directory writable — and, most usefully, that **the residue named in your
required-interaction gate actually exists in the receptor with the atoms you
asked for**. Receptor preparation can renumber residues or relabel chains; if
that happens, every pose fails the mandatory gate and a week of compute selects
nothing. This catches it in advance.

When it reports `Ready to run.`:

```bash
python run.py --config configs/drd2_6cm4.yml
```

The arm comes from `run.arm` in the config, or `--arm archive|classical|baseline`
to override it. Preflight runs automatically before each launch, so a broken
config stops immediately rather than part-way through round one.

Two other useful modes:

```bash
python run.py --config ... --print-command   # show the command, run nothing
python run.py --config ... --show-defaults   # print the fully resolved config
```

### Driving the scripts directly

`run.py` is a thin layer: it builds a command line and launches one of the loop
scripts, which are unchanged and can still be run by hand. The shell wrappers
remain for that:

```bash
./scripts/run_archive.sh      # archive-based active learning
./scripts/run_classical.sh    # classical (current-round-only) active learning
./scripts/run_baseline.sh     # unchanged pretrained checkpoint, no fine-tuning
```

These read `configs/paths.env` and `configs/gates_drd2_6cm4.env` instead of the
YAML. Both routes produce identical campaign arguments — this is checked, flag
by flag, and the only textual difference is `1.0e-5` versus `1e-05` for the
learning rate, which argparse parses to the same float.

The three arms differ only in how the fine-tuning set is built — the archive
arm trains on the whole cumulative archive
(`--archive_training_mode cumulative_filter_pass`), the classical arm on the
round just finished (`disabled`), and the baseline arm not at all. Every gate,
sampling and compute setting is shared through `configs/`, and the run scripts
are checked to pass byte-identical gate arguments in all three arms.

Both learning arms use a random **90:10 train/validation split**, set once in
`configs/gates_drd2_6cm4.env` and applied identically to each. The only thing
that differs between them is how the training set is assembled.

The commands exactly as published are kept verbatim in
[`paper-runs/`](paper-runs/), including their original absolute paths — those
are the record of what was executed, so they are not rewritten.
[`paper-runs/README.md`](paper-runs/README.md) maps each path onto the
corresponding file in [`6CM4_case_study/`](6CM4_case_study/).
[`docs/toolset-provenance.md`](docs/toolset-provenance.md) records where those
published runs differed from the scripts here.

Any extra arguments are passed straight through to the loop script, so resuming
an interrupted run works the same way through either route:

```bash
python run.py --config configs/drd2_6cm4.yml --resume --resume_round 12 --resume_from sampling
./scripts/run_archive.sh --resume --resume_round 12 --resume_from sampling
```

Valid `--resume_from` stages are `sampling`, `ligprep`, `predocking`,
`docking`, `controlled`, `shape` and `selection`.

### Applying the workflow to another target

Nothing in the pipeline hardcodes DRD2 paths — every path is passed on the
command line — but two values still default to the 6CM4 campaign: the Glide
receptor-constraint label and the Glide job-name prefix.

1. Point `configs/paths.local.env` at your receptor, grid and reference ligand,
   and set `TARGET_PREFIX` there.
2. Build a Glide grid containing your own receptor constraint and pass its
   label, in Schrödinger's `CHAIN:RESNAME:RESNUM:ATOM(type):index` form:

   ```bash
   ./scripts/run_archive.sh --glide_constraint_label "A:ASP:155:OD1(hbond):1"
   ```

3. Edit the gate values and the `--controlled_interaction` requirement in
   `configs/gates_drd2_6cm4.env` to match your own design criteria.

The docking-score gate (`--docking_score_min`) is target-specific by
construction: the published value is the mean Glide SP score of risperidone
cross-docked into two independent DRD2 structures, minus one standard
deviation. Derive the equivalent number for your own reference ligand rather
than reusing `-8.687`.

## Target preparation

The receptor was prepared with Schrödinger's Protein Preparation Wizard
(hydrogens and disulfides assigned, protonation states from Epik at pH 7 ± 2,
loops and side chains rebuilt with Prime, hydrogen-bond network optimised with
PROPKA at pH 7, restrained minimisation with OPLS4). The Glide grid was built
around the co-crystallised ligand with default box settings plus a receptor
hydrogen-bond constraint on the ASP114 carboxylate.

## Data

The prepared DRD2 target — receptor, Glide grid and reference pose — is in
[`6CM4_case_study/`](6CM4_case_study/), so the commands in
[`paper-runs/`](paper-runs/) have everything they need to point at.

The pretrained starting checkpoint `crossdocked_fullatom_cond.ckpt` comes from
[DiffSBDD][diffsbdd].

Fine-tuned checkpoints, the cumulative archives and the per-round selection
tables run to hundreds of gigabytes and are deposited separately.

## Citation

This workflow fine-tunes a pretrained DiffSBDD model, so please cite DiffSBDD:

> Schneuing, A., Harris, C., Du, Y., Didi, K., Jamasb, A., Igashov, I., Du, W.,
> Gomes, C., Blundell, T. L., Lio, P., Welling, M., Bronstein, M. & Correia, B.
> Structure-based drug design with equivariant diffusion models.
> *Nature Computational Science* (2024).

Credit for the CrossDocked2020 dataset DiffSBDD was pretrained on belongs to
Francoeur et al., and for the DRD2 structure to the authors of PDB `6CM4`.

## Licence and acknowledgements

Released under the [MIT Licence](LICENSE).

This work is built directly on **[DiffSBDD][diffsbdd]** by Schneuing et al.
(MIT Licence). The generative model, its architecture and its pretrained
weights are entirely theirs; this repository contributes the gated
active-learning loop around them. DiffSBDD is neither redistributed nor
modified here — it is imported from a separate clone at the path given by
`--repo_dir`, so the upstream code stays untouched and independently
updatable.

Other tools relied on: **RDKit** for all pose-independent properties and the
PAINS/NIH alert catalogues; **`chembl-gen-check`** for the ChEMBL ring-system
precedent and LACAN checks; **Schrödinger** LigPrep, Epik, Glide and
`structutils.interactions` for ligand preparation, docking and interaction
detection.

[diffsbdd]: https://github.com/arneschneuing/DiffSBDD
