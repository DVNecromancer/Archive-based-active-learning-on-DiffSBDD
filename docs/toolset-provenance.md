# Which code produced which arm

The three published arms were run from three tool directories on the author's
machine. Two of those directories hold the *same* build:

| Arm | Tool directory | Build generation |
| --- | --- | --- |
| Archive-based | `new_archive_training` | current |
| Unchanged baseline | `baseline_10_rounds` | current — identical to the archive build |
| Classical | `active_learning_tools_dynamic_gate` | earlier |

This repository ships **one** toolset, the current build, in `pipeline/`. It is
a superset of all three: the shared stages, plus `archive_update.py` for the
archive arm and `baseline_loop.py` + `collect_passing.py` for the baseline arm.

So only one arm was produced by code that differs from what is shipped — the
classical arm. This note records exactly how that earlier build differed and
what was checked, so the published classical arm can be reproduced from the
shipped code.

## Baseline build vs archive build

Every file the two directories share is **byte-identical**: `AL_scoring.py`,
`sampling.py`, `parallel_sampling.py`, `ligprep.py`, `pre_docking_filter.py`,
`variant_properties.py`, `docking.py`, `controlled_interaction.py`,
`controlled_interaction_worker.py`, `shape_similarity.py`. (One file differed
by a single trailing newline.) Verified by hashing every file in both
directories.

`baseline_10_rounds` additionally contains two files that exist nowhere else:

- `baseline_loop.py` — `active_learning_loop.py` with the three training stages
  removed (`archive_update.py`, `process_training_data.py`, `fine_tuning.py`).
  It takes one frozen `--checkpoint` instead of `--initial_checkpoint` plus
  `--initial_config`, there is no checkpoint chaining between rounds, and it
  **rejects `--gate_order`** so every round applies the same filtering.
- `collect_passing.py` — a read-only collector that pools each round's passing
  molecules into one table. It does not touch the rounds.

Because the shared files are identical, the baseline arm needs no separate
reproduction argument: it is the shipped code, called with the training stages
switched off.

## Classical build vs archive build

Byte-identical in both builds: `docking.py`, `fine_tuning.py`,
`process_training_data.py`.

Differing: `active_learning_loop.py`, `AL_scoring.py`, `sampling.py`,
`ligprep.py`, `parallel_sampling.py`, `pre_docking_filter.py`,
`variant_properties.py`, `shape_similarity.py`, `controlled_interaction.py`,
`controlled_interaction_worker.py`.

Present in only one build: `archive_update.py` (archive build),
`test_npz.py` (classical build; an inspection utility that validates NPZ ligand
coordinates against the selected pose SDFs — not part of the loop).

## What actually changed

**`controlled_interaction.py`, `controlled_interaction_worker.py`** — a
shebang and encoding line. Otherwise identical.

**`variant_properties.py`** — the property *functions* are identical except
`calculate_stereocenter_counts`, which counts unassigned-then-assigned in one
build and assigned-then-unassigned in the other; the totals are the same by
construction. The remaining changes reorder dictionary keys and reword
docstrings. Verified empirically: both modules were run over the 20 Table S1
molecules plus three controls, and all 64 compared property fields were
identical for every molecule. The BOILED-Egg ellipse constants, ECFP4
settings, ChEMBL LACAN threshold and structural-alert catalogue list are
identical, as is `PROPERTY_GATE_DEFINITIONS`.

**`pre_docking_filter.py`** (2.3.0 → 2.4.0) — `evaluate_numeric_gate`,
`evaluate_boolean_gate` and `apply_filters` are byte-identical, so gating is
unchanged. The differences are gate-list ordering, extra CLI aliases, and the
bookkeeping that decides whether a summary-JSON flag such as
`stereocenter_counts_calculated_for_every_variant` reports true. None of this
affects which molecules pass.

**`AL_scoring.py`** — the archive build drops the `--top_percent` pruning from
`rank_and_select_variants` and selects every eligible variant. The classical
run set `--top_percent 100`, which selects `floor(n_eligible × 100/100)` —
every eligible variant. The two are therefore equivalent for this experiment.
`build_descriptor_filters` differs only in the order of the descriptor tuples;
since all gates are hard ANDs, order does not change the passing set.

**`active_learning_loop.py`** — the archive build adds seven archive-specific
functions and modifies the nine that must know about the archive (the
`selected_csv` handed to training becomes the archive CSV, the archive step is
inserted into the round, and the new arguments are parsed and validated).

**`parallel_sampling.py`, `sampling.py`, `ligprep.py`, `shape_similarity.py`** —
rewritten between builds for robustness (NFS-safe temporary-directory cleanup
in `sampling.py`, a different multi-GPU scheme in `parallel_sampling.py`, and
so on) and for the different parallel-sampling flags. `shape_similarity.py` was
disabled in both runs (`--no_shape_similarity`).

## Settings that differed between the published runs

**The gate curriculum is a no-op.** The classical command passes
`--gate_order` with every gate suffixed `_1`, plus
`--gate_order_target_mode count --gate_order_target_value 10000`. The schedule
parser groups by that suffix, so all twelve gates sit in batch 1, are active
from round 1, and there is no batch 2 to unlock. This matches the archive
arm's static gates. (The run directory name, `classical_all_stage1_...`,
records the same intent.)

**The train/validation split differed, and the manuscript does not say so.**

| Arm | Policy | Effect |
| --- | --- | --- |
| Archive-based | `random`, 0.9 / 0.1 / 0.0 | trains on a random 90%, validates on the held-out 10% |
| Classical | `train_only`, 1.0 / 0.0 / 0.0 | `process_training_data.py` duplicates every example into **both** the train and validation sets, so the model trains on 100% of its passing molecules and validates on the same molecules |

The manuscript's Methods state that both strategies used a random 90:10 split.
Two consequences:

- The classical arm trained on ~11% more examples per round than a 90:10 split
  would have given it, and on correspondingly more batches. The discrepancy
  therefore runs *against* the reported result rather than for it: the
  archive-based model produced 832 pose-level passes to the classical model's
  291 while the classical model was being given all of its data.
- `loss/val` is not a held-out quantity in the classical arm, so the
  `best-model` checkpoint it selects is not meaningful. This does not affect
  the experiment: `fine_tuning.py` passes `last.ckpt`, not the best checkpoint,
  to the next round (`checkpoint_for_next_sampling`).

`scripts/run_classical.sh` uses `SPLIT_RANDOM_90_10`, so the two learning
arms are directly comparable and match what the Methods describe. To reproduce
the published classical arm exactly, swap in `SPLIT_TRAIN_ONLY` (both arrays
are defined in `configs/gates_drd2_6cm4.env`), or run
`paper-runs/classical.sh`, which is kept verbatim.

**Starting config filename.** The classical run passed
`crossdock_ca_cond.yml` and the archive run `crossdock_fullatom_cond.yml`,
while both used the same `crossdocked_fullatom_cond.ckpt` checkpoint.
`fine_tuning.py` merges the checkpoint's own hyperparameters over the YAML and
records `architecture_source: previous_checkpoint_hyper_parameters`, so the
architecture should have come from the checkpoint in both cases and the
filename difference should be cosmetic. Confirm from round 1 of each run:
`round_001/08_finetune/finetune_config_resolved.yml` records
`architecture_source`, `pocket_representation` and the `egnn_params` actually
used.

**Minor.** `--workers 30` (classical) vs `40` (archive and baseline),
compute only. `--allow_zero_selection` was set for the archive and baseline
arms but not the classical one; without it a round that produced no passing
molecule would have aborted the classical run, which did not occur.

**Baseline round seeds.** `baseline_loop.py` derives each round's sampling seed
as `--seed + --seed_stride * (round - 1)`. The published run passed `--seed 42`
and no `--seed_stride`, so the default stride of 100000 applied and the rounds
sampled with seeds 42, 100042, 200042, … The stride has to clear the child-seed
range `parallel_sampling.py` consumes within a round (one seed per GPU, plus a
band at +10000 for fill rounds); `baseline_loop.py` validates this and refuses
a stride small enough to let two rounds generate identical molecules.

## Summary

The baseline arm ran on code byte-identical to the shipped toolset, so it
needs no reproduction argument at all.

For the classical arm, given the flags each run used, the earlier build is
functionally equivalent to the shipped one for every step that decides which
molecules pass — sampling bookkeeping, property calculation, the thirteen
gates, docking, the interaction checks, and representative-pose selection.

The one substantive difference between the published arms is the
train/validation split. That is a run setting rather than a code difference,
it is reproducible from the shipped toolset either way, and it is the one item
in this note that the manuscript's Methods section currently describes
incorrectly.
