# Commands as published

The exact commands used for the runs reported in the manuscript, kept verbatim
for the record. They reference the author's local paths and the three tool
directories described in [`../docs/toolset-provenance.md`](../docs/toolset-provenance.md).

To *run* the workflow, use the scripts in `scripts/`, which reproduce these
settings against the single toolset shipped in `pipeline/`.

| File | Arm | Tool directory used | Entrypoint |
| --- | --- | --- | --- |
| `archive_based.sh` | Archive-based active learning | `new_archive_training` | `active_learning_loop.py` |
| `classical.sh` | Classical active learning | `active_learning_tools_dynamic_gate` | `active_learning_loop.py` |
| `baseline.sh` | Unchanged pretrained DiffSBDD | `baseline_10_rounds` | `baseline_loop.py` |

All three were launched as resume invocations part-way through the campaign
(archive from round 12, baseline from round 11, classical as a fresh run). The
earlier rounds used the same flags without `--resume`, `--resume_round` and
`--resume_from`.

## Where the files these commands point at actually are

The paths below are the author's own and are kept unchanged, because the point
of this directory is to record exactly what was executed. The target files
themselves are in this repository:

| Path in these commands | In this repository |
| --- | --- |
| `.../receptor_n_pose/6CM4_grid_4_inter.pdb` | [`../6CM4_case_study/6CM4_grid_4_inter.pdb`](../6CM4_case_study/6CM4_grid_4_inter.pdb) |
| `.../receptor_n_pose/6CM4_grid_ASP114_hbond.zip` | [`../6CM4_case_study/6CM4_grid_ASP114_hbond.zip`](../6CM4_case_study/6CM4_grid_ASP114_hbond.zip) |
| `.../receptor_n_pose/6CM4_ref_pose.sdf` | [`../6CM4_case_study/6CM4_ref_pose.sdf`](../6CM4_case_study/6CM4_ref_pose.sdf) |

Two paths point outside this repository and are not redistributed:

| Path in these commands | Where to get it |
| --- | --- |
| `.../checkpoints/crossdocked_fullatom_cond.ckpt` | the [DiffSBDD](https://github.com/arneschneuing/DiffSBDD) release |
| `.../configs/crossdock_*_cond.yml` | the DiffSBDD clone you pass as `--repo_dir` |

To run the same campaign without editing paths by hand, use
`configs/drd2_6cm4.yml`, whose target paths already point at
`6CM4_case_study/`.

## Differences between these commands and `scripts/`

Three differences are deliberate and are the only ones that affect behaviour:

1. **Training split.** `classical.sh` was launched with
   `--training_split_policy train_only`, `archive_based.sh` with a random
   90:10 split. `scripts/run_classical.sh` uses the random 90:10 split so the
   two learning arms are directly comparable. See
   [`../docs/toolset-provenance.md`](../docs/toolset-provenance.md).
2. **Round count.** The two learning arms were launched with `--num_rounds 100`
   and stopped at 20; the baseline was launched with `--num_rounds 20`. The run
   scripts default to `NUM_ROUNDS=20`, the number actually reported.
3. **Gate schedule.** `classical.sh` passes a `--gate_order` string whose
   entries all carry the `_1` suffix, which makes it a single batch active from
   round 1 — behaviourally identical to the static gates the run scripts use,
   and to the baseline, which rejects `--gate_order` outright.
