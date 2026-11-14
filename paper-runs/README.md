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
