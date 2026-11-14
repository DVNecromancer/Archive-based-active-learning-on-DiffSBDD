#!/usr/bin/env bash
# Classical active learning: only the molecules that passed in the round just
# finished are used to build the training set. Nothing accumulates.
#
# NOTE ON THE TRAINING SPLIT
# The paper's classical arm was launched with --training_split_policy
# train_only (train fraction 1.0), which process_training_data.py expands into
# train == val, because DiffSBDD's trainer.fit requires a validation loader.
# The archive arm used a random 90:10 split. This script uses the random 90:10
# split for both arms so they are directly comparable; the command actually
# used for the paper is preserved verbatim in paper-runs/classical.sh.
# See docs/toolset-provenance.md for the full note.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

launch "classical" "active_learning_loop.py" \
  "${TRAINING_ARM_ARGS[@]}" \
  --archive_training_mode disabled \
  "${SPLIT_RANDOM_90_10[@]}" \
  "$@"
