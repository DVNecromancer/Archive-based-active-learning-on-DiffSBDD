#!/usr/bin/env bash
# Archive-based active learning: successful molecules accumulate in a
# cumulative, deduplicated archive and the whole archive is used to build the
# training set for every subsequent round.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

launch "archive_based" "active_learning_loop.py" \
  "${TRAINING_ARM_ARGS[@]}" \
  --archive_training_mode cumulative_filter_pass \
  --archive_dedup_key_columns auto \
  --archive_keep_duplicate best_docking_score \
  --archive_max_size_ratio 0.5 \
  --min_archive_size_for_training 2 \
  "${SPLIT_RANDOM_90_10[@]}" \
  "$@"
