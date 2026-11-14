#!/usr/bin/env bash
# No-training baseline: the frozen checkpoint is re-sampled once per round and
# pushed through the identical filtering pipeline. Nothing is trained, nothing
# accumulates, and each round is an independent draw. This is the control arm
# that makes a rising pass count in the two learning arms interpretable rather
# than indistinguishable from sampling noise.
#
# baseline_loop.py takes a single frozen --checkpoint and rejects --gate_order,
# so it gets CORE_ARGS rather than TRAINING_ARM_ARGS.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

# Round seeds are BASELINE_SEED + SEED_STRIDE * (round - 1). The stride must
# exceed the child-seed range parallel_sampling.py consumes per round, which is
# 10000 + fill rounds; baseline_loop.py validates this and refuses a stride that
# would let two rounds generate identical molecules.
BASELINE_SEED="${BASELINE_SEED:-42}"
SEED_STRIDE="${SEED_STRIDE:-100000}"

launch "baseline" "baseline_loop.py" \
  "${CORE_ARGS[@]}" \
  --checkpoint "${INITIAL_CHECKPOINT}" \
  --start_round_index 1 \
  --seed "${BASELINE_SEED}" \
  --seed_mode increment \
  --seed_stride "${SEED_STRIDE}" \
  --collect_passing \
  "$@"
