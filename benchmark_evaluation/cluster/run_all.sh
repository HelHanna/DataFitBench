#!/bin/bash
# ==================================================
# Runs all entries of a submit file one after the other on THIS machine (no HTCondor),
# with exactly the models and options of its queue list:
#
#   bash benchmark_evaluation/cluster/run_all.sh benchmark_evaluation/cluster/main.sub
#
# Run from the repository root. Models with tp=2 need two GPUs: set e.g.
# CUDA_VISIBLE_DEVICES=0,1. A failed model does not stop the others; rerunning the
# script continues where it stopped (finished samples are skipped).
# ==================================================
set -uo pipefail
SUB="${1:?usage: run_all.sh <submit file, e.g. benchmark_evaluation/cluster/main.sub>}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT=$(awk -F'=' '/^experiment[[:space:]]*=/{gsub(/[[:space:]]/, "", $2); print $2}' "$SUB")
[ -n "$EXPERIMENT" ] || { echo "No 'experiment = ...' line in $SUB"; exit 2; }

# queue lines: <gpus> <cpus> <memory> <gpumem> <model config> [options]
mapfile -t ENTRIES < <(awk '/^queue .* from \($/{f=1; next} f && /^\)/{f=0} f' "$SUB" \
                       | sed 's/^[[:space:]]*//' | grep -v -e '^#' -e '^$')
echo "$EXPERIMENT: ${#ENTRIES[@]} model(s) from $SUB"

FAILED=()
for entry in "${ENTRIES[@]}"; do
    read -r _gpus _cpus _mem _gpumem cfg opts <<< "$entry"
    read -ra OPTS <<< "${opts:-}"
    echo "=================== $EXPERIMENT | $cfg ${opts:-} ==================="
    bash "$DIR/run_experiments.sh" "$EXPERIMENT" "$cfg" "${OPTS[@]}"
    rc=$?
    [ "$rc" -ne 0 ] && FAILED+=("$cfg (exit $rc)")
done

echo "=================== DONE: $EXPERIMENT ==================="
if [ "${#FAILED[@]}" -gt 0 ]; then
    printf 'not complete (rerun this script to continue):\n'; printf '  %s\n' "${FAILED[@]}"
    exit 1
fi
echo "all models complete"
