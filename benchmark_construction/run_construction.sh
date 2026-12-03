#!/bin/bash
# ==================================================
# Builds the benchmark: runs construction steps 01-08 in order.
#
#   bash benchmark_construction/run_construction.sh            # all steps
#   bash benchmark_construction/run_construction.sh --from 03  # continue at step 03
#
# Run from the repository root (or submit run_construction.sub from there). Every step
# reads the output of the steps before it from the repository root; the result is
# benchmark.jsonl (queries) with requirement_profiles.jsonl (requirement profiles).
# Needs OPENAI_API_KEY (and HF_TOKEN) in the environment or in .env.
#
# The script stops at the first failing step. Steps 03-08 skip papers that are already
# done, so after an interruption, simply run the script again (with --from).
#
# Optional environment variables: CONDA_SH, CONDA_ENV (conda environment to activate),
# SELECT_ARGS (extra options of step 02, e.g. "--exclude-models Qwen3.5-35B-A3B").
# ==================================================
set -euo pipefail

FROM="01"
if [ "${1:-}" = "--from" ]; then FROM="${2:?--from needs a step number, e.g. 03}"; fi

if [ -n "${CONDA_ENV:-}" ] && [ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]; then
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate "$CONDA_ENV"
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
read -ra SELECT_OPTS <<< "${SELECT_ARGS:-}"

step() {   # step <number> <script> [args...]
    local n=$1 script=$2; shift 2
    [[ "$n" < "$FROM" ]] && return 0
    echo "========== step $n: $script =========="
    python "$DIR/$script" "$@"
}

step 01 01_fetch_daily_papers.py                  # -> paper_pool.jsonl
step 02 02_select_papers.py "${SELECT_OPTS[@]}"   # -> papers_to_annotate.jsonl, reserve_papers.jsonl, paper_dates.json
step 03 03_extract_paper_sections.py              # -> paper_sections.json
step 04 04_extract_datasets_and_usage.py          # -> paper_datasets_and_usages.json
step 05 05_annotate_dataset_tasks.py              # -> paper_dataset_annotations.json
step 06 06_group_by_usage.py                      # -> usage_groups.jsonl
step 07 07_map_requirements_to_ontology.py        # -> requirement_profiles.jsonl
step 08 08_generate_queries.py                    # -> benchmark.jsonl

echo "========== done: benchmark.jsonl, requirement_profiles.jsonl =========="
