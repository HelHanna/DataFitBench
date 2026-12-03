#!/bin/bash
# ==================================================
# Evaluates the finished retrieval runs: annotates every returned dataset (steps 02-04)
# and scores and analyses all runs (steps 05-08), with the settings of the thesis.
#
#   bash benchmark_evaluation/run_evaluation.sh
#
# Run from the repository root after the retrieval runs (cluster/main.sub, grid.sub,
# ablation.sub) have finished. Reads the runs in v4/, v4_kg/, v5/, v5_kg/ and
# requirement_profiles.jsonl; writes returned_datasets/ and one folder per comparison in
# results/ (e.g. results/v5_default/ for the main configuration). Needs OPENAI_API_KEY and
# HF_TOKEN. Steps 02 and 04 skip datasets that are already annotated, so the script can
# simply be run again after an interruption.
#
# Optional environment variables: CONDA_SH, CONDA_ENV (conda environment to activate).
# ==================================================
set -euo pipefail

if [ -n "${CONDA_ENV:-}" ] && [ -f "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" ]; then
    source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
    conda activate "$CONDA_ENV"
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========== step 02: characterise the returned datasets =========="
python "$DIR/02_characterise_datasets.py" --snapshot-hub-metadata
echo "========== step 03: infer dataset usages =========="
python "$DIR/03_infer_dataset_usages.py"
echo "========== step 04: map the datasets onto the ontology =========="
python "$DIR/04_map_datasets_to_ontology.py"
echo "========== steps 05-08: scoring and analyses =========="
python "$DIR/run_scoring_and_analyses.py" --restrict-gold-to-predicted --rq4-design 6:2:25 --fetch-paper-dates

echo "========== done: results/ =========="
