# DataFitBench: Dynamic dataset retrieval benchmark

Code of the master's thesis *Finding Data That Fits: A Dynamic, Requirement-Based Benchmark for LLM Dataset Retrieval* (Saarland University, 2026).

DataFitBench evaluates how well retrieval systems find suitable datasets on the Hugging Face Hub. Its research needs come from recent papers: for every paper and usage (e.g. evaluation, fine-tuning), the datasets the paper used are described in an ontology of tasks and facets, which gives a *requirement profile*. A retrieved dataset counts as suitable if it fulfils this profile, not only if it is the exact dataset the paper used. Because the research needs are built automatically from papers, the benchmark can be rebuilt at any time, e.g. from papers published after the knowledge cutoff of a new model.

The repository also contains **DatasetChat**, a knowledge-graph-based retrieval system, and an agentic baseline that searches the Hub with the tools of the Hugging Face MCP server.

## Repository structure

```
ontology.json                  the DataFitBench ontology (canonical tasks and facets)
model_cutoffs.json             knowledge cutoff of every model
benchmark_construction/        building the benchmark (steps 01-08, run_construction.sh/.sub)
benchmark_evaluation/          running the retrieval systems and scoring them
  datasetchat/                 DatasetChat (knowledge-graph-based retrieval)
  cluster/                     retrieval runs on GPUs (vLLM; HTCondor or local)
utils/                         additional analyses, the thesis-specific benchmark assembly,
                               the ontology construction and the preliminary Hub-tag experiment
```

All scripts are run from the **repository root**: every step reads the output of the steps before it from there and writes its own output there.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in the repository root:

```
OPENAI_API_KEY=...    # GPT-5.2: annotation steps, query generation, dataset characterisation
HF_TOKEN=hf_...       # Hugging Face Hub and MCP server (or run `hf auth login`)
```

The open-weight models are served with vLLM (0.27.1) in a conda environment (default name `vllm_py312`, with vLLM, LiteLLM and the packages above). The two Gemma 4 models need Transformers 5.14.1; the launcher creates a separate environment for them automatically. Paths and names can be changed with environment variables (see the header of `benchmark_evaluation/cluster/run_experiments.sh`).

## Running the pipeline

The whole pipeline consists of three runs. On an HTCondor cluster, submit them from the repository root (`mkdir -p condor_logs` first); without HTCondor, run the shell scripts directly.

| | HTCondor | Without HTCondor | Result |
|---|---|---|---|
| 1. Build the benchmark | `condor_submit benchmark_construction/run_construction.sub` | `bash benchmark_construction/run_construction.sh` | `benchmark.jsonl`, `requirement_profiles.jsonl` |
| 2. Retrieval runs | `condor_submit benchmark_evaluation/cluster/main.sub` | `bash benchmark_evaluation/cluster/run_all.sh benchmark_evaluation/cluster/main.sub` | `v5/`, `v5_kg/` |
| 3. Evaluation | `condor_submit benchmark_evaluation/run_evaluation.sub` | `bash benchmark_evaluation/run_evaluation.sh` | `results/` |

All steps can be interrupted and run again: finished papers, samples and datasets are skipped.

### 1. Building the benchmark

`run_construction.sh` runs these steps in order (`--from 03` continues at a given step):

| Step | Script | What it does | Reads | Writes |
|---|---|---|---|---|
| 01 | `01_fetch_daily_papers.py` | Downloads papers from Hugging Face Daily Papers, with publication dates | | `paper_pool.jsonl` |
| 02 | `02_select_papers.py` | Selects papers so that every model has 50 papers in the 6 months before and 50 in the 6 months after its knowledge cutoff (RQ4), plus reserve papers | `paper_pool.jsonl`, `model_cutoffs.json` | `papers_to_annotate.jsonl`, `reserve_papers.jsonl`, `paper_dates.json` |
| 03 | `03_extract_paper_sections.py` | Rule-based: extracts the dataset-relevant sections of each paper from ar5iv | `papers_to_annotate.jsonl` | `paper_sections.json` |
| 04 | `04_extract_datasets_and_usage.py` | LLM: datasets used in each paper and their usages, with evidence | `papers_to_annotate.jsonl`, `paper_sections.json` | `paper_datasets_and_usages.json` |
| 05 | `05_annotate_dataset_tasks.py` | LLM: task, capabilities, learning objective, modality and domain of each dataset | as step 04 + `paper_datasets_and_usages.json` | `paper_dataset_annotations.json` |
| 06 | `06_group_by_usage.py` | Groups the datasets of each paper by usage (no LLM) | `paper_dataset_annotations.json` | `usage_groups.jsonl` |
| 07 | `07_map_requirements_to_ontology.py` | LLM: maps each usage group onto the ontology -> requirement profiles | `usage_groups.jsonl`, `ontology.json` | `requirement_profiles.jsonl` |
| 08 | `08_generate_queries.py` | LLM: writes the search query of each paper from its title and abstract; the usages are appended as a fixed block | `requirement_profiles.jsonl`, `paper_pool.jsonl` | `benchmark.jsonl` |

`query_generation.py` holds the prompt and the functions of the query generation.

### 2. Retrieval runs

`cluster/run_experiments.sh` runs one model through all configurations of one experiment: it starts a vLLM server for the model (one per context window), checks the MCP server and the model's tool calls (`preflight_checks.py`), and runs the agentic baseline and/or DatasetChat with `01_run_retrieval.py`. Each submit file contains exactly the models and configurations of the thesis; one submission runs the whole experiment, one job per model.

| Submit file | Experiment | Benchmark | Configurations | Output |
|---|---|---|---|---|
| `main.sub` | main configuration | `benchmark.jsonl` (307 papers) | 10 baselines (greedy, 32k context, 10 results per search) and DatasetChat S3 with 8 backbones | `v5/`, `v5_kg/` |
| `grid.sub` | hyperparameter grid | `benchmark_subset.jsonl` (100 papers) | 10 baselines x 8 configurations (context 16k/32k x default/greedy sampling x 10/free results per search) | `v4/` |
| `ablation.sub` | DatasetChat ablation | `benchmark_subset.jsonl` | 12 settings (S0 ... S3, with and without judgment) with 4 backbones (132 configurations) | `v4_kg/` |

A single model: `bash benchmark_evaluation/cluster/run_experiments.sh main "Qwen/Qwen3-14B|hermes|default|qwen3|1|"`. Infrastructure errors (MCP server, network, vLLM) are retried and never counted against a model; a job that still ends with such errors is resubmitted automatically and computes only the missing samples. Run logs are written to `logs/`.

### 3. Evaluation

`run_evaluation.sh` annotates every dataset returned in any run (once per dataset, shared by all runs, in `returned_datasets/`) and then scores and analyses all runs with `run_scoring_and_analyses.py`:

| Step | Script | What it does | Writes |
|---|---|---|---|
| 02 | `02_characterise_datasets.py` | Describes every returned dataset from its Hub information (LLM); records invented / unresolvable IDs; popularity for RQ3 | `returned_datasets/dataset_characterisations.jsonl`, `dataset_lookup_failures.jsonl` |
| 03 | `03_infer_dataset_usages.py` | Rule-based: usages each dataset is suitable for | `returned_datasets/dataset_usages.jsonl` |
| 04 | `04_map_datasets_to_ontology.py` | LLM: maps every returned dataset onto the ontology | `returned_datasets/dataset_ontology_mappings.jsonl` |
| 05 | `05_merge_predictions.py` | Attaches the annotations of the returned datasets to every retrieval result | `<run folder>/merged/` |
| 06 | `06_build_scorecards.py` | Scores every run against `requirement_profiles.jsonl` | `<run folder>/scorecards/` |
| 07 | `07_compare_configurations.py` | Compares configurations (bootstrap intervals, ablation ladder, ...) | `model_comparison.json`, `comparison_tables/` |
| 08 | `08_analyse_research_questions.py` | Analyses for RQ1-RQ5, incl. the knowledge-cutoff analysis (`paper_dates.json`, `model_cutoffs.json`) | `rq_analyses.json`, `rq_tables/` |

Steps 07 and 08 write one folder per comparison:

| Folder | Contents | Thesis |
|---|---|---|
| `results/v5_default/` | main configuration: 10 baselines and DatasetChat S3 on 307 papers | results chapter, RQ1-RQ5 |
| `results/v4_baselines/` | hyperparameter grid of the baselines | robustness, appendix |
| `results/v4_datasetchat/` | ablation of DatasetChat | RQ5 ablation, appendix |

`common.py` is shared by the baseline and DatasetChat (usage definitions, LLM wrapper, MCP connection and retries), so that infrastructure errors are handled identically for both systems. `datasetchat/datasetchat_agent.py` implements the DatasetChat pipeline and its ablation settings `s0` ... `s3` (with and without judgment, `_nj`); `datasetchat/knowledge_graph.py` defines the knowledge graph.

## Reproducing the thesis

The LLM steps are not deterministic, so building the benchmark again gives a new benchmark of the same kind. To reproduce the numbers of the thesis, use the released benchmark files `benchmark.jsonl` (307 papers), `benchmark_subset.jsonl` (100 papers) and `requirement_profiles.jsonl`, and start with the retrieval runs (`main.sub`, `grid.sub`, `ablation.sub`) and the evaluation.

The thesis benchmark was built in two rounds: a first benchmark of 100 papers (`benchmark_subset.jsonl`, used for the hyperparameter grid and the ablation), extended by papers selected for the knowledge-cutoff analysis. All papers were annotated again in the same format, but the 100 papers kept their queries, so that the runs on the subset stay valid. `utils/thesis_benchmark/` contains the scripts for this:

```bash
python benchmark_construction/01_fetch_daily_papers.py
python benchmark_construction/02_select_papers.py --benchmark benchmark_subset.jsonl
python utils/thesis_benchmark/build_annotation_list.py           # adds the 100 papers to papers_to_annotate.jsonl
python benchmark_construction/03_extract_paper_sections.py       # steps 03-07 as above
python benchmark_construction/04_extract_datasets_and_usage.py
python benchmark_construction/05_annotate_dataset_tasks.py
python benchmark_construction/06_group_by_usage.py
python benchmark_construction/07_map_requirements_to_ontology.py
python benchmark_construction/08_generate_queries.py --output benchmark_new_papers.jsonl
# unusable papers (no ar5iv version, no usage with datasets) -> replaced by reserve papers of the same month
python utils/thesis_benchmark/find_replacement_papers.py --dropped <IDs without ar5iv version>
python utils/thesis_benchmark/annotate_replacement_papers.py     # steps 03-07 for the replacements
python benchmark_construction/08_generate_queries.py --ids replacement_papers_usable.txt --output benchmark_new_papers.jsonl
python utils/thesis_benchmark/build_full_benchmark.py            # subset (queries unchanged) + new papers -> benchmark.jsonl
```

## Utilities (`utils/`)

| Script | What it does |
|---|---|
| `check_runs.py` | Error types of the runs, how often DatasetChat used its fallback steps, run-to-run comparison of the main configuration on the 100 papers (`repeat-all --a v4 v4_kg --b v5 v5_kg`), tool-call loops |
| `count_returned_ids_on_hub.py` | Share of returned dataset IDs that exist on the Hub, are invented, or are models/spaces (`--simple`) |
| `check_paper_dates.py` | Compares the publication dates of the papers (arXiv ID, Hugging Face, arXiv API) and counts papers before/after each cutoff |
| `collect_sampling_settings.py` | Collects the sampling and serving settings of all runs (appendix table) |
| `extract_llm_profiles_for_manual_check.py` | Exports requirement profiles in the format of the manual annotations, for the manual validation |
| `rerun_failed_queries.py` | Reruns queries that still failed because of the infrastructure (`collect`) and puts the new records into the result files (`merge`) |
| `thesis_benchmark/` | How the thesis benchmark was assembled from the 100-paper subset and the new papers (see above) |
| `ontology_construction/` | Building the task inventory of the ontology: clustering of the task descriptions (`02_…`), canonical names by an LLM (`03_…`), duplicate check after the manual refinement (`04_…`), saturation check on additional papers (`05_…`); the numbers follow the construction steps in the thesis, and `ontology.json` is the result |
| `hub_tag_experiment/` | Preliminary experiment (appendix): does the annotation model adopt the Hub task tags when they are in the prompt? `01_run_annotations.py` runs the four conditions, `02_analyse_tag_influence.py` compares them |

Inputs that no script in this repository produces: `benchmark_subset.jsonl` (released with the benchmark files); for `utils/ontology_construction/`: `task_descriptions.json` and `task_descriptions_additional_papers.json` (task descriptions extracted by an LLM, ontology step 1) and `canonical_task_list_refined.json` (manual refinement); for `utils/hub_tag_experiment/`: `hub_tag_experiment_papers.jsonl` and `hub_tag_experiment_dataset_samples.jsonl`.

## Citation

```
Hanna Helbig. Finding Data That Fits: A Dynamic, Requirement-Based Benchmark for LLM
Dataset Retrieval. Master's thesis, Saarland University, 2026.
```
