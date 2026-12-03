"""
Utility: annotation runs of the preliminary experiment on Hub task tags in the prompt
(appendix "Hub Task Tags in the Annotation Prompt"; analysed by 02_analyse_tag_influence.py).

An LLM annotates, for every paper of the 100-paper sample, the modality, task, subtask and
domain that the paper requires, based on the Hub information and up to three sample rows
of each of its datasets. The subtasks come from a preliminary tag vocabulary
(preliminary_tag_vocabulary.py, which includes the Hub task tags); every run
offers a random sample of --k of these tags (--full: all of them). Several runs with
different samples show how stable the chosen tags are (saturation statistics and plots
when --runs > 1).

The four conditions of the experiment differ only in the prompt:
  --no-hub-tags     leave out the Hub task tags (task_categories, task_ids) of each dataset
  --abstract        add the abstract of the paper
  --descriptions    add the description of each dataset (used in all four conditions)
e.g. (five runs each, one folder per condition, as read by 02_analyse_tag_influence.py):
  python utils/hub_tag_experiment/01_run_annotations.py --runs 5 --descriptions --no-hub-tags \\
      --outdir hub_tag_runs/no_tags_no_abstract
  python utils/hub_tag_experiment/01_run_annotations.py --runs 5 --descriptions --no-hub-tags --abstract \\
      --outdir hub_tag_runs/no_tags_with_abstract
  python utils/hub_tag_experiment/01_run_annotations.py --runs 5 --descriptions \\
      --outdir hub_tag_runs/tags_no_abstract
  python utils/hub_tag_experiment/01_run_annotations.py --runs 5 --descriptions --abstract \\
      --outdir hub_tag_runs/tags_with_abstract

Inputs:  hub_tag_experiment_papers.jsonl  (papers with their Hub datasets and dataset metadata)
         hub_tag_experiment_dataset_samples.jsonl    (sample rows per dataset)
Outputs: <outdir>/run_XX.jsonl (one per run), <outdir>/tag_saturation_stats.json and plots (--runs > 1)

Other modes
  --test [--n 30]   only the first N papers (output test_run_XX.jsonl)
  --skip N          leave out the first N papers
"""

import argparse
import json
import os
import time
import re
import openai
import random
import collections
import copy
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BENCHMARK_FILE   = "hub_tag_experiment_papers.jsonl"
SAMPLES_FILE     = "hub_tag_experiment_dataset_samples.jsonl"
OUTPUT_DIR       = "hub_tag_runs/run"  # folder for the runs (use one folder per condition)
OUTPUT_FILE      = "hub_tag_annotations.jsonl"
OUTPUT_FILE_TEST = "hub_tag_annotations_test.jsonl"

SLEEP_BETWEEN_CALLS = 1.0
MAX_RETRIES         = 3
RETRY_BACKOFF_BASE  = 10

MODEL = "gpt-4o"

# --------------------------------------------------
# TAG VOCABULARY
# --------------------------------------------------

from preliminary_tag_vocabulary import TAXONOMY_SUBTASKS

TAXONOMY_SET = set(TAXONOMY_SUBTASKS)


def sample_taxonomy(k: int, rng: random.Random | None = None) -> list[str]:
    """Draws k random tags from the tag vocabulary."""
    pool = rng or random
    return pool.sample(TAXONOMY_SUBTASKS, min(k, len(TAXONOMY_SUBTASKS)))


def build_taxonomy_block(subtasks: list[str]) -> str:
    return f"""
## MODALITY (one or more):
Text | Image | Audio | Video | Document | Tabular | Time-series | Graph | 3D

## TASK (Capability Level, one or more):
Classification | Token / Structured Prediction | Question Answering | Generation |
Retrieval | Ranking | Understanding / Semantic Reasoning | Detection | Segmentation |
Speech / Audio Processing | Time-series Forecasting | Robotics / Control |
Graph Learning | Representation Learning | Parsing

## SUBTASK (sampled HF task ids, choose only from these):
{", ".join(subtasks) if subtasks else "N/A"}

## DOMAIN (one or more):
General | Science (Biology) | Science (Chemistry) | Healthcare / Medical | Finance |
Legal | Software / Code | Climate / Environment | Arts | Music | Agentic Systems |
Synthetic Data
"""

# --------------------------------------------------
# PROMPTS
# --------------------------------------------------

SYSTEM_PROMPT = """You are a precise ML benchmark annotator. Your task is to classify what a research paper requires in terms of modality, task, subtask, and domain — based on the datasets it uses.

You will receive:
- The datasets used in a research paper
- For each dataset: its HuggingFace tags (task_categories, task_ids, language, modality, other_tags)
- For each dataset: up to 3 sample rows showing actual data content


Use ALL of this information together to infer what the paper actually needs.

Rules:
- Base your classification on WHAT THE PAPER NEEDS, not just what individual datasets provide
- If datasets cover multiple tasks, include all that are genuinely required by the paper
- use the sample rows to understand the data, especially for ambiguous cases
- For subtasks: ONLY choose from the exact list provided — do not invent new tags
- For domain: only mark non-General if there is clear evidence
- Ignore infrastructure/library tags like "library:datasets", "region:us", "format:parquet"
- Return ONLY valid JSON, no explanation, no markdown fences

Output format (strict JSON):
{
  "modality": ["Text"],
  "task": ["Classification", "Token / Structured Prediction"],
  "subtask": ["text-classification", "named-entity-recognition"],
  "domain": ["General"]
}"""


def build_user_prompt(record: dict, samples_by_dataset: dict, sampled_tags: list[str],
                      hub_tags: bool = True, descriptions: bool = False, abstract: bool = False) -> str:
    lines = ["", "Datasets used by this paper:"]

    for ds_name, meta in record.get("dataset_metadata", {}).items():
        lines.append(f"\n### Dataset: {ds_name}")

        task_cats = meta.get("task_categories", []) if hub_tags else []
        task_ids  = meta.get("task_ids", []) if hub_tags else []
        modality  = meta.get("modality", [])
        language  = meta.get("language", [])
        other     = [
            t for t in meta.get("other_tags", [])
            if not any(t.startswith(p) for p in [
                "library:", "region:", "format:", "doi:", "arxiv:"
            ])
        ]
        description = meta.get("description", "") if descriptions else ""
        paper_abstract = meta.get("abstract", "") if abstract else ""

        if task_cats: lines.append(f"  task_categories: {', '.join(task_cats)}")
        if task_ids:  lines.append(f"  task_ids: {', '.join(task_ids)}")
        if modality:  lines.append(f"  modality: {', '.join(modality)}")
        if language:  lines.append(f"  language: {', '.join(language)}")
        if other:     lines.append(f"  other_tags: {', '.join(other)}")
        if description: lines.append(f"  dataset_description: {description}")
        if paper_abstract: lines.append(f"  paper_abstract: {paper_abstract}")

        sample_data = samples_by_dataset.get(ds_name)
        if sample_data and sample_data.get("samples"):
            lines.append("  sample rows (first columns only):")
            for i, s in enumerate(sample_data["samples"][:3], 1):
                row = s.get("row", {})
                preview = {}
                for k, v in list(row.items())[:5]:
                    v_str = str(v)
                    preview[k] = v_str[:120] + "..." if len(v_str) > 120 else v_str
                lines.append(f"    row {i}: {json.dumps(preview, ensure_ascii=False)}")
        else:
            lines.append("  sample rows: (not available)")

    taxonomy = build_taxonomy_block(sampled_tags)
    lines.append(f"\n---\nTaxonomy to choose from:\n{taxonomy}")
    lines.append("\nReturn ONLY a JSON object with keys: modality, task, subtask, domain")
    return "\n".join(lines)

# --------------------------------------------------
# API
# --------------------------------------------------

def call_openai(client: openai.OpenAI, user_prompt: str) -> str:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                max_tokens=512,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            return response.choices[0].message.content
        except openai.RateLimitError:
            wait = RETRY_BACKOFF_BASE * attempt
            print(f"  ⚠️  Rate limit. Waiting {wait}s... (attempt {attempt}/{MAX_RETRIES})")
            time.sleep(wait)
        except openai.APIStatusError as e:
            if e.status_code in (529, 503, 500):
                wait = RETRY_BACKOFF_BASE * attempt
                print(f"  ⚠️  API overloaded ({e.status_code}). Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"API call failed after {MAX_RETRIES} attempts")


def parse_llm_output(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"```$", "", text.strip())
    try:
        result = json.loads(text)
        for key in ("modality", "task", "subtask", "domain"):
            if key not in result:
                result[key] = []
            elif isinstance(result[key], str):
                result[key] = [result[key]]
        # keep only tags of the vocabulary
        result["subtask"] = [t for t in result["subtask"] if t in TAXONOMY_SET]
        return result
    except json.JSONDecodeError as e:
        raise ValueError(f"Could not parse the LLM output: {e}\nOutput was:\n{text}")

# --------------------------------------------------
# LOADING
# --------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_samples_index(samples_records: list[dict]) -> dict:
    return {rec["dataset"]: rec for rec in samples_records if "dataset" in rec}

# --------------------------------------------------
# SATURATION ANALYSIS (across runs)
# --------------------------------------------------

def compute_saturation(all_run_results: list[list[dict]]) -> dict:
    """
    all_run_results: list of runs, each a list of paper results with 'subtask'.

    Returns:
      - cumulative[run][paper]:    unique tags after N papers
      - new_per_paper[run][paper]: new tags per paper
      - union_tags:                all tags ever chosen (over all runs)
      - intersection_tags:         tags chosen in EVERY run
      - tag_frequency:             in how many runs each tag was chosen
    """
    all_cumulative    = []
    all_new_per_paper = []
    all_final_sets    = []

    for run_results in all_run_results:
        seen = set()
        cumulative    = []
        new_per_paper = []
        for paper in run_results:
            tags = paper.get("llm_annotation", {}).get("subtask", [])
            before = len(seen)
            seen.update(tags)
            cumulative.append(len(seen))
            new_per_paper.append(len(seen) - before)
        all_cumulative.append(cumulative)
        all_new_per_paper.append(new_per_paper)
        all_final_sets.append(seen)

    union_tags        = set().union(*all_final_sets) if all_final_sets else set()
    intersection_tags = set.intersection(*all_final_sets) if all_final_sets else set()

    tag_frequency: dict[str, int] = collections.Counter()
    for s in all_final_sets:
        tag_frequency.update(s)

    return {
        "cumulative":         all_cumulative,
        "new_per_paper":      all_new_per_paper,
        "union_tags":         sorted(union_tags),
        "intersection_tags":  sorted(intersection_tags),
        "tag_frequency":      dict(sorted(tag_frequency.items(), key=lambda x: -x[1])),
        "num_runs":           len(all_run_results),
        "num_papers":         len(all_run_results[0]) if all_run_results else 0,
    }


def print_saturation_summary(stats: dict) -> None:
    import statistics

    final_counts = [c[-1] for c in stats["cumulative"]]
    mean = statistics.mean(final_counts)
    stdev = statistics.stdev(final_counts) if len(final_counts) > 1 else 0.0

    print("\n" + "=" * 55)
    print("SATURATION ANALYSIS")
    print("=" * 55)
    print(f"  Runs:                {stats['num_runs']}")
    print(f"  Papers per run:      {stats['num_papers']}")
    print(f"  Mean final tags:     {mean:.1f} ± {stdev:.1f}")
    print(f"  Union  (ever seen):  {len(stats['union_tags'])}")
    print(f"  Core   (every run):  {len(stats['intersection_tags'])}")
    print(f"\n  Core tags (in ALL runs):")
    for t in stats["intersection_tags"]:
        print(f"    ✓ {t}")
    print(f"\n  Top-10 by frequency:")
    for tag, count in list(stats["tag_frequency"].items())[:10]:
        print(f"    {tag:<45} {count}/{stats['num_runs']} runs")
    print("=" * 55)


def plot_saturation(stats: dict, output_dir: str, k: int) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        import numpy as np
    except ImportError:
        print("  ⚠️  matplotlib not installed -> no plots")
        return

    os.makedirs(output_dir, exist_ok=True)
    n_papers = stats["num_papers"]
    x = list(range(1, n_papers + 1))
    all_cum = np.array(stats["cumulative"])
    all_new = np.array(stats["new_per_paper"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Tag Saturation  |  {stats['num_runs']} LLM runs × {k} sampled tags per paper",
        fontsize=13, fontweight="bold",
    )

    # --- plot A: cumulative tags ---
    ax = axes[0]
    for row in all_cum:
        ax.plot(x, row, color="#aaaaaa", linewidth=0.8, alpha=0.5)
    mean_cum = all_cum.mean(axis=0)
    std_cum  = all_cum.std(axis=0)
    ax.plot(x, mean_cum, color="#2563EB", linewidth=2.2, label="Mean")
    ax.fill_between(x, mean_cum - std_cum, mean_cum + std_cum,
                    color="#2563EB", alpha=0.15, label="±1 std")
    ax.set_xlabel("Papers (cumulative)")
    ax.set_ylabel("Unique tags discovered")
    ax.set_title("Saturation curve")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.3)

    # --- plot B: new tags per paper ---
    ax2 = axes[1]
    mean_new = all_new.mean(axis=0)
    window   = min(5, n_papers)
    smoothed = np.convolve(mean_new, np.ones(window) / window, mode="valid")
    x_smooth = list(range(window, n_papers + 1))
    ax2.bar(x, mean_new, color="#93C5FD", alpha=0.6, label="Mean new/paper")
    ax2.plot(x_smooth, smoothed, color="#1D4ED8", linewidth=2,
             label=f"Rolling avg (w={window})")
    ax2.axhline(0, color="#888", linewidth=0.8)
    ax2.set_xlabel("Papers (cumulative)")
    ax2.set_ylabel("New tags added")
    ax2.set_title("New tags per paper  →  approaches 0 at saturation")
    ax2.legend(fontsize=9)
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(output_dir, "saturation_curve.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> plot saved: {path}")

    # --- plot C: tag frequencies ---
    top_n  = min(40, len(stats["tag_frequency"]))
    tags   = list(stats["tag_frequency"].keys())[:top_n]
    freqs  = [stats["tag_frequency"][t] for t in tags]
    colors = ["#2563EB" if t in set(stats["intersection_tags"]) else "#93C5FD" for t in tags]

    fig2, ax3 = plt.subplots(figsize=(12, max(5, top_n * 0.30)))
    ax3.barh(tags[::-1], freqs[::-1], color=colors[::-1], height=0.7)
    ax3.set_xlabel(f"Runs in which tag was chosen (max {stats['num_runs']})")
    ax3.set_title(f"Top {top_n} tags by frequency  (dark blue = core tag, in every run)")
    ax3.grid(axis="x", alpha=0.3)
    fig2.tight_layout()
    path2 = os.path.join(output_dir, "tag_frequencies.png")
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  -> plot saved: {path2}")

# --------------------------------------------------
# ONE RUN
# --------------------------------------------------

def run_annotation(
    client:        openai.OpenAI,
    benchmark:     list[dict],
    samples_index: dict,
    sampled_tags:  list[str],
    run_label:     str,
    output_file:   str,
    prompt_opts:   dict,
) -> list[dict]:
    """
    Annotates all papers in `benchmark` with the LLM; `sampled_tags` are the tags offered
    for every paper of this run. Writes the results to `output_file` and returns them.
    """
    total   = len(benchmark)
    results = []
    success = 0
    failed  = 0

    print(f"\n{'─' * 55}")
    print(f"  {run_label}  |  Tags: {sampled_tags[:5]}... ({len(sampled_tags)} total)")
    print(f"{'─' * 55}")

    with open(output_file, "w", encoding="utf-8") as f_out:
        for i, record in enumerate(benchmark, 1):
            paper_id = record.get("id", f"#{i}")
            title    = record.get("title", "").strip().replace("\n", " ")
            print(f"  [{i}/{total}] {paper_id}: {title[:60]}...")

            samples_by_dataset = {
                ds: samples_index[ds]
                for ds in record.get("huggingface_datasets", [])
                if ds in samples_index
            }

            try:
                user_prompt = build_user_prompt(record, samples_by_dataset, sampled_tags, **prompt_opts)
                raw_output  = call_openai(client, user_prompt)
                evaluation  = parse_llm_output(raw_output)
                print(f"    ✓ subtask={evaluation['subtask']}")
                success += 1
            except Exception as e:
                print(f"    ✗ Error: {e}")
                evaluation = {
                    "modality": [], "task": [], "subtask": [], "domain": [],
                    "annotation_error": str(e),
                }
                failed += 1

            final_record = {
                "id":                   record.get("id"),
                "title":                title,
                "github_links":         record.get("github_links", []),
                "query":                record.get("query"),
                "huggingface_datasets": record.get("huggingface_datasets", []),
                "dataset_metadata":     record.get("dataset_metadata", {}),
                "dataset_samples": {
                    ds: {
                        "status":            samples_index[ds].get("status"),
                        "sampling_strategy": samples_index[ds].get("sampling_strategy"),
                        "sampled_configs":   samples_index[ds].get("sampled_configs", []),
                        "samples":           samples_index[ds].get("samples", []),
                    }
                    for ds in record.get("huggingface_datasets", [])
                    if ds in samples_index
                },
                "llm_annotation":       evaluation,
                "sampled_taxonomy_tags": sampled_tags,
            }

            results.append(final_record)
            f_out.write(json.dumps(final_record, ensure_ascii=False) + "\n")
            f_out.flush()
            time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"  ✓ {success} succeeded, ✗ {failed} failed -> {output_file}")
    return results

# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Annotation runs of the Hub-tag experiment")
    parser.add_argument("--test",  action="store_true", help="only the first N papers (default: 5)")
    parser.add_argument("--n",     type=int, default=5, help="number of papers in test mode (default: 5)")
    parser.add_argument("--runs",  type=int, default=1, help="number of annotation runs (default: 1)")
    parser.add_argument("--k",     type=int, default=50, help="tags offered per run (default: 50)")
    parser.add_argument("--full",  action="store_true", help="one run with ALL tags of the vocabulary")
    parser.add_argument("--seed",  type=int, default=42, help="random seed (default: 42)")
    parser.add_argument("--outdir", default=OUTPUT_DIR, help=f"output folder of the runs (default: {OUTPUT_DIR})")
    parser.add_argument("--skip", type=int, default=0, help="leave out the first N papers (default: 0)")
    parser.add_argument("--no-hub-tags", action="store_true",
                        help="leave out the Hub task tags (task_categories, task_ids) of each dataset")
    parser.add_argument("--descriptions", action="store_true", help="add the description of each dataset")
    parser.add_argument("--abstract", action="store_true", help="add the abstract of the paper")
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if api_key is None:
        raise ValueError("OPENAI_API_KEY environment variable missing")
    client = openai.OpenAI(api_key=api_key)
    prompt_opts = {"hub_tags": not args.no_hub_tags, "descriptions": args.descriptions,
                   "abstract": args.abstract}
    print(f"Prompt: {prompt_opts}")

    print(f"Loading {BENCHMARK_FILE}...")
    benchmark = load_jsonl(BENCHMARK_FILE)
    print(f"  {len(benchmark)} papers loaded")

    print(f"Loading {SAMPLES_FILE}...")
    samples_index = build_samples_index(load_jsonl(SAMPLES_FILE))
    print(f"  {len(samples_index)} dataset samples loaded")

    if args.skip > 0:
        benchmark = benchmark[args.skip:]
        print(f"  ⏭️  Leaving out the first {args.skip} papers")

    if args.test:
        benchmark = benchmark[:args.n]
        print(f"\n⚙️  TEST MODE: papers {args.skip + 1}-{args.skip + len(benchmark)}")
    else:
        print(f"\n⚙️  All {len(benchmark)} papers (from #{args.skip + 1})")

    all_ds    = set(ds for r in benchmark for ds in r.get("huggingface_datasets", []))
    matched   = all_ds & set(samples_index.keys())
    unmatched = all_ds - set(samples_index.keys())
    print(f"  Datasets: {len(all_ds)} total, {len(matched)} with samples, {len(unmatched)} without")

    os.makedirs(args.outdir, exist_ok=True)

    num_runs = args.runs
    all_run_results: list[list[dict]] = []
    rng = random.Random(args.seed)

    for run_idx in range(1, num_runs + 1):
        # tags offered in this run
        if args.full:
            sampled_tags = TAXONOMY_SUBTASKS.copy()
            label = f"Run {run_idx}/{num_runs} (FULL - all {len(sampled_tags)} tags)"
        else:
            sampled_tags = sample_taxonomy(k=args.k, rng=rng)
            label = f"Run {run_idx}/{num_runs}"

        prefix = "test_" if args.test else ""
        out_file = os.path.join(args.outdir, f"{prefix}run_{run_idx:02d}.jsonl")

        all_run_results.append(run_annotation(
            client        = client,
            benchmark     = benchmark,
            samples_index = samples_index,
            sampled_tags  = sampled_tags,
            run_label     = label,
            output_file   = out_file,
            prompt_opts   = prompt_opts,
        ))

    # a single run is also written to the standard output file
    if num_runs == 1:
        single_out = OUTPUT_FILE_TEST if args.test else OUTPUT_FILE
        with open(single_out, "w", encoding="utf-8") as f:
            for r in all_run_results[0]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n📄 Result also saved: {single_out}")

        if args.test:
            json_path = single_out.replace(".jsonl", ".json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(all_run_results[0], f, ensure_ascii=False, indent=2)
            print(f"📄 Test overview: {json_path}")

    # saturation statistics (only meaningful with > 1 run)
    if num_runs > 1:
        stats = compute_saturation(all_run_results)
        stats_file = os.path.join(args.outdir, "tag_saturation_stats.json")
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(copy.deepcopy(stats), f, ensure_ascii=False, indent=2)
        print(f"  -> statistics saved: {stats_file}")

        print_saturation_summary(stats)
        plot_saturation(stats, output_dir=args.outdir, k=len(TAXONOMY_SUBTASKS) if args.full else args.k)

    print(f"\n✅ Done: {num_runs} run(s), {len(benchmark)} papers per run")
    print(f"   All results in: {args.outdir}/")


if __name__ == "__main__":
    main()
