"""
Benchmark construction, step 04: extract the datasets of each paper and their usage.

For every paper, the title, the abstract and the sections extracted from its ar5iv
version (03_extract_paper_sections.py, paper_sections.json) are combined
into one input text. An LLM (GPT-5.2) lists the datasets that the paper uses and
assigns each dataset one or more usages (source, pretraining, training, fine_tuning,
evaluation, ablation, data_collection), each with evidence quoted from the paper.

Input:  papers_to_annotate.jsonl                 (papers to annotate, output of step 02)
        paper_sections.json   (sections per paper)
Output: paper_datasets_and_usages.json         (datasets + usages per paper)

The script can be stopped and restarted: papers already in the output are skipped.
"""
import re
import os
import json
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODEL = "gpt-5.2"

INPUT_PAPERS_FILE = "papers_to_annotate.jsonl"   # papers to annotate (id or paper_id, title, abstract)
SECTIONS_TEXT_FILE = "paper_sections.json"
DATASETS_AND_USAGES_FILE = "paper_datasets_and_usages.json"

BATCH_LIMIT = 500          # max papers to process in this run
CHECKPOINT_INTERVAL = 1    # save progress every N newly-processed papers (1 while testing)


# ============================================================
# PROGRESS PERSISTENCE
# ============================================================

def load_progress(filename: str) -> dict:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()

            if not content:
                print(f"WARNING: {filename} is empty, starting fresh")
                return {}

            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"WARNING: {filename} is corrupted, starting fresh")
                return {}

    return {}


def save_progress(results: dict, filename: str):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def load_json(filename: str) -> dict:
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if not content:
                return {}
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"WARNING: {filename} is corrupted or empty")
                return {}
    return {}


# ============================================================
# INPUT TEXT ASSEMBLY
# ============================================================

def build_paper_text(title: str, abstract: str, sections: dict) -> str:
    """
    Combines title, abstract, and pre-extracted section texts into a
    single input string for the LLM. `sections` is a dict of
    {section_path: section_text} as saved by the ar5iv extraction
    script. Section paths are included as headers so the LLM retains
    some structural context (e.g. distinguishing "evaluation > code
    comprehension" from "further analysis > code comprehension").
    """
    parts = []

    if title:
        parts.append(f"Title: {title}")
    if abstract:
        parts.append(f"Abstract: {abstract}")

    for path, text in sections.items():
        if text and text.strip():
            parts.append(f"[{path}]\n{text.strip()}")

    return "\n\n".join(parts)


# ============================================================
# JSON PARSING HELPER
# ============================================================

def _parse_llm_json(raw_text: str, label: str):
    raw_text = raw_text.strip()
    raw_text = re.sub(r"```(?:json)?\s*", "", raw_text).strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        print(f"    [{label}] JSON parse error at pos {e.pos}: {repr(raw_text[max(0, e.pos - 20):e.pos + 20])}")
        try:
            last_brace = raw_text.rfind('}')
            if last_brace == -1:
                return []
            partial = raw_text[:last_brace + 1]
            salvaged = json.loads(partial + ']')
            print(f"    [{label}] Salvaged {len(salvaged)} entries from partial output")
            return salvaged
        except Exception as e2:
            print(f"    [{label}] Salvage also failed: {e2}")
            return []


# ============================================================
# PASS 1: DATASET EXTRACTION + USAGE
# ============================================================

EXTRACTION_PROMPT_TEMPLATE = """You are a scientific paper evidence extraction assistant.

Your task is to extract datasets and their usage from a scientific paper.

Paper excerpt:
{paper_text}

Rules:

1. Dataset extraction:
- Extract only datasets explicitly mentioned in the paper.
- Keep dataset names exactly as written.
- Do not merge datasets.
- Do not normalize dataset names.
- Do not use prior knowledge about datasets.
- Ignore datasets that appear only in:
    - Related Work
    - Background
    - Literature Review
    - References
  unless the authors explicitly state that they also use that dataset in their own experiments.
- Do not annotate datasets that are not used in the paper.
- If no datasets are used in the paper, return an empty list: []

2. Dataset usage:
Assign one or more of the following usage types to each dataset.
Only assign a usage if it is explicitly supported by the paper, and only if you can quote
evidence for it. If you cannot quote supporting text, do not assign the usage.

- data_collection
  The authors create, collect, curate, or construct a new dataset in this paper.
  This usage applies only to the newly created dataset itself.

- source
  An existing dataset or data source that is used as input to create, filter, or curate another dataset introduced in this paper.
  The dataset is not directly used for model training or evaluation, but serves as source material.

- pretraining
  The dataset is used for language model pretraining or continual pretraining before downstream supervised training or fine-tuning.

- training
  The dataset is used for supervised or self-supervised model training.
  Do not use this category for language model pretraining or fine-tuning.

- fine_tuning
  The dataset is used to adapt an already pretrained model using supervised fine-tuning (SFT), instruction tuning, preference tuning, or similar post-pretraining training.

- evaluation
  The dataset is used to evaluate, test, benchmark, or compare model performance.
  Use this category for all evaluation datasets, including benchmark datasets.

- ablation
  The dataset is used in an ablation study or controlled experiment to analyze the effect of individual components, design choices, or training strategies.
  Assign this usage only if the paper explicitly identifies the experiment as an ablation study or performs controlled analyses on this dataset.

A dataset may have multiple usage types if explicitly stated.
For example, a dataset introduced in the paper may have both "data_collection" and "pretraining".

For every assigned usage, quote the relevant phrase(s) from the paper as evidence.

Return only valid JSON.

Schema (always use a list for "name", even for a single dataset):

[
  {{
    "name": [""],
    "usage_mentions": [
      {{
        "usage": "evaluation",
        "evidence": [""]
      }}
    ]
  }}
]

If multiple datasets fulfill the same purpose and usage in the paper, list all names together
instead of repeating the entry:

[
  {{
    "name": ["ARC-E", "ARC-C", "BoolQ", "Wiki2", "Winogrande", "Hellaswag", "PIQA"],
    "usage_mentions": [
      {{
        "usage": "evaluation",
        "evidence": [""]
      }}
    ]
  }}
]

Only group datasets when they share the same usage in the paper.
Do not include reasoning.
"""


def llm_extract_datasets_usage(paper_text: str):
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(paper_text=paper_text)

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You extract dataset names and their usage from scientific papers. Output only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        temperature=0.0,
        max_completion_tokens=2500,
    )

    raw_text = completion.choices[0].message.content.strip()
    print(f"    [step 05] RAW LLM OUTPUT: {repr(raw_text[:200])}")

    token_usage = {
        "input_tokens": completion.usage.prompt_tokens,
        "output_tokens": completion.usage.completion_tokens,
        "total_tokens": completion.usage.total_tokens,
    }

    result = _parse_llm_json(raw_text, "step 05")

    return result, token_usage


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    with open(INPUT_PAPERS_FILE, "r", encoding="utf-8") as f:
        papers = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    sections_by_paper = load_json(SECTIONS_TEXT_FILE)
    pass1_results_all = load_progress(DATASETS_AND_USAGES_FILE)

    print(f"Loaded {len(papers)} papers from {INPUT_PAPERS_FILE}")
    print(f"Loaded sections for {len(sections_by_paper)} papers from {SECTIONS_TEXT_FILE}")
    print(f"Already in Pass 1: {len(pass1_results_all)}")

    processed_since_checkpoint = 0

    for paper in papers[:BATCH_LIMIT]:

        paper_id = paper.get("paper_id") or paper["id"]  # selected papers use "paper_id", the pool "id"

        if paper_id in pass1_results_all:
            print(f"[PASS 1] Already available for {paper_id}, skipping.")
            continue

        print(f"\n{'=' * 60}")
        print(f"[PASS 1] Running dataset extraction for {paper_id}")
        print(f"{'=' * 60}")

        try:
            title = paper.get("title", "")
            abstract = paper.get("abstract", "")

            sections = sections_by_paper.get(paper_id)

            if sections is None:
                print(f"[PASS 1] WARNING: No sections available for {paper_id} (ar5iv unavailable or not yet processed), skipping.")
                continue

            if not sections:
                print(f"[PASS 1] WARNING: No target sections matched for {paper_id}, falling back to title+abstract only.")

            paper_text = build_paper_text(title, abstract, sections)

            print(f"[PASS 1] Sections included: {list(sections.keys())}")
            print(f"[PASS 1] Combined input text: {len(paper_text)} chars")

            if not paper_text.strip():
                print("[PASS 1] WARNING: No text available at all")
                continue

            pass1_datasets, token_usage = llm_extract_datasets_usage(paper_text)

            print(f"[PASS 1] Detected datasets: {[d.get('name') for d in pass1_datasets]}")

            pass1_data = {
                "id": paper_id,
                "title": title,
                "datasets": pass1_datasets,
                "token_usage": {
                    "pass1": token_usage
                }
            }

            pass1_results_all[paper_id] = pass1_data
            processed_since_checkpoint += 1

            if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
                save_progress(pass1_results_all, DATASETS_AND_USAGES_FILE)
                print(f"[PASS 1] Checkpoint saved to {DATASETS_AND_USAGES_FILE}")
                processed_since_checkpoint = 0

        except Exception as e:
            print(f"[PASS 1] ERROR processing {paper_id}: {e}")
            continue

    # make sure any papers processed since the last checkpoint aren't lost
    if processed_since_checkpoint > 0:
        save_progress(pass1_results_all, DATASETS_AND_USAGES_FILE)
        print(f"[PASS 1] Final checkpoint saved to {DATASETS_AND_USAGES_FILE}")

    print(f"\n{'=' * 60}")
    print("PASS 1 SUMMARY")
    print(f"{'=' * 60}")
    print(f"Pass 1 papers: {len(pass1_results_all)}")
