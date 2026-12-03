"""
Benchmark evaluation, step 04: map every returned dataset onto the DataFitBench ontology.

Each characterised dataset is mapped individually onto the facets of the ontology, with
the same prompt structure as the mapping of the requirement profiles
(benchmark_construction/07_map_requirements_to_ontology.py). The mapping is keyed by the
dataset ID, so a dataset that several papers, models or runs return is mapped only once.
The per-dataset mapping is what allows to check whether a single dataset satisfies a
requirement profile on its own.

Input:  returned_datasets/dataset_usages.jsonl (output of step 03), ontology.json
Output: returned_datasets/dataset_ontology_mappings.jsonl
        one line per dataset: {"dataset": ..., "llm_gold_labels": {...}, "token_usage": {...}}
"""
import re
import os
import json
import time
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODEL = "gpt-5.2"
RESULTS_DIR = "v4"

SHARED_DIR = "returned_datasets"

DATASET_USAGES_FILE = os.path.join(SHARED_DIR, "dataset_usages.jsonl")
ONTOLOGY_FILE = "ontology.json"
OUTPUT_FILE = os.path.join(SHARED_DIR, "dataset_ontology_mappings.jsonl")
FAILED_FILE = os.path.join(SHARED_DIR, "dataset_ontology_mapping_failures.jsonl")

MAX_RETRIES = 5
RETRY_BACKOFF_BASE = 5
MAX_COMPLETION_TOKENS = 1500  # doubled automatically if the output gets truncated


# ============================================================
# PROGRESS PERSISTENCE (keyed by dataset name, not paper id)
# ============================================================

def load_jsonl(filename: str) -> list:
    records = []
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"WARNING: skipping corrupted line in {filename}")
    return records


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


def load_existing_mappings(path):
    """Returns the set of dataset names already mapped, regardless of
    which paper or model originally referenced them -- this is what
    makes the cache cross-paper and cross-model."""
    done = set()
    for rec in load_jsonl(path):
        ds = rec.get("dataset")
        if ds:
            done.add(ds)
    return done


def append_result(record: dict, path: str):
    with open(path, "a", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
        f.write("\n")


# ============================================================
# LOAD UNIQUE DATASETS FROM STEP 03
# ============================================================

def load_unique_dataset_annotations(path):
    """
    The output of step 03 is one JSON object per line, one per unique dataset
    (already deduplicated upstream by Steps 02/03's own caching). Returns
    {dataset_name: record}.
    """
    by_name = {}
    for rec in load_jsonl(path):
        ds = rec.get("dataset")
        if ds:
            by_name[ds] = rec
    return by_name


# ============================================================
# ONTOLOGY SCOPING (identical pattern to construction step 07)
# ============================================================

def get_scoped_task_facets(ontology: dict, canonical_tasks: list) -> dict:
    all_task_facets = ontology.get("task_specific_facets", {})
    if not canonical_tasks:
        return all_task_facets
    scoped = {}
    for task in canonical_tasks:
        if task in all_task_facets:
            scoped[task] = all_task_facets[task]
    return scoped


def get_canonical_task_reference(ontology: dict) -> dict:
    return ontology.get("canonical_task_definitions", {})


def build_facet_payload(ontology: dict, canonical_tasks: list) -> dict:
    return {
        "task_specific_facets": get_scoped_task_facets(ontology, canonical_tasks),
        "canonical_task_reference": get_canonical_task_reference(ontology),
        "general_facets": ontology.get("general_facets", {}),
    }


# ============================================================
# JSON PARSING HELPER
# ============================================================

def _parse_llm_json(raw_text: str, label: str):
    """Parses the model output as JSON. Returns None if it is not valid
    JSON. (No 'salvaging': appending a closing brace to a broken object
    either breaks valid output or fixes only one nesting level.
    Truncated output is detected via finish_reason instead.)"""
    raw_text = raw_text.strip()
    raw_text = re.sub(r"```(?:json)?\s*", "", raw_text).strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as e:
        print(f"    [{label}] JSON parse error at pos {e.pos}: {repr(raw_text[max(0, e.pos - 20):e.pos + 20])}")
        return None


# ============================================================
# OUTPUT PRUNING (identical to construction step 07)
# ============================================================

def prune_empty(value):
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, list):
        cleaned = [prune_empty(v) for v in value]
        cleaned = [v for v in cleaned if v is not None]
        return cleaned if cleaned else None
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            pruned_v = prune_empty(v)
            if pruned_v is not None:
                cleaned[k] = pruned_v
        return cleaned if cleaned else None
    return value


def build_llm_gold_labels(mapping_result: dict) -> dict:
    if not mapping_result:
        return {}
    gold = {}
    if mapping_result.get("task_mismatch"):
        gold["task_mismatch"] = True
        suggested = mapping_result.get("suggested_canonical_task")
        if suggested:
            gold["suggested_canonical_task"] = suggested
        evidence = mapping_result.get("task_mismatch_evidence")
        if evidence:
            gold["task_mismatch_evidence"] = evidence
    task_facets = prune_empty(mapping_result.get("task_specific_facet_values"))
    if task_facets:
        gold["task_specific_facet_values"] = task_facets
    general_facets = prune_empty(mapping_result.get("general_facet_values"))
    if general_facets:
        gold["general_facet_values"] = general_facets
    return gold


# ============================================================
# BUILD THE PER-DATASET INPUT (from step 03's schema)
# ============================================================

def build_dataset_facts(step7_record):
    """
    Extracts the evidence step 03 already produced for one dataset:
    canonical_tasks, specific_tasks, modality, domain -- the same shape
    step_9 pooled from an entire usage group, but here scoped to a
    single dataset.
    """
    return {
        "dataset": step7_record.get("dataset"),
        "canonical_tasks": step7_record.get("canonical_tasks", []),
        "specific_tasks": step7_record.get("specific_tasks", []),
        "modality": step7_record.get("modality", []),
        "domain": step7_record.get("domain", []),
        "dataset_nature": step7_record.get("annotation", {}).get("dataset_nature", []),
    }


# ============================================================
# STEP 04: PER-DATASET ONTOLOGY MAPPING
# ============================================================

DATASET_MAPPING_PROMPT_TEMPLATE = """You are a scientific paper evidence extraction assistant.

Your task is to map an already-extracted, SINGLE-DATASET annotation onto
a fixed facet ontology.

This is evidence about ONE Hugging Face dataset only -- not a pooled
aggregate across multiple datasets. You are mapping exactly what this
one dataset's own evidence supports.

==================================================
INPUT
==================================================

Dataset evidence (from prior extraction steps):
{dataset_json}

==================================================
TASK-SPECIFIC FACETS AVAILABLE TO YOU
==================================================

You are given task-specific facet options ONLY for the canonical
task(s) already identified for this dataset: {canonical_tasks_list}.

{task_specific_facets_json}

==================================================
CANONICAL TASK REFERENCE (names + definitions only, no facets)
==================================================

{canonical_task_reference_json}

You do NOT have facet options for any canonical task outside
{canonical_tasks_list}, even though all task names and definitions are
listed above for reference.

==================================================
GENERAL FACETS (always fully available)
==================================================

{general_facets_json}

==================================================
INSTRUCTIONS
==================================================

1. Using the dataset evidence above (canonical_tasks, specific_tasks,
   modality, domain, dataset_nature) as evidence, map it onto the facet
   options provided.

2. For each facet, only assign a value if there is clear support in the
   dataset's own specific_tasks, modality, or domain fields. Do not
   guess. Use an empty list/value if evidence is insufficient.

3. GENERAL FACETS DO NOT REQUIRE A CANONICAL TASK:
   If canonical_tasks and specific_tasks are both empty, you should
   still annotate "general_facet_values" (data_type, domain,
   training_paradigm, etc.) whenever modality or domain evidence is
   present. In that case, leave "task_specific_facet_values" as an
   empty object.

4. MULTIPLE CANONICAL TASKS:
   If more than one canonical task is listed in {canonical_tasks_list},
   produce a SEPARATE entry in "task_specific_facet_values" for EACH
   task, using its own facet tree. Do not merge facets from different
   tasks together.

5. MULTIPLE VALUES PER FACET:
   If this single dataset's own evidence supports more than one
   distinct value for the same facet, include all of them, e.g.
   "answer_format": ["multiple_choice", "extractive"]. Only include a
   value if it has real, direct support in this dataset's own evidence
   -- do not pad with plausible-sounding values.

6. VALUE NOTATION FOR NESTED FACETS:
   Some facets are nested more than one level deep (e.g. under
   "prediction_target", "equivalence_checking" contains a child
   "clone_detection"). Write nested values as a DOT-PATH relative to
   the facet's own root (e.g. "equivalence_checking.clone_detection"),
   not the full ontology path and not just the bare leaf name if it
   sits deeper than one level. A value that is already a direct child
   of the facet is written plain, with no dot. Never use "/" as a
   separator, and never include the facet's own name in the path.

7. TASK MISMATCH CHECK:
   If this dataset's own evidence CLEARLY and STRONGLY suggests a
   different canonical task than {canonical_tasks_list} -- one you were
   not given facets for -- set "task_mismatch" to true, provide
   "suggested_canonical_task" and "task_mismatch_evidence", and leave
   "task_specific_facet_values" empty. Only flag when the evidence is
   clear and strong; prefer using the facets you were given otherwise.

8. If no canonical task was identified at all (full facet tree given as
   fallback), select whichever task subtree(s) best match the evidence
   and set "task_mismatch" to false.

9. Return only valid JSON. Do not include reasoning or explanations
   outside the JSON structure.

==================================================
OUTPUT FORMAT
==================================================

{{
  "task_mismatch": false,
  "suggested_canonical_task": "",
  "task_mismatch_evidence": "",

  "task_specific_facet_values": {{
    "<canonical_task_name>": {{
      "<facet_name>": ["<value, dot-path if nested>", "..."]
    }}
  }},

  "general_facet_values": {{
    "data_type": [""],
    "input_output_relation": [""],
    "language": [""],
    "interaction_type": [""],
    "interaction_structure": [""],
    "context": [""],
    "domain": [""],
    "training_paradigm": [""],
    "learning_objective": [""],
    "capabilities": [""],
    "evaluation": [""]
  }}
}}

Use [] for any facet category with no supporting evidence. Do not return
null or "unknown". Do not invent facet values that are not present in
the provided ontology trees.
"""


def is_non_retryable_llm_error(exception):
    message = str(exception)
    markers = ["context_length_exceeded", "maximum context length", "invalid_request_error"]
    return any(m in message for m in markers)


def llm_map_dataset_ontology(dataset_facts: dict, ontology: dict):
    canonical_tasks = dataset_facts.get("canonical_tasks", [])
    facet_payload = build_facet_payload(ontology, canonical_tasks)

    canonical_tasks_list = ", ".join(canonical_tasks) if canonical_tasks else "(none identified — full task-facet tree provided as fallback)"

    prompt = DATASET_MAPPING_PROMPT_TEMPLATE.format(
        dataset_json=json.dumps(dataset_facts, ensure_ascii=False, indent=2),
        canonical_tasks_list=canonical_tasks_list,
        task_specific_facets_json=json.dumps(facet_payload["task_specific_facets"], ensure_ascii=False, indent=2),
        canonical_task_reference_json=json.dumps(facet_payload["canonical_task_reference"], ensure_ascii=False, indent=2),
        general_facets_json=json.dumps(facet_payload["general_facets"], ensure_ascii=False, indent=2),
    )

    last_exception = None
    max_tokens = MAX_COMPLETION_TOKENS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You map single-dataset annotations onto a fixed facet ontology. Output only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_completion_tokens=max_tokens,
            )

            choice = completion.choices[0]

            # Truncated output cannot be parsed reliably -> retry with a
            # larger limit instead of trying to repair broken JSON.
            # (For reasoning models, reasoning tokens also count against
            # max_completion_tokens.)
            if choice.finish_reason == "length":
                print(f"    ⚠️  Output truncated at {max_tokens} tokens, retrying with {max_tokens * 2}...")
                max_tokens *= 2
                last_exception = RuntimeError("LLM output truncated (finish_reason=length)")
                continue

            raw_text = (choice.message.content or "").strip()
            token_usage = {
                "input_tokens": completion.usage.prompt_tokens,
                "output_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }
            result = _parse_llm_json(raw_text, "step 04")
            return result, token_usage

        except Exception as e:
            if is_non_retryable_llm_error(e):
                print(f"    ⛔ Non-retryable error, giving up immediately: {e}")
                raise
            last_exception = e
            wait = RETRY_BACKOFF_BASE * attempt
            print(f"    ⚠️  Attempt {attempt}/{MAX_RETRIES} failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    raise last_exception


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    os.makedirs(SHARED_DIR, exist_ok=True)

    dataset_annotations = load_unique_dataset_annotations(DATASET_USAGES_FILE)
    if not dataset_annotations:
        raise FileNotFoundError(f"{DATASET_USAGES_FILE} is empty or missing. Run step 03 first.")

    ontology = load_json(ONTOLOGY_FILE)
    if not ontology:
        raise FileNotFoundError(f"{ONTOLOGY_FILE} is empty or missing.")

    already_mapped = load_existing_mappings(OUTPUT_FILE)

    remaining = sorted(set(dataset_annotations) - already_mapped)

    print(f"Unique datasets in step 03: {len(dataset_annotations)}")
    print(f"Already ontology-mapped:   {len(already_mapped)}")
    print(f"Remaining:                 {len(remaining)}")

    mismatch_count = 0
    still_failed = []

    for i, ds_name in enumerate(remaining, start=1):
        print(f"[{i}/{len(remaining)}] {ds_name}")

        step7_record = dataset_annotations[ds_name]
        dataset_facts = build_dataset_facts(step7_record)

        has_any_evidence = (
            dataset_facts["canonical_tasks"]
            or dataset_facts["specific_tasks"]
            or dataset_facts["modality"]
            or dataset_facts["domain"]
        )

        if not has_any_evidence:
            print("    No evidence at all for this dataset, saving empty mapping.")
            append_result({
                "dataset": ds_name,
                "llm_gold_labels": {},
                "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            }, OUTPUT_FILE)
            continue

        try:
            mapping_result, token_usage = llm_map_dataset_ontology(dataset_facts, ontology)

            if mapping_result is None:
                print(f"    ERROR: could not parse LLM output for {ds_name}, logging as failed.")
                still_failed.append({"dataset": ds_name, "error": "unparseable LLM output"})
                continue

            if mapping_result.get("task_mismatch"):
                mismatch_count += 1
                print(f"    TASK MISMATCH flagged: suggested='{mapping_result.get('suggested_canonical_task')}'")

            gold_labels = build_llm_gold_labels(mapping_result)

            append_result({
                "dataset": ds_name,
                "llm_gold_labels": gold_labels,
                "token_usage": token_usage,
            }, OUTPUT_FILE)

        except Exception as e:
            print(f"ERROR processing {ds_name} (exhausted retries): {e}")
            still_failed.append({"dataset": ds_name, "error": str(e)})

    print("\nDone.")
    print(f"Mapped this run:   {len(remaining) - len(still_failed)}")
    print(f"Task mismatches:   {mismatch_count}")
    print(f"Still failing:     {len(still_failed)}")
    if still_failed:
        with open(FAILED_FILE, "w", encoding="utf-8") as f:
            for entry in still_failed:
                json.dump(entry, f, ensure_ascii=False)
                f.write("\n")
        print(f"See {FAILED_FILE}")
