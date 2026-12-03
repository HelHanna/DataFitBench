"""
Benchmark construction, step 07: map each usage group onto the DataFitBench ontology.

For every (paper, usage) group from 06_group_by_usage.py, an LLM (GPT-5.2) maps the
pooled annotation onto the facets of the ontology (ontology.json). The prompt contains
the task-specific facets of the canonical task(s) of the group (or all of them if no
canonical task was found), the general facets and the definitions of all canonical
tasks. If the evidence clearly points to another canonical task, the model flags a
task mismatch instead of forcing the evidence into the wrong facets.

Empty facets are removed before saving; the remaining facet values form the
requirement profile of the group ("llm_gold_labels").

Input:  usage_groups.jsonl (output of step 06), ontology.json
Output: requirement_profiles.jsonl (requirement profiles, the gold standard)
"""
import re
import os
import json
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

MODEL = "gpt-5.2"

INPUT_USAGE_GROUPS_FILE = "usage_groups.jsonl"
ONTOLOGY_FILE = "ontology.json"
REQUIREMENT_PROFILES_FILE = "requirement_profiles.jsonl"

CHECKPOINT_INTERVAL = 1  # save progress every N newly-processed papers


# ============================================================
# PROGRESS PERSISTENCE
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


def load_progress_by_paper_id(filename: str) -> dict:
    """Loads a JSONL results file into a {paper_id: record} dict for
    fast skip-if-already-done checks."""
    records = load_jsonl(filename)
    return {r["id"]: r for r in records if "id" in r}


def save_progress_jsonl(results_by_id: dict, filename: str):
    tmp_path = filename + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        for paper_id, record in results_by_id.items():
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(tmp_path, filename)


# ============================================================
# ONTOLOGY SCOPING
# ============================================================

def get_scoped_task_facets(ontology: dict, canonical_tasks: list) -> dict:
    """
    Returns the union of task_specific_facets subtrees for the given
    canonical tasks. If canonical_tasks is empty, returns the FULL
    task_specific_facets tree (fallback for usage groups where no
    canonical task was identified but specific_tasks exist).
    """
    all_task_facets = ontology.get("task_specific_facets", {})

    if not canonical_tasks:
        return all_task_facets

    scoped = {}
    for task in canonical_tasks:
        if task in all_task_facets:
            scoped[task] = all_task_facets[task]

    return scoped


def get_canonical_task_reference(ontology: dict) -> dict:
    """
    Cheap, always-included reference: task names + one-line definitions
    only (no facet trees). Lets the model flag a task mismatch without
    needing full access to every task's facets.
    """
    return ontology.get("canonical_task_definitions", {})


def build_facet_payload(ontology: dict, canonical_tasks: list) -> dict:
    """
    Assembles the full facet payload for one usage group's LLM prompt:
      - scoped task-specific facets (union of the group's canonical
        tasks, or the full tree if none were identified)
      - the complete canonical task name+definition list (escape hatch
        reference)
      - the complete general_facets tree (always available in full)
    """
    return {
        "task_specific_facets": get_scoped_task_facets(ontology, canonical_tasks),
        "canonical_task_reference": get_canonical_task_reference(ontology),
        "general_facets": ontology.get("general_facets", {}),
    }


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
                return None
            partial = raw_text[:last_brace + 1] + "}"
            salvaged = json.loads(partial)
            print(f"    [{label}] Salvaged partial object output")
            return salvaged
        except Exception as e2:
            print(f"    [{label}] Salvage also failed: {e2}")
            return None


# ============================================================
# OUTPUT PRUNING
# ============================================================

def prune_empty(value):
    """
    Recursively removes empty lists, empty strings, empty dicts, and
    None values from a nested structure. Returns None if nothing
    non-empty remains, so callers can drop the key entirely.
    """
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
    """
    Builds the trimmed-down output actually saved for a usage group:
    only non-empty facet annotations, under "llm_gold_labels". Mismatch
    fields are only included if a mismatch was actually flagged --
    "task_mismatch: false" plus two empty strings adds nothing useful.
    """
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
# PASS 4: ONTOLOGY MAPPING
# ============================================================

ONTOLOGY_MAPPING_PROMPT_TEMPLATE = """You are a scientific paper evidence extraction assistant.

Your task is to map an already-extracted dataset usage annotation onto a
fixed facet ontology.

==================================================
INPUT
==================================================

Paper title: {paper_title}

Usage: {usage}

Aggregated annotation for this usage group (from prior extraction steps):
{usage_group_json}

==================================================
TASK-SPECIFIC FACETS AVAILABLE TO YOU
==================================================

You are given task-specific facet options ONLY for the canonical task(s)
already identified for this usage group: {canonical_tasks_list}.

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

1. Using the aggregated annotation above (canonical_tasks, specific_tasks,
   capabilities, learning_objectives, modality, domain) as evidence, map
   it onto the facet options provided.

2. For each facet, only assign a value if there is clear support in the
   aggregated annotation's specific_tasks, capabilities, modality, or
   domain fields. Do not guess. Use an empty list/value if evidence is
   insufficient.

3. TASK MISMATCH CHECK (important):
   If the aggregated annotation's specific_tasks or other evidence
   CLEARLY and STRONGLY suggests a different canonical task than
   {canonical_tasks_list} -- one that is NOT among the task-specific
   facets you were given -- do NOT attempt to force-fit that evidence
   into the facets you do have. Instead:
     - Set "task_mismatch" to true
     - Set "suggested_canonical_task" to the best-fitting task name from
       the canonical task reference above
     - Set "task_mismatch_evidence" to a brief quote or paraphrase of
       why you believe the task was misclassified
     - Leave "task_specific_facet_values" empty for this usage group

   Only flag a mismatch when the evidence is clear and strong. Do NOT
   flag ambiguous or borderline cases. When in doubt, prefer using the
   facets you were given if there is any reasonable fit, and set
   "task_mismatch" to false.

4. If no canonical task was identified at all for this usage group (you
   were given the full task-specific facet tree as a fallback), select
   whichever task subtree best matches the evidence, and set
   "task_mismatch" to false regardless (there was nothing to mismatch
   against).

5. Return only valid JSON. Do not include reasoning or explanations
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
      "<facet_name>": ["<selected_leaf_value>", "..."]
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


def llm_map_ontology(
    paper_title: str,
    usage: str,
    usage_group: dict,
    ontology: dict,
):
    canonical_tasks = usage_group.get("canonical_tasks", [])
    facet_payload = build_facet_payload(ontology, canonical_tasks)

    canonical_tasks_list = ", ".join(canonical_tasks) if canonical_tasks else "(none identified — full task-facet tree provided as fallback)"

    prompt = ONTOLOGY_MAPPING_PROMPT_TEMPLATE.format(
        paper_title=paper_title,
        usage=usage,
        usage_group_json=json.dumps(usage_group, ensure_ascii=False, indent=2),
        canonical_tasks_list=canonical_tasks_list,
        task_specific_facets_json=json.dumps(facet_payload["task_specific_facets"], ensure_ascii=False, indent=2),
        canonical_task_reference_json=json.dumps(facet_payload["canonical_task_reference"], ensure_ascii=False, indent=2),
        general_facets_json=json.dumps(facet_payload["general_facets"], ensure_ascii=False, indent=2),
    )

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You map extracted dataset usage annotations onto a fixed facet ontology. Output only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        temperature=0.0,
        max_completion_tokens=2000,
    )

    raw_text = completion.choices[0].message.content.strip()
    print(f"    [step 08] RAW LLM OUTPUT: {repr(raw_text[:200])}")

    token_usage = {
        "input_tokens": completion.usage.prompt_tokens,
        "output_tokens": completion.usage.completion_tokens,
        "total_tokens": completion.usage.total_tokens,
    }

    result = _parse_llm_json(raw_text, "step 08")

    return result, token_usage


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    usage_group_records = load_jsonl(INPUT_USAGE_GROUPS_FILE)

    if not usage_group_records:
        raise FileNotFoundError(
            f"{INPUT_USAGE_GROUPS_FILE} is empty or missing. "
            "Please run the usage-grouping step first."
        )

    ontology = load_json(ONTOLOGY_FILE)
    if not ontology:
        raise FileNotFoundError(
            f"{ONTOLOGY_FILE} is empty or missing."
        )

    pass4_results_by_id = load_progress_by_paper_id(REQUIREMENT_PROFILES_FILE)

    print(f"Papers in {INPUT_USAGE_GROUPS_FILE}: {len(usage_group_records)}")
    print(f"Already in Pass 4: {len(pass4_results_by_id)}")

    processed_since_checkpoint = 0
    mismatch_count = 0

    for paper_record in usage_group_records:
        paper_id = paper_record.get("id")
        paper_title = paper_record.get("title", "")
        usage_groups = paper_record.get("usage_groups", {})

        if paper_id in pass4_results_by_id:
            print(f"[PASS 4] Already available for {paper_id}, skipping.")
            continue

        print(f"\n{'=' * 60}")
        print(f"[PASS 4] Mapping ontology for {paper_id}")
        print(f"{'=' * 60}")

        if not usage_groups:
            print("[PASS 4] No usage groups for this paper. Saving empty Pass 4 result.")
            pass4_results_by_id[paper_id] = {
                "id": paper_id,
                "title": paper_title,
                "usage_groups": {},
                "token_usage": {"total": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
            }
            processed_since_checkpoint += 1
        else:
            mapped_usage_groups = {}
            total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

            for usage, usage_group in usage_groups.items():
                print(f"  [PASS 4] Usage: {usage}  (canonical_tasks={usage_group.get('canonical_tasks')})")

                try:
                    mapping_result, token_usage = llm_map_ontology(
                        paper_title, usage, usage_group, ontology
                    )

                    if mapping_result is None:
                        print(f"    [PASS 4] ERROR: could not parse LLM output for usage '{usage}', skipping this usage group.")
                        continue

                    if mapping_result.get("task_mismatch"):
                        mismatch_count += 1
                        print(f"    [PASS 4] TASK MISMATCH flagged: suggested='{mapping_result.get('suggested_canonical_task')}' "
                              f"evidence='{mapping_result.get('task_mismatch_evidence', '')[:100]}'")

                    gold_labels = build_llm_gold_labels(mapping_result)

                    mapped_usage_groups[usage] = {
                        **usage_group,
                        "llm_gold_labels": gold_labels,
                    }

                    for k in total_usage:
                        total_usage[k] += token_usage.get(k, 0)

                except Exception as e:
                    print(f"    [PASS 4] ERROR mapping usage '{usage}' for {paper_id}: {e}")
                    continue

            pass4_results_by_id[paper_id] = {
                "id": paper_id,
                "title": paper_title,
                "usage_groups": mapped_usage_groups,
                "token_usage": {"total": total_usage},
            }
            processed_since_checkpoint += 1

        if processed_since_checkpoint >= CHECKPOINT_INTERVAL:
            save_progress_jsonl(pass4_results_by_id, REQUIREMENT_PROFILES_FILE)
            print(f"[PASS 4] Checkpoint saved to {REQUIREMENT_PROFILES_FILE}")
            processed_since_checkpoint = 0

    if processed_since_checkpoint > 0:
        save_progress_jsonl(pass4_results_by_id, REQUIREMENT_PROFILES_FILE)
        print(f"\n[PASS 4] Final checkpoint saved to {REQUIREMENT_PROFILES_FILE}")

    # ============================================================
    # SUMMARY
    # ============================================================

    print(f"\n{'=' * 60}")
    print("PASS 4 SUMMARY")
    print(f"{'=' * 60}")
    print(f"Papers processed: {len(pass4_results_by_id)}")
    print(f"Task mismatches flagged: {mismatch_count}")

    token_records = [
        r["token_usage"]["total"]
        for r in pass4_results_by_id.values()
        if "token_usage" in r
    ]

    if token_records:
        n = len(token_records)
        total_input = sum(x["input_tokens"] for x in token_records)
        total_output = sum(x["output_tokens"] for x in token_records)
        total_tokens = sum(x["total_tokens"] for x in token_records)

        print(f"\n{'=' * 60}")
        print("TOKEN USAGE SUMMARY")
        print(f"{'=' * 60}")
        print(f"Papers with token data: {n}")
        print(f"Total input tokens:  {total_input:,}")
        print(f"Total output tokens: {total_output:,}")
        print(f"Total tokens:        {total_tokens:,}")
        print(f"\nMean input tokens / paper:  {total_input / n:.2f}")
        print(f"Mean output tokens / paper: {total_output / n:.2f}")
        print(f"Mean total tokens / paper:  {total_tokens / n:.2f}")
