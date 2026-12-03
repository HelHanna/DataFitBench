"""
Benchmark evaluation, step 03: derive the possible usages of every characterised dataset.

Rule-based, no LLM. From the characterisation of 02_characterise_datasets.py, each
dataset gets the usages for which it is structurally suitable (e.g. a raw corpus without
labels -> pretraining; a benchmark -> evaluation), each with a short reason. Explicit
usages found in the dataset card are kept as such; usage_summary merges both with their
provenance. Canonical tasks are checked against the ontology here, so that steps 04 and
05 work on the same cleaned values. The rules are intentionally conservative.

Input:  returned_datasets/dataset_characterisations.jsonl, ontology.json
Output: returned_datasets/dataset_usages.jsonl
"""
import os
import json


# ============================================================
# Infer candidate dataset usages from step-02 annotation (trimmed schema)
#
# IMPORTANT:
# - explicit_usage from step 02 is preserved as explicit evidence
# - inferred_usage contains only structurally plausible candidates,
#   each with a short rationale string explaining why it fired
# - inference is intentionally conservative
# - usage_summary merges explicit + inferred into one per-usage view
#   with provenance, so downstream steps don't have to reconcile two
#   separate lists themselves
# - task/modality/domain information is extracted separately
# - canonical tasks are validated against ontology.json here, so
#   step 04 and step 05 both see the same cleaned values
# ============================================================


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
RESULTS_DIR = "v4"
SHARED_DIR = "returned_datasets"

INPUT_FILE = os.path.join(SHARED_DIR, "dataset_characterisations.jsonl")
OUTPUT_FILE = os.path.join(SHARED_DIR, "dataset_usages.jsonl")
ONTOLOGY_FILE = "ontology.json"

VALID_CANONICAL_TASKS = None  # populated at startup from ontology.json

ALLOWED_USAGE = {
    "source",
    "pretraining",
    "training",
    "fine_tuning",
    "evaluation",
    "retrieval",
    "data_collection",
}


def load_valid_canonical_tasks(ontology_path):
    """Valid task names = keys of canonical_task_definitions (same key
    step 04 uses as its canonical task reference)."""
    with open(ontology_path, "r", encoding="utf-8") as f:
        ontology = json.load(f)
    tasks = set(ontology.get("canonical_task_definitions", {}).keys())
    if not tasks:
        raise ValueError(f"No 'canonical_task_definitions' found in {ontology_path}")
    return tasks


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def is_true(value):
    """Accept only an actual True or the string 'true'. The trimmed
    step-02 schema uses true / false / "unknown" exclusively for its
    signals, so this is the only truthiness check needed now."""
    return value is True or value == "true"


def has_split(meta, target_names):
    """Case-insensitive check for whether any of target_names appears
    in the dataset's split list, as recorded in Step 02's meta.split_structure."""
    splits = (meta.get("split_structure", {}) or {}).get("splits", []) or []
    lowered = {s.lower() for s in splits}
    return bool(lowered.intersection(target_names))


# ------------------------------------------------------------
# Infer candidate use cases (each with a rationale)
# ------------------------------------------------------------

def infer_candidate_use_cases(annotation):
    """
    Infer plausible dataset usages from the step-02 annotation.

    IMPORTANT:
    This does NOT claim the dataset was actually used in any paper this
    way -- it only identifies usages that are structurally plausible
    given the dataset's own nature and signals.

    Returns:
        list[dict]  -- each {"usage": str, "reason": str}
    """

    nature = set(annotation.get("dataset_nature") or [])
    signals = annotation.get("signals") or {}
    meta = annotation.get("meta") or {}

    has_labels = signals.get("has_labels", "unknown")
    has_queries = signals.get("has_queries", "unknown")
    has_candidates = signals.get("has_candidates", "unknown")
    has_relevance_labels = signals.get("has_relevance_labels", "unknown")

    candidates = []

    # ========================================================
    # 1. SOURCE
    # ========================================================
    # A corpus explicitly characterized as raw/retrieval material can
    # plausibly serve as source material for building a new dataset.
    # Based on dataset_nature, not merely the presence of text/documents.
    # ========================================================

    if "raw_corpus" in nature:
        candidates.append({
            "usage": "source",
            "reason": "dataset_nature includes raw_corpus (unprocessed material suitable as source)",
        })
    elif "retrieval_corpus" in nature:
        candidates.append({
            "usage": "source",
            "reason": "dataset_nature includes retrieval_corpus (collection suitable as source material)",
        })

    # ========================================================
    # 2. PRETRAINING
    # ========================================================
    # Conservative: raw corpus AND no explicit labels. We do NOT infer
    # pretraining merely because the dataset contains text/documents or
    # has a train split -- that overpredicts massively.
    # ========================================================

    if "raw_corpus" in nature and has_labels in (False, "false"):
        candidates.append({
            "usage": "pretraining",
            "reason": "dataset_nature is raw_corpus and has_labels is false (unlabeled text suitable for LM pretraining)",
        })

    # ========================================================
    # 3. SUPERVISED TRAINING
    # ========================================================
    # A labeled dataset is plausibly usable for supervised training --
    # BUT only if it isn't purely an evaluation benchmark without a
    # train split. Most benchmarks have labels (that's how they're
    # scored), so "labeled_dataset -> training" alone overpredicts
    # heavily on eval-only test sets. Require an actual train split
    # when the dataset is also tagged benchmark.
    # ========================================================

    is_labeled = "labeled_dataset" in nature or is_true(has_labels)
    is_benchmark_only = "benchmark" in nature and not has_split(meta, {"train", "training"})

    if is_labeled and not is_benchmark_only:
        candidates.append({
            "usage": "training",
            "reason": "dataset is labeled and either is not benchmark-tagged or has an available train split",
        })

    # ========================================================
    # 4. FINE-TUNING
    # ========================================================
    # Only inferred from structures particularly characteristic of
    # instruction/preference/conversational tuning -- NOT from generic
    # input-output pairs (e.g. AG News text->label is supervised
    # training/classification, not automatically fine-tuning).
    # ========================================================

    fine_tuning_natures = nature.intersection({
        "instruction_dataset",
        "preference_dataset",
        "conversational_dataset",
    })
    if fine_tuning_natures:
        candidates.append({
            "usage": "fine_tuning",
            "reason": f"dataset_nature includes {sorted(fine_tuning_natures)} (characteristic of instruction/preference/conversational tuning data)",
        })

    # ========================================================
    # 5. EVALUATION
    # ========================================================
    # Strong structural evidence: benchmark nature, or explicit
    # relevance judgments. We do NOT infer evaluation merely because a
    # dataset has a test split -- lots of training datasets do too.
    # ========================================================

    if "benchmark" in nature:
        candidates.append({
            "usage": "evaluation",
            "reason": "dataset_nature includes benchmark",
        })
    if is_true(has_relevance_labels):
        candidates.append({
            "usage": "evaluation",
            "reason": "has_relevance_labels is true (explicit relevance judgments support evaluation use)",
        })

    # ========================================================
    # 6. RETRIEVAL
    # ========================================================
    # retrieval_corpus nature is strong evidence on its own. Otherwise,
    # require an explicit retrieval structure (queries + candidates or
    # relevance labels) -- do not classify arbitrary document datasets
    # as retrieval just because they contain documents.
    # ========================================================

    if "retrieval_corpus" in nature:
        candidates.append({
            "usage": "retrieval",
            "reason": "dataset_nature includes retrieval_corpus",
        })
    elif is_true(has_queries) and (is_true(has_candidates) or is_true(has_relevance_labels)):
        candidates.append({
            "usage": "retrieval",
            "reason": "has_queries is true together with has_candidates or has_relevance_labels (explicit retrieval structure)",
        })

    # ========================================================
    # 7. DATA COLLECTION
    # ========================================================
    # Not reliably inferable from structural annotation alone.
    # If step 02 explicitly found "data_collection", it remains available
    # in explicit_usage -- intentionally not inferred here.
    # ========================================================

    # ========================================================
    # 8. ABLATION
    # ========================================================
    # Ablation is paper-level usage information, not a property of the
    # dataset itself -- cannot be inferred here, and is out of scope
    # for this step entirely.
    # ========================================================

    return candidates


# ------------------------------------------------------------
# Merge explicit + inferred into one per-usage view with provenance
# ------------------------------------------------------------

def build_usage_summary(explicit_usage, inferred_usage):
    """
    Produces one entry per distinct usage type seen in either explicit
    or inferred evidence, tagged with where it came from:

        {
          "training": {"explicit": false, "inferred": true,
                        "reasons": ["..."]},
          "evaluation": {"explicit": true, "inferred": true,
                          "reasons": ["..."]},
          ...
        }

    This is the single source of truth downstream steps should read --
    it avoids having to separately reconcile two flat lists, and
    surfaces the reasoning behind every inferred entry so it can be
    audited or discarded per-usage instead of trusting a bare label.
    """
    summary = {}

    for usage in explicit_usage:
        summary.setdefault(usage, {"explicit": False, "inferred": False, "reasons": []})
        summary[usage]["explicit"] = True

    for entry in inferred_usage:
        usage = entry["usage"]
        summary.setdefault(usage, {"explicit": False, "inferred": False, "reasons": []})
        summary[usage]["inferred"] = True
        summary[usage]["reasons"].append(entry["reason"])

    return summary


# ------------------------------------------------------------
# Extract canonical task / modality / domain
# ------------------------------------------------------------

def extract_task_modality_domain(annotation):
    """
    Extract information from the step-02 annotation into flat fields.

    step 02 (trimmed schema) stores:
        task_mentions[].canonical_task_hypothesis
        task_mentions[].specific_tasks
        signals.modalities
        signals.domains

    Canonical tasks that are not part of the ontology vocabulary (e.g.
    a literal "unknown") are dropped here, once, so that step 04 and
    step 05 work on identical values.
    """

    signals = annotation.get("signals") or {}
    task_mentions = annotation.get("task_mentions") or []

    canonical_tasks = set()
    specific_tasks = set()

    for task_mention in task_mentions:
        if not isinstance(task_mention, dict):
            continue

        canonical_task = task_mention.get("canonical_task_hypothesis")
        if canonical_task and canonical_task in VALID_CANONICAL_TASKS:
            canonical_tasks.add(canonical_task)

        for task in task_mention.get("specific_tasks") or []:
            if task:
                specific_tasks.add(task)

    modalities = {m for m in (signals.get("modalities") or []) if m}
    domains = {d for d in (signals.get("domains") or []) if d}

    return {
        "canonical_tasks": sorted(canonical_tasks),
        "specific_tasks": sorted(specific_tasks),
        "modality": sorted(modalities),
        "domain": sorted(domains),
    }


# ------------------------------------------------------------
# Validate explicit usage
# ------------------------------------------------------------

def clean_explicit_usage(annotation):
    """Keep only valid explicit usage labels produced by step 02. This is
    defensive validation only -- it does not infer anything."""

    explicit_usage = annotation.get("explicit_usage") or []

    if not isinstance(explicit_usage, list):
        return []

    return sorted({usage for usage in explicit_usage if usage in ALLOWED_USAGE})


# ------------------------------------------------------------
# Process one annotation
# ------------------------------------------------------------

def process_annotation(annotation):
    """Create the step-03 representation for one dataset annotation."""

    explicit_usage = clean_explicit_usage(annotation)
    inferred_usage = infer_candidate_use_cases(annotation)
    usage_summary = build_usage_summary(explicit_usage, inferred_usage)
    task_info = extract_task_modality_domain(annotation)

    return {
        "explicit_usage": explicit_usage,
        "inferred_usage": inferred_usage,
        "usage_summary": usage_summary,
        "canonical_tasks": task_info["canonical_tasks"],
        "specific_tasks": task_info["specific_tasks"],
        "modality": task_info["modality"],
        "domain": task_info["domain"],
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    global VALID_CANONICAL_TASKS
    VALID_CANONICAL_TASKS = load_valid_canonical_tasks(ONTOLOGY_FILE)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run step 02 first.")
    os.makedirs(SHARED_DIR, exist_ok=True)

    processed = 0
    errors = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as fin, \
         open(OUTPUT_FILE, "w", encoding="utf-8") as fout:

        for line_number, line in enumerate(fin, start=1):

            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)

                if "dataset" not in obj:
                    raise ValueError("Missing 'dataset' field")
                if "annotation" not in obj:
                    raise ValueError("Missing 'annotation' field")

                annotation = obj["annotation"]
                step7 = process_annotation(annotation)

                # Keep original annotation intact; add step-03 info at
                # the top level.
                obj["explicit_usage"] = step7["explicit_usage"]
                obj["inferred_usage"] = step7["inferred_usage"]
                obj["usage_summary"] = step7["usage_summary"]
                obj["canonical_tasks"] = step7["canonical_tasks"]
                obj["specific_tasks"] = step7["specific_tasks"]
                obj["modality"] = step7["modality"]
                obj["domain"] = step7["domain"]

                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

                processed += 1
                usages_seen = sorted(step7["usage_summary"].keys())
                print(f"[{processed}] {obj['dataset']} -> usages={usages_seen}")

            except Exception as e:
                errors += 1
                print(f"ERROR line {line_number}: {e}")

    print()
    print("======================================")
    print("STEP 03 FINISHED")
    print("======================================")
    print(f"Processed: {processed}")
    print(f"Errors:    {errors}")
    print(f"Output:    {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
