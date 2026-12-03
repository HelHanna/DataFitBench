"""
Benchmark evaluation, step 05: attach the dataset annotations to every retrieval result.

For every retrieval result file (01_run_retrieval.py), each returned dataset of each usage
group gets its characterisation (step 02), its usages (step 03) and its ontology mapping
(step 04). Datasets without annotation keep the reason from step 02 ("resolution", e.g.
an invented ID), so that step 06 can score them strictly or leniently. The ontology
mappings of all datasets of a group are also pooled into one group-level mapping.

Input:  <RUN_DIR>/*.jsonl and <RUN_DIR>_kg/*.jsonl, returned_datasets/ (steps 02-04), ontology.json
Output: <RUN_DIR>/merged/<same file name>.jsonl
"""

import os
import re
import sys
import glob
import json
import tempfile
from collections import defaultdict, Counter

# ============================================================
# PATHS
# ============================================================
# Inputs:
#   <RUN_DIR>/<model>_<setting>_<turn>.jsonl   (retrieval results of step 01, one per run)
#   returned_datasets/...                              (steps 02-04, per DATASET)
# Outputs (one per input file, same file name):
#   <RUN_DIR>/merged/<model>_<setting>_<turn>.jsonl
# ---- which experiment folder ------------------------------------------------
# RUN_DIR = folder with the retrieval predictions (step 01) of THIS experiment (+ RUN_DIR_kg for
# DatasetChat). All outputs of this step go below RUN_DIR, so a second experiment
# (e.g. RUN_DIR=v5 for RQ4) never overwrites the v4 results.
# Dataset annotations (steps 02-04) are per DATASET and shared by all experiments:
# they always stay in BASE_DIR/shared.
#   bash:        RUN_DIR=v5 python <script>.py
#   PowerShell:  $env:RUN_DIR="v5"; python <script>.py
BASE_DIR = "v4"
RESULTS_DIR = os.getenv("RUN_DIR", BASE_DIR)
if not os.path.isdir(RESULTS_DIR):
    raise SystemExit(f"RUN_DIR '{RESULTS_DIR}' does not exist.")
SHARED_DIR = "returned_datasets"
print(f"[paths] experiment: {RESULTS_DIR}/ | shared dataset annotations: {SHARED_DIR}/")

# Retrieval results of BOTH systems, same folders as in step 02 (not recursive, so
# logs/ and merged/ are never picked up as inputs).
INPUT_GLOBS = [os.path.join(RESULTS_DIR, "*.jsonl"),           # baselines
               os.path.join(RESULTS_DIR + "_kg", "*.jsonl")]   # DatasetChat
# Files in the result folders that are NOT retrieval results (step 01) (same lists as step 02)
EXCLUDE_PREFIXES = ("tool_cache_",)
EXCLUDE_SUFFIXES = (".errors.jsonl", ".summary.jsonl", ".summary.json", ".config.json")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "merged")

ANNOTATIONS_FILE = os.path.join(SHARED_DIR, "dataset_usages.jsonl")
DATASET_ONTOLOGY_FILE = os.path.join(SHARED_DIR, "dataset_ontology_mappings.jsonl")
# Why a dataset was NOT annotated (hallucinated / not found / technical error, ...).
# Copied into every unannotated dataset entry as "resolution" -> step 06 can
# count hallucinated IDs as wrong (strict) or ignore them (lenient).
LOOKUP_FAILURES_FILE = os.path.join(SHARED_DIR, "dataset_lookup_failures.jsonl")

# step-02 categories meaning "this ID does not resolve to an HF dataset".
# MUST match UNRESOLVED_PREFIXES in step 06.
UNRESOLVED_PREFIXES = ("not_found__", "invalid_format", "wrong_repo_type")
ONTOLOGY_FILE = "ontology.json"


# ============================================================
# TYPE GUARDS
# ============================================================

def _as_dict(value):
    """Returns value if it is a dict, else {}. Protects every .get()/.items()
    call against the LLM (or an upstream step) writing a list, string or null
    where a dict is expected."""
    return value if isinstance(value, dict) else {}


def _as_str_list(values):
    """Normalises a field that should be a list of strings.
      - None             -> []
      - bare string      -> [string]  (set.update("abc") would add 'a', 'b', 'c')
      - list/tuple/set   -> only its non-empty string items
    Everything else (dicts, numbers, nested lists, ...) is dropped: unhashable
    items would crash set.update(), and mixed types would crash sorted()."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    elif not isinstance(values, (list, tuple, set)):
        return []
    return [v for v in values if isinstance(v, str) and v.strip()]


# ============================================================
# LOADING
# ============================================================

def load_valid_canonical_tasks(ontology_path):
    """Valid task names = keys of canonical_task_definitions (same key
    step 03 and step 04 use). Raises if empty: an empty set would silently
    drop every canonical task."""
    with open(ontology_path, "r", encoding="utf-8") as f:
        ontology = json.load(f)
    definitions = _as_dict(_as_dict(ontology).get("canonical_task_definitions"))
    if not definitions:
        raise ValueError(f"No 'canonical_task_definitions' found in {ontology_path}")
    return frozenset(definitions.keys())


def _iter_jsonl_records(path, stats):
    """Yields every line of a JSONL file that parses to a dict with a
    non-empty string 'dataset' field. Everything else is counted in
    stats instead of crashing the whole run."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                stats["invalid JSON"] += 1
                continue
            if not isinstance(rec, dict):
                stats["not a JSON object"] += 1
                continue
            name = rec.get("dataset")
            if not isinstance(name, str) or not name.strip():
                stats["missing/invalid 'dataset' field"] += 1
                continue
            yield name, rec


def _report_load(label, lookup, stats, n_duplicates):
    print(f"{label}: {len(lookup)} loaded")
    for reason, count in stats.items():
        print(f"  WARNING: {count} lines skipped ({reason})")
    if n_duplicates:
        print(f"  WARNING: {n_duplicates} duplicate dataset names (the last entry wins)")


def load_annotations(path):
    """Builds a lookup dataset_name -> annotation entry (step 03)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run steps 02 and 03 first.")
    lookup = {}
    stats = Counter()
    n_duplicates = 0
    for name, rec in _iter_jsonl_records(path, stats):
        if name in lookup:
            n_duplicates += 1
        lookup[name] = rec
    _report_load("Annotated datasets (step 03)", lookup, stats, n_duplicates)
    return lookup


def load_dataset_ontology(path):
    """dataset_name -> llm_gold_labels (step 04). Missing entries (a
    dataset that was never ontology-mapped, e.g. still pending or
    failed) resolve to {} downstream, same as any other missing lookup
    in this pipeline."""
    lookup = {}
    if not path or not os.path.exists(path):
        print(f"WARNING: {path} not found -- continuing without per-dataset ontology mappings.")
        return lookup
    stats = Counter()
    n_duplicates = 0
    for name, rec in _iter_jsonl_records(path, stats):
        if name in lookup:
            n_duplicates += 1
        lookup[name] = _as_dict(rec.get("llm_gold_labels"))
    _report_load("Ontology-mapped Datasets (step 04)", lookup, stats, n_duplicates)
    return lookup


def load_step6_failures(path):
    """dataset_name -> step-02 failure category."""
    lookup = {}
    if not os.path.exists(path):
        print(f"WARNING: {path} not found -- unannotated datasets get no 'resolution' "
              f"(strict scoring in step 06 = lenient).")
        return lookup
    stats = Counter()
    for name, rec in _iter_jsonl_records(path, stats):
        cat = rec.get("category")
        lookup[name] = cat if isinstance(cat, str) and cat else "unknown_failure"
    _report_load("Failure categories (step 02)", lookup, stats, 0)
    return lookup


def resolution_group(category):
    """Coarse group of a step-02 category, for console reports."""
    if category.startswith(UNRESOLVED_PREFIXES):
        return "unresolved (hallucinated / not found / invalid / wrong repo type)"
    if category == "not_in_step6":
        return "not in step 02 at all (step 02 not re-run after new predictions?)"
    return "not scored (gated-blocked / disabled / technical error)"


# ============================================================
# RUN NAME
# ============================================================

def parse_run_name(path):
    """
    Splits '<model>_<setting>_<turn>.jsonl' into its parts, e.g.
      vllm_Qwen_Qwen2.5-7B-Instruct_default_1.jsonl
        -> model='vllm_Qwen_Qwen2.5-7B-Instruct', setting='default', turn='1'
    Falls back to the plain file stem as model name if the name does not
    follow this pattern (e.g. the original gpt-5.2 file).
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"^(?P<model>.+)_(?P<setting>[^_]+)_(?P<turn>\d+)$", stem)
    if m:
        return m.group("model"), m.group("setting"), m.group("turn")
    return stem, None, None


# ============================================================
# PER-DATASET / PER-GROUP LOGIC
# ============================================================

def clean_canonical_tasks(tasks, valid_tasks):
    """Drops any value not in the fixed ontology vocabulary (e.g. a
    literal "unknown" the LLM sometimes emits instead of an empty list).
    Silently accepting these would corrupt facet scoping later, since
    an invalid task name never matches any key in task_specific_facets.

    valid_tasks is passed explicitly (no module-level global), so this
    also works when the module is imported from another script."""
    return sorted({t for t in _as_str_list(tasks) if t in valid_tasks})


def dataset_output_entry(ds_name, ann, usage, valid_tasks, failures=None):
    """
    Full record for a dataset as retrieved under a given usage group.
    Always keeps the dataset here (never moved/dropped), with:

      - "annotated": whether steps 02/03 ever produced an annotation for
        this dataset at all
      - "usage_matched": whether the dataset's OWN evidence (via
        usage_summary) actually supports the usage it was retrieved
        for -- only meaningful when "annotated" is true; always false
        when unannotated, since there's nothing to check against

    Task/modality/domain fields are populated whenever an annotation
    exists, regardless of usage_matched.
    """
    if ann is None:
        return {
            "dataset": ds_name,
            "annotated": False,
            # step-02 category explaining WHY there is no annotation
            "resolution": (failures or {}).get(ds_name, "not_in_step6"),
            "usage_matched": False,
            "usage_summary": {},
            "canonical_tasks": [],
            "specific_tasks": [],
            "modality": [],
            "domain": [],
            "dataset_nature": [],
        }

    usage_summary = _as_dict(ann.get("usage_summary"))
    # usage must be a string: a list/dict would raise TypeError on "in dict",
    # and a substring check on a non-dict usage_summary would give false hits.
    usage_matched = isinstance(usage, str) and usage in usage_summary

    return {
        "dataset": ds_name,
        "annotated": True,
        "usage_matched": usage_matched,
        "usage_summary": usage_summary,
        "canonical_tasks": clean_canonical_tasks(ann.get("canonical_tasks"), valid_tasks),
        "specific_tasks": _as_str_list(ann.get("specific_tasks")),
        "modality": _as_str_list(ann.get("modality")),
        "domain": _as_str_list(ann.get("domain")),
        "dataset_nature": _as_str_list(_as_dict(ann.get("annotation")).get("dataset_nature")),
    }


def aggregate_group(dataset_entries):
    """
    Unions task/modality/domain across ALL annotated datasets in this
    usage group, regardless of usage_matched. A dataset with
    usage_matched=false can still have entirely correct task/domain/
    modality evidence -- excluding it would throw away good signal and
    make the aggregate overly sensitive to a single upstream
    usage-classification error.

    matched_dataset_count is a separate, purely informational count of
    how many contributing datasets also had their usage confirmed --
    useful as a rough confidence indicator, but does NOT filter what
    feeds the aggregate.
    """
    annotated = [d for d in dataset_entries if d["annotated"]]
    matched = [d for d in annotated if d["usage_matched"]]

    canonical_tasks = set()
    specific_tasks = set()
    modality = set()
    domain = set()

    for ds in annotated:
        canonical_tasks.update(ds["canonical_tasks"])
        specific_tasks.update(ds["specific_tasks"])
        modality.update(ds["modality"])
        domain.update(ds["domain"])

    return {
        "canonical_tasks": sorted(canonical_tasks),
        "specific_tasks": sorted(specific_tasks),
        "modality": sorted(modality),
        "domain": sorted(domain),
        "annotated_dataset_count": len(annotated),
        "matched_dataset_count": len(matched),
        "total_dataset_count": len(dataset_entries),
    }


def merge_gold_labels(gold_labels_list):
    """
    Unions a list of per-dataset llm_gold_labels (step 04) into one
    pooled group-level llm_gold_labels:
      - task_specific_facet_values: unioned per (task, facet_name)
      - general_facet_values: unioned per facet_name
    task_mismatch flags are collected as a list rather than a single
    bool, so each flag stays attributable to a specific dataset.
    """
    task_facets = defaultdict(lambda: defaultdict(set))
    general_facets = defaultdict(set)
    mismatches = []

    for gold in gold_labels_list:
        gold = _as_dict(gold)
        if not gold:
            continue

        if gold.get("task_mismatch") is True:
            mismatches.append({
                "suggested_canonical_task": gold.get("suggested_canonical_task"),
                "task_mismatch_evidence": gold.get("task_mismatch_evidence"),
            })

        for task, facet_dict in _as_dict(gold.get("task_specific_facet_values")).items():
            for facet_name, values in _as_dict(facet_dict).items():
                task_facets[task][facet_name].update(_as_str_list(values))

        for facet_name, values in _as_dict(gold.get("general_facet_values")).items():
            general_facets[facet_name].update(_as_str_list(values))

    result = {}

    if task_facets:
        result["task_specific_facet_values"] = {
            task: {fname: sorted(vals) for fname, vals in facets.items()}
            for task, facets in task_facets.items()
        }

    if general_facets:
        result["general_facet_values"] = {
            fname: sorted(vals) for fname, vals in general_facets.items()
        }

    if mismatches:
        result["dataset_level_task_mismatches"] = mismatches

    return result


def iter_dataset_names(value):
    """Yields clean dataset-name strings from a 'datasets' field.
    MUST behave exactly like the same function in step 02, otherwise
    names annotated there would not be found here.

    Nested lists are flattened, a bare string is treated as a
    one-element list, everything that is not a non-empty string
    (dicts, numbers, None, ...) is ignored."""
    if isinstance(value, str):
        name = value.strip()
        if name:
            yield name
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from iter_dataset_names(item)


def build_usage_group(group, annotations_lookup, dataset_ontology_lookup,
                      valid_tasks, missing_accumulator, failures=None):
    usage = group.get("usage")

    dataset_entries = []
    for ds_name in iter_dataset_names(group.get("datasets")):
        ann = annotations_lookup.get(ds_name)
        if ann is None:
            missing_accumulator.add(ds_name)
        dataset_entries.append(dataset_output_entry(ds_name, ann, usage, valid_tasks, failures))

    gold_labels_list = [
        dataset_ontology_lookup.get(ds["dataset"], {})
        for ds in dataset_entries
        if ds["annotated"]
    ]

    return {
        "usage": usage,
        "datasets": dataset_entries,
        "dataset_derived": aggregate_group(dataset_entries),
        "llm_gold_labels": merge_gold_labels(gold_labels_list),
    }


# ============================================================
# MERGE ONE RESULTS FILE
# ============================================================

def merge(papers_path, annotations_lookup, dataset_ontology_lookup, valid_tasks,
          output_path, model, setting, turn, failures=None):
    missing = set()
    skipped = Counter()
    n_papers = 0

    # Write to a temp file in the same directory and only move it into place
    # once everything succeeded -> a crash never leaves a half-written output
    # that looks like a finished one.
    out_dir = os.path.dirname(output_path) or "."
    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".tmp_", suffix=".jsonl")

    try:
        with open(papers_path, "r", encoding="utf-8") as f_in, \
             os.fdopen(fd, "w", encoding="utf-8") as f_out:

            for line in f_in:
                if not line.strip():
                    continue

                try:
                    paper = json.loads(line)
                except json.JSONDecodeError:
                    skipped["invalid JSON"] += 1
                    continue

                if not isinstance(paper, dict):
                    skipped["not a JSON object"] += 1
                    continue

                groups = _as_dict(paper.get("prediction")).get("usage_groups")
                if not isinstance(groups, list):
                    skipped["no usage_groups list"] += 1
                    continue

                paper_id = paper.get("id")
                if paper_id is None:
                    skipped["missing id"] += 1
                    continue

                n_papers += 1

                usage_groups_out = [
                    build_usage_group(group, annotations_lookup, dataset_ontology_lookup,
                                      valid_tasks, missing, failures)
                    for group in groups
                    if isinstance(group, dict)
                ]

                record = {
                    "model": model,
                    "setting": setting,
                    "turn": turn,
                    "id": paper_id,
                    "title": paper.get("title", ""),
                    "query": paper.get("query", ""),
                    "usage_groups": usage_groups_out,
                }

                json.dump(record, f_out, ensure_ascii=False)
                f_out.write("\n")

        os.replace(tmp_path, output_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise

    n_skipped = sum(skipped.values())
    print(f"  Papers processed: {n_papers}" + (f" ({n_skipped} lines skipped)" if n_skipped else ""))
    for reason, count in skipped.items():
        print(f"    - {count}x {reason}")
    print(f"  Datasets without annotation: {len(missing)}")
    if missing:
        groups = Counter(resolution_group((failures or {}).get(ds, "not_in_step6")) for ds in missing)
        for g, c in groups.most_common():
            print(f"    {c:5d}  {g}")
    if missing:
        print("    Missing datasets (first 20):")
        for ds in sorted(missing)[:20]:
            print(f"      - {ds}")


# ============================================================
# MAIN
# ============================================================

def main():
    valid_tasks = load_valid_canonical_tasks(ONTOLOGY_FILE)
    annotations_lookup = load_annotations(ANNOTATIONS_FILE)
    dataset_ontology_lookup = load_dataset_ontology(DATASET_ONTOLOGY_FILE)
    failures = load_step6_failures(LOOKUP_FAILURES_FILE)

    paper_files = sorted(
        p for pattern in INPUT_GLOBS for p in glob.glob(pattern)
        if not os.path.basename(p).startswith(EXCLUDE_PREFIXES)
        and not os.path.basename(p).endswith(EXCLUDE_SUFFIXES)
    )
    if not paper_files:
        raise FileNotFoundError(f"No result files found for: {INPUT_GLOBS}")
    # all outputs go into ONE folder -> two inputs with the same file name would overwrite each other
    names = Counter(os.path.basename(p) for p in paper_files)
    clashes = [n for n, c in names.items() if c > 1]
    if clashes:
        raise ValueError(f"Same file name in several result folders: {clashes[:5]}")
    print(f"Result files: {len(paper_files)} "
          f"({sum(1 for p in paper_files if os.path.dirname(p) == RESULTS_DIR + '_kg')} DatasetChat)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    failed = []
    for papers_path in paper_files:
        model, setting, turn = parse_run_name(papers_path)
        output_path = os.path.join(OUTPUT_DIR, os.path.basename(papers_path))

        print(f"\n=== {os.path.basename(papers_path)} "
              f"(model={model}, setting={setting}, turn={turn}) ===")
        try:
            merge(papers_path, annotations_lookup, dataset_ontology_lookup, valid_tasks,
                  output_path, model, setting, turn, failures)
        except Exception as e:  # one broken file should not stop the others
            print(f"  ERROR: {type(e).__name__}: {e}")
            failed.append(os.path.basename(papers_path))

    print(f"\nDone. Outputs in: {OUTPUT_DIR}")
    if failed:
        print(f"{len(failed)} file(s) failed: {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
