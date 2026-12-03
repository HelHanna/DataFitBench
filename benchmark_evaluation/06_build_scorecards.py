"""
Benchmark evaluation, step 06: score every run against the requirement profiles.

Compares the datasets returned for every (paper, usage) group with the requirement
profile of that group (benchmark_construction/07_map_requirements_to_ontology.py) and
computes the metrics of the thesis per group, e.g. single-dataset sufficiency, joint
satisfaction, the best single-dataset score, coverage per requirement category, task
match and sufficient rates (lenient and strict), and the minimum number of datasets
needed to cover the profile. Usages that the query does not ask for are excluded.

Input:  <RUN_DIR>/merged/*.jsonl (step 05), requirement_profiles.jsonl,
        returned_datasets/dataset_ontology_mappings.jsonl (step 04)
Output: <RUN_DIR>/scorecards/<run>.json (one scorecard per run)
"""

import os
import re
import glob
import json
import math
import argparse
import itertools
from collections import defaultdict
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

GOLD_FILE = "requirement_profiles.jsonl"  # requirement profiles (construction step 07)
ONTOLOGY_MAPPINGS_FILE = os.path.join(SHARED_DIR, "dataset_ontology_mappings.jsonl")
MERGED_DIR = os.path.join(RESULTS_DIR, "merged")
SCORECARD_DIR = os.path.join(RESULTS_DIR, "scorecards")

CATEGORIES = ["task", "domain", "data_type", "facets"]

# Exact minimum set cover is searched as long as the number of candidate subsets
# of one size stays below this limit (otherwise the greedy size is kept).
EXACT_COVER_LIMIT = 200_000

# Keys under which construction steps 06/07 may store the paper datasets that formed a gold group.
# ADJUST if your requirement-profile file uses another key.
GOLD_DATASET_KEYS = ("datasets", "dataset_names", "source_datasets", "members")

# The retrieval QUERY asks for usages with fixed bullet templates, e.g.
#   "- evaluation", "- supervised fine-tuning or instruction tuning.",
#   "- source datasets that can be combined into a curated dataset.",
#   "- pretraining.", "- supervised/self-supervised model training."
# Not every gold usage of a paper is asked for (e.g. ablation, data_collection have
# no template). No model can be expected to return a group for a usage the query
# does not ask for, so such gold groups are EXCLUDED from scoring -- decided PER PAPER
# from that paper's own query, not by usage name.
# Patterns are matched (lowercase) against the text of each "- ..." bullet.
QUERY_USAGE_PATTERNS = {
    "evaluation": r"^evaluation\b",
    "fine_tuning": r"fine-?tuning|instruction tuning",
    "source": r"^source datasets",
    "pretraining": r"^pretraining\b",
    "training": r"\bmodel training\b",
}

# General facets describing how a dataset is USED in a paper rather than
# what it IS -> reported per label, but not part of the headline categories.
USE_DEPENDENT_FACETS = {"training_paradigm", "learning_objective", "capabilities", "evaluation"}

# ---- hallucinated / unresolvable dataset IDs ------------------------------
# Every returned dataset falls into exactly one class (via step 05's "resolution",
# i.e. the step-02 category):
#   resolved    annotated -> scored as before
#   unresolved  ID does not resolve to an HF dataset (hallucinated, typo/renamed,
#               paper-style name, model/space repo, private) -> the model's fault
#   unscored    real but not annotated (gated metadata blocked, disabled) or a
#               technical error (viewer down, rate limit, LLM failure) -> NOT the
#               model's fault, ignored in both variants
# Two variants of every precision metric:
#   lenient (= previous behaviour): denominator = resolved datasets
#   strict (*_strict):              denominator = resolved + unresolved, i.e.
#                                   a hallucinated ID counts as a wrong dataset
# Coverage / sufficiency / min cover are recall-type ("is the need covered?") and
# identical in both variants: a hallucinated ID can never cover anything.
UNRESOLVED_PREFIXES = ("not_found__", "invalid_format", "wrong_repo_type")
LIKELY_HALLUCINATED_PREFIX = "not_found__namespace_missing"   # strictest subset


def resolution_class(d):
    if d.get("annotated"):
        return "resolved"
    if str(d.get("resolution") or "").startswith(UNRESOLVED_PREFIXES):
        return "unresolved"
    return "unscored"


# ============================================================
# LOADING
# ============================================================

def load_jsonl(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_by_id(path):
    return {r["id"]: r for r in load_jsonl(path) if "id" in r}


def load_dataset_ontology_lookup(path):
    """dataset_name -> llm_gold_labels, from step 04."""
    lookup = {}
    for rec in load_jsonl(path):
        lookup[rec["dataset"]] = rec.get("llm_gold_labels", {}) or {}
    return lookup


def normalize_usage_groups(record):
    """construction step 07 stores usage_groups as {usage: group}; step 05 as [group, ...]."""
    raw = record.get("usage_groups", {}) if record else {}
    if isinstance(raw, dict):
        return raw
    out = {}
    for g in raw or []:
        if not isinstance(g, dict):
            continue
        u = g.get("usage")
        if u:
            out[u] = g
    return out


def parse_run_name(path):
    """'<model>_<setting>_<turn>.jsonl' -> (model, setting, turn)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"^(?P<model>.+)_(?P<setting>[^_]+)_(?P<turn>\d+)$", stem)
    if m:
        return m.group("model"), m.group("setting"), m.group("turn")
    return stem, None, None


# ============================================================
# NORMALIZATION / HIERARCHICAL MATCHING
# ============================================================

def norm(v):
    return str(v).strip().lower().replace(" > ", ".").replace("/", ".")


def is_ancestor_or_equal(a, b):
    if a == b:
        return True
    return a.startswith(b + ".") or b.startswith(a + ".")


def hierarchical_hit(target_value, candidate_values):
    return any(is_ancestor_or_equal(target_value, c) for c in candidate_values)


# ============================================================
# PROFILES: {label_key: set(values)}
#   "task"                          canonical tasks
#   "general.<facet>"               general facets (domain, data_type, ...)
#   "task_facet.<task>.<facet>"     task-specific facets
# ============================================================

def _add(profile, key, values):
    if values is None:
        return
    if isinstance(values, str):
        values = [values]
    for v in values:
        if v is None or str(v).strip() == "":
            continue
        profile[key].add(norm(v))


def gold_profile(gold_group):
    profile = defaultdict(set)
    labels = gold_group.get("llm_gold_labels", {}) or {}

    _add(profile, "task", gold_group.get("canonical_tasks", []))

    for name, values in (labels.get("general_facet_values", {}) or {}).items():
        _add(profile, f"general.{name}", values)

    for task, facet_dict in (labels.get("task_specific_facet_values", {}) or {}).items():
        for facet_name, values in (facet_dict or {}).items():
            _add(profile, f"task_facet.{task}.{facet_name}", values)

    return {k: v for k, v in profile.items() if v}


def dataset_profile(ds_entry, ds_ontology_lookup):
    """ONE dataset: task/domain/modality from its own pre-ontology fields,
    everything else from its step 04 ontology mapping."""
    ds_gold = ds_ontology_lookup.get(ds_entry.get("dataset"), {}) or {}
    profile = defaultdict(set)

    _add(profile, "task", ds_entry.get("canonical_tasks", []))
    _add(profile, "general.domain", ds_entry.get("domain", []))
    _add(profile, "general.data_type", ds_entry.get("modality", []))

    for name, values in (ds_gold.get("general_facet_values", {}) or {}).items():
        _add(profile, f"general.{name}", values)

    for task, facet_dict in (ds_gold.get("task_specific_facet_values", {}) or {}).items():
        for facet_name, values in (facet_dict or {}).items():
            _add(profile, f"task_facet.{task}.{facet_name}", values)

    return profile


def union_profiles(profiles):
    pooled = defaultdict(set)
    for p in profiles:
        for key, values in p.items():
            pooled[key].update(values)
    return pooled


def category_of(key):
    """Maps a label key to one of the four headline categories (or None)."""
    if key == "task":
        return "task"
    if key == "general.domain":
        return "domain"
    if key == "general.data_type":
        return "data_type"
    if key.startswith("task_facet."):
        return "facets"
    return None


def flatten_by_category(profile):
    """{category: set(values)}. The 'facets' category flattens all task-
    specific facet values (lenient: matches regardless of facet name)."""
    flat = {c: set() for c in CATEGORIES}
    for key, values in profile.items():
        c = category_of(key)
        if c:
            flat[c].update(values)
    return flat


def is_use_dependent(key):
    return key.startswith("general.") and key.split(".", 1)[1] in USE_DEPENDENT_FACETS


# ============================================================
# COVERAGE / SUFFICIENCY / SET COVER
# ============================================================

def category_coverage(required, available):
    """Fraction of `required` satisfied by `available` (hierarchical match).
    None if nothing was required for this category (not applicable, not 0)."""
    if not required:
        return None
    hits = sum(1 for r in required if hierarchical_hit(r, available))
    return hits / len(required)


def dataset_is_fully_sufficient(ds_flat, required):
    for category, req_set in required.items():
        if not req_set:
            continue
        available = ds_flat.get(category, set())
        if not all(hierarchical_hit(r, available) for r in req_set):
            return False
    return True


def macro_coverage(ds_flat, required):
    """Mean of the category coverages (each category equal weight),
    over categories that have requirements."""
    covs = [category_coverage(required[c], ds_flat.get(c, set()))
            for c in required if required[c]]
    covs = [c for c in covs if c is not None]
    return sum(covs) / len(covs) if covs else 0.0


def cover_analysis(required, ds_flats, exact_limit=EXACT_COVER_LIMIT):
    """
    Returns (pooled_fully_satisfied, min_cover_size, min_cover_exact).
    Elements to cover: every (category, required value). A dataset covers an
    element if it hierarchically matches it. min_cover_size is the smallest
    number of datasets whose union covers every element; it is found by
    exhaustive search over subsets of increasing size (deterministic). Only if
    that search space is too large, the greedy size (an upper bound) is kept
    and min_cover_exact is False. None if the union does not cover everything.
    """
    universe = {(c, r) for c, vals in required.items() for r in vals}
    if not universe:
        return False, None, None

    covers = [
        frozenset((c, r) for (c, r) in universe if hierarchical_hit(r, flat.get(c, set())))
        for flat in ds_flats
    ]
    union = set().union(*covers) if covers else set()
    if union != universe:
        return False, None, None

    # greedy upper bound
    remaining = set(universe)
    greedy = 0
    while remaining:
        best = max(covers, key=lambda cv: len(cv & remaining))
        gain = best & remaining
        if not gain:
            return True, None, None
        remaining -= gain
        greedy += 1

    # exact search below the greedy size (identical cover sets are merged)
    unique = sorted({cv for cv in covers if cv}, key=lambda cv: sorted(cv))
    for k in range(1, greedy):
        if math.comb(len(unique), k) > exact_limit:
            return True, greedy, False
        for combo in itertools.combinations(unique, k):
            if frozenset().union(*combo) >= universe:
                return True, k, True
    return True, greedy, True


def gold_dataset_count(gold_group):
    """Number of paper datasets that formed this gold group (None if not stored)."""
    for key in GOLD_DATASET_KEYS:
        value = gold_group.get(key)
        if isinstance(value, (list, tuple, set)):
            return len(value)
        if isinstance(value, dict):
            return len(value)
    return None


def label_results(required_profile, pooled_profile):
    """Per gold label group: how many required values were found in the
    pooled datasets (match only within the SAME facet key)."""
    out = {}
    for key, values in required_profile.items():
        available = pooled_profile.get(key, set())
        missing = sorted(v for v in values if not hierarchical_hit(v, available))
        out[key] = {
            "required_values": sorted(values),
            "required": len(values),
            "hits": len(values) - len(missing),
            "missing": missing,
            "use_dependent": is_use_dependent(key),
        }
    return out


def usage_match_rate(dataset_entries):
    annotated = [d for d in dataset_entries if d.get("annotated")]
    if not annotated:
        return None
    return sum(1 for d in annotated if d.get("usage_matched")) / len(annotated)


# ============================================================
# SCORE ONE (PAPER, USAGE) GROUP
# ============================================================

def task_status(ds_tasks, required_tasks):
    """'match' (>=1 required task), 'wrong' (has tasks, none required),
    'unknown' (no task annotation), None (group requires no task)."""
    if not required_tasks:
        return None
    if not ds_tasks:
        return "unknown"
    if any(hierarchical_hit(r, ds_tasks) for r in required_tasks):
        return "match"
    return "wrong"


def score_group(gold_group, pred_group, ds_ontology_lookup, cap_k=None):
    req_profile = gold_profile(gold_group)
    required = flatten_by_category(req_profile)
    if not any(required.values()):
        return None  # nothing (intrinsic) required, not scoreable

    pred_group = pred_group or {}
    prediction_available = bool(pred_group)

    dataset_entries = pred_group.get("datasets", []) or []
    n_returned = len(dataset_entries)
    if cap_k is not None:
        dataset_entries = dataset_entries[:cap_k]   # keep the model's own order
    positions = [i for i, d in enumerate(dataset_entries) if d.get("annotated")]
    annotated = [dataset_entries[i] for i in positions]

    profiles = [dataset_profile(d, ds_ontology_lookup) for d in annotated]
    flats = [flatten_by_category(p) for p in profiles]
    pooled_profile = union_profiles(profiles)
    available = flatten_by_category(pooled_profile)

    # ---- pooled (set level) ----
    coverage = {c: category_coverage(required[c], available[c]) for c in CATEGORIES}
    missing = {
        c: sorted(r for r in required[c] if not hierarchical_hit(r, available[c]))
        for c in CATEGORIES
    }
    pooled_fully, min_cover, min_cover_exact = cover_analysis(required, flats)

    # ---- per dataset ----
    sufficient_flags = [dataset_is_fully_sufficient(f, required) for f in flats]
    strict_flags = [s and bool(d.get("usage_matched")) for s, d in zip(sufficient_flags, annotated)]
    sufficient_count = sum(sufficient_flags)
    strict_count = sum(strict_flags)
    best_single = max((macro_coverage(f, required) for f in flats), default=0.0)

    n_datasets = len(dataset_entries)
    n_annotated = len(annotated)

    # ---- hallucinated / unresolvable IDs (within the cap, same as everything else) ----
    unresolved = [d for d in dataset_entries if resolution_class(d) == "unresolved"]
    n_unresolved = len(unresolved)
    n_likely_hallucinated = sum(1 for d in unresolved
                                if str(d.get("resolution")).startswith(LIKELY_HALLUCINATED_PREFIX))
    n_unscored = sum(1 for d in dataset_entries if resolution_class(d) == "unscored")
    n_judgeable = n_annotated + n_unresolved      # strict denominator

    # ---- task plausibility of each retrieved dataset ----
    # "match":   has >=1 required task (extra tasks/domains/facets are NEVER penalised)
    # "wrong":   HAS task annotations, but none matches a required task (evident error)
    # "unknown": no task annotation at all (neither confirmed nor evidently wrong)
    required_tasks = required["task"]
    statuses = [task_status(f["task"], required_tasks) for f in flats]
    match_n = statuses.count("match")
    wrong_n = statuses.count("wrong")
    unknown_n = statuses.count("unknown")
    judged = bool(required_tasks)

    # ---- per dataset details (RQ2: per-category best single; RQ3: popularity) ----
    per_dataset = []
    for pos, d, f, suff, status in zip(positions, annotated, flats, sufficient_flags, statuses):
        per_dataset.append({
            "dataset": d.get("dataset"),
            "position": pos,
            "fully_sufficient": suff,
            "macro_coverage": macro_coverage(f, required),
            "category_coverage": {c: category_coverage(required[c], f.get(c, set()))
                                  for c in CATEGORIES},
            "task_status": status,
            "usage_matched": bool(d.get("usage_matched")),
        })
    best_single_category = {}
    for c in CATEGORIES:
        if not required[c]:
            best_single_category[c] = None
        else:
            best_single_category[c] = max(
                (pd["category_coverage"][c] for pd in per_dataset), default=0.0)

    return {
        "required_counts": {c: len(v) for c, v in required.items()},
        "prediction_available": prediction_available,

        # pooled
        "task_coverage": coverage["task"],
        "domain_coverage": coverage["domain"],
        "data_type_coverage": coverage["data_type"],
        "facets_coverage": coverage["facets"],
        "pooled_fully_satisfied": pooled_fully,
        "min_cover_size": min_cover,
        "min_cover_exact": min_cover_exact,
        "only_combination": bool(pooled_fully and sufficient_count == 0),
        "n_gold_datasets": gold_dataset_count(gold_group),

        # per dataset
        "has_fully_sufficient_dataset": sufficient_count > 0,
        "sufficient_dataset_count": sufficient_count,
        "sufficient_rate": (sufficient_count / n_annotated) if n_annotated else None,
        "best_single_dataset_score": best_single,
        "best_single_category_coverage": best_single_category,
        "has_fully_sufficient_dataset_usage_strict": strict_count > 0,
        "sufficient_dataset_count_usage_strict": strict_count,

        # per dataset: task plausibility (lenient, never penalises supersets)
        "task_match_count": match_n if judged else None,
        "task_match_rate": (match_n / n_annotated) if (judged and n_annotated) else None,
        "task_wrong_count": wrong_n if judged else None,
        "task_wrong_rate": (wrong_n / n_annotated) if (judged and n_annotated) else None,
        "task_unknown_count": unknown_n if judged else None,

        # per dataset: STRICT precision (hallucinated IDs count as wrong datasets)
        "task_match_rate_strict": (match_n / n_judgeable) if (judged and n_judgeable) else None,
        "task_wrong_rate_strict": ((wrong_n + n_unresolved) / n_judgeable) if (judged and n_judgeable) else None,
        "sufficient_rate_strict": (sufficient_count / n_judgeable) if n_judgeable else None,

        # hallucination diagnostics
        "n_unresolved": n_unresolved,
        "n_likely_hallucinated": n_likely_hallucinated,
        "n_unscored": n_unscored,
        "unresolved_rate": (n_unresolved / (n_datasets - n_unscored)) if (n_datasets - n_unscored) else None,
        "has_unresolved": (n_unresolved > 0) if n_datasets else None,

        # diagnostics
        "usage_match_rate": usage_match_rate(dataset_entries),
        "n_datasets": n_datasets,
        "n_returned_before_cap": n_returned,
        "n_annotated": n_annotated,
        "annotated_rate": (n_annotated / n_datasets) if n_datasets else None,

        # details
        "missing": {c: v for c, v in missing.items() if v},
        "labels": label_results(req_profile, pooled_profile),
        "per_dataset": per_dataset,
        "unannotated_datasets": [d.get("dataset") for d in dataset_entries if not d.get("annotated")],
        "unresolved_datasets": [{"dataset": d.get("dataset"), "category": d.get("resolution")}
                                for d in unresolved],
    }


# ============================================================
# SCORE ONE RUN
# ============================================================

def parse_asked_usages(query):
    """Usages a query asks for + the bullets that matched no known template."""
    asked, unmatched = set(), []
    for line in (query or "").split("\n"):
        line = line.strip()
        if not line.startswith("-"):
            continue
        text = line.lstrip("-").strip().lower()
        hits = [u for u, pat in QUERY_USAGE_PATTERNS.items() if re.search(pat, text)]
        if hits:
            asked.update(hits)
        else:
            unmatched.append(text[:90])
    return asked, unmatched


def load_queries(step8_paths, queries_file=None):
    """paper_id -> query text. Taken from the merged files (step 05) of all runs
    (every record carries 'query'); an optional queries file overrides them."""
    queries = {}
    for path in step8_paths:
        for rec in load_jsonl(path):
            pid = rec.get("id")
            if pid and rec.get("query") and pid not in queries:
                queries[pid] = rec["query"]
    if queries_file:
        for rec in load_jsonl(queries_file):
            pid = rec.get("paper_id") or rec.get("id")
            if pid and rec.get("query"):
                queries[pid] = rec["query"]
    return queries


def build_asked_by_paper(queries):
    """paper_id -> set of asked usages, or None if the query cannot be interpreted
    (no bullets / no known template): then NO group of that paper is excluded."""
    asked_by_paper, unmatched_all, uninterpretable = {}, set(), []
    for pid, q in queries.items():
        asked, unmatched = parse_asked_usages(q)
        unmatched_all.update(unmatched)
        if asked:
            asked_by_paper[pid] = asked
        else:
            asked_by_paper[pid] = None
            uninterpretable.append(pid)
    return asked_by_paper, sorted(unmatched_all), uninterpretable


def is_excluded(paper_id, usage, asked_by_paper, explicit_exclude):
    if explicit_exclude is not None:          # manual override: exclude by usage name
        return usage in explicit_exclude
    asked = asked_by_paper.get(paper_id)
    if asked is None:                          # unknown query -> cannot judge, keep the group
        return False
    return usage not in asked


def query_purposes(pred_record):
    """Bullet lines ('- ...') of the paper's query = the purposes the model was asked for."""
    query = (pred_record or {}).get("query", "") or ""
    return [line.strip().lstrip("-").strip()[:90] for line in query.split("\n")
            if line.strip().startswith("-")]


def score_run(gold, pred, ds_ontology_lookup, asked_by_paper=None, explicit_exclude=None, cap_k=None):
    """Iterates over ALL gold papers/groups (except usages the paper's query never
    asks for) so every run has the same denominator. Returns (entries, excluded_info)."""
    asked_by_paper = asked_by_paper or {}
    entries = []
    excluded = {"mode": "list" if explicit_exclude is not None else "query",
                "n_groups": 0, "by_usage": {},
                "n_groups_predicted_anyway": 0, "predicted_anyway": []}
    for paper_id in sorted(gold):
        gold_groups = normalize_usage_groups(gold[paper_id])
        paper_in_prediction = paper_id in pred
        pred_groups = normalize_usage_groups(pred.get(paper_id))
        title = gold[paper_id].get("title", "")

        for usage, gold_group in gold_groups.items():
            if is_excluded(paper_id, usage, asked_by_paper, explicit_exclude):
                if score_group(gold_group, {}, ds_ontology_lookup) is not None:
                    excluded["n_groups"] += 1
                    excluded["by_usage"][usage] = excluded["by_usage"].get(usage, 0) + 1
                    if pred_groups.get(usage):
                        # Sanity check: the model returned a group for a usage that was not
                        # asked for. Such groups are simply not scored.
                        excluded["n_groups_predicted_anyway"] += 1
                        excluded["predicted_anyway"].append({
                            "paper_id": paper_id, "usage": usage,
                            "query_purposes": query_purposes(pred.get(paper_id)),
                        })
                continue

            result = score_group(gold_group, pred_groups.get(usage, {}), ds_ontology_lookup, cap_k)
            if result is None:
                continue

            # WHY is there no prediction? Two different causes:
            #   paper_missing: the paper is not in the model's merged output (step 05) at all
            #                  (unparseable / skipped / crashed output, id mismatch)
            #   usage_missing: the paper is there, but the model did not output a
            #                  group for THIS usage (it predicted other usages)
            if result["prediction_available"]:
                failure_reason = None
            else:
                failure_reason = "usage_missing" if paper_in_prediction else "paper_missing"

            entries.append({"paper_id": paper_id, "title": title, "usage": usage,
                            "failure_reason": failure_reason,
                            "predicted_usages": sorted(pred_groups.keys()),
                            **result})
    return entries, excluded


def run_one(step8_path, output_path, gold, ds_ontology_lookup, model_override=None,
            asked_by_paper=None, explicit_exclude=None, cap_k=None):
    records = load_jsonl(step8_path)
    pred = {r["id"]: r for r in records if "id" in r}

    file_model, file_setting, file_turn = parse_run_name(step8_path)
    first = records[0] if records else {}
    model = model_override or first.get("model") or file_model
    setting = first.get("setting", file_setting)
    turn = first.get("turn", file_turn)

    entries, excluded = score_run(gold, pred, ds_ontology_lookup, asked_by_paper, explicit_exclude, cap_k)

    unannotated = [d for r in records for g in (r.get("usage_groups") or []) if isinstance(g, dict)
                   for d in (g.get("datasets") or []) if isinstance(d, dict) and not d.get("annotated")]
    resolution_available = (not unannotated) or any("resolution" in d for d in unannotated)

    scorecard = {
        "model_name": model,
        "setting": setting,
        "turn": turn,
        "source_file": os.path.basename(step8_path),
        "cap_k": cap_k,
        "n_gold_papers": len(gold),
        "n_papers_in_prediction": len(set(gold) & set(pred)),
        "n_groups_scored": len(entries),
        "excluded": excluded,
        "n_groups_without_prediction": sum(1 for e in entries if not e["prediction_available"]),
        "resolution_info_available": resolution_available,
        "entries": entries,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, ensure_ascii=False, indent=2)

    print(f"  {os.path.basename(step8_path)} -> model={model}, setting={setting}, turn={turn}")
    print(f"    papers in prediction: {scorecard['n_papers_in_prediction']}/{len(gold)}, "
          f"groups scored: {len(entries)}, "
          f"without prediction (scored as 0): {scorecard['n_groups_without_prediction']}")
    print(f"    excluded (usage not asked by the paper's query): {excluded['n_groups']} groups {excluded['by_usage']}"
          + (f" -- note: model still returned {excluded['n_groups_predicted_anyway']} of them (not scored)"
             if excluded["n_groups_predicted_anyway"] else ""))
    for item in excluded["predicted_anyway"][:8]:
        print(f"      predicted anyway: paper {item['paper_id']}, usage '{item['usage']}' "
              f"| query purposes: {item['query_purposes']}")
    if not resolution_available:
        print("    WARNING: merged file (step 05) has no 'resolution' for unannotated datasets -> re-run step 05; "
              "until then the strict metrics equal the lenient ones.")
    n_ret = sum(e["n_datasets"] for e in entries)
    n_unres = sum(e["n_unresolved"] for e in entries)
    if n_ret:
        print(f"    returned datasets: {n_ret}, unresolvable (hallucinated/not found): {n_unres} "
              f"({100 * n_unres / n_ret:.1f}%), not scored (technical): {sum(e['n_unscored'] for e in entries)}")
    print(f"    saved to {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Build per-run scorecards.")
    parser.add_argument("--merged-dir", default=MERGED_DIR)
    parser.add_argument("--output-dir", default=SCORECARD_DIR)
    parser.add_argument("--merged-file", help="Single merged file (step 05) (instead of batch mode)")
    parser.add_argument("--output", help="Output path (single-file mode)")
    parser.add_argument("--model-name", help="Override the model name (optional)")
    parser.add_argument("--exclude-usages", nargs="*", default=None,
                        help="Manual override: exclude these gold usages for ALL papers. "
                             "Default (not given): decide per paper from its query. "
                             "Pass with no values to exclude nothing.")
    parser.add_argument("--queries-file", help="Optional jsonl with paper_id + query (overrides the queries in step 05)")
    parser.add_argument("--gold-file", default=GOLD_FILE)
    parser.add_argument("--ontology-mappings-file", default=ONTOLOGY_MAPPINGS_FILE)
    parser.add_argument("--cap-k", type=int, default=None,
                        help="Score only the first K returned datasets per group (RQ5 sensitivity). "
                             "Default output dir becomes scorecards_k<K>.")
    args = parser.parse_args()
    if args.cap_k is not None and args.output_dir == SCORECARD_DIR:
        args.output_dir = f"{SCORECARD_DIR}_k{args.cap_k}"

    gold = load_by_id(args.gold_file)
    ds_ontology_lookup = load_dataset_ontology_lookup(args.ontology_mappings_file)

    print(f"Gold papers: {len(gold)}")
    step8_paths = sorted(glob.glob(os.path.join(args.merged_dir, "*.jsonl")))
    if args.merged_file and args.merged_file not in step8_paths:
        step8_paths.append(args.merged_file)

    asked_by_paper = {}
    if args.exclude_usages is None:
        queries = load_queries(step8_paths, args.queries_file)
        asked_by_paper, unmatched, uninterpretable = build_asked_by_paper(queries)
        print(f"Queries parsed: {len(queries)} papers (gold: {len(gold)})")
        if unmatched:
            print(f"WARNING: bullets in queries that match no known usage template "
                  f"(extend QUERY_USAGE_PATTERNS if they ask for a usage): {unmatched}")
        if uninterpretable:
            print(f"WARNING: no interpretable purposes in the query of {len(uninterpretable)} papers "
                  f"-> none of their groups is excluded: {uninterpretable[:5]}")
        missing_q = [p for p in gold if p not in asked_by_paper]
        if missing_q:
            print(f"WARNING: no query found for {len(missing_q)} gold papers -> none of their groups is excluded")

        overview = {}
        for pid, rec in gold.items():
            for usage in normalize_usage_groups(rec):
                row = overview.setdefault(usage, [0, 0])
                row[0] += 1
                if not is_excluded(pid, usage, asked_by_paper, None):
                    row[1] += 1
        print("Gold groups per usage (total / asked by query = scored):")
        for usage, (tot, kept) in sorted(overview.items()):
            print(f"  {usage:16s} {tot:3d} / {kept:3d}")
    else:
        print(f"Manual exclusion of gold usages: {args.exclude_usages}")
    print(f"Per-dataset ontology mappings loaded: {len(ds_ontology_lookup)}")
    sample_groups = [g for rec in gold.values() for g in normalize_usage_groups(rec).values()]
    if sample_groups and all(gold_dataset_count(g) is None for g in sample_groups):
        print(f"WARNING: no gold group stores its paper datasets under {GOLD_DATASET_KEYS} -> "
              f"n_gold_datasets is None (RQ1 breakdown unavailable). Adjust GOLD_DATASET_KEYS.")

    if args.merged_file:
        output = args.output or os.path.join(
            args.output_dir, os.path.splitext(os.path.basename(args.merged_file))[0] + ".json")
        run_one(args.merged_file, output, gold, ds_ontology_lookup, args.model_name, asked_by_paper,
                args.exclude_usages, args.cap_k)
        return

    files = sorted(glob.glob(os.path.join(args.merged_dir, "*.jsonl")))
    if not files:
        raise FileNotFoundError(f"No merged files (step 05) in {args.merged_dir}")

    for path in files:
        output = os.path.join(args.output_dir, os.path.splitext(os.path.basename(path))[0] + ".json")
        run_one(path, output, gold, ds_ontology_lookup, asked_by_paper=asked_by_paper,
                explicit_exclude=args.exclude_usages, cap_k=args.cap_k)


if __name__ == "__main__":
    main()
