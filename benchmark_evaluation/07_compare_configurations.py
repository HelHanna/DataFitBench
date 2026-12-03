"""
Benchmark evaluation, step 07: compare the configurations.

Groups the scorecards (step 06) by configuration (model x system x DatasetChat setting x
decoding / context window / results per search), aggregates the metrics over runs, and
compares configurations with paired cluster-bootstrap confidence intervals (papers are
resampled), wins/ties per group, planned comparisons along the DatasetChat ablation
ladder, label recall, failures per usage and lenient vs. strict metrics.

Input:  <RUN_DIR>/scorecards/*.json
Output: <RUN_DIR>/model_comparison.json and the tables in <RUN_DIR>/comparison_tables/
"""

import os
import re
import csv
import glob
import json
import random
import argparse
import itertools
import statistics
from collections import defaultdict, namedtuple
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
SCORECARD_DIR = os.path.join(RESULTS_DIR, "scorecards")
DEFAULT_OUTPUT = os.path.join(RESULTS_DIR, "model_comparison.json")
DEFAULT_TABLES_DIR = os.path.join(RESULTS_DIR, "comparison_tables")

COVERAGE_CATEGORIES = ["task_coverage", "domain_coverage", "data_type_coverage", "facets_coverage"]

# group-level metrics used for wins/ties and for the bootstrap (higher = better)
COMPARE_METRICS = COVERAGE_CATEGORIES + [
    "pooled_fully_satisfied",
    "has_fully_sufficient_dataset",
    "best_single_dataset_score",
    "task_match_count",          # yield
    "sufficient_dataset_count",  # yield
    "task_match_rate",           # precision, lenient (hallucinated IDs ignored)
    "sufficient_rate",           # precision, lenient
    "task_match_rate_strict",    # precision, strict (hallucinated IDs count as wrong)
    "sufficient_rate_strict",    # precision, strict
]
ZERO_IF_UNDEFINED = {"task_match_rate", "sufficient_rate",
                     "task_match_rate_strict", "sufficient_rate_strict"}
# Metrics where LOWER is better: bootstrap CIs + planned comparisons only
# (wins/ties assume higher = better, so they are not computed for these).
LOWER_IS_BETTER_METRICS = ["unresolved_rate"]
# lenient / strict pairs for the side-by-side report
LENIENT_STRICT_PAIRS = [("task_match_rate", "task_match_rate_strict"),
                        ("sufficient_rate", "sufficient_rate_strict")]
# Per-dataset metric as primary: pooled metrics grow with the number of returned
# datasets, which would favour configurations that simply return more (see RQ5).
DEFAULT_PRIMARY = "has_fully_sufficient_dataset"

# ---- KG ablation ladder -------------------------------------------------
# Order in which KG settings are listed in tables.
KG_SETTING_ORDER = ["s0", "s1_1", "s1", "s2", "s2b", "s3"]
# Ablation steps (setting WITHOUT component, setting WITH component).
# Matches datasetchat_agent.SETTINGS: s3 uses the paper search as fallback, i.e. builds on s2b.
LADDER_STEPS = [
    ("s0", "s1_1"),    # + arXiv-tag structural expansion
    ("s1_1", "s1"),    # + tag selection agent
    ("s1", "s2"),      # + paper search, always on
    ("s1", "s2b"),     # + paper search, fallback only
    ("s2b", "s3"),     # + tag matching agent fallback (s3 = s2b + tag matching, see datasetchat_agent.SETTINGS)
]
NO_JUDGE_SUFFIX = "_nj"

ANALYSES = {
    "sampling": "Baseline sampling: model default - greedy (other factors equal)",
    "context": "Baseline context window: 32k - 16k (other factors equal)",
    "search_limit": "Baseline search results: chosen by model - fixed 10 (other factors equal)",
    "turn_budget": "Baseline turn budget (legacy runs): more turns - fewer turns",
    "kg_vs_baseline": "KG system - baseline (same model)",
    "kg_component": "KG ablation: setting with component - setting without",
    "kg_judge": "KG judge: judge on - judge off",
}

# (label, key in summary metrics, kind); ("H", title) = section header
TABLE_SPEC = [
    ("H", "0 Reliability"),
    ("failure_rate (no group for this usage)", "failure_rate", "pct"),
    ("   of which: paper missing in output", "failure_rate_paper_missing", "pct"),
    ("   of which: usage not predicted", "failure_rate_usage_missing", "pct"),
    ("groups predicted but with 0 datasets", "empty_group_rate", "pct"),
    ("annotated_rate (annotated / retrieved, groups with >=1 dataset)", "mean_annotated_rate", "pct"),
    ("mean # retrieved datasets per group", "mean_n_datasets", "num"),
    ("unresolved_rate (hallucinated / not-found IDs among returned)", "mean_unresolved_rate", "pct"),
    ("   groups with >=1 unresolved ID", "pct_groups_with_unresolved", "pct"),
    ("   mean # unresolved IDs per group", "mean_n_unresolved", "num"),
    ("   of which likely hallucinated (namespace missing)", "mean_n_likely_hallucinated", "num"),
    ("H", "1 Pooled: all retrieved datasets together"),
    ("pooled_fully_satisfied", "pooled_fully_satisfied_rate", "pct"),
    ("task_coverage", "mean_task_coverage", "pct"),
    ("domain_coverage", "mean_domain_coverage", "pct"),
    ("data_type_coverage", "mean_data_type_coverage", "pct"),
    ("facets_coverage", "mean_facets_coverage", "pct"),
    ("min_cover_size (only coverable groups)", "mean_min_cover_size", "num"),
    ("H", "2a Per dataset - yield (count per group)"),
    ("# task-matching datasets", "mean_task_match_count", "num"),
    ("# fully sufficient datasets", "mean_sufficient_dataset_count", "num"),
    ("H", "2b Per dataset - precision (share of annotated datasets)"),
    ("task_match_rate (all groups) - lenient", "mean_task_match_rate_all", "pct"),
    ("task_match_rate (all groups) - STRICT", "mean_task_match_rate_strict_all", "pct"),
    ("   gap lenient - strict", "gap_task_match_rate", "pct"),
    ("sufficient_rate (all groups) - lenient", "mean_sufficient_rate_all", "pct"),
    ("sufficient_rate (all groups) - STRICT", "mean_sufficient_rate_strict_all", "pct"),
    ("   gap lenient - strict", "gap_sufficient_rate", "pct"),
    ("task_wrong_rate (groups with output) - lenient", "mean_task_wrong_rate", "pct"),
    ("task_wrong_rate (groups with output) - STRICT", "mean_task_wrong_rate_strict", "pct"),
    ("H", "2c Per dataset - one dataset alone"),
    ("groups with a fully sufficient dataset", "pct_groups_with_sufficient_dataset", "pct"),
    ("  ... on feasible groups only", "sufficiency_on_feasible_groups", "pct"),
    ("best_single_dataset_score", "mean_best_single_dataset_score", "pct"),
    ("H", "3 Usage (diagnostic, not part of the content scores)"),
    ("usage_match_rate", "mean_usage_match_rate", "pct"),
    ("groups with sufficient dataset, usage-strict", "pct_groups_with_sufficient_dataset_usage_strict", "pct"),
]


# ============================================================
# HELPERS
# ============================================================

def load_scorecard(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def as_float(v):
    return None if v is None else float(v)


def as_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def mean_ignoring_none(values):
    filtered = [v for v in values if v is not None]
    return sum(filtered) / len(filtered) if filtered else None


def std_ignoring_none(values):
    filtered = [v for v in values if v is not None]
    return statistics.stdev(filtered) if len(filtered) >= 2 else None


def fmt(v, kind="pct"):
    if v is None:
        return "n/a"
    return f"{v:.1%}" if kind == "pct" else f"{v:.2f}"


def value_for_compare(entry, metric):
    """Group-level value used for wins/bootstrap. Undefined precision rates
    (nothing retrieved/annotated) count as 0; 'not judged' stays None."""
    v = as_float(entry.get(metric))
    if v is None and metric in ZERO_IF_UNDEFINED:
        if (metric in ("task_match_rate", "task_match_rate_strict")
                and entry.get("task_match_count") is None):
            return None  # this gold group has no required task -> not judged
        return 0.0
    return v


# ============================================================
# CONFIGURATIONS (parsed from the run file name)
# ============================================================

# temperature / ctx / search_limit: factors of the v2+ runs (None for legacy runs)
Config = namedtuple("Config", "model system kg_setting run_tag max_turns temperature ctx search_limit",
                    defaults=(None, None, None))

# Files in the results folder that are NOT prediction files -> never scored/compared
NON_PREDICTION_RE = re.compile(r"^(tool_cache_.*|.*\.errors|.*\.config|summary_.*|environment_.*)$")

# Current naming (01_run_retrieval.py):
#   vllm_<model>_<tag>_turns20_temp0_ctx32768_lim10      (baseline)
#   vllm_<model>_<tag>_kg-s3_nj_temp0_ctx32768           (DatasetChat)
PROVIDER = r"(?:(?:vllm|openai|ollama|anthropic)_)?"
NEW_BASELINE_RE = re.compile(
    r"^" + PROVIDER + r"(?P<model>.+)_(?P<tag>[^_]+)_turns(?P<turns>\d+)"
    r"_temp(?P<temp>[^_]+)_ctx(?P<ctx>\d+|None)_lim(?P<lim>\d+|free)$")
NEW_KG_RE = re.compile(
    r"^" + PROVIDER + r"(?P<model>.+)_(?P<tag>[^_]+)_kg-(?P<setting>.+)"
    r"_temp(?P<temp>[^_]+)_ctx(?P<ctx>\d+|None)$")

# Legacy naming (older runs)
BASELINE_RE = re.compile(r"^(?P<model>.+)_baseline_(?P<tag>[^_]+)_(?P<turns>\d+)$")
KG_RE = re.compile(r"^(?P<model>.+)_kg-(?P<setting>.+?)_(?P<tag>[^_]+)_(?P<turns>na|\d+)$")
LEGACY_RE = re.compile(r"^(?P<model>.+)_(?P<tag>[^_]+)_(?P<turns>\d+)$")


def is_prediction_file(name):
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    return bool(stem) and not NON_PREDICTION_RE.match(stem)


def parse_source_file(name):
    stem = os.path.splitext(os.path.basename(name or ""))[0]
    m = NEW_BASELINE_RE.match(stem)
    if m:
        return Config(m["model"], "baseline", None, m["tag"], int(m["turns"]),
                      m["temp"], m["ctx"], m["lim"])
    m = NEW_KG_RE.match(stem)
    if m:
        return Config(m["model"], "kg", m["setting"], m["tag"], None,
                      m["temp"], m["ctx"], None)
    m = BASELINE_RE.match(stem)
    if m:
        return Config(m["model"], "baseline", None, m["tag"], int(m["turns"]))
    m = KG_RE.match(stem)
    if m:
        turns = None if m["turns"] == "na" else int(m["turns"])
        return Config(m["model"], "kg", m["setting"], m["tag"], turns)
    m = LEGACY_RE.match(stem)
    if m:
        return Config(m["model"], "baseline", None, m["tag"], int(m["turns"]))
    return None


def config_of(scorecard):
    parsed = parse_source_file(scorecard.get("source_file"))
    if parsed is not None:
        return parsed
    # fallback: fields written by step 06
    return Config(scorecard.get("model_name"), "baseline", None,
                  str(scorecard.get("setting")), as_int(scorecard.get("turn")))


def kg_base_setting(setting):
    if setting and setting.endswith(NO_JUDGE_SUFFIX):
        return setting[: -len(NO_JUDGE_SUFFIX)], False
    return setting, True


def factor_label(c):
    """', t=0, 32k, lim10' for v2+ runs, '' for legacy runs."""
    parts = []
    if c.temperature is not None:
        parts.append("t=default" if c.temperature == "default" else f"t={c.temperature}")
    if c.ctx not in (None, "None"):
        parts.append(f"{int(c.ctx) // 1024}k")
    if c.search_limit is not None:
        parts.append(f"lim{c.search_limit}")
    return "".join(f", {p}" for p in parts)


def config_label(c):
    tag = "" if c.run_tag in (None, "None", "default") else f", {c.run_tag}"
    if c.temperature is not None:  # v2+ run: factors are shown, max_turns is only a safety cap
        if c.system == "kg":
            return f"{c.model} [KG {c.kg_setting}{factor_label(c)}{tag}]"
        return f"{c.model} [baseline{factor_label(c)}{tag}]"
    if c.system == "kg":
        return f"{c.model} [KG {c.kg_setting}{tag}]"
    if c.max_turns is None:
        return f"{c.model} [baseline{tag}]"
    plural = "" if c.max_turns == 1 else "s"
    return f"{c.model} [baseline, {c.max_turns} turn{plural}{tag}]"


def config_sort_key(c):
    factors = (str(c.temperature), str(c.ctx), str(c.search_limit))
    if c.system == "kg":
        base, judged = kg_base_setting(c.kg_setting)
        order = KG_SETTING_ORDER.index(base) if base in KG_SETTING_ORDER else len(KG_SETTING_ORDER)
        return (str(c.model), str(c.run_tag), 1, factors, order, 0 if judged else 1, str(c.kg_setting), 0)
    return (str(c.model), str(c.run_tag), 0, factors, 0, 0, "", c.max_turns if c.max_turns is not None else -1)


# ============================================================
# ONE SCORECARD -> flat metric dict
# ============================================================

def feasible_groups(scorecards):
    """(paper, usage) groups where ANY scorecard reached full single-dataset
    sufficiency. Depends on ALL compared configurations."""
    feasible = set()
    for sc in scorecards:
        for e in sc["entries"]:
            if e.get("has_fully_sufficient_dataset"):
                feasible.add((e["paper_id"], e["usage"]))
    return feasible


def run_metrics(scorecard, feasible):
    entries = scorecard["entries"]
    n = len(entries)
    valid = [e for e in entries if e.get("prediction_available", True)]
    feas_entries = [e for e in entries if (e["paper_id"], e["usage"]) in feasible]

    m = {
        "n_groups": n,
        # 0. reliability
        "failure_rate": (1 - len(valid) / n) if n else None,
        "failure_rate_paper_missing": (sum(1 for e in entries if e.get("failure_reason") == "paper_missing") / n) if n else None,
        "failure_rate_usage_missing": (sum(1 for e in entries if e.get("failure_reason") == "usage_missing") / n) if n else None,
        "empty_group_rate": (sum(1 for e in valid if e.get("n_datasets") == 0) / n) if n else None,
        "mean_annotated_rate": mean_ignoring_none([e.get("annotated_rate") for e in valid]),
        "mean_n_datasets": mean_ignoring_none([e.get("n_datasets") for e in entries]),
    }

    # 1. pooled
    for cat in COVERAGE_CATEGORIES:
        m[f"mean_{cat}"] = mean_ignoring_none([e[cat] for e in entries])
        m[f"mean_{cat}_valid_only"] = mean_ignoring_none([e[cat] for e in valid])
    m["pooled_fully_satisfied_rate"] = mean_ignoring_none(
        [as_float(e.get("pooled_fully_satisfied")) for e in entries])
    m["mean_min_cover_size"] = mean_ignoring_none([e.get("min_cover_size") for e in entries])

    # 2a. yield
    m["mean_task_match_count"] = mean_ignoring_none([e.get("task_match_count") for e in entries])
    m["mean_sufficient_dataset_count"] = mean_ignoring_none([e.get("sufficient_dataset_count") for e in entries])

    # 2b. precision
    m["mean_task_match_rate_all"] = mean_ignoring_none([value_for_compare(e, "task_match_rate") for e in entries])
    m["mean_task_match_rate"] = mean_ignoring_none([e.get("task_match_rate") for e in valid])
    m["mean_sufficient_rate_all"] = mean_ignoring_none([value_for_compare(e, "sufficient_rate") for e in entries])
    m["mean_sufficient_rate"] = mean_ignoring_none([e.get("sufficient_rate") for e in valid])
    m["mean_task_wrong_rate"] = mean_ignoring_none([e.get("task_wrong_rate") for e in valid])
    m["mean_task_wrong_count"] = mean_ignoring_none([e.get("task_wrong_count") for e in entries])

    # 2b'. strict precision: hallucinated / unresolvable IDs count as wrong datasets
    m["mean_task_match_rate_strict_all"] = mean_ignoring_none(
        [value_for_compare(e, "task_match_rate_strict") for e in entries])
    m["mean_sufficient_rate_strict_all"] = mean_ignoring_none(
        [value_for_compare(e, "sufficient_rate_strict") for e in entries])
    m["mean_task_wrong_rate_strict"] = mean_ignoring_none([e.get("task_wrong_rate_strict") for e in valid])
    for lenient, strict in (("task_match_rate", "mean_task_match_rate"),
                            ("sufficient_rate", "mean_sufficient_rate")):
        a, b = m[f"{strict}_all"], m[f"{strict}_strict_all"]
        m[f"gap_{lenient}"] = (a - b) if a is not None and b is not None else None

    # hallucination diagnostics
    m["mean_unresolved_rate"] = mean_ignoring_none([e.get("unresolved_rate") for e in valid])
    m["pct_groups_with_unresolved"] = mean_ignoring_none([as_float(e.get("has_unresolved")) for e in valid])
    m["mean_n_unresolved"] = mean_ignoring_none([e.get("n_unresolved") for e in entries])
    m["mean_n_likely_hallucinated"] = mean_ignoring_none([e.get("n_likely_hallucinated") for e in entries])
    total_ret = sum(e.get("n_datasets") or 0 for e in entries)
    total_unres = sum(e.get("n_unresolved") or 0 for e in entries)
    total_unscored = sum(e.get("n_unscored") or 0 for e in entries)
    # pooled over all returned IDs of the run (not averaged per group)
    m["unresolved_share_of_all_returned"] = (total_unres / (total_ret - total_unscored)
                                             if total_ret - total_unscored else None)

    # 2c. one dataset alone
    m["pct_groups_with_sufficient_dataset"] = mean_ignoring_none(
        [as_float(e.get("has_fully_sufficient_dataset")) for e in entries])
    m["sufficiency_on_feasible_groups"] = mean_ignoring_none(
        [as_float(e.get("has_fully_sufficient_dataset")) for e in feas_entries])
    m["mean_best_single_dataset_score"] = mean_ignoring_none([e.get("best_single_dataset_score") for e in entries])

    # 3. usage
    m["mean_usage_match_rate"] = mean_ignoring_none([e.get("usage_match_rate") for e in entries])
    m["pct_groups_with_sufficient_dataset_usage_strict"] = mean_ignoring_none(
        [as_float(e.get("has_fully_sufficient_dataset_usage_strict")) for e in entries])
    return m


def failure_by_usage(scorecards):
    per_run = []
    for sc in scorecards:
        counts = defaultdict(lambda: [0, 0])  # usage -> [failed, total]
        for e in sc["entries"]:
            counts[e["usage"]][1] += 1
            if not e.get("prediction_available", True):
                counts[e["usage"]][0] += 1
        per_run.append(counts)
    usages = set().union(*[c.keys() for c in per_run]) if per_run else set()
    out = {}
    for u in usages:
        rates = [c[u][0] / c[u][1] for c in per_run if u in c and c[u][1]]
        total = max((c[u][1] for c in per_run if u in c), default=0)
        out[u] = {"n_gold_groups": total, "failure_rate": sum(rates) / len(rates) if rates else None}
    return out


def label_totals(scorecards):
    totals = {}
    for sc in scorecards:
        for e in sc["entries"]:
            for key, info in (e.get("labels") or {}).items():
                t = totals.setdefault(key, {"hits": 0, "required": 0,
                                            "use_dependent": info.get("use_dependent", False)})
                t["hits"] += info["hits"]
                t["required"] += info["required"]
    n_runs = max(len(scorecards), 1)
    return {
        key: {
            "recall": (t["hits"] / t["required"]) if t["required"] else None,
            "required_per_run": t["required"] / n_runs,
            "use_dependent": t["use_dependent"],
        }
        for key, t in totals.items()
    }


# ============================================================
# CONFIGURATION LEVEL
# ============================================================

def config_summary(label, config, scorecards, feasible):
    per_run = [run_metrics(sc, feasible) for sc in scorecards]
    metric_names = [k for k in per_run[0] if k != "n_groups"]

    metrics = {}
    for name in metric_names:
        values = [r[name] for r in per_run]
        metrics[name] = {"mean": mean_ignoring_none(values),
                         "std_across_repetitions": std_ignoring_none(values)}

    return {
        "config": label,
        **config._asdict(),
        "n_repetitions": len(scorecards),
        "runs": [{"source_file": sc.get("source_file")} for sc in scorecards],
        "n_groups": per_run[0]["n_groups"],
        "metrics": metrics,
        "label_recall": label_totals(scorecards),
        "failure_by_usage": failure_by_usage(scorecards),
    }


def config_group_values(scorecards, metric):
    collected = defaultdict(list)
    for sc in scorecards:
        for e in sc["entries"]:
            v = value_for_compare(e, metric)
            if v is not None:
                collected[(e["paper_id"], e["usage"])].append(v)
    return {k: sum(v) / len(v) for k, v in collected.items()}


def paper_level_values(scorecards, metric):
    by_paper = defaultdict(list)
    for (pid, _usage), v in config_group_values(scorecards, metric).items():
        by_paper[pid].append(v)
    return {pid: sum(vs) / len(vs) for pid, vs in by_paper.items()}


# ============================================================
# WINS / TIES
# ============================================================

def compare_on_metric(values_by_config):
    all_groups = set()
    for idx in values_by_config.values():
        all_groups.update(idx.keys())

    wins = defaultdict(int)
    shared_best = defaultdict(int)
    all_tied = 0
    comparable = 0

    for key in sorted(all_groups):
        values = {c: round(idx[key], 9) for c, idx in values_by_config.items() if key in idx}
        if len(values) < 2:
            continue
        comparable += 1
        best = max(values.values())
        winners = [c for c, v in values.items() if v == best]

        if len(winners) == len(values):
            all_tied += 1
        elif len(winners) == 1:
            wins[winners[0]] += 1
        else:
            for w in winners:
                shared_best[w] += 1

    return {
        "comparable_groups": comparable,
        "wins_per_config": dict(wins),
        "shared_best_per_config": dict(shared_best),
        "all_tied_groups": all_tied,
    }


# ============================================================
# PAIRED BOOTSTRAP OVER PAPERS
# ============================================================

def bootstrap_analysis(by_config, configs, metrics, n_boot, seed):
    """Resamples PAPERS with the SAME draws for all configurations, so
    differences are paired. Per-draw means are computed once per
    configuration; pair differences are differences of these means."""
    rng = random.Random(seed)
    out = {"n_boot": n_boot, "seed": seed, "metrics": {}}
    lo_i, hi_i = int(0.025 * n_boot), min(n_boot - 1, int(0.975 * n_boot))

    for metric in metrics:
        per_config = {c: paper_level_values(by_config[c], metric) for c in configs}
        papers = sorted(set.intersection(*[set(v) for v in per_config.values()]))
        n = len(papers)
        if n < 2:
            continue

        draws = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
        vals = {c: [per_config[c][p] for p in papers] for c in configs}
        boot_means = {c: [sum(vals[c][i] for i in d) / n for d in draws] for c in configs}

        config_stats = {}
        for c in configs:
            s = sorted(boot_means[c])
            config_stats[c] = {"mean": sum(vals[c]) / n, "ci95": [s[lo_i], s[hi_i]]}

        pairs = []
        for a, b in itertools.combinations(configs, 2):
            diffs = sorted(x - y for x, y in zip(boot_means[a], boot_means[b]))
            lo, hi = diffs[lo_i], diffs[hi_i]
            pairs.append({
                "a": a, "b": b,
                "mean_diff_a_minus_b": sum(x - y for x, y in zip(vals[a], vals[b])) / n,
                "ci95": [lo, hi],
                "ci_excludes_zero": bool(lo > 0 or hi < 0),
            })

        out["metrics"][metric] = {"n_papers": n, "configs": config_stats, "pairs": pairs}
    return out


def build_pair_index(bootstrap):
    return {metric: {(p["a"], p["b"]): p for p in b["pairs"]}
            for metric, b in bootstrap["metrics"].items()}


def oriented_diff(pair_index, metric, x, y):
    """Difference x - y with its 95% CI, or None if not available."""
    idx = pair_index.get(metric, {})
    p = idx.get((x, y))
    if p:
        return p["mean_diff_a_minus_b"], p["ci95"], p["ci_excludes_zero"]
    p = idx.get((y, x))
    if p:
        return -p["mean_diff_a_minus_b"], [-p["ci95"][1], -p["ci95"][0]], p["ci_excludes_zero"]
    return None


# ============================================================
# PLANNED COMPARISONS
# ============================================================

def planned_comparisons(config_by_label):
    """List of (analysis, x, y): the difference x - y is reported.
    Only configurations of the same model and run tag are compared."""
    comps = []
    by_key = defaultdict(list)
    for label, c in config_by_label.items():
        by_key[(c.model, c.run_tag)].append(label)

    for _key, labels in sorted(by_key.items()):
        baselines = [l for l in labels if config_by_label[l].system == "baseline"]
        with_turns = sorted([l for l in baselines if config_by_label[l].max_turns is not None],
                            key=lambda l: config_by_label[l].max_turns)
        kg = {config_by_label[l].kg_setting: l for l in labels if config_by_label[l].system == "kg"}

        legacy = [l for l in baselines if config_by_label[l].temperature is None]
        v2 = [l for l in baselines if config_by_label[l].temperature is not None]

        # 1a. turn budget (legacy baseline runs only; in v2+ max_turns is a safety cap)
        legacy_turns = sorted([l for l in legacy if config_by_label[l].max_turns is not None],
                              key=lambda l: config_by_label[l].max_turns)
        for fewer, more in itertools.combinations(legacy_turns, 2):
            if config_by_label[fewer].max_turns != config_by_label[more].max_turns:
                comps.append(("turn_budget", more, fewer))

        # 1b. experimental factors (v2+): pairs that differ in exactly ONE factor
        #     orientation: default - greedy, 32k - 16k, free - 10
        factor_order = {
            "sampling": ("temperature", "default"),
            "context": ("ctx", "32768"),
            "search_limit": ("search_limit", "free"),
        }
        for a, b in itertools.combinations(v2, 2):
            ca, cb = config_by_label[a], config_by_label[b]
            diff = [f for f in ("temperature", "ctx", "search_limit") if getattr(ca, f) != getattr(cb, f)]
            if len(diff) != 1:
                continue
            for analysis, (field, x_value) in factor_order.items():
                if diff[0] == field:
                    x, y = (a, b) if getattr(ca, field) == x_value else (b, a)
                    comps.append((analysis, x, y))

        # KG configurations grouped by (temperature, ctx): ablations only within a group
        kg_groups = defaultdict(dict)
        for l in labels:
            c = config_by_label[l]
            if c.system == "kg":
                kg_groups[(c.temperature, c.ctx)][c.kg_setting] = l

        for (temp, ctx), kg in sorted(kg_groups.items(), key=lambda kv: str(kv[0])):
            # 2. KG vs baseline: same model, same sampling and context window
            #    (legacy KG runs without factors are compared with all legacy baselines)
            if temp is None:
                partners = legacy
            else:
                partners = [l for l in v2 if config_by_label[l].temperature == temp
                            and config_by_label[l].ctx == ctx]
            for setting in sorted(kg):
                for b in partners:
                    comps.append(("kg_vs_baseline", kg[setting], b))

            # 3. KG ablation ladder (with and without judge)
            for without, with_ in LADDER_STEPS:
                for suffix in ("", NO_JUDGE_SUFFIX):
                    if without + suffix in kg and with_ + suffix in kg:
                        comps.append(("kg_component", kg[with_ + suffix], kg[without + suffix]))

            # 4. KG judge on vs off
            for setting in sorted(kg):
                if not setting.endswith(NO_JUDGE_SUFFIX) and setting + NO_JUDGE_SUFFIX in kg:
                    comps.append(("kg_judge", kg[setting], kg[setting + NO_JUDGE_SUFFIX]))
    return comps


def compute_effects(comps, bootstrap, pair_index):
    rows = []
    for metric in bootstrap["metrics"]:
        for analysis, x, y in comps:
            r = oriented_diff(pair_index, metric, x, y)
            if r is None:
                continue
            diff, ci, sig = r
            rows.append({"analysis": analysis, "metric": metric, "config_x": x, "config_y": y,
                         "mean_diff_x_minus_y": diff, "ci95": ci, "ci_excludes_zero": sig})
    return rows


# ============================================================
# TABLES (console / markdown / csv)
# ============================================================

def build_table(summaries):
    rows = []
    for spec in TABLE_SPEC:
        if spec[0] == "H":
            rows.append(("H", spec[1], None))
            continue
        label, key, kind = spec
        values = [s["metrics"].get(key, {}).get("mean") for s in summaries]
        rows.append((kind, label, values))
    return rows


def print_table(rows, configs):
    print(f"{'metric':50s}" + "".join(f"{i + 1:>9d}" for i in range(len(configs))))
    for kind, label, values in rows:
        if kind == "H":
            print(f"\n{label}")
            continue
        print(f"{label[:50]:50s}" + "".join(f"{fmt(v, kind):>9s}" for v in values))
    print("\ncolumns: " + ", ".join(f"{i + 1}={c}" for i, c in enumerate(configs)))


def write_report_markdown(rows, configs, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("| metric | " + " | ".join(configs) + " |\n")
        f.write("|---|" + "---|" * len(configs) + "\n")
        for kind, label, values in rows:
            if kind == "H":
                f.write(f"| **{label}** |" + " |" * len(configs) + "\n")
            else:
                f.write(f"| {label} | " + " | ".join(fmt(v, kind) for v in values) + " |\n")


def write_report_csv(rows, configs, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + configs)
        for kind, label, values in rows:
            if kind == "H":
                w.writerow([f"## {label}"])
            else:
                w.writerow([label] + ["" if v is None else round(v, 6) for v in values])


def write_per_run_csv(scorecards, feasible, path):
    rows = []
    for sc in scorecards:
        c = config_of(sc)
        m = run_metrics(sc, feasible)
        rows.append({"config": config_label(c), **c._asdict(),
                     "source_file": sc.get("source_file"), **m})
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["config"], str(r["source_file"]))):
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def write_label_csv(summaries, path):
    configs = [s["config"] for s in summaries]
    keys = set()
    for s in summaries:
        keys.update(s["label_recall"].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "use_dependent", "required_per_run"] + configs)
        for k in sorted(keys):
            infos = [s["label_recall"].get(k) for s in summaries]
            req = max((i["required_per_run"] for i in infos if i), default=0)
            ud = any(i["use_dependent"] for i in infos if i)
            w.writerow([k, ud, round(req, 3)] +
                       ["" if not i or i["recall"] is None else round(i["recall"], 6) for i in infos])


def write_failure_by_usage_csv(summaries, path):
    configs = [s["config"] for s in summaries]
    usages = sorted(set().union(*[s["failure_by_usage"].keys() for s in summaries]))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["usage", "n_gold_groups"] + configs)
        for u in usages:
            n = max((s["failure_by_usage"].get(u, {}).get("n_gold_groups", 0) for s in summaries), default=0)
            w.writerow([u, n] + ["" if s["failure_by_usage"].get(u, {}).get("failure_rate") is None
                                 else round(s["failure_by_usage"][u]["failure_rate"], 6) for s in summaries])


def write_bootstrap_csvs(bootstrap, path_configs, path_pairs):
    with open(path_configs, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "config", "n_papers", "mean", "ci95_low", "ci95_high"])
        for metric, b in bootstrap["metrics"].items():
            for config, st in b["configs"].items():
                w.writerow([metric, config, b["n_papers"], round(st["mean"], 6),
                            round(st["ci95"][0], 6), round(st["ci95"][1], 6)])
    with open(path_pairs, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "config_a", "config_b", "mean_diff_a_minus_b", "ci95_low", "ci95_high", "ci_excludes_zero"])
        for metric, b in bootstrap["metrics"].items():
            for p in b["pairs"]:
                w.writerow([metric, p["a"], p["b"], round(p["mean_diff_a_minus_b"], 6),
                            round(p["ci95"][0], 6), round(p["ci95"][1], 6), p["ci_excludes_zero"]])


def lenient_vs_strict_rows(summaries):
    """Per configuration: lenient vs strict precision, their gap and the rank of the
    configuration under each variant (1 = best). Shows whether penalising
    hallucinated IDs changes the ORDER of the systems, not only the numbers."""
    rows = []
    for lenient, strict in LENIENT_STRICT_PAIRS:
        lk, sk = f"mean_{lenient}_all", f"mean_{lenient}_strict_all"
        vals = [(s["config"], s["metrics"][lk]["mean"], s["metrics"][sk]["mean"]) for s in summaries]

        def rank(idx):
            # competition ranking: ties share a rank (1 + number of strictly better configs)
            scored = [v for v in vals if v[idx] is not None]
            return {v[0]: 1 + sum(1 for w in scored if round(w[idx], 9) > round(v[idx], 9))
                    for v in scored}

        rl, rs = rank(1), rank(2)
        for cfg, a, b in vals:
            rows.append({"metric": lenient, "config": cfg, "lenient": a, "strict": b,
                         "gap": (a - b) if a is not None and b is not None else None,
                         "rank_lenient": rl.get(cfg), "rank_strict": rs.get(cfg)})
    return rows


def write_lenient_vs_strict_csv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "config", "lenient", "strict", "gap_lenient_minus_strict",
                    "rank_lenient", "rank_strict"])
        for r in rows:
            w.writerow([r["metric"], r["config"]] +
                       ["" if r[k] is None else round(r[k], 6) for k in ("lenient", "strict", "gap")] +
                       [r["rank_lenient"], r["rank_strict"]])


def write_effects_csv(effects, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["analysis", "metric", "config_x", "config_y", "mean_diff_x_minus_y",
                    "ci95_low", "ci95_high", "ci_excludes_zero"])
        for r in effects:
            w.writerow([r["analysis"], r["metric"], r["config_x"], r["config_y"],
                        round(r["mean_diff_x_minus_y"], 6),
                        round(r["ci95"][0], 6), round(r["ci95"][1], 6), r["ci_excludes_zero"]])


# ============================================================
# CHECKS
# ============================================================

def check_same_groups(scorecards):
    key_sets = {
        sc.get("source_file", str(i)): {(e["paper_id"], e["usage"]) for e in sc["entries"]}
        for i, sc in enumerate(scorecards)
    }
    reference = max(key_sets.values(), key=len)
    for name, keys in key_sets.items():
        if keys != reference:
            print(f"WARNING: {name} covers {len(keys)} groups, expected {len(reference)} "
                  f"-- scorecards were probably created with different gold files.")


def check_parsing(scorecards):
    unparsed = [sc.get("source_file") for sc in scorecards
                if parse_source_file(sc.get("source_file")) is None]
    if unparsed:
        print(f"WARNING: configuration could not be read from {len(unparsed)} file name(s); "
              f"falling back to scorecard fields: {unparsed[:5]}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Compare configurations (model x system x setting x factors).")
    parser.add_argument("--scorecards", nargs="+", help="Scorecard JSON files (default: all in scorecards/)")
    parser.add_argument("--scorecard-dir", default=SCORECARD_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--tables-dir", default=DEFAULT_TABLES_DIR)
    parser.add_argument("--primary-metric", default=DEFAULT_PRIMARY, choices=COMPARE_METRICS,
                        help="Metric shown on the console (all metrics are in the files)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    paths = args.scorecards or sorted(glob.glob(os.path.join(args.scorecard_dir, "*.json")))
    if not paths:
        raise FileNotFoundError("No scorecards found.")

    scorecards = [load_scorecard(p) for p in paths]
    skipped = [sc.get("source_file") for sc in scorecards if not is_prediction_file(sc.get("source_file"))]
    if skipped:
        print(f"NOTE: ignoring {len(skipped)} scorecard(s) of non-prediction files "
              f"(tool caches, error logs, configs): {skipped[:5]}")
    scorecards = [sc for sc in scorecards if is_prediction_file(sc.get("source_file"))]
    if not scorecards:
        raise FileNotFoundError("No scorecards of prediction files found.")
    check_same_groups(scorecards)
    check_parsing(scorecards)

    # ---- group by configuration ----
    by_cfg = defaultdict(list)
    for sc in scorecards:
        by_cfg[config_of(sc)].append(sc)
    cfgs = sorted(by_cfg, key=config_sort_key)
    configs = [config_label(c) for c in cfgs]
    by_config = {config_label(c): by_cfg[c] for c in cfgs}
    config_by_label = {config_label(c): c for c in cfgs}

    feasible = feasible_groups(scorecards)
    total_groups = max(len(sc["entries"]) for sc in scorecards)

    summaries = [config_summary(l, config_by_label[l], by_config[l], feasible) for l in configs]

    pairwise = {}
    for metric in COMPARE_METRICS:
        values_by_config = {l: config_group_values(by_config[l], metric) for l in configs}
        pairwise[metric] = compare_on_metric(values_by_config)

    bootstrap = bootstrap_analysis(by_config, configs, COMPARE_METRICS + LOWER_IS_BETTER_METRICS,
                                   args.n_boot, args.seed)
    pair_index = build_pair_index(bootstrap)
    comps = planned_comparisons(config_by_label)
    effects = compute_effects(comps, bootstrap, pair_index)

    result = {
        "n_feasible_groups": len(feasible),
        "n_groups": total_groups,
        "config_summaries": summaries,
        "pairwise_comparison": pairwise,
        "bootstrap": bootstrap,
        "planned_comparisons": effects,
        "lenient_vs_strict": lenient_vs_strict_rows(summaries),
    }
    if not all(sc.get("resolution_info_available", False) for sc in scorecards):
        print("WARNING: some scorecards were built without step-02 'resolution' info "
              "(old versions of steps 05/06) -> their strict metrics equal the lenient ones. Re-run steps 05 and 06.")

    # ---------------- console report ----------------
    rows = build_table(summaries)
    print("=" * 90)
    print("RESULTS TABLE (one column per configuration; groups without prediction count as 0)")
    excl = scorecards[0].get("excluded", {})
    if excl.get("n_groups"):
        print(f"not scored (usage not asked by the paper's query): {excl['n_groups']} gold groups "
              f"per run {excl.get('by_usage', {})}")
    print(f"gold groups: {total_groups} | feasible for single-dataset sufficiency "
          f"(reached by any configuration): {len(feasible)} | repetitions per configuration: "
          + ", ".join(f"{s['n_repetitions']}" for s in summaries))
    print("=" * 90)
    print_table(rows, configs)

    print("\n" + "=" * 90)
    print("LENIENT vs STRICT precision (strict: hallucinated / unresolvable IDs count as wrong)")
    print("=" * 90)
    for metric, _ in LENIENT_STRICT_PAIRS:
        print(f"\n{metric}")
        print(f"  {'':4s}{'lenient':>10s}{'strict':>10s}{'gap':>9s}   rank lenient -> strict")
        for r in result["lenient_vs_strict"]:
            if r["metric"] != metric:
                continue
            i = configs.index(r["config"]) + 1
            moved = "" if r["rank_lenient"] == r["rank_strict"] else "   <- rank changes"
            print(f"  {i:<4d}{fmt(r['lenient']):>10s}{fmt(r['strict']):>10s}{fmt(r['gap']):>9s}   "
                  f"{r['rank_lenient']} -> {r['rank_strict']}{moved}")

    print("\n" + "=" * 90)
    print("FAILURE RATE PER GOLD USAGE (share of gold groups with no prediction)")
    print("=" * 90)
    usages = sorted(set().union(*[s["failure_by_usage"].keys() for s in summaries]))
    print(f"{'usage':30s}{'n':>4s}  " + "".join(f"{i + 1:>8d}" for i in range(len(configs))))
    for u in usages:
        n = max(s["failure_by_usage"].get(u, {}).get("n_gold_groups", 0) for s in summaries)
        cells = "".join(f"{fmt(s['failure_by_usage'].get(u, {}).get('failure_rate')):>8s}" for s in summaries)
        print(f"{u[:30]:30s}{n:4d}  {cells}")

    print("\n" + "=" * 90)
    print("PER LABEL: pooled recall (match within the same facet); (u) = use-dependent facet")
    print("=" * 90)
    all_keys = set()
    for s in summaries:
        all_keys.update(s["label_recall"].keys())
    ref_required = {k: max(s["label_recall"].get(k, {}).get("required_per_run", 0) for s in summaries)
                    for k in all_keys}
    top_keys = sorted(all_keys, key=lambda k: (-ref_required[k], k))[:20]
    print(f"{'label':52s}{'req':>5s}  " + "  ".join(f"{i + 1:>6d}" for i in range(len(configs))))
    for k in top_keys:
        mark = "(u)" if any(s["label_recall"].get(k, {}).get("use_dependent") for s in summaries) else "   "
        cells = "  ".join(f"{fmt(s['label_recall'].get(k, {}).get('recall')):>6s}" for s in summaries)
        print(f"{k[:48]:48s}{mark}{ref_required[k]:5.1f}  {cells}")
    if len(all_keys) > len(top_keys):
        print(f"  (top {len(top_keys)} of {len(all_keys)} label groups; all in comparison_label_recall.csv)")

    print("\n" + "=" * 90)
    print("PAIRWISE on group level (unique wins | shared best | all tied); higher = better")
    print("=" * 90)
    for metric, stats in pairwise.items():
        print(f"\n{metric}  (comparable groups: {stats['comparable_groups']}, all tied: {stats['all_tied_groups']})")
        for i, c in enumerate(configs):
            w = stats["wins_per_config"].get(c, 0)
            sb = stats["shared_best_per_config"].get(c, 0)
            print(f"  {i + 1}: {w} unique wins, {sb} shared best")

    pm = args.primary_metric
    print("\n" + "=" * 90)
    print(f"PRIMARY METRIC '{pm}': paired bootstrap over papers, 95% CI ({args.n_boot} draws)")
    print("=" * 90)
    if pm in bootstrap["metrics"]:
        b = bootstrap["metrics"][pm]
        print(f"papers: {b['n_papers']}")
        for i, c in enumerate(configs):
            st = b["configs"][c]
            print(f"  {i + 1}: {st['mean']:.3f}  [{st['ci95'][0]:.3f}, {st['ci95'][1]:.3f}]")
        print("  (all pairwise differences in comparison_bootstrap_pairs.csv)")
    else:
        print("  not enough papers for a bootstrap")

    print("\n" + "=" * 90)
    print(f"PLANNED COMPARISONS on '{pm}' (difference x - y, 95% CI; * = CI excludes 0)")
    print("=" * 90)
    pm_effects = [r for r in effects if r["metric"] == pm]
    if not pm_effects:
        print("  none available (no configurations of the same model to compare)")
    for analysis, title in ANALYSES.items():
        rows_a = [r for r in pm_effects if r["analysis"] == analysis]
        if not rows_a:
            continue
        print(f"\n{title}")
        for r in rows_a:
            flag = "  *" if r["ci_excludes_zero"] else ""
            print(f"  {r['config_x']}  -  {r['config_y']}: {r['mean_diff_x_minus_y']:+.3f} "
                  f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]{flag}")
    print("\n  (all metrics in comparison_effects.csv; many comparisons are tested -> indicative)")

    # ---------------- files ----------------
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    os.makedirs(args.tables_dir, exist_ok=True)
    write_report_markdown(rows, configs, os.path.join(args.tables_dir, "comparison_report_table.md"))
    write_report_csv(rows, configs, os.path.join(args.tables_dir, "comparison_report_table.csv"))
    write_per_run_csv(scorecards, feasible, os.path.join(args.tables_dir, "comparison_per_run.csv"))
    write_label_csv(summaries, os.path.join(args.tables_dir, "comparison_label_recall.csv"))
    write_failure_by_usage_csv(summaries, os.path.join(args.tables_dir, "comparison_failure_by_usage.csv"))
    write_bootstrap_csvs(bootstrap,
                         os.path.join(args.tables_dir, "comparison_bootstrap.csv"),
                         os.path.join(args.tables_dir, "comparison_bootstrap_pairs.csv"))
    write_effects_csv(effects, os.path.join(args.tables_dir, "comparison_effects.csv"))
    write_lenient_vs_strict_csv(result["lenient_vs_strict"],
                                os.path.join(args.tables_dir, "comparison_lenient_vs_strict.csv"))

    print(f"\nFull comparison saved to {args.output}")
    print(f"Tables saved to {args.tables_dir}/")


if __name__ == "__main__":
    main()
