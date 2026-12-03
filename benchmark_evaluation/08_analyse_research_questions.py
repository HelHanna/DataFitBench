"""
Benchmark evaluation, step 08: analyses per research question (RQ1-RQ5).

  RQ1  single vs. combined datasets (by the number of datasets the paper used)
  RQ2  coverage per requirement category
  RQ3  popularity of the returned datasets (needs --snapshot-hub-metadata in step 02)
  RQ4  knowledge cutoff: papers before vs. after the cutoff of each model, with equal-size
       bins on both sides, bootstrap intervals and a difference-in-differences analysis
  RQ5  structured (DatasetChat) vs. agentic retrieval (baselines)

Runs are grouped exactly as in 07_compare_configurations.py, which is imported.

Input:  <RUN_DIR>/scorecards/*.json, returned_datasets/dataset_characterisations.jsonl,
        paper_dates.json, model_cutoffs.json
Output: <RUN_DIR>/rq_analyses.json and the tables in <RUN_DIR>/rq_tables/
"""

import os
import sys
import csv
import glob
import json
import math
import zlib
import argparse
import importlib
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configuration logic (file-name parsing incl. temperature / context / search limit,
# labels, filtering of non-prediction files) comes from the comparison script, so that
# 07_compare_configurations.py and 08_analyse_research_questions.py always group runs identically.
# -> set this to the file name of YOUR comparison script (without .py)
COMPARISON_MODULE = "07_compare_configurations"
_cmp = importlib.import_module(COMPARISON_MODULE)
RESULTS_DIR, SCORECARD_DIR = _cmp.RESULTS_DIR, _cmp.SCORECARD_DIR
load_scorecard, config_of, config_label = _cmp.load_scorecard, _cmp.config_of, _cmp.config_label
config_sort_key, value_for_compare = _cmp.config_sort_key, _cmp.value_for_compare
is_prediction_file = _cmp.is_prediction_file

# Main configuration of the experiments (Section "Experimental Factors"):
# greedy decoding, 32k context, 10 results per search (DatasetChat: no search limit).
MAIN_FACTORS = {"temperature": "0", "ctx": "32768", "search_limit": ("10", None)}

# Shared by all experiments (RUN_DIR only changes predictions / scorecards / tables):
SHARED_DIR = _cmp.SHARED_DIR                                       # returned_datasets
CHARACTERISATIONS_FILE = os.path.join(SHARED_DIR, "dataset_characterisations.jsonl")
PAPER_DATES_FILE = "paper_dates.json"  # dates per paper, one file for all runs
MODEL_CUTOFFS_FILE = "model_cutoffs.json"
DEFAULT_TABLES_DIR = os.path.join(RESULTS_DIR, "rq_tables")
DEFAULT_OUTPUT = os.path.join(RESULTS_DIR, "rq_analyses.json")

CATEGORIES = ["task", "domain", "data_type", "facets"]
N_GOLD_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, None, "5+")]
POPULARITY_FIELDS = ("downloads", "downloads_all_time", "likes")

RQ4_METRICS = [
    "has_fully_sufficient_dataset",
    "pooled_fully_satisfied",
    "best_single_dataset_score",
    "task_coverage",
    "annotated_rate",
    "unresolved_rate",          # do models hallucinate more IDs for papers after their cutoff?
]
RQ5_METRICS = [
    "has_fully_sufficient_dataset",
    "sufficient_rate",
    "task_match_rate",
    "sufficient_rate_strict",   # hallucinated IDs count as wrong
    "task_match_rate_strict",
    "unresolved_rate",
    "pooled_fully_satisfied",
    "n_datasets",
]
COST_FIELDS = ["n_llm_calls", "n_tool_calls", "n_tool_errors", "prompt_tokens", "completion_tokens",
               "total_tokens", "n_masked_observations"]
# outcome of a run per query (field "status" of the v2+ prediction files)
STATUS_VALUES = ["ok", "budget_exhausted", "tool_loop", "context_overflow", "error"]


# ============================================================
# SMALL HELPERS
# ============================================================

def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def fnum(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def auc(higher, lower):
    """P(a > b) + 0.5 P(a = b) for a from `higher`, b from `lower` (Mann-Whitney)."""
    if not higher or not lower:
        return None
    total = 0.0
    for a in higher:
        for b in lower:
            total += 1.0 if a > b else 0.5 if a == b else 0.0
    return total / (len(higher) * len(lower))


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    rx, ry = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else None


def fmt(v, kind="num"):
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{100 * v:.1f}%"
    return f"{v:.3f}"


# ============================================================
# CLUSTER BOOTSTRAP OVER PAPERS (mean-type statistics)
# ============================================================

class Bootstrap:
    def __init__(self, n_boot, seed):
        self.n_boot = n_boot
        self.seed = seed

    def _rng(self, key):
        return np.random.default_rng([self.seed, zlib.crc32(key.encode("utf-8"))])

    def _draws(self, n, key):
        return self._rng(key).integers(0, n, size=(self.n_boot, n))

    @staticmethod
    def _sums(values_by_paper, papers):
        s = np.array([sum(values_by_paper[p]) for p in papers], dtype=float)
        c = np.array([len(values_by_paper[p]) for p in papers], dtype=float)
        return s, c

    def _boot_means(self, values_by_paper, key):
        papers = sorted(p for p, v in values_by_paper.items() if v)
        if len(papers) < 2:
            return None
        s, c = self._sums(values_by_paper, papers)
        d = self._draws(len(papers), key)
        num, den = s[d].sum(axis=1), c[d].sum(axis=1)
        return num / den

    def mean_ci(self, values_by_paper, key):
        """values_by_paper: {paper: [group values]} -> dict(estimate, ci_low, ci_high, n_papers, n_items)."""
        papers = [p for p, v in values_by_paper.items() if v]
        items = [x for p in papers for x in values_by_paper[p]]
        out = {"estimate": mean(items), "ci_low": None, "ci_high": None,
               "n_papers": len(papers), "n_items": len(items)}
        boot = self._boot_means(values_by_paper, key)
        if boot is not None:
            out["ci_low"], out["ci_high"] = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
        return out

    def diff_ci(self, a_by_paper, b_by_paper, key):
        """Difference of two group means from DISJOINT paper sets (a - b), resampled
        independently (e.g. after-cutoff minus before-cutoff papers)."""
        ea = mean([x for v in a_by_paper.values() for x in v])
        eb = mean([x for v in b_by_paper.values() for x in v])
        out = {"estimate": (ea - eb) if ea is not None and eb is not None else None,
               "ci_low": None, "ci_high": None}
        ba = self._boot_means(a_by_paper, key + ":a")
        bb = self._boot_means(b_by_paper, key + ":b")
        if ba is not None and bb is not None:
            out["ci_low"], out["ci_high"] = (float(x) for x in np.percentile(ba - bb, [2.5, 97.5]))
        return out


def with_ci(prefix, r, kind="num"):
    return {prefix: r["estimate"], f"{prefix}_ci_low": r["ci_low"], f"{prefix}_ci_high": r["ci_high"]}


def ci_text(r, kind="num"):
    if r["estimate"] is None:
        return "n/a"
    if r["ci_low"] is None:
        return fmt(r["estimate"], kind)
    return f"{fmt(r['estimate'], kind)} [{fmt(r['ci_low'], kind)}, {fmt(r['ci_high'], kind)}]"


def by_paper(entries, fn):
    out = defaultdict(list)
    for e in entries:
        v = fn(e)
        if v is not None:
            out[e["paper_id"]].append(v)
    return out


# ============================================================
# LOADING
# ============================================================

def is_main_config(c):
    """True for the main configuration (legacy runs without factors are kept)."""
    if c.temperature is None:
        return True
    lim_ok = c.search_limit in MAIN_FACTORS["search_limit"]
    return c.temperature == MAIN_FACTORS["temperature"] and c.ctx == MAIN_FACTORS["ctx"] and lim_ok


def load_configurations(scorecard_dir, paths=None, main_only=False, baselines_only=False):
    paths = paths or sorted(glob.glob(os.path.join(scorecard_dir, "*.json")))
    if not paths:
        raise FileNotFoundError(f"No scorecards in {scorecard_dir}")
    scorecards = [load_scorecard(p) for p in paths]
    # tool caches, error logs etc. are no prediction files
    scorecards = [sc for sc in scorecards if is_prediction_file(sc.get("source_file"))]
    if main_only:
        scorecards = [sc for sc in scorecards if is_main_config(config_of(sc))]
    if baselines_only:
        # feasible profiles and RQ3 pools are then built from the baselines alone
        scorecards = [sc for sc in scorecards if config_of(sc).system == "baseline"]
    if not scorecards:
        raise FileNotFoundError(f"No scorecards of prediction files in {scorecard_dir}")
    missing = [sc.get("source_file") for sc in scorecards
               if sc["entries"] and "per_dataset" not in sc["entries"][0]]
    if missing:
        raise RuntimeError("These scorecards were made with the old step 06 (no 'per_dataset'); "
                           f"re-run 06_build_scorecards.py first: {missing[:3]}")
    by_cfg = defaultdict(list)
    for sc in scorecards:
        by_cfg[config_of(sc)].append(sc)
    cfgs = sorted(by_cfg, key=config_sort_key)
    configs = []
    for c in cfgs:
        entries = []
        for rep, sc in enumerate(by_cfg[c]):
            for e in sc["entries"]:
                entries.append({**e, "_rep": rep})
        configs.append({"label": config_label(c), "config": c, "scorecards": by_cfg[c],
                        "entries": entries})
    return configs


def load_popularity(characterisations_file, field):
    pop, n_missing = {}, 0
    for rec in read_jsonl(characterisations_file):
        meta = rec.get("hub_metadata") or {}
        v = meta.get(field)
        if v is None or meta.get("error"):
            n_missing += 1
            continue
        pop[rec["dataset"]] = math.log10(1 + float(v))
    return pop, n_missing


def load_paper_dates(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def fetch_paper_dates(paper_ids, dates, path):
    """Fills missing dates with the arXiv publication date (first version) from the Hub."""
    from huggingface_hub import HfApi
    api = HfApi(token=os.getenv("HF_TOKEN"))
    todo = [p for p in sorted(paper_ids) if p not in dates]
    print(f"Fetching publication dates for {len(todo)} papers ...")
    for i, pid in enumerate(todo, start=1):
        try:
            info = api.paper_info(pid)
            if info.published_at:
                dates[pid] = info.published_at.date().isoformat()
        except Exception as e:
            print(f"  {pid}: {type(e).__name__}: {str(e)[:100]}")
        if i % 50 == 0:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(dates, f, indent=1, sort_keys=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dates, f, indent=1, sort_keys=True)
    return dates


def load_cutoffs(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cutoff_for(model, cutoffs):
    """Longest key of `cutoffs` that occurs in the model name (case-insensitive)."""
    m = (model or "").lower()
    keys = [k for k in cutoffs if k.lower() in m]
    return cutoffs[max(keys, key=len)] if keys else None


# ============================================================
# RQ1: SINGLE VS. COMBINED DATASETS
# ============================================================

def n_gold_bin(n):
    if n is None:
        return None
    for lo, hi, name in N_GOLD_BINS:
        if n >= lo and (hi is None or n <= hi):
            return name
    return None


def rq1_rows(cfg, boot, entries=None, key_suffix=""):
    entries = cfg["entries"] if entries is None else entries
    lab = cfg["label"] + key_suffix
    pooled = boot.mean_ci(by_paper(entries, lambda e: fnum(e["pooled_fully_satisfied"])), f"rq1:pool:{lab}")
    single = boot.mean_ci(by_paper(entries, lambda e: fnum(e["has_fully_sufficient_dataset"])), f"rq1:single:{lab}")
    combo = boot.mean_ci(by_paper(entries, lambda e: fnum(e.get("only_combination"))), f"rq1:combo:{lab}")
    none_ = boot.mean_ci(by_paper(entries, lambda e: 1.0 - fnum(e["pooled_fully_satisfied"])), f"rq1:none:{lab}")
    mcs_combo = boot.mean_ci(by_paper(entries, lambda e: fnum(e["min_cover_size"]) if e.get("only_combination") else None),
                             f"rq1:mcs_combo:{lab}")
    mcs_all = boot.mean_ci(by_paper(entries, lambda e: fnum(e["min_cover_size"])), f"rq1:mcs_all:{lab}")
    share_combo_of_pooled = (combo["estimate"] / pooled["estimate"]
                             if pooled["estimate"] else None)
    return {
        "n_groups": len(entries),
        **with_ci("pooled_satisfied", pooled),
        **with_ci("single_sufficient", single),
        **with_ci("only_combination", combo),
        **with_ci("not_satisfied", none_),
        "combination_share_of_satisfied": share_combo_of_pooled,
        **with_ci("min_cover_size_only_combination", mcs_combo),
        **with_ci("min_cover_size_all_satisfied", mcs_all),
        "min_cover_inexact_groups": sum(1 for e in entries if e.get("min_cover_exact") is False),
    }, {"pooled": pooled, "single": single, "combo": combo, "mcs_combo": mcs_combo}


def rq1(configs, boot):
    main, breakdown = [], []
    # feasible profiles: at least one of the analysed configurations returned a fully
    # sufficient dataset for them (depends on the configurations loaded in this run)
    feasible = {(e["paper_id"], e["usage"]) for c in configs for e in c["entries"]
                if fnum(e.get("has_fully_sufficient_dataset")) == 1.0}
    for cfg in configs:
        row, _ = rq1_rows(cfg, boot)
        f_entries = [e for e in cfg["entries"] if (e["paper_id"], e["usage"]) in feasible]
        single_f = boot.mean_ci(by_paper(f_entries, lambda e: fnum(e["has_fully_sufficient_dataset"])),
                                f"rq1:single_feasible:{cfg['label']}")
        row.update({"n_feasible_groups": len(f_entries), **with_ci("single_sufficient_feasible", single_f)})
        main.append({"config": cfg["label"], **row})
        if all(e.get("n_gold_datasets") is None for e in cfg["entries"]):
            continue
        for _lo, _hi, name in N_GOLD_BINS:
            sub = [e for e in cfg["entries"] if n_gold_bin(e.get("n_gold_datasets")) == name]
            if not sub:
                continue
            brow, _ = rq1_rows(cfg, boot, sub, key_suffix=f":bin{name}")
            breakdown.append({"config": cfg["label"], "n_gold_datasets": name, **brow})
    return main, breakdown


# ============================================================
# RQ2: REQUIREMENT DIFFICULTY
# ============================================================

def label_category(key):
    if key == "task":
        return "task"
    if key == "general.domain":
        return "domain"
    if key == "general.data_type":
        return "data_type"
    if key.startswith("task_facet."):
        return "facets"
    return "other"


def rq2(configs, boot):
    rows, values = [], []
    for cfg in configs:
        lab = cfg["label"]
        for c in CATEGORIES:
            g_c = [e for e in cfg["entries"] if (e.get("required_counts") or {}).get(c, 0) > 0]
            cov = boot.mean_ci(by_paper(g_c, lambda e: fnum(e[f"{c}_coverage"])), f"rq2:cov:{lab}:{c}")
            full = boot.mean_ci(by_paper(g_c, lambda e: 1.0 if fnum(e[f"{c}_coverage"]) == 1.0 else 0.0),
                                f"rq2:full:{lab}:{c}")
            best = boot.mean_ci(by_paper(g_c, lambda e: fnum((e.get("best_single_category_coverage") or {}).get(c))),
                                f"rq2:best:{lab}:{c}")
            failed = [e for e in g_c if not e["pooled_fully_satisfied"]]
            bott = boot.mean_ci(by_paper(failed, lambda e: 1.0 if (e.get("missing") or {}).get(c) else 0.0),
                                f"rq2:bottleneck:{lab}:{c}")
            rows.append({
                "config": lab, "category": c, "n_groups_with_requirement": len(g_c),
                **with_ci("pooled_coverage", cov),
                **with_ci("full_hit_rate", full),
                **with_ci("best_single_coverage", best),
                "n_unsatisfied_groups": len(failed),
                **with_ci("bottleneck_share", bott),
            })

        # value-level recall (pooled), all label groups incl. per-label-only facets
        counts = defaultdict(lambda: [0, 0])  # (key, value) -> [required, hits]
        for e in cfg["entries"]:
            for key, info in (e.get("labels") or {}).items():
                missing = set(info.get("missing") or [])
                for v in info.get("required_values") or []:
                    counts[(key, v)][0] += 1
                    counts[(key, v)][1] += 0 if v in missing else 1
        for (key, v), (req, hits) in counts.items():
            values.append({"config": lab, "category": label_category(key), "label": key,
                           "value": v, "required": req, "hits": hits, "recall": hits / req})
    values.sort(key=lambda r: (r["config"], r["category"], -r["required"], r["label"], r["value"]))
    return rows, values


# ============================================================
# RQ3: POPULARITY
# ============================================================

def rq3(configs, boot, pop):
    overall, alternatives, fit, distribution = [], [], [], []

    # pools of suitable alternatives per gold group, over ALL configurations
    pool_suff, pool_match = defaultdict(set), defaultdict(set)
    for cfg in configs:
        for e in cfg["entries"]:
            g = (e["paper_id"], e["usage"])
            for d in e["per_dataset"]:
                if d["fully_sufficient"]:
                    pool_suff[g].add(d["dataset"])
                if d["task_status"] == "match":
                    pool_match[g].add(d["dataset"])

    for cfg in configs:
        lab = cfg["label"]
        occ = [(e, d) for e in cfg["entries"] for d in e["per_dataset"]]
        with_pop = [(e, d, pop[d["dataset"]]) for e, d in occ if d["dataset"] in pop]

        # (a) overall popularity
        p_by_paper = defaultdict(list)
        for e, d, p in with_pop:
            p_by_paper[e["paper_id"]].append(p)
        mp = boot.mean_ci(p_by_paper, f"rq3:mean_p:{lab}")
        ps = [p for _e, _d, p in with_pop]
        overall.append({
            "config": lab, "n_dataset_occurrences": len(occ), "n_with_popularity": len(with_pop),
            "n_unique_datasets": len({d["dataset"] for _e, d, _p in with_pop}),
            "median_p": median(ps), **with_ci("mean_p", mp),
            "share_p_ge_3": mean([1.0 if p >= 3 else 0.0 for p in ps]),  # >= 1000 downloads
            "spearman_p_vs_macro_coverage": spearman(ps, [d["macro_coverage"] for _e, d, _p in with_pop]),
        })
        for e, d, p in with_pop:
            distribution.append({"config": lab, "paper_id": e["paper_id"], "usage": e["usage"],
                                 "dataset": d["dataset"], "p": p, "task_status": d["task_status"],
                                 "fully_sufficient": d["fully_sufficient"],
                                 "macro_coverage": d["macro_coverage"], "position": d["position"]})

        # (b) choice among suitable alternatives
        for pool_name, pool, flag in (("fully_sufficient", pool_suff, lambda d: d["fully_sufficient"]),
                                      ("task_match", pool_match, lambda d: d["task_status"] == "match")):
            auc_by, delta_by = defaultdict(list), defaultdict(list)
            for e in cfg["entries"]:
                g = (e["paper_id"], e["usage"])
                chosen = {d["dataset"] for d in e["per_dataset"] if flag(d)}
                not_chosen = pool[g] - chosen
                pc = [pop[x] for x in chosen if x in pop]
                pu = [pop[x] for x in not_chosen if x in pop]
                if pc and pu:
                    auc_by[e["paper_id"]].append(auc(pc, pu))
                    delta_by[e["paper_id"]].append(mean(pc) - mean(pu))
            a = boot.mean_ci(auc_by, f"rq3:alt_auc:{pool_name}:{lab}")
            dl = boot.mean_ci(delta_by, f"rq3:alt_delta:{pool_name}:{lab}")
            alternatives.append({"config": lab, "pool": pool_name, "n_groups": a["n_items"],
                                 **with_ci("auc_chosen_more_popular", a),
                                 **with_ci("delta_p_chosen_minus_not", dl)})

        # (c) popularity vs. fit, within groups
        auc_by, delta_by = defaultdict(list), defaultdict(list)
        for e in cfg["entries"]:
            pw = [pop[d["dataset"]] for d in e["per_dataset"]
                  if d["task_status"] == "wrong" and d["dataset"] in pop]
            pm = [pop[d["dataset"]] for d in e["per_dataset"]
                  if d["task_status"] == "match" and d["dataset"] in pop]
            if pw and pm:
                auc_by[e["paper_id"]].append(auc(pw, pm))
                delta_by[e["paper_id"]].append(mean(pw) - mean(pm))
        a = boot.mean_ci(auc_by, f"rq3:fit_auc:{lab}")
        dl = boot.mean_ci(delta_by, f"rq3:fit_delta:{lab}")
        pw_all = [p for _e, d, p in with_pop if d["task_status"] == "wrong"]
        pm_all = [p for _e, d, p in with_pop if d["task_status"] == "match"]
        fit.append({"config": lab, "n_groups_with_both": a["n_items"],
                    **with_ci("auc_wrong_more_popular", a),
                    **with_ci("delta_p_wrong_minus_match", dl),
                    "mean_p_task_wrong_all": mean(pw_all), "mean_p_task_match_all": mean(pm_all)})
    return overall, alternatives, fit, distribution


# ============================================================
# RQ4: KNOWLEDGE CUTOFF
# ============================================================

def metric_value(e, metric):
    if metric == "annotated_rate":
        return fnum(e.get("annotated_rate"))
    return fnum(e.get(metric))


def paper_means(entries, metric):
    pm = by_paper(entries, lambda e: metric_value(e, metric))
    return {p: sum(v) / len(v) for p, v in pm.items()}


# ---------- balanced, symmetric windows around the cutoff ----------
# A design "W:K:N" uses the W months before and the W months after each cutoff, splits
# each side into K distance bins of W/K months (bin 0 = closest to the cutoff) and draws
# exactly N papers per bin -> K*N papers per side, the same distance distribution on
# both sides, and the same sample size for every model. Month granularity, identical to
# select_cutoff_papers.py: with cutoff C (1st of a month), "before" bin k covers the
# months C-1-k*W/K ... and "after" bin k the months C+k*W/K ...
# The draw depends only on (seed, design, cutoff, side, bin), so all models with the
# same cutoff (e.g. Llama 3.x) and all their configurations get the SAME papers.

def parse_rq4_design(text):
    try:
        w, k, n = (int(x) for x in text.split(":"))
    except ValueError:
        raise SystemExit(f"--rq4-design '{text}': expected W:K:N, e.g. 6:2:25")
    if w <= 0 or k <= 0 or n <= 0 or w % k:
        raise SystemExit(f"--rq4-design '{text}': W, K, N > 0 and W divisible by K")
    return {"label": f"w{w}_b{k}_n{n}", "W": w, "K": k, "N": n}


def month_index(date_str):
    return int(date_str[:4]) * 12 + int(date_str[5:7]) - 1


def side_and_bin(date_str, cut, W, K):
    """('before'|'after', bin) of a paper relative to a cutoff, or None outside the window."""
    mi, ci = month_index(date_str), month_index(cut)
    side, dist = ("before", ci - mi - 1) if mi < ci else ("after", mi - ci)
    return (side, dist // (W // K)) if dist < W else None


def seeded_draw(candidates, n, seed, key):
    pool = sorted(candidates)
    rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
    order = rng.permutation(len(pool))
    return [pool[i] for i in order[:n]]


def balanced_sample(universe, dates, cut, design, seed):
    """{side: [papers of bin 0, papers of bin 1, ...]} and a list of bins with < N papers."""
    W, K, N = design["W"], design["K"], design["N"]
    bins = defaultdict(list)
    for p in universe:
        if p in dates:
            sb = side_and_bin(dates[p], cut, W, K)
            if sb:
                bins[sb].append(p)
    sample, short = {"before": [], "after": []}, []
    for side in ("before", "after"):
        for k in range(K):
            got = seeded_draw(bins[(side, k)], N, seed, f"rq4:{design['label']}:{cut}:{side}:{k}")
            if len(got) < N:
                short.append(f"{side} bin {k}: {len(got)}/{N}")
            sample[side].append(got)
    return sample, short


def rq4_balanced(configs, boot, dates, cutoffs, designs, seed, did_min_gap_months):
    split_rows, bin_rows, did_rows, sample_rows = [], [], [], []
    universe = {e["paper_id"] for c in configs for e in c["entries"]}
    with_cut = [(cfg, cutoff_for(cfg["config"].model, cutoffs)) for cfg in configs]
    with_cut = [(cfg, cut) for cfg, cut in with_cut if cut]

    for design in designs:
        lab_d, W, K, N = design["label"], design["W"], design["K"], design["N"]

        # ---- one sample per cutoff, shared by all models/configs with that cutoff ----
        samples = {}
        for cut in sorted({cut for _cfg, cut in with_cut}):
            samples[cut] = balanced_sample(universe, dates, cut, design, seed)
            for side in ("before", "after"):
                for k, papers in enumerate(samples[cut][0][side]):
                    for p in papers:
                        sample_rows.append({"design": lab_d, "cutoff": cut, "side": side, "bin": k,
                                            "paper_id": p, "date": dates[p]})

        # ---- within-model split ----
        for cfg, cut in with_cut:
            sample, short = samples[cut]
            have = {e["paper_id"] for e in cfg["entries"]}
            sets = {side: {p for b in sample[side] for p in b} for side in ("before", "after")}
            missing = sum(len(sets[s] - have) for s in sets)
            entries = {s: [e for e in cfg["entries"] if e["paper_id"] in sets[s]] for s in sets}
            complete = not short and not missing
            for m in RQ4_METRICS:
                key = f"rq4b:{lab_d}:{cfg['label']}:{m}"
                fb = by_paper(entries["before"], lambda e: metric_value(e, m))
                fa = by_paper(entries["after"], lambda e: metric_value(e, m))
                b, a = boot.mean_ci(fb, key + ":before"), boot.mean_ci(fa, key + ":after")
                d = boot.diff_ci(fa, fb, key + ":diff")
                split_rows.append({"design": lab_d, "config": cfg["label"], "cutoff": cut, "metric": m,
                                   "complete": complete, "short_bins": "; ".join(short),
                                   "papers_missing_in_config": missing,
                                   "n_papers_before": b["n_papers"], "n_papers_after": a["n_papers"],
                                   **with_ci("before", b), **with_ci("after", a),
                                   **with_ci("after_minus_before", d)})
                # same distance bin on both sides, e.g. bin 0 = the months closest to the
                # cutoff (side least certain), bin K-1 = farthest (side most certain)
                for k in range(K):
                    pb, pa = set(sample["before"][k]), set(sample["after"][k])
                    gb = by_paper([e for e in entries["before"] if e["paper_id"] in pb], lambda e: metric_value(e, m))
                    ga = by_paper([e for e in entries["after"] if e["paper_id"] in pa], lambda e: metric_value(e, m))
                    dk = boot.diff_ci(ga, gb, f"{key}:bin{k}")
                    bin_rows.append({"design": lab_d, "config": cfg["label"], "cutoff": cut, "metric": m,
                                     "bin": k, "months_from_cutoff": f"{k * W // K}-{(k + 1) * W // K}",
                                     "n_papers_before": len(gb), "n_papers_after": len(ga),
                                     "before": mean([x for v in gb.values() for x in v]),
                                     "after": mean([x for v in ga.values() for x in v]),
                                     **with_ci("after_minus_before", dk)})

        # ---- difference-in-differences ----
        # window = papers between the two cutoffs, reference = the W months before the early
        # cutoff; both drawn to the same size. Pairs whose cutoffs are closer than
        # did_min_gap_months are skipped (closer than the uncertainty of the cutoff dates).
        for ce, te in with_cut:
            for cl, tl in with_cut:
                if not te < tl or month_index(tl) - month_index(te) < did_min_gap_months:
                    continue
                if ce["config"]._replace(model=None) != cl["config"]._replace(model=None):
                    continue
                for m in RQ4_METRICS:
                    pe, pl = paper_means(ce["entries"], m), paper_means(cl["entries"], m)
                    common = [p for p in set(pe) & set(pl) if p in dates]
                    win = [p for p in common if te <= dates[p] < tl]
                    ref = [p for p in common if month_index(te) - W <= month_index(dates[p]) < month_index(te)]
                    n = min(len(win), len(ref), K * N)
                    win = seeded_draw(win, n, seed, f"rq4b:did:{lab_d}:{te}:{tl}:window")
                    ref = seeded_draw(ref, n, seed, f"rq4b:did:{lab_d}:{te}:{tl}:reference")
                    w = {p: [pl[p] - pe[p]] for p in win}
                    r = {p: [pl[p] - pe[p]] for p in ref}
                    d = boot.diff_ci(w, r, f"rq4b:did:{lab_d}:{ce['label']}:{cl['label']}:{m}")
                    did_rows.append({"design": lab_d, "config_early_cutoff": ce["label"], "cutoff_early": te,
                                     "config_late_cutoff": cl["label"], "cutoff_late": tl, "metric": m,
                                     "n_papers_window": len(w), "n_papers_reference": len(r),
                                     "complete": n == K * N,
                                     "gap_late_minus_early_window": mean([v[0] for v in w.values()]),
                                     "gap_late_minus_early_reference": mean([v[0] for v in r.values()]),
                                     **with_ci("did", d)})
    return split_rows, bin_rows, did_rows, sample_rows


def rq4(configs, boot, dates, cutoffs):
    split_rows, did_rows, status = [], [], []
    with_cut = []
    for cfg in configs:
        cut = cutoff_for(cfg["config"].model, cutoffs)
        undated = len({e["paper_id"] for e in cfg["entries"] if e["paper_id"] not in dates})
        status.append({"config": cfg["label"], "cutoff": cut, "papers_without_date": undated})
        if not cut:
            continue
        with_cut.append((cfg, cut))
        before = [e for e in cfg["entries"] if e["paper_id"] in dates and dates[e["paper_id"]] < cut]
        after = [e for e in cfg["entries"] if e["paper_id"] in dates and dates[e["paper_id"]] >= cut]
        for m in RQ4_METRICS:
            key = f"rq4:{cfg['label']}:{m}"
            b = boot.mean_ci(by_paper(before, lambda e: metric_value(e, m)), key + ":before")
            a = boot.mean_ci(by_paper(after, lambda e: metric_value(e, m)), key + ":after")
            d = boot.diff_ci(by_paper(after, lambda e: metric_value(e, m)),
                             by_paper(before, lambda e: metric_value(e, m)), key + ":diff")
            split_rows.append({"config": cfg["label"], "cutoff": cut, "metric": m,
                               "n_papers_before": b["n_papers"], "n_papers_after": a["n_papers"],
                               **with_ci("before", b), **with_ci("after", a),
                               **with_ci("after_minus_before", d)})

    # difference-in-differences for pairs with different cutoffs:
    # window W = [t_early, t_late): after the early model's cutoff, before the late one's;
    # reference R = papers before both cutoffs.
    # DiD = [M_late(W) - M_early(W)] - [M_late(R) - M_early(R)]; > 0 suggests that the
    # model which may have seen the window papers profits from that (memorisation).
    for i in range(len(with_cut)):
        for j in range(len(with_cut)):
            (ce, te), (cl, tl) = with_cut[i], with_cut[j]
            if not te < tl:
                continue
            a, b = ce["config"], cl["config"]
            # only the model may differ: same system, KG setting, turn budget, run tag
            # AND the same experimental factors (temperature, context window, search limit)
            if a._replace(model=None) != b._replace(model=None):
                continue
            for m in RQ4_METRICS:
                pe, pl = paper_means(ce["entries"], m), paper_means(cl["entries"], m)
                common = [p for p in set(pe) & set(pl) if p in dates]
                w = {p: [pl[p] - pe[p]] for p in common if te <= dates[p] < tl}
                r = {p: [pl[p] - pe[p]] for p in common if dates[p] < te}
                d = boot.diff_ci(w, r, f"rq4:did:{ce['label']}:{cl['label']}:{m}")
                did_rows.append({"config_early_cutoff": ce["label"], "cutoff_early": te,
                                 "config_late_cutoff": cl["label"], "cutoff_late": tl, "metric": m,
                                 "n_papers_window": len(w), "n_papers_reference": len(r),
                                 "gap_late_minus_early_window": mean([v[0] for v in w.values()]),
                                 "gap_late_minus_early_reference": mean([v[0] for v in r.values()]),
                                 **with_ci("did", d)})
    return status, split_rows, did_rows


# ============================================================
# RQ5: COST NEXT TO THE MAIN METRICS
# ============================================================

def load_prediction_records(predictions_dirs, source_file):
    """Looks for the retrieval file (step 01) in every prediction folder (baselines: v4, DatasetChat: v4_kg)."""
    if isinstance(predictions_dirs, str):
        predictions_dirs = [predictions_dirs]
    for d in predictions_dirs:
        path = os.path.join(d, source_file or "")
        if source_file and os.path.exists(path):
            return {r.get("id"): r for r in read_jsonl(path) if r.get("id")}, True
    return {}, False


def rq5(configs, boot, predictions_dir):
    rows = []
    for cfg in configs:
        lab = cfg["label"]
        papers = {e["paper_id"] for e in cfg["entries"]}
        cost = defaultdict(lambda: defaultdict(list))  # field -> paper -> values
        found_files = 0
        for sc in cfg["scorecards"]:
            recs, exists = load_prediction_records(predictions_dir, sc.get("source_file"))
            found_files += exists
            for pid in papers:
                r = recs.get(pid)
                if r is None:
                    continue
                for fld in COST_FIELDS:
                    v = fnum(r.get(fld))
                    if v is None and fld == "n_llm_calls" and r.get("finish_reasons") is not None:
                        # v2+ baseline files: one finish_reason per LLM call (incl. closing call)
                        v = float(len(r["finish_reasons"]))
                    if v is not None:
                        cost[fld][pid].append(v)
                cost["error"][pid].append(1.0 if r.get("error") else 0.0)
                cost["output_truncated"][pid].append(1.0 if r.get("output_truncated") else 0.0)
                status = r.get("status")
                if status is None and r.get("budget_exhausted") is not None:  # legacy files
                    status = "budget_exhausted" if r.get("budget_exhausted") else "ok"
                if status is not None:
                    for s in STATUS_VALUES:
                        cost[f"status_{s}"][pid].append(1.0 if status == s else 0.0)
        row = {"config": lab, "prediction_files_found": f"{found_files}/{len(cfg['scorecards'])}"}
        for fld in COST_FIELDS + ["error", "output_truncated"] + [f"status_{s}" for s in STATUS_VALUES]:
            row.update(with_ci(f"mean_{fld}", boot.mean_ci(cost[fld], f"rq5:cost:{lab}:{fld}")))
        for m in RQ5_METRICS:
            fn = (lambda e, m=m: fnum(e.get(m))) if m == "n_datasets" else (lambda e, m=m: value_for_compare(e, m))
            row.update(with_ci(m, boot.mean_ci(by_paper(cfg["entries"], fn), f"rq5:metric:{lab}:{m}")))
        rows.append(row)
    return rows


# ============================================================
# OUTPUT
# ============================================================

def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (round(r[k], 6) if isinstance(r[k], float) else r[k]))
                        for k in keys})


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def r(row, prefix, kind="num"):
    return ci_text({"estimate": row.get(prefix), "ci_low": row.get(f"{prefix}_ci_low"),
                    "ci_high": row.get(f"{prefix}_ci_high")}, kind)



# ============================================================
# SEPARATE VIEWS: baselines only / DatasetChat (+ its baseline partners)
# ============================================================
# All statistics are computed ONCE over all configurations (feasible profiles and the
# RQ3 pools depend on every configuration); the views only select rows for output.

RES_TABLES = ("rq1", "rq1_by_n_gold_datasets", "rq2", "rq2_value_recall", "rq3_overall",
              "rq3_alternatives", "rq3_fit", "rq4_status", "rq4_split", "rq4_did",
              "rq4_balanced_split", "rq4_balanced_bins", "rq4_balanced_did", "rq5")


def view_labels(configs):
    """-> {"baselines": labels, "datasetchat": labels}. The DatasetChat view contains every
    DatasetChat configuration plus the baseline of the same model with the same sampling and
    context window and 10 results per search (the partner it is compared with in step 07)."""
    base = {c["label"] for c in configs if c["config"].system == "baseline"}
    kg = [c for c in configs if c["config"].system == "kg"]
    partners = set()
    for k in kg:
        kc = k["config"]
        for c in configs:
            cc = c["config"]
            if (cc.system == "baseline" and cc.model == kc.model and cc.temperature == kc.temperature
                    and cc.ctx == kc.ctx and cc.search_limit in ("10", None)):
                partners.add(c["label"])
    return {"baselines": base, "datasetchat": {k["label"] for k in kg} | partners}


def filter_res(res, labels):
    out = dict(res)
    for name in RES_TABLES:
        rows = res.get(name) or []
        out[name] = [r for r in rows
                     if r.get("config") in labels
                     or (r.get("config_early_cutoff") in labels and r.get("config_late_cutoff") in labels)]
    return out

def summary_markdown(res, meta):
    parts = [f"# Analyses per research question\n\n{meta}\n"]
    parts.append("## RQ1 Single vs. combined datasets\n\n" + md_table(
        ["config", "groups", "pooled satisfied", "single sufficient", "only combination",
         "min cover (only comb.)", "feasible groups", "single sufficient (feasible)"],
        [[x["config"], x["n_groups"], r(x, "pooled_satisfied", "pct"), r(x, "single_sufficient", "pct"),
          r(x, "only_combination", "pct"), r(x, "min_cover_size_only_combination"),
          x.get("n_feasible_groups", "n/a"), r(x, "single_sufficient_feasible", "pct")] for x in res["rq1"]]))
    if res["rq1_by_n_gold_datasets"]:
        parts.append("\n### by number of paper datasets in the gold group\n\n" + md_table(
            ["config", "n gold datasets", "groups", "pooled", "single", "only comb."],
            [[x["config"], x["n_gold_datasets"], x["n_groups"], r(x, "pooled_satisfied", "pct"),
              r(x, "single_sufficient", "pct"), r(x, "only_combination", "pct")]
             for x in res["rq1_by_n_gold_datasets"]]))
    parts.append("\n## RQ2 Requirement difficulty\n\n" + md_table(
        ["config", "category", "groups", "pooled coverage", "full hit", "best single", "bottleneck"],
        [[x["config"], x["category"], x["n_groups_with_requirement"], r(x, "pooled_coverage", "pct"),
          r(x, "full_hit_rate", "pct"), r(x, "best_single_coverage", "pct"), r(x, "bottleneck_share", "pct")]
         for x in res["rq2"]]))
    if res["rq3_overall"]:
        parts.append(f"\n## RQ3 Popularity (p = log10(1 + {meta_pop(res)}))\n\n" + md_table(
            ["config", "datasets w/ popularity", "median p", "mean p", "Spearman p~coverage"],
            [[x["config"], x["n_with_popularity"], fmt(x["median_p"]), r(x, "mean_p"),
              fmt(x["spearman_p_vs_macro_coverage"])] for x in res["rq3_overall"]]))
        parts.append("\n### (b) chosen vs. not-chosen suitable alternatives (AUC > 0.5: chosen are more popular)\n\n"
                     + md_table(["config", "pool", "groups", "AUC", "delta p"],
                                [[x["config"], x["pool"], x["n_groups"], r(x, "auc_chosen_more_popular"),
                                  r(x, "delta_p_chosen_minus_not")] for x in res["rq3_alternatives"]]))
        parts.append("\n### (c) popularity vs. fit (AUC > 0.5: task-wrong datasets are more popular)\n\n"
                     + md_table(["config", "groups", "AUC", "delta p"],
                                [[x["config"], x["n_groups_with_both"], r(x, "auc_wrong_more_popular"),
                                  r(x, "delta_p_wrong_minus_match")] for x in res["rq3_fit"]]))
    parts.append("\n## RQ4 Knowledge cutoff\n\n" + md_table(
        ["config", "cutoff", "papers without date"],
        [[x["config"], x["cutoff"] or "not set", x["papers_without_date"]] for x in res["rq4_status"]]))
    if res["rq4_split"]:
        parts.append("\n" + md_table(
            ["config", "metric", "papers before/after", "before", "after", "after - before"],
            [[x["config"], x["metric"], f"{x['n_papers_before']}/{x['n_papers_after']}", r(x, "before"),
              r(x, "after"), r(x, "after_minus_before")] for x in res["rq4_split"]]))
    if res["rq4_did"]:
        parts.append("\n### difference-in-differences\n\n" + md_table(
            ["early-cutoff config", "late-cutoff config", "metric", "papers window/ref", "DiD"],
            [[x["config_early_cutoff"], x["config_late_cutoff"], x["metric"],
              f"{x['n_papers_window']}/{x['n_papers_reference']}", r(x, "did")] for x in res["rq4_did"]]))
    for design in res.get("rq4_designs", []):
        lab = design["label"]
        rows = [x for x in res["rq4_balanced_split"] if x["design"] == lab]
        parts.append(f"\n### balanced symmetric window {lab}: {design['W']} months per side, "
                     f"{design['K']} distance bin(s), {design['N']} papers per bin "
                     f"(incomplete = a bin had fewer papers or papers lack a prediction)\n\n" + md_table(
            ["config", "metric", "papers before/after", "before", "after", "after - before", "complete"],
            [[x["config"], x["metric"], f"{x['n_papers_before']}/{x['n_papers_after']}", r(x, "before"),
              r(x, "after"), r(x, "after_minus_before"), "yes" if x["complete"] else f"NO ({x['short_bins'] or 'missing predictions'})"]
             for x in rows]))
        bins = [x for x in res["rq4_balanced_bins"] if x["design"] == lab and x["metric"] == RQ4_METRICS[0]]
        if design["K"] > 1 and bins:
            parts.append(f"\n#### {lab}: after - before per distance bin ({RQ4_METRICS[0]}; "
                         f"bin 0 = closest to the cutoff)\n\n" + md_table(
                ["config", "months from cutoff", "papers before/after", "after - before"],
                [[x["config"], x["months_from_cutoff"], f"{x['n_papers_before']}/{x['n_papers_after']}",
                  r(x, "after_minus_before")] for x in bins]))
        dids = [x for x in res["rq4_balanced_did"] if x["design"] == lab]
        if dids:
            parts.append(f"\n#### {lab}: difference-in-differences (reference = {design['W']} months before "
                         f"the early cutoff, window and reference drawn to equal size)\n\n" + md_table(
                ["early-cutoff config", "late-cutoff config", "metric", "papers window/ref", "DiD"],
                [[x["config_early_cutoff"], x["config_late_cutoff"], x["metric"],
                  f"{x['n_papers_window']}/{x['n_papers_reference']}", r(x, "did")] for x in dids]))
    parts.append("\n## RQ5 Cost and main per-dataset metrics\n\n" + md_table(
        ["config", "LLM calls", "tool calls", "tokens", "datasets/group", "single sufficient",
         "sufficient rate (lenient)", "sufficient rate (strict)", "unresolved IDs"],
        [[x["config"], r(x, "mean_n_llm_calls"), r(x, "mean_n_tool_calls"), r(x, "mean_total_tokens"),
          r(x, "n_datasets"), r(x, "has_fully_sufficient_dataset", "pct"), r(x, "sufficient_rate", "pct"),
          r(x, "sufficient_rate_strict", "pct"), r(x, "unresolved_rate", "pct")]
         for x in res["rq5"]]))
    parts.append("\n### run outcomes (share of queries)\n\n" + md_table(
        ["config", "ok", "turn cap reached", "context overflow", "error", "masked tool results",
         "tool loop"],
        [[x["config"], r(x, "mean_status_ok", "pct"), r(x, "mean_status_budget_exhausted", "pct"),
          r(x, "mean_status_context_overflow", "pct"), r(x, "mean_status_error", "pct"),
          r(x, "mean_n_masked_observations"), r(x, "mean_status_tool_loop", "pct")] for x in res["rq5"]]))
    return "\n".join(parts) + "\n"


def meta_pop(res):
    return res.get("popularity_field", "downloads_all_time")


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Analyses per research question (RQ1-RQ5).")
    ap.add_argument("--scorecard-dir", default=SCORECARD_DIR)
    ap.add_argument("--scorecards", nargs="+")
    ap.add_argument("--characterisations-file", default=CHARACTERISATIONS_FILE)
    ap.add_argument("--predictions-dir", nargs="+", default=[RESULTS_DIR, RESULTS_DIR + "_kg"],
                    help="folders with the retrieval files (step 01) (default: <RESULTS_DIR> and <RESULTS_DIR>_kg)")
    ap.add_argument("--paper-dates", default=PAPER_DATES_FILE)
    ap.add_argument("--fetch-paper-dates", action="store_true")
    ap.add_argument("--model-cutoffs", default=MODEL_CUTOFFS_FILE)
    # downloads_all_time = cumulative downloads (stable, comparable across datasets of different
    # age); "downloads" = last 30 days only (what the Hub shows, volatile)
    ap.add_argument("--popularity-field", default="downloads_all_time", choices=POPULARITY_FIELDS)
    ap.add_argument("--tables-dir", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--main-only", action="store_true",
                    help="only the main configuration (greedy, 32k, 10 results per search; "
                         "DatasetChat greedy, 32k) -> tables for RQ1-RQ4 in the thesis")
    ap.add_argument("--baselines-only", action="store_true",
                    help="load only baseline scorecards, so that the feasible profiles and the RQ3 "
                         "pools of suitable alternatives come from the baselines alone")
    ap.add_argument("--rq4-design", action="append", default=[], metavar="W:K:N",
                    help="balanced symmetric RQ4 design: W months per side, K distance bins, N papers "
                         "per bin; repeatable, e.g. --rq4-design 6:2:25 --rq4-design 12:4:13")
    ap.add_argument("--did-min-gap-months", type=int, default=4,
                    help="balanced DiD: skip model pairs whose cutoffs are closer than this")
    args = ap.parse_args()
    designs = [parse_rq4_design(t) for t in args.rq4_design]

    tag =os.path.basename(os.path.normpath(args.scorecard_dir))
    suffix = (("" if tag == "scorecards" else f"_{tag}") + ("_main" if args.main_only else "")
              + ("_baselines" if args.baselines_only else ""))
    tables_dir = args.tables_dir or DEFAULT_TABLES_DIR + suffix
    output = args.output or DEFAULT_OUTPUT.replace(".json", f"{suffix}.json")

    configs = load_configurations(args.scorecard_dir, args.scorecards, main_only=args.main_only,
                                  baselines_only=args.baselines_only)
    boot = Bootstrap(args.n_boot, args.seed)
    paper_ids = {e["paper_id"] for c in configs for e in c["entries"]}

    pop, n_pop_missing = load_popularity(args.characterisations_file, args.popularity_field)
    dates = load_paper_dates(args.paper_dates)
    if args.fetch_paper_dates:
        dates = fetch_paper_dates(paper_ids, dates, args.paper_dates)
    cutoffs = load_cutoffs(args.model_cutoffs)

    print(f"configurations: {len(configs)} | papers: {len(paper_ids)} | "
          f"datasets with popularity: {len(pop)} (missing: {n_pop_missing}) | "
          f"papers with date: {len(paper_ids & set(dates))}/{len(paper_ids)} | cutoffs: {cutoffs or 'none'}")
    if not pop:
        print("WARNING: no popularity data -> RQ3 skipped. Run step 02 with --snapshot-hub-metadata.")
    if not cutoffs:
        print(f"WARNING: no model cutoffs ({args.model_cutoffs}) -> RQ4 skipped.")

    res = {"popularity_field": args.popularity_field, "n_boot": args.n_boot, "seed": args.seed,
           "scorecard_dir": args.scorecard_dir}
    res["rq1"], res["rq1_by_n_gold_datasets"] = rq1(configs, boot)
    res["rq2"], res["rq2_value_recall"] = rq2(configs, boot)
    if pop:
        res["rq3_overall"], res["rq3_alternatives"], res["rq3_fit"], dist = rq3(configs, boot, pop)
    else:
        res["rq3_overall"], res["rq3_alternatives"], res["rq3_fit"], dist = [], [], [], []
    res["rq4_status"], res["rq4_split"], res["rq4_did"] = rq4(configs, boot, dates, cutoffs)
    res["rq4_designs"] = designs if cutoffs else []
    if designs and cutoffs:
        if not args.main_only:
            print("NOTE: balanced RQ4 designs without --main-only -> configurations that were not run "
                  "on the added papers are reported as incomplete.")
        (res["rq4_balanced_split"], res["rq4_balanced_bins"], res["rq4_balanced_did"],
         rq4_samples) = rq4_balanced(configs, boot, dates, cutoffs, designs, args.seed, args.did_min_gap_months)
    else:
        res["rq4_balanced_split"], res["rq4_balanced_bins"], res["rq4_balanced_did"], rq4_samples = [], [], [], []
    res["rq5"] = rq5(configs, boot, args.predictions_dir)

    os.makedirs(tables_dir, exist_ok=True)
    for name in ("rq1", "rq1_by_n_gold_datasets", "rq2", "rq2_value_recall", "rq3_overall",
                 "rq3_alternatives", "rq3_fit", "rq4_status", "rq4_split", "rq4_did",
                 "rq4_balanced_split", "rq4_balanced_bins", "rq4_balanced_did", "rq5"):
        write_csv(res[name], os.path.join(tables_dir, f"rq_{name}.csv"))
    # which papers were drawn per design / cutoff / side / bin (reproducibility, appendix)
    write_csv(rq4_samples, os.path.join(tables_dir, "rq_rq4_balanced_samples.csv"))
    write_csv(dist, os.path.join(tables_dir, "rq_rq3_popularity_per_dataset.csv"))
    meta = (f"scorecards: `{args.scorecard_dir}` | bootstrap: {args.n_boot} draws over papers, seed {args.seed} "
            f"| 95% CI in brackets")
    md = summary_markdown(res, meta)
    with open(os.path.join(tables_dir, "rq_summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    # separate views (same numbers, fewer rows): baselines only / DatasetChat + baseline partners
    for view, labels in view_labels(configs).items():
        if not labels or (view == "datasetchat" and not any(c["config"].system == "kg" for c in configs)):
            continue
        vres = filter_res(res, labels)
        vdir = os.path.join(tables_dir, view)
        os.makedirs(vdir, exist_ok=True)
        for name in RES_TABLES:
            write_csv(vres[name], os.path.join(vdir, f"rq_{name}.csv"))
        with open(os.path.join(vdir, "rq_summary.md"), "w", encoding="utf-8") as f:
            f.write(summary_markdown(vres, meta + f" | view: {view} ({len(labels)} configurations; "
                                                  "feasible profiles and RQ3 pools from all configurations)"))
        print(f"View '{view}': {len(labels)} configurations -> {vdir}/")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(md)
    print(f"Tables: {tables_dir}/  |  JSON: {output}")


if __name__ == "__main__":
    main()
