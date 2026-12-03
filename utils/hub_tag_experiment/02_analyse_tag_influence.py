"""
Utility: analysis of the preliminary experiment on Hub task tags in the annotation prompt
(appendix "Hub Task Tags in the Annotation Prompt").

Question: does the annotation model choose the task tags that the Hugging Face Hub lists
for a dataset (task_ids / task_categories) more often when these tags are part of the
prompt?

The annotation runs of the four conditions (01_run_annotations.py) are read from
<experiments_dir>/ (all run_*.jsonl or test_run_*.jsonl files of a folder, five runs per
condition):
  no_tags_no_abstract     no Hub tags | no abstract
  no_tags_with_abstract   no Hub tags | abstract
  tags_no_abstract        Hub tags    | no abstract
  tags_with_abstract      Hub tags    | abstract

Metrics
  A) Hub-tag overlap rate: share of the chosen tags that are also a Hub task tag of the
     dataset (higher with tags in the prompt = the model adopts them)
  B) Tag diversity (Shannon entropy) of the chosen tags (lower = bias towards few tags)
  C) Vocabulary shift: tags chosen only with / only without Hub tags, and the tags whose
     frequency rises most when the Hub tags are shown
  D) Matched pairs: per paper present in both conditions, the difference in overlap
     (controls for the content of the paper)
  E) Exact task_id hit rate: share of chosen tags that are exact Hub task_ids (the more
     specific tags, as opposed to the broad task_categories)

Usage
  python utils/hub_tag_experiment/02_analyse_tag_influence.py
  python utils/hub_tag_experiment/02_analyse_tag_influence.py --plot        # also writes figures to hub_tag_influence_plots/
  python utils/hub_tag_experiment/02_analyse_tag_influence.py --verbose     # paper-level details
Output: hub_tag_influence_results.json (all metrics)
"""

import argparse
import json
import math
import collections
from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

# one folder per condition below --experiments_dir (written by 01_run_annotations.py)
EXPERIMENT_DIRS = {
    "no_tags_no_abstract":   "no_tags_no_abstract",
    "no_tags_with_abstract": "no_tags_with_abstract",
    "tags_no_abstract":      "tags_no_abstract",
    "tags_with_abstract":    "tags_with_abstract",
}


# --------------------------------------------------
# LOADING
# --------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_condition(base_dir: Path, condition_dir: str) -> list[dict]:
    """Loads all run_*.jsonl files of one experiment folder."""
    cond_path = base_dir / condition_dir
    if not cond_path.exists():
        print(f"  ⚠️  Folder not found: {cond_path}")
        return []
    run_files = sorted(cond_path.glob("run_*.jsonl"))
    if not run_files:
        # also accept test_run_*.jsonl
        run_files = sorted(cond_path.glob("test_run_*.jsonl"))
    if not run_files:
        print(f"  ⚠️  No run_*.jsonl in {cond_path}")
        return []
    all_records = []
    for f in run_files:
        all_records.extend(load_jsonl(f))
    print(f"  ✓ {condition_dir}: {len(run_files)} run(s), {len(all_records)} paper annotations")
    return all_records


# --------------------------------------------------
# HUB TAGS
# --------------------------------------------------

def extract_hf_tags_for_paper(record: dict) -> set[str]:
    """task_ids and task_categories of all datasets of the paper, i.e. the tags the model
    would have seen in the prompt in the conditions with Hub tags."""
    hf_tags = set()
    for ds_name, meta in record.get("dataset_metadata", {}).items():
        # task_ids as they are (e.g. "named-entity-recognition")
        for tag in meta.get("task_ids", []):
            hf_tags.add(tag.strip().lower())
        # task_categories as they are, without mapping
        for cat in meta.get("task_categories", []):
            hf_tags.add(cat.strip().lower())
    return hf_tags


def get_chosen_subtasks(record: dict) -> list[str]:
    return record.get("llm_annotation", {}).get("subtask", [])


# --------------------------------------------------
# METRIC A: HUB-TAG OVERLAP RATE
# --------------------------------------------------

def compute_hf_overlap_rate(records: list[dict]) -> dict:
    """
    Per paper: share of the chosen tags that are Hub tags of the paper's datasets.
    Returns mean, standard deviation and the paper-level values.
    """
    per_paper = []
    for rec in records:
        hf_tags = extract_hf_tags_for_paper(rec)
        chosen = get_chosen_subtasks(rec)
        if not chosen:
            continue
        if not hf_tags:
            # the paper's datasets have no Hub tags -> overlap is necessarily 0, but the
            # paper is kept (the model cannot be biased towards tags it never saw)
            per_paper.append({"paper_id": rec.get("id"), "overlap_rate": 0.0,
                              "n_chosen": len(chosen), "n_hf_tags": 0,
                              "hf_tags": set(), "chosen": chosen, "overlap_tags": set()})
            continue
        overlap = set(chosen) & hf_tags
        rate = len(overlap) / len(chosen)
        per_paper.append({
            "paper_id":     rec.get("id"),
            "overlap_rate": rate,
            "n_chosen":     len(chosen),
            "n_hf_tags":    len(hf_tags),
            "hf_tags":      hf_tags,
            "chosen":       chosen,
            "overlap_tags": overlap,
        })

    rates = [p["overlap_rate"] for p in per_paper]
    mean = sum(rates) / len(rates) if rates else 0.0
    var = sum((r - mean) ** 2 for r in rates) / len(rates) if rates else 0.0
    std = math.sqrt(var)
    return {"mean": mean, "std": std, "per_paper": per_paper, "n": len(per_paper)}


# --------------------------------------------------
# METRIC B: SHANNON ENTROPY
# --------------------------------------------------

def compute_entropy(records: list[dict]) -> dict:
    """
    Shannon entropy of the distribution of chosen tags over all papers,
    H = -sum p(t) log2 p(t). Higher entropy = more diverse tags.
    """
    counter = collections.Counter()
    for rec in records:
        for tag in get_chosen_subtasks(rec):
            counter[tag] += 1

    total = sum(counter.values())
    if total == 0:
        return {"entropy": 0.0, "n_unique": 0, "total": 0, "distribution": {}}

    entropy = 0.0
    for count in counter.values():
        p = count / total
        entropy -= p * math.log2(p)

    return {
        "entropy":      entropy,
        "n_unique":     len(counter),
        "total":        total,
        "distribution": dict(counter.most_common()),
    }


# --------------------------------------------------
# METRIC C: VOCABULARY SHIFT
# --------------------------------------------------

def compute_vocabulary_shift(
    no_tag_records: list[dict],
    with_tag_records: list[dict],
    top_n: int = 20,
) -> dict:
    """Compares the tag vocabularies of the conditions without and with Hub tags."""
    def tag_set_and_freqs(records):
        counter = collections.Counter()
        for rec in records:
            for tag in get_chosen_subtasks(rec):
                counter[tag] += 1
        return set(counter.keys()), counter

    no_tag_vocab, no_tag_freq = tag_set_and_freqs(no_tag_records)
    with_tag_vocab, with_tag_freq = tag_set_and_freqs(with_tag_records)

    only_in_no_tag = no_tag_vocab - with_tag_vocab
    only_in_with_tag = with_tag_vocab - no_tag_vocab
    in_both = no_tag_vocab & with_tag_vocab

    # change of the relative frequency of tags that occur in both conditions
    n_no = max(sum(no_tag_freq.values()), 1)
    n_with = max(sum(with_tag_freq.values()), 1)

    freq_shifts = {}
    for tag in in_both:
        p_no = no_tag_freq[tag] / n_no
        p_with = with_tag_freq[tag] / n_with
        freq_shifts[tag] = {
            "freq_no_tag":   round(p_no, 4),
            "freq_with_tag": round(p_with, 4),
            "delta":         round(p_with - p_no, 4),
        }

    top_gained = sorted(freq_shifts.items(), key=lambda x: -x[1]["delta"])[:top_n]
    top_lost = sorted(freq_shifts.items(), key=lambda x: x[1]["delta"])[:top_n]

    return {
        "only_in_no_tag_condition":   sorted(only_in_no_tag),
        "only_in_with_tag_condition": sorted(only_in_with_tag),
        "top_tags_gained_with_hf":    top_gained,
        "top_tags_lost_with_hf":      top_lost,
        "vocab_size_no_tag":          len(no_tag_vocab),
        "vocab_size_with_tag":        len(with_tag_vocab),
    }


# --------------------------------------------------
# METRIC D: MATCHED PAIRS (per paper)
# --------------------------------------------------

def compute_matched_pairs(
    no_tag_records: list[dict],
    with_tag_records: list[dict],
) -> dict:
    """
    For the papers present in BOTH conditions: compares the Hub-tag overlap per paper
    (same papers, different prompt condition).
    """
    def index_by_id(records):
        idx = {}
        for rec in records:
            pid = rec.get("id")
            if pid:
                if pid not in idx:
                    idx[pid] = []
                idx[pid].append(rec)
        return idx

    no_tag_idx = index_by_id(no_tag_records)
    with_tag_idx = index_by_id(with_tag_records)

    common_ids = set(no_tag_idx.keys()) & set(with_tag_idx.keys())
    if not common_ids:
        return {"n_matched": 0, "mean_delta": 0.0, "per_paper": []}

    pairs = []
    for pid in sorted(common_ids):
        # several runs -> mean of the overlap rates
        def mean_overlap(recs):
            rates = []
            for rec in recs:
                hf_tags = extract_hf_tags_for_paper(rec)
                chosen = get_chosen_subtasks(rec)
                if not chosen or not hf_tags:
                    continue
                overlap = set(chosen) & hf_tags
                rates.append(len(overlap) / len(chosen))
            return sum(rates) / len(rates) if rates else 0.0

        overlap_no = mean_overlap(no_tag_idx[pid])
        overlap_with = mean_overlap(with_tag_idx[pid])

        pairs.append({
            "paper_id":         pid,
            "overlap_no_tag":   round(overlap_no, 4),
            "overlap_with_tag": round(overlap_with, 4),
            "delta":            round(overlap_with - overlap_no, 4),
        })

    deltas = [p["delta"] for p in pairs]
    mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
    n_positive = sum(1 for d in deltas if d > 0)
    n_negative = sum(1 for d in deltas if d < 0)
    n_zero = sum(1 for d in deltas if d == 0)

    return {
        "n_matched":  len(pairs),
        "mean_delta": round(mean_delta, 4),
        "n_positive": n_positive,   # Hub tags increase the overlap
        "n_negative": n_negative,   # Hub tags decrease the overlap
        "n_zero":     n_zero,
        "per_paper":  sorted(pairs, key=lambda x: -x["delta"]),
    }


# --------------------------------------------------
# METRIC E: EXACT TASK_ID HIT RATE
# --------------------------------------------------

def compute_hf_tag_purity(records: list[dict]) -> dict:
    """
    Share of the chosen tags that are exact Hub task_ids of the paper's datasets.
    task_ids are the more specific tags (e.g. "named-entity-recognition"), as opposed to
    task_categories ("token-classification"); this measures whether the model prefers
    the fine-grained Hub tags.
    """
    exact_task_id_hits = 0
    total_chosen = 0

    for rec in records:
        task_ids = set()
        for ds_name, meta in rec.get("dataset_metadata", {}).items():
            for tid in meta.get("task_ids", []):
                task_ids.add(tid.strip().lower())
        chosen = get_chosen_subtasks(rec)
        for tag in chosen:
            total_chosen += 1
            if tag in task_ids:
                exact_task_id_hits += 1

    rate = exact_task_id_hits / total_chosen if total_chosen else 0.0
    return {
        "exact_task_id_hit_rate": round(rate, 4),
        "total_chosen":           total_chosen,
        "exact_task_id_hits":     exact_task_id_hits,
    }


# --------------------------------------------------
# REPORTING
# --------------------------------------------------

def print_header(title: str) -> None:
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


def print_overlap_table(conditions: dict, results: dict) -> None:
    print_header("METRIC A: HUB-TAG OVERLAP RATE")
    print("  (share of chosen tags that are also a Hub tag of the dataset)")
    print()
    print(f"  {'Condition':<45} {'Mean':>8} {'Std':>8} {'N':>6}")
    print(f"  {'─' * 45} {'─' * 8} {'─' * 8} {'─' * 6}")
    for cond_key in conditions:
        r = results[cond_key]["overlap"]
        marker = "◀ Hub tags" if "tags" in cond_key and not cond_key.startswith("no_tags") else ""
        print(f"  {cond_key:<45} {r['mean']:>8.3f} {r['std']:>8.3f} {r['n']:>6}  {marker}")

    print()
    print("  Interpretation:")
    print("  -> higher mean with Hub tags = the model adopts the Hub tags")
    print("  -> same mean = the Hub tags in the prompt have no effect")


def print_entropy_table(conditions: dict, results: dict) -> None:
    print_header("METRIC B: TAG DIVERSITY (Shannon entropy)")
    print("  (higher = more diverse tags; low = bias towards few tags)")
    print()
    print(f"  {'Condition':<45} {'Entropy':>10} {'Unique':>8} {'Total':>8}")
    print(f"  {'─' * 45} {'─' * 10} {'─' * 8} {'─' * 8}")
    for cond_key in conditions:
        e = results[cond_key]["entropy"]
        marker = "◀ Hub tags" if "tags" in cond_key and not cond_key.startswith("no_tags") else ""
        print(f"  {cond_key:<45} {e['entropy']:>10.3f} {e['n_unique']:>8} {e['total']:>8}  {marker}")


def print_purity_table(conditions: dict, results: dict) -> None:
    print_header("METRIC E: EXACT TASK_ID HIT RATE")
    print("  (share of chosen tags that are exact Hub task_ids)")
    print()
    print(f"  {'Condition':<45} {'Hit rate':>10} {'Hits':>8} {'Total':>8}")
    print(f"  {'─' * 45} {'─' * 10} {'─' * 8} {'─' * 8}")
    for cond_key in conditions:
        p = results[cond_key]["purity"]
        marker = "◀ Hub tags" if "tags" in cond_key and not cond_key.startswith("no_tags") else ""
        print(f"  {cond_key:<45} {p['exact_task_id_hit_rate']:>10.3f} {p['exact_task_id_hits']:>8} "
              f"{p['total_chosen']:>8}  {marker}")


PAIR_COMPARISONS = [
    ("no_tags_no_abstract",   "tags_no_abstract",      "Effect of Hub tags (without abstract)"),
    ("no_tags_with_abstract", "tags_with_abstract",    "Effect of Hub tags (with abstract)"),
    ("no_tags_no_abstract",   "no_tags_with_abstract", "Effect of the abstract (without Hub tags)"),
    ("tags_no_abstract",      "tags_with_abstract",    "Effect of the abstract (with Hub tags)"),
]


def print_matched_pairs(results: dict) -> None:
    print_header("METRIC D: MATCHED PAIRS")
    for baseline_key, treatment_key, label in PAIR_COMPARISONS:
        key = f"{baseline_key}_vs_{treatment_key}"
        if key not in results:
            continue
        mp = results[key]
        print(f"\n  {label}")
        print(f"  Matched papers: {mp['n_matched']}")
        print(f"  Mean delta (treatment - baseline): {mp['mean_delta']:+.4f}")
        print(f"  delta > 0 (treatment higher): {mp['n_positive']}  |  delta < 0: {mp['n_negative']}"
              f"  |  delta = 0: {mp['n_zero']}")


def print_vocabulary_shift(results: dict) -> None:
    print_header("METRIC C: VOCABULARY SHIFT (tags added with Hub tags in the prompt)")

    comparisons = [
        ("no_tags_no_abstract", "tags_no_abstract", "without abstract"),
        ("no_tags_with_abstract", "tags_with_abstract", "with abstract"),
    ]

    for no_tag_key, tag_key, label in comparisons:
        key = f"vocab_{no_tag_key}_vs_{tag_key}"
        if key not in results:
            continue
        vs = results[key]
        print(f"\n  [{label}]")
        print(f"  Vocabulary size  |  without Hub tags: {vs['vocab_size_no_tag']}  "
              f"|  with Hub tags: {vs['vocab_size_with_tag']}")

        if vs["only_in_with_tag_condition"]:
            print(f"  Tags chosen ONLY with Hub tags (+{len(vs['only_in_with_tag_condition'])}):")
            for t in vs["only_in_with_tag_condition"][:15]:
                print(f"    + {t}")

        if vs["only_in_no_tag_condition"]:
            print(f"  Tags chosen ONLY without Hub tags (-{len(vs['only_in_no_tag_condition'])}):")
            for t in vs["only_in_no_tag_condition"][:15]:
                print(f"    - {t}")

        if vs["top_tags_gained_with_hf"]:
            print("  Tags with the largest frequency increase with Hub tags:")
            for tag, info in vs["top_tags_gained_with_hf"][:10]:
                print(f"    ↑ {tag:<45} without: {info['freq_no_tag']:.3f}  with: {info['freq_with_tag']:.3f}"
                      f"  delta={info['delta']:+.3f}")


def print_verbose_paper_details(results: dict, condition: str, top_n: int = 10) -> None:
    """Paper-level details of one condition."""
    if condition not in results:
        return
    papers = results[condition]["overlap"]["per_paper"]
    papers_sorted = sorted(papers, key=lambda x: -x["overlap_rate"])

    print(f"\n  Paper details for: {condition} (top {top_n} overlap)")
    for p in papers_sorted[:top_n]:
        print(f"  [{p['overlap_rate']:.2f}] {p['paper_id']}")
        print(f"       Chosen:   {p['chosen']}")
        print(f"       Hub tags: {sorted(p['hf_tags'])}")
        print(f"       Overlap:  {sorted(p['overlap_tags'])}")


# --------------------------------------------------
# PLOTS
# --------------------------------------------------

def make_plots(conditions: dict, results: dict, output_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.patches import Patch
    except ImportError:
        print("  ⚠️  matplotlib not installed -> no plots")
        return

    output_dir.mkdir(exist_ok=True)
    cond_labels = list(conditions.keys())
    has_hf_tags = [not c.startswith("no_tags") for c in cond_labels]

    # ── plot 1: overlap rate, entropy, vocabulary size ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Influence of Hub task tags in the prompt", fontsize=13, fontweight="bold")

    colors = ["#EF4444" if h else "#3B82F6" for h in has_hf_tags]
    labels_short = [c.replace("_", "\n", 1).replace("with_abstract", "w_abstract") for c in cond_labels]
    legend_elements = [Patch(facecolor="#EF4444", label="with Hub tags"),
                       Patch(facecolor="#3B82F6", label="without Hub tags")]

    ax = axes[0]
    means = [results[c]["overlap"]["mean"] for c in cond_labels]
    stds = [results[c]["overlap"]["std"] for c in cond_labels]
    ax.bar(labels_short, means, yerr=stds, capsize=5, color=colors, alpha=0.8, edgecolor="white")
    ax.set_title("Hub-tag overlap rate\n(share of chosen tags = Hub tags)")
    ax.set_ylabel("Mean overlap rate")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handles=legend_elements, fontsize=8)

    ax2 = axes[1]
    entropies = [results[c]["entropy"]["entropy"] for c in cond_labels]
    ax2.bar(labels_short, entropies, color=colors, alpha=0.8, edgecolor="white")
    ax2.set_title("Shannon entropy\n(diversity of chosen tags)")
    ax2.set_ylabel("Entropy (bits)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(handles=legend_elements, fontsize=8)

    ax3 = axes[2]
    unique_counts = [results[c]["entropy"]["n_unique"] for c in cond_labels]
    ax3.bar(labels_short, unique_counts, color=colors, alpha=0.8, edgecolor="white")
    ax3.set_title("Vocabulary size\n(# unique tags)")
    ax3.set_ylabel("# unique tags")
    ax3.grid(axis="y", alpha=0.3)
    ax3.legend(handles=legend_elements, fontsize=8)

    fig.tight_layout()
    path1 = output_dir / "ablation_overview.png"
    fig.savefig(path1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> plot: {path1}")

    # ── plot 2: matched-pairs deltas ──
    fig2, ax = plt.subplots(figsize=(10, 5))
    fig2.suptitle("Matched pairs: delta Hub-tag overlap (treatment - baseline)", fontsize=12, fontweight="bold")
    bar_labels, bar_values, bar_colors = [], [], []
    for b, t, lbl in PAIR_COMPARISONS:
        key = f"{b}_vs_{t}"
        if key in results:
            mp = results[key]
            bar_labels.append(lbl.replace(" (", "\n("))
            bar_values.append(mp["mean_delta"])
            bar_colors.append("#EF4444" if mp["mean_delta"] > 0 else "#3B82F6")
    if bar_values:
        ax.bar(bar_labels, bar_values, color=bar_colors, alpha=0.8, edgecolor="white")
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylabel("Mean delta overlap rate")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("positive = treatment increases the Hub-tag bias\nnegative = treatment reduces it")
    fig2.tight_layout()
    path2 = output_dir / "ablation_matched_pairs.png"
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  -> plot: {path2}")

    # ── plot 3: tag frequencies, top 20, without vs with Hub tags (no abstract) ──
    key_no, key_yes = "no_tags_no_abstract", "tags_no_abstract"
    if key_no in results and key_yes in results:
        dist_no = results[key_no]["entropy"]["distribution"]
        dist_yes = results[key_yes]["entropy"]["distribution"]
        all_tags = sorted(set(dist_no) | set(dist_yes))
        n_no = max(sum(dist_no.values()), 1)
        n_yes = max(sum(dist_yes.values()), 1)

        # top 20 by combined frequency
        combined = {t: dist_no.get(t, 0) / n_no + dist_yes.get(t, 0) / n_yes for t in all_tags}
        top_tags = sorted(combined, key=lambda t: -combined[t])[:20]
        freq_no = [dist_no.get(t, 0) / n_no for t in top_tags]
        freq_yes = [dist_yes.get(t, 0) / n_yes for t in top_tags]

        fig3, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(top_tags))
        w = 0.4
        ax.bar(x - w / 2, freq_no, w, label="without Hub tags", color="#3B82F6", alpha=0.8)
        ax.bar(x + w / 2, freq_yes, w, label="with Hub tags", color="#EF4444", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(top_tags, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Relative frequency")
        ax.set_title("Top-20 tags: without vs. with Hub tags (no abstract)")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig3.tight_layout()
        path3 = output_dir / "ablation_tag_frequencies.png"
        fig3.savefig(path3, dpi=150, bbox_inches="tight")
        plt.close(fig3)
        print(f"  -> plot: {path3}")


# --------------------------------------------------
# EXPORT
# --------------------------------------------------

def export_json(results: dict, output_path: Path) -> None:
    """Writes all metrics as JSON (sets -> sorted lists)."""
    def serialize(obj):
        if isinstance(obj, set):
            return sorted(obj)
        raise TypeError(f"Not serializable: {type(obj)}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=serialize)
    print(f"\n  -> results written: {output_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Influence of Hub task tags in the annotation prompt")
    parser.add_argument("--experiments_dir", default="hub_tag_runs",
                        help="folder with the four condition folders (default: hub_tag_runs)")
    parser.add_argument("--plot", action="store_true", help="write matplotlib figures to hub_tag_influence_plots/")
    parser.add_argument("--verbose", action="store_true", help="show paper-level details")
    parser.add_argument("--export", default="hub_tag_influence_results.json",
                        help="JSON output path (default: hub_tag_influence_results.json)")
    args = parser.parse_args()

    base_dir = Path(args.experiments_dir)
    print(f"\n{'═' * 60}")
    print("  HUB TAGS IN THE ANNOTATION PROMPT")
    print(f"  Experiments folder: {base_dir.resolve()}")
    print(f"{'═' * 60}")

    print("\nLoading the annotation runs...")
    condition_data = {cond_key: load_condition(base_dir, cond_dir)
                      for cond_key, cond_dir in EXPERIMENT_DIRS.items()}

    missing = [k for k, v in condition_data.items() if not v]
    if missing:
        print(f"\n  ⚠️  No data for: {missing}")
        print("     The analysis continues with the available conditions.")

    available = {k: v for k, v in condition_data.items() if v}
    if len(available) < 2:
        print("\n  ✗ Not enough data for a comparison.")
        return

    print("\nComputing metrics...")
    results = {}
    for cond_key, records in available.items():
        print(f"\n  [{cond_key}] ({len(records)} annotations)")
        results[cond_key] = {
            "overlap": compute_hf_overlap_rate(records),
            "entropy": compute_entropy(records),
            "purity":  compute_hf_tag_purity(records),
        }
        print(f"    Overlap: {results[cond_key]['overlap']['mean']:.3f} ± {results[cond_key]['overlap']['std']:.3f}")
        print(f"    Entropy: {results[cond_key]['entropy']['entropy']:.3f}  |  "
              f"unique tags: {results[cond_key]['entropy']['n_unique']}")
        print(f"    task_id hit rate: {results[cond_key]['purity']['exact_task_id_hit_rate']:.3f}")

    for base_key, treat_key, _ in PAIR_COMPARISONS:
        if base_key in available and treat_key in available:
            results[f"{base_key}_vs_{treat_key}"] = compute_matched_pairs(available[base_key], available[treat_key])

    for base_key, treat_key in [("no_tags_no_abstract", "tags_no_abstract"),
                                ("no_tags_with_abstract", "tags_with_abstract")]:
        if base_key in available and treat_key in available:
            results[f"vocab_{base_key}_vs_{treat_key}"] = compute_vocabulary_shift(available[base_key],
                                                                                   available[treat_key])

    print_overlap_table(available, results)
    print_entropy_table(available, results)
    print_purity_table(available, results)
    print_matched_pairs(results)
    print_vocabulary_shift(results)

    if args.verbose:
        for cond_key in available:
            print_verbose_paper_details(results, cond_key)

    if args.plot:
        print(f"\n{'═' * 60}\n  PLOTS\n{'═' * 60}")
        make_plots(available, results, Path("hub_tag_influence_plots"))

    export_json(results, Path(args.export))

    print(f"\n{'═' * 60}\n  SUMMARY\n{'═' * 60}")
    for no_key, yes_key, ctx in [("no_tags_no_abstract", "tags_no_abstract", "without abstract"),
                                 ("no_tags_with_abstract", "tags_with_abstract", "with abstract")]:
        if no_key in results and yes_key in results:
            delta_overlap = results[yes_key]["overlap"]["mean"] - results[no_key]["overlap"]["mean"]
            delta_entropy = results[yes_key]["entropy"]["entropy"] - results[no_key]["entropy"]["entropy"]
            mp_delta = results.get(f"{no_key}_vs_{yes_key}", {}).get("mean_delta", "N/A")

            print(f"\n  Effect of Hub tags ({ctx}):")
            print(f"    delta overlap rate:  {delta_overlap:+.3f}  "
                  f"({'more Hub-tag bias' if delta_overlap > 0 else 'less Hub-tag bias' if delta_overlap < 0 else 'no effect'})")
            print(f"    delta entropy:       {delta_entropy:+.3f}  "
                  f"({'less diverse' if delta_entropy < 0 else 'more diverse' if delta_entropy > 0 else 'unchanged'})")
            if isinstance(mp_delta, float):
                print(f"    matched-pairs delta: {mp_delta:+.4f}")

    print(f"\n{'═' * 60}\n")


if __name__ == "__main__":
    main()
