"""
Benchmark evaluation: run steps 04-07 for all experiments and write one result folder
per comparison.

Phase 1 (skip with --skip-scoring): 05_merge_predictions.py and 06_build_scorecards.py
for every run folder (v4 = 100-paper subset, v5 = full benchmark of 307 papers), each with
its own requirement profiles (--gold-v4, --gold-v5). Before scoring, the script checks
that the requirement-profile file contains exactly the papers that were run.

Phase 2: 07_compare_configurations.py and 08_analyse_research_questions.py per view, on
the selected scorecards only. Views (--views):

  v4_baselines     all baseline configurations of the hyperparameter grid (v4)
  v4_datasetchat   all DatasetChat configurations of the ablation (v4_kg)
  v5_default       main configuration on the 307 papers: baselines (v5) and DatasetChat
                   S3 (v5_kg), greedy decoding, 32k context, baselines with 10 results
                   per search
  optional:
  v4_head_to_head  DatasetChat vs. baselines with the same model, sampling and context
                   window (only models run in both systems)
  v5_all           every v5/v5_kg scorecard, no filter

Every view folder results/<view>/ contains
  model_comparison.json + comparison_tables/   (step 06: tables, bootstrap intervals,
                                                planned comparisons, lenient vs strict)
  rq_analyses.json      + rq_tables/           (step 07: RQ1-RQ5)
  scorecards_used.txt                          (the scorecards of this view)

Phase 2 changes nothing in v4/ or v5/; phase 1 rewrites <run dir>/merged and
<run dir>/scorecards exactly like running steps 04 and 06 by hand.

Usage (from the repository root), as in the thesis:
  python benchmark_evaluation/run_scoring_and_analyses.py --restrict-gold-to-predicted \\
      --rq4-design 6:2:25 --fetch-paper-dates
  (both experiments are scored against requirement_profiles.jsonl; the 100 papers of
  the subset have the same profiles in v4 and v5)
  python benchmark_evaluation/run_scoring_and_analyses.py --skip-scoring --views v4_head_to_head
"""

import os
import sys
import json
import glob
import argparse
import subprocess

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MERGE = os.path.join(HERE, "05_merge_predictions.py")
SCORE = os.path.join(HERE, "06_build_scorecards.py")
COMPARE = os.path.join(HERE, "07_compare_configurations.py")
ANALYSE = os.path.join(HERE, "08_analyse_research_questions.py")
DEFAULT_GOLD = "requirement_profiles.jsonl"   # requirement profiles (construction step 07)
RESULTS_ROOT = "results"


def run(cmd, run_dir):
    env = dict(os.environ, RUN_DIR=run_dir)
    print(f"\n>> RUN_DIR={run_dir} {' '.join(cmd[:2])} ...", flush=True)
    subprocess.run(cmd, env=env, check=True)


def comparison_module():
    """Config parsing exactly as in 07_compare_configurations.py (same grouping and labels)."""
    os.environ.setdefault("RUN_DIR", "v4")
    import importlib
    sys.path.insert(0, os.path.dirname(os.path.abspath(COMPARE)))
    return importlib.import_module(os.path.splitext(os.path.basename(COMPARE))[0])


def current_scorecards(run_dir, cmp):
    """Scorecards in <run_dir>/scorecards whose retrieval result file (step 01) still exists in
    <run_dir> or <run_dir>_kg -> stale scorecards of deleted/renamed runs are ignored."""
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "scorecards", "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            sc = json.load(f)
        src = sc.get("source_file")
        if not cmp.is_prediction_file(src):
            continue
        if not any(os.path.exists(os.path.join(d, src)) for d in (run_dir, run_dir + "_kg")):
            print(f"   (ignoring stale scorecard {os.path.basename(path)}: {src} not found)")
            continue
        out.append((path, cmp.config_of(sc)))
    return out


EXCLUDE_PREFIXES = ("tool_cache_",)
EXCLUDE_SUFFIXES = (".errors.jsonl", ".summary.jsonl", ".summary.json", ".config.json")


def _ids(path, key_candidates=("id", "paper_id")):
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k in key_candidates:
                if isinstance(rec, dict) and rec.get(k) is not None:
                    ids.add(str(rec[k]))
                    break
    return ids


def restrict_gold(run_dir, gold_file, predicted):
    """Writes a copy of gold_file with only the papers that were actually run in
    run_dir(_kg). The original gold file is never modified."""
    out_dir = os.path.join(RESULTS_ROOT, "_gold")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{run_dir}_gold_restricted_to_predicted.jsonl")
    dropped = []
    with open(gold_file, "r", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = str(rec.get("id", rec.get("paper_id")))
            if pid in predicted:
                fout.write(line if line.endswith("\n") else line + "\n")
            else:
                dropped.append(pid)
    with open(out.replace(".jsonl", "_dropped_ids.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(dropped)) + "\n")
    print(f"   ✂️  restricted gold for {run_dir}: dropped {len(dropped)} never-run papers "
          f"-> {out} (list: *_dropped_ids.txt)")
    return out


def check_gold(run_dir, gold_file, tolerance, restrict=False):
    """06_build_scorecards.py scores EVERY gold paper; a paper missing from a run counts as 0.
    -> the gold file must contain exactly the papers this experiment was run on.
    Aborts if the gold file has papers that no run of <run_dir>(_kg) predicted."""
    if not os.path.exists(gold_file):
        sys.exit(f"Gold file for {run_dir} not found: {gold_file}")
    gold = _ids(gold_file)
    files = [p for d in (run_dir, run_dir + "_kg") for p in sorted(glob.glob(os.path.join(d, "*.jsonl")))
             if not os.path.basename(p).startswith(EXCLUDE_PREFIXES)
             and not os.path.basename(p).endswith(EXCLUDE_SUFFIXES)]
    per_file = {p: _ids(p) for p in files}
    predicted = set().union(*per_file.values()) if per_file else set()
    not_run = gold - predicted
    not_in_gold = predicted - gold
    print(f"[gold check {run_dir}] gold papers: {len(gold)} | papers in predictions: {len(predicted)} "
          f"| gold papers no run predicted: {len(not_run)} | predicted papers not in gold: {len(not_in_gold)}")
    if restrict and not_run:
        gold_file = restrict_gold(run_dir, gold_file, predicted)
        gold = gold & predicted
        not_run = set()
    for p, ids in per_file.items():
        cov = len(ids & gold) / len(gold) if gold else 0
        if cov < 1 - tolerance:
            print(f"   ⚠️  {os.path.relpath(p)} covers only {len(ids & gold)}/{len(gold)} gold papers "
                  f"-> the rest is scored as 'paper_missing' (0)")
    if gold and len(not_run) / len(gold) > tolerance:
        sys.exit(f"❌ {len(not_run)} of {len(gold)} papers in {gold_file} were never run in {run_dir}/"
                 f"{run_dir}_kg (e.g. {sorted(not_run)[:3]}). Wrong gold file for {run_dir}? "
                 f"If these papers were deliberately not run: --restrict-gold-to-predicted "
                 f"(scores only the papers that were run). To score them as 0 instead: --gold-tolerance 1")
    if not_in_gold:
        print(f"   ℹ️  {len(not_in_gold)} predicted papers have no gold labels -> not scored "
              f"(e.g. {sorted(not_in_gold)[:3]})")
    return gold_file


def head_to_head(cards, search_limit):
    """DatasetChat configs + baselines with the same model, temperature and context window
    (DatasetChat has no search limit; baselines restricted to `search_limit`, 'any' = all).
    Only models that exist in BOTH systems."""
    kg = [(p, c) for p, c in cards if c.system == "kg"]
    base = [(p, c) for p, c in cards if c.system == "baseline"
            and (search_limit == "any" or c.search_limit == search_limit)]

    def same(a, b):
        return a.model == b.model and a.temperature == b.temperature and a.ctx == b.ctx

    kg_keep = [(p, c) for p, c in kg if any(same(c, b) for _, b in base)]
    base_keep = [(p, c) for p, c in base if any(same(c, k) for _, k in kg_keep)]
    models = sorted({c.model for _, c in kg_keep})
    return [p for p, _ in kg_keep + base_keep], models


def main():
    ap = argparse.ArgumentParser(description="Score v4/v5 and write one result folder per comparison.")
    ap.add_argument("--views", nargs="+",
                    default=["v4_baselines", "v4_datasetchat", "v5_default"])
    ap.add_argument("--main-temperature", default="0")
    ap.add_argument("--main-ctx", default="32768")
    ap.add_argument("--main-search-limit", default="10")
    ap.add_argument("--popularity-field", default="downloads_all_time",
                    choices=["downloads", "downloads_all_time", "likes"],
                    help="RQ3 popularity measure passed to step 07 (default: all-time downloads)")
    ap.add_argument("--skip-scoring", action="store_true", help="skip steps 04 + 06 (scorecards are current)")
    ap.add_argument("--gold-v4", default=DEFAULT_GOLD, help="requirement profiles of the 100-paper subset")
    ap.add_argument("--gold-v5", default=DEFAULT_GOLD, help="requirement profiles of the 307 papers")
    ap.add_argument("--h2h-search-limit", default="10",
                    help="baseline search limit used in the head-to-head view ('10' = main setting, 'any' = all)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--rq4-design", action="append", default=[], metavar="W:K:N",
                    help="passed to 08_analyse_research_questions.py for the v5 views (cutoff-balanced RQ4 sample)")
    ap.add_argument("--rq4-all-views", action="store_true",
                    help="also pass --rq4-design to the v4 views (bins will be incomplete with 100 papers)")
    ap.add_argument("--restrict-gold-to-predicted", action="store_true",
                    help="drop gold papers that NO run of the folder predicted (copy in results/_gold/, "
                         "original untouched). Papers missing in only SOME runs still count as 0 there.")
    ap.add_argument("--gold-tolerance", type=float, default=0.02,
                    help="max. share of gold papers that no run predicted before aborting (default 0.02)")
    ap.add_argument("--fetch-paper-dates", action="store_true", help="passed to step 07")
    ap.add_argument("--model-cutoffs", default=None,
                    help="model_cutoffs.json for RQ4 (default: working directory, else next to this script)")
    args = ap.parse_args()

    run_dirs = sorted({v.split("_", 1)[0] for v in args.views})
    for d in run_dirs:
        if not os.path.isdir(d):
            sys.exit(f"Folder '{d}' not found (needed for views {args.views}).")

    # ---------------- phase 1: merged predictions + scorecards (steps 04, 05) ----------------
    if not args.skip_scoring:
        gold = {"v4": args.gold_v4, "v5": args.gold_v5}
        if ("v4" in run_dirs and os.path.abspath(args.gold_v4) == os.path.abspath(args.gold_v5)
                and not args.restrict_gold_to_predicted):
            print("ℹ️  v4 and v5 use the same requirement-profile file: v4 covers only the 100-paper subset, "
                  "so pass --restrict-gold-to-predicted (scores v4 on the papers it was run on).")
        for d in run_dirs:
            gold[d] = check_gold(d, gold.get(d, DEFAULT_GOLD), args.gold_tolerance,
                                 args.restrict_gold_to_predicted)
        for d in run_dirs:
            run([PY, MERGE], d)
            run([PY, SCORE, "--gold-file", gold.get(d, DEFAULT_GOLD)], d)

    # ---------------- phase 2: one comparison per view (steps 06, 07) ----------------
    cmp = comparison_module()
    cards = {d: current_scorecards(d, cmp) for d in run_dirs}
    selections = {}
    for view in args.views:
        d = view.split("_", 1)[0]
        if view.endswith("_baselines"):
            sel, note = [p for p, c in cards[d] if c.system == "baseline"], "baselines"
        elif view.endswith("_datasetchat"):
            sel, note = [p for p, c in cards[d] if c.system == "kg"], "DatasetChat"
        elif view.endswith("_head_to_head"):
            sel, models = head_to_head(cards[d], args.h2h_search_limit)
            note = f"models in both systems: {models}"
        elif view.endswith("_default"):
            def is_main(c):
                return (c.temperature == args.main_temperature and c.ctx == args.main_ctx
                        and (c.system == "kg" or c.search_limit == args.main_search_limit))
            sel = [p for p, c in cards[d] if is_main(c)]
            left_out = [os.path.basename(p) for p, c in cards[d] if not is_main(c)]
            n_kg = sum(1 for p, c in cards[d] if is_main(c) and c.system == "kg")
            note = (f"main configuration: {len(sel) - n_kg} baselines + {n_kg} DatasetChat"
                    + (f"; NOT in main config, left out: {left_out}" if left_out else ""))
        elif view.endswith("_all"):
            sel, note = [p for p, _ in cards[d]], "all configurations"
        else:
            sys.exit(f"Unknown view '{view}'")
        selections[view] = (d, sel)
        print(f"[{view}] {len(sel)} scorecards ({note})")

    common14 = ["--n-boot", str(args.n_boot), "--popularity-field", args.popularity_field]
    cutoffs = args.model_cutoffs or next((p for p in ("model_cutoffs.json",
                                                      os.path.join(HERE, "model_cutoffs.json"))
                                          if os.path.exists(p)), None)
    if cutoffs:
        print(f"[RQ4] model cutoffs: {cutoffs}")
        common14 += ["--model-cutoffs", cutoffs]
    else:
        print("⚠️  [RQ4] no model_cutoffs.json found (working directory or next to this script) "
              "-> RQ4 is skipped. Pass --model-cutoffs <path>.")
    if args.fetch_paper_dates:
        common14.append("--fetch-paper-dates")
    rq4_args = sum((["--rq4-design", x] for x in args.rq4_design), [])

    done, skipped = [], []
    for view, (d, sel) in selections.items():
        if not sel:
            skipped.append(view)
            continue
        out = os.path.join(RESULTS_ROOT, view)
        os.makedirs(out, exist_ok=True)
        run([PY, COMPARE, "--scorecards", *sel,
             "--output", os.path.join(out, "model_comparison.json"),
             "--tables-dir", os.path.join(out, "comparison_tables"),
             "--n-boot", str(args.n_boot)], d)
        run([PY, ANALYSE, "--scorecards", *sel,
             "--output", os.path.join(out, "rq_analyses.json"),
             "--tables-dir", os.path.join(out, "rq_tables"), *common14,
             *(rq4_args if (d == "v5" or args.rq4_all_views) else [])], d)
        with open(os.path.join(out, "scorecards_used.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(sel) + "\n")
        done.append(out)

    print("\n" + "=" * 70)
    for o in done:
        print(f"  ✅ {o}/")
    for v in skipped:
        print(f"  ⚠️  {v}: no matching scorecards -> skipped")


if __name__ == "__main__":
    main()
