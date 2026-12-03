"""
Benchmark construction, step 02: select the papers of the benchmark.

Draws papers from the paper pool (step 01) so that every model in model_cutoffs.json has
enough papers before AND after its knowledge cutoff (RQ4): for every model, at least N
papers (--n, default 50) in the W months before its cutoff and N in the W months after it
(--window-months, default 6). Each side is split into K distance bins (--distance-bins,
default 2) with equal quotas, so both sides have the same distribution of distances to the
cutoff. Windows of different models overlap, so every paper is placed where it fills as
many windows as possible at once (greedy, deterministic; papers within a month are drawn at
random with --seed). Papers already in a benchmark (--benchmark) count towards the windows.

For every month that gets papers, --reserve further papers are listed as reserves, to
replace papers that turn out to be unusable during annotation.

Input:  paper_pool.jsonl (step 01), model_cutoffs.json
Output: papers_to_annotate.jsonl   selected papers (input of steps 03-05)
        reserve_papers.jsonl       reserve papers per month
        selection_plan.csv         per month: existing / new / total / pool size
        paper_dates.json           publication date per paper (RQ4 analysis)
A report per model (papers before/after the cutoff, mean distance on each side) is printed.

Usage
  python benchmark_construction/02_select_papers.py
  python benchmark_construction/02_select_papers.py --exclude-models Qwen3.5-35B-A3B Qwen3.8-27B
"""

import os
import re
import csv
import json
import math
import random
import argparse
from collections import Counter, defaultdict

ARXIV_ID_RE = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}(v\d+)?$")


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def month_index(date_str):
    """'2024-06-15' or '2024-06' -> 2024*12 + 5"""
    y, m = int(date_str[:4]), int(date_str[5:7])
    return y * 12 + (m - 1)


def month_label(idx):
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def arxiv_id_date(pid):
    m = ARXIV_ID_RE.match(pid)
    if not m:
        return None
    return f"{2000 + int(m.group(1)):04d}-{int(m.group(2)):02d}-01"


def paper_id_of(rec):
    return str(rec.get("paper_id") or rec.get("id")).strip()


# ------------------------------------------------------------
# main
# ------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Select papers for a symmetric before/after-cutoff comparison.")
    ap.add_argument("--benchmark", default=None,
                    help="optional: papers already in a benchmark; they count towards the windows "
                         "and are not selected again")
    ap.add_argument("--pool", default="paper_pool.jsonl")
    ap.add_argument("--model-cutoffs", default="model_cutoffs.json")
    ap.add_argument("--paper-dates", default=None, help="optional dates for benchmark papers not in the pool")
    ap.add_argument("--n", type=int, default=50, help="papers needed per side and model")
    ap.add_argument("--window-months", type=int, default=6)
    ap.add_argument("--buffer-months", type=int, default=0)
    ap.add_argument("--distance-bins", type=int, default=2,
                    help="split each side into this many distance bins with equal quotas "
                         "(e.g. 4 = quarters) -> same distance distribution before and after")
    ap.add_argument("--max-per-month", type=int, default=None,
                    help="cap for existing+new papers per month (default: ceil(n/window)+2)")
    ap.add_argument("--reserve", type=int, default=3, help="reserve candidates per month that gets new papers")
    ap.add_argument("--models", nargs="+", default=None, help="only these models (substrings of the keys)")
    ap.add_argument("--exclude-models", nargs="+", default=[], help="skip these models (substrings)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="papers_to_annotate.jsonl", help="selected papers (input of step 03)")
    ap.add_argument("--reserve-out", default="reserve_papers.jsonl", help="reserve papers per month")
    ap.add_argument("--plan-out", default="selection_plan.csv")
    ap.add_argument("--dates-out", default="paper_dates.json",
                    help="publication dates of all papers (RQ4 analysis); merged into an existing file")
    args = ap.parse_args()

    N, W, B = args.n, args.window_months, args.buffer_months
    max_pm = args.max_per_month or math.ceil(N / W) + 2

    # ---------- models ----------
    with open(args.model_cutoffs, "r", encoding="utf-8") as f:
        cutoffs = json.load(f)
    models = {m: c for m, c in cutoffs.items()
              if (args.models is None or any(s.lower() in m.lower() for s in args.models))
              and not any(s.lower() in m.lower() for s in args.exclude_models)}
    if not models:
        raise SystemExit("No models left after --models / --exclude-models.")
    for m, c in models.items():
        if not c.endswith("-01"):
            print(f"WARNING: cutoff of {m} ({c}) is not the 1st of a month -- month granularity is used.")

    # ---------- pool ----------
    pool = {}
    for rec in read_jsonl(args.pool):
        pid = paper_id_of(rec)
        if rec.get("published_date"):
            pool[pid] = rec

    # ---------- existing benchmark papers + their dates ----------
    extra_dates = {}
    if args.paper_dates and os.path.exists(args.paper_dates):
        with open(args.paper_dates, "r", encoding="utf-8") as f:
            extra_dates = json.load(f)
    bench_ids = sorted({paper_id_of(r) for r in read_jsonl(args.benchmark)}) if args.benchmark else []
    bench_dates, approx = {}, []
    for pid in bench_ids:
        if pid in pool:
            bench_dates[pid] = pool[pid]["published_date"]
        elif pid in extra_dates:
            bench_dates[pid] = extra_dates[pid]
        elif arxiv_id_date(pid):
            bench_dates[pid] = arxiv_id_date(pid)
            approx.append(pid)
    undated = [p for p in bench_ids if p not in bench_dates]
    print(f"Benchmark: {len(bench_ids)} papers, dated {len(bench_dates)} "
          f"({len(approx)} only via arXiv-ID month), undated {len(undated)}")
    print(f"Pool: {len(pool)} papers with a publication date")

    existing = Counter(month_index(d) for d in bench_dates.values())
    by_month = defaultdict(list)  # candidate pool papers per month, not in the benchmark
    for pid, rec in pool.items():
        if pid not in bench_dates:
            by_month[month_index(rec["published_date"])].append(pid)
    rng = random.Random(args.seed)
    for mi in sorted(by_month):
        lst = sorted(by_month[mi])
        rng.shuffle(lst)
        by_month[mi] = lst

    # ---------- windows ----------
    # unique cutoffs (e.g. all Llama 3.x share one) -> one pair of windows each
    cut_models = defaultdict(list)
    for m, c in models.items():
        cut_models[month_index(c)].append(m)

    # Each side is split into `bins` distance bins of W/bins months (bin 0 = closest to the
    # cutoff), and every bin needs ceil(N/bins) papers. With bins > 1 both sides therefore
    # get the SAME distribution of distances to the cutoff (symmetric comparison).
    K = args.distance_bins
    if W % K:
        raise SystemExit("--window-months must be divisible by --distance-bins")
    per_bin_months, need = W // K, math.ceil(N / K)

    def side_months(ci, side):
        """months ordered by distance from the cutoff (closest first)"""
        if side == "before":
            return [ci - B - 1 - d for d in range(W)]
        return [ci + B + d for d in range(W)]

    windows = []  # dicts: ci, side, bin, months, need
    for ci in sorted(cut_models):
        for side in ("before", "after"):
            ms = side_months(ci, side)
            for k in range(K):
                windows.append({"ci": ci, "side": side, "bin": k, "need": need,
                                "months": set(ms[k * per_bin_months:(k + 1) * per_bin_months])})

    add = Counter()

    def total(months, with_add=True):
        return sum(existing[mi] + (add[mi] if with_add else 0) for mi in months)

    def room(mi):
        return min(len(by_month[mi]) - add[mi], max(0, max_pm - existing[mi] - add[mi]))

    infeasible = []
    for w in windows:
        reachable = sum(existing[mi] + min(len(by_month[mi]), max(0, max_pm - existing[mi])) for mi in w["months"])
        if reachable < w["need"]:
            infeasible.append((w, reachable))
    infeasible_sides = {(w["ci"], w["side"]) for w, _ in infeasible}
    # a side with one infeasible bin is dropped completely (it can never be symmetric)
    active = [w for w in windows if (w["ci"], w["side"]) not in infeasible_sides]

    # ---------- greedy ----------
    while True:
        short = [w for w in active if total(w["months"]) < w["need"]]
        if not short:
            break
        best, best_score = None, None
        for mi in sorted(set().union(*(w["months"] for w in short))):
            if room(mi) <= 0:
                continue
            score = (sum(1 for w in short if mi in w["months"]), -(existing[mi] + add[mi]), -mi)
            if best_score is None or score > best_score:
                best, best_score = mi, score
        if best is None:  # cannot happen for feasible windows, but never loop forever
            break
        add[best] += 1

    # ---------- outputs ----------
    selected, reserves = [], []
    for mi in sorted(add):
        cands = by_month[mi]
        for rank, pid in enumerate(cands[:add[mi] + args.reserve], start=1):
            rec = pool[pid]
            row = {"paper_id": pid, "title": rec.get("title"), "abstract": rec.get("abstract"),
                   "published_date": rec["published_date"], "daily_date": rec.get("daily_date"),
                   "month": month_label(mi), "rank_in_month": rank,
                   "role": "selected" if rank <= add[mi] else "reserve"}
            (selected if row["role"] == "selected" else reserves).append(row)

    for path, rows in ((args.out, selected), (args.reserve_out, reserves)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_months = sorted(set(existing) | set(add) | set().union(*(w["months"] for w in windows)))
    with open(args.plan_out, "w", encoding="utf-8", newline="") as f:
        w_ = csv.writer(f)
        w_.writerow(["month", "existing", "new", "total", "pool_candidates"])
        for mi in all_months:
            w_.writerow([month_label(mi), existing[mi], add[mi], existing[mi] + add[mi], len(by_month[mi])])

    dates_out = {}
    if os.path.exists(args.dates_out):
        with open(args.dates_out, "r", encoding="utf-8") as f:
            dates_out = json.load(f)
    dates_out.update(bench_dates)
    dates_out.update({r["paper_id"]: r["published_date"] for r in selected + reserves})
    with open(args.dates_out, "w", encoding="utf-8") as f:
        json.dump(dates_out, f, indent=1, sort_keys=True)

    # ---------- report ----------
    print(f"\nN={N} per side | window {W} months | {K} distance bin(s) of {per_bin_months} months, "
          f"{need} papers each | buffer {B} | max {max_pm} papers/month | seed {args.seed}")
    print("\nPlan per month (only months that matter):")
    print(f"  {'month':<8} {'exist':>5} {'new':>4} {'total':>5} {'pool':>5}")
    for mi in all_months:
        if existing[mi] or add[mi] or any(mi in w["months"] for w in windows):
            mark = "  <-- all pool papers of this month used" if add[mi] and add[mi] >= len(by_month[mi]) else ""
            print(f"  {month_label(mi):<8} {existing[mi]:>5} {add[mi]:>4} "
                  f"{existing[mi] + add[mi]:>5} {len(by_month[mi]):>5}{mark}")
    print(f"\nNew papers to annotate: {sum(add.values())}  (+ {len(reserves)} reserves)")

    def mean_dist(ci, side):
        """mean distance (months) to the cutoff of the papers that a per-bin balanced draw
        would use: `need` papers from every bin -> mean of the bin centres if all are full"""
        dist = []
        for d, mi in enumerate(side_months(ci, side)):
            dist += [d + 0.5] * (existing[mi] + add[mi])
        return sum(dist) / len(dist) if dist else float("nan")

    print(f"\nPer model: papers in window, now -> with new papers (need {N} per side, {need} per bin)")
    print(f"  {'model(s)':<52} {'cutoff':<8} {'before':>10} {'after':>10}  "
          f"{'bins before (closest first)':<28} {'bins after':<20} mean dist b/a")
    for ci in sorted(cut_models):
        names = ", ".join(sorted(cut_models[ci]))
        cols, bins_txt, flags = [], [], []
        for side in ("before", "after"):
            ws = [w for w in windows if w["ci"] == ci and w["side"] == side]
            ms = set().union(*(w["months"] for w in ws))
            cols.append(f"{total(ms, False):>3} -> {total(ms):>3}")
            bins_txt.append("/".join(str(total(w["months"])) for w in ws))
            if (ci, side) in infeasible_sides:
                flags.append(f"{side} INFEASIBLE")
        print(f"  {names[:52]:<52} {month_label(ci):<8} {cols[0]:>10} {cols[1]:>10}  "
              f"{bins_txt[0]:<28} {bins_txt[1]:<20} "
              f"{mean_dist(ci, 'before'):.1f} / {mean_dist(ci, 'after'):.1f}"
              + (f"   [{'; '.join(flags)}]" if flags else ""))

    if infeasible:
        print("\nInfeasible (not enough papers on the Hub even with all of them, under the "
              "--max-per-month cap, or the window lies in the future) -> raise --max-per-month, "
              "shorten --window-months, or exclude these models:")
        for w, reach in infeasible:
            months = sorted(w["months"])
            print(f"  {', '.join(sorted(cut_models[w['ci']]))} [{w['side']}, bin {w['bin']}: "
                  f"{month_label(months[0])}..{month_label(months[-1])}]: max {reach} of {w['need']} reachable")
    if approx:
        print(f"\nNote: {len(approx)} benchmark papers are not in the pool; their month comes from the "
              f"arXiv ID (pass --paper-dates for exact dates): {approx[:5]}")
    print(f"\nWritten: {args.out} ({len(selected)} papers), {args.reserve_out} ({len(reserves)} reserves), "
          f"{args.plan_out}, {args.dates_out}")


if __name__ == "__main__":
    main()
